"""LLM客户端核心管理器"""

import asyncio
import time
import hashlib
import logging
from typing import Dict, Any, List, Optional, Union
from datetime import datetime, timedelta
from collections import OrderedDict

from .models import (
    LLMRequest, LLMResponse, ModelInfo, ProviderConfig,
    RequestStats, CacheEntry
)
from .openai_compatible import OpenAICompatibleProvider
from .processors import ResponseProcessor
from shared.exceptions import (
    LLMException, ConfigurationError, CacheError,
    RetryExhaustedError, ProcessingError
)


class LLMClient:
    """LLM客户端核心管理器"""

    def __init__(self, config_manager):
        """初始化LLM客户端

        Args:
            config_manager: 配置管理器实例
        """
        self.logger = logging.getLogger(__name__)
        self.config_manager = config_manager
        self.provider = None
        self.processor = ResponseProcessor()
        self.stats = RequestStats()
        
        # 缓存配置 - 从配置文件获取
        cache_config = self.config_manager.get_config('llm.cache')
        if not cache_config:
            raise ConfigurationError("配置文件中缺少 'llm.cache' 配置项")
        
        if 'enabled' not in cache_config:
            raise ConfigurationError("配置文件中缺少 'llm.cache.enabled' 配置项")
        if 'size_limit' not in cache_config:
            raise ConfigurationError("配置文件中缺少 'llm.cache.size_limit' 配置项")
        if 'ttl' not in cache_config:
            raise ConfigurationError("配置文件中缺少 'llm.cache.ttl' 配置项")
        
        self.cache_enabled = cache_config['enabled']
        self.cache_size_limit = cache_config['size_limit']
        self.cache_ttl = cache_config['ttl']
        self._cache = OrderedDict()
        
        # 初始化提供商
        self._initialize_provider()

    def _initialize_provider(self):
        """初始化LLM提供商"""
        try:
            llm_config = self.config_manager.get_llm_config()
            
            if not llm_config:
                raise ConfigurationError("LLM配置为空")
            
            # 检查必需的配置项
            required_fields = ['base_url', 'api_key', 'model', 'timeout', 'max_retries']
            for field in required_fields:
                if field not in llm_config:
                    raise ConfigurationError(f"配置文件中缺少 'llm.{field}' 配置项")
            
            if 'generation' not in llm_config:
                raise ConfigurationError("配置文件中缺少 'llm.generation' 配置项")
            
            # 构建提供商配置
            provider_config = ProviderConfig(
                base_url=llm_config['base_url'],
                api_key=llm_config['api_key'],
                model=llm_config['model'],
                api_format=llm_config.get("api_format", "chat_completions"),
                timeout=llm_config['timeout'],
                max_retries=llm_config['max_retries'],
                retry_delay=llm_config.get('retry_delay', 2),  # 这个可以有默认值
                headers=llm_config.get('headers', {}),  # 这个可以有默认值
                generation_params=llm_config['generation']
            )
            
            # 验证配置
            if not provider_config.validate():
                raise ConfigurationError("LLM提供商配置无效")

            # 创建提供商实例
            self.provider = OpenAICompatibleProvider(provider_config)

            self.logger.info(f"LLM提供商初始化成功: {provider_config.model}")

        except Exception as e:
            self.logger.error(f"LLM提供商初始化失败: {e}")
            self.provider = None
            raise
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        if self.provider:
            await self.provider.__aenter__()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        if self.provider:
            await self.provider.__aexit__(exc_type, exc_val, exc_tb)
    
    def _create_cache_key(self, prompt: str, **kwargs) -> str:
        """创建缓存键"""
        if self.provider:
            return self.provider.create_cache_key(prompt, **kwargs)
        
        # 如果提供商不可用，使用简单的哈希
        key_data = {"prompt": prompt, **kwargs}
        key_str = str(key_data)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _get_from_cache(self, cache_key: str) -> Optional[LLMResponse]:
        """从缓存获取响应"""
        if not self.cache_enabled or cache_key not in self._cache:
            return None
        
        entry = self._cache[cache_key]
        
        # 检查是否过期
        if entry.is_expired():
            del self._cache[cache_key]
            return None
        
        # 移到最后（LRU策略）
        self._cache.move_to_end(cache_key)
        
        # 返回缓存的响应副本
        cached_response = entry.response
        response = LLMResponse(
            content=cached_response.content,
            model=cached_response.model,
            finish_reason=cached_response.finish_reason,
            request_id=f"cached_{int(time.time())}",
            response_time=0.0,  # 缓存响应时间为0
            token_usage=cached_response.token_usage.copy(),
            raw_response=cached_response.raw_response.copy(),
            success=cached_response.success,
            error=cached_response.error
        )
        
        return response
    
    def _save_to_cache(self, cache_key: str, response: LLMResponse):
        """保存响应到缓存"""
        if not self.cache_enabled or not response.success:
            return
        
        # 检查缓存大小限制
        while len(self._cache) >= self.cache_size_limit:
            # 删除最旧的条目
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        
        # 创建缓存条目
        entry = CacheEntry(
            key=cache_key,
            response=response,
            timestamp=datetime.now(),
            ttl=self.cache_ttl
        )
        
        self._cache[cache_key] = entry
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """生成响应
        
        Args:
            prompt: 输入提示词
            **kwargs: 生成参数
            
        Returns:
            LLM响应对象
        """
        if not self.provider:
            return LLMResponse(
                content="",
                error="LLM提供商未初始化",
                success=False
            )
        
        # 创建缓存键
        cache_key = self._create_cache_key(prompt, **kwargs)
        
        # 尝试从缓存获取
        cached_response = self._get_from_cache(cache_key)
        if cached_response:
            print(f"🔄 使用缓存响应: {cache_key[:8]}...")
            return cached_response
        
        start_time = time.time()
        
        try:
            # 调用提供商生成
            response = await self.provider.generate(prompt, **kwargs)
            
            # 处理响应
            if response.success:
                try:
                    response = self.processor.process_response(response)
                except ProcessingError as e:
                    print(f"[WARN] 响应处理失败: {e}")
                    # 处理失败不影响原始响应
            
            # 保存到缓存
            self._save_to_cache(cache_key, response)
            
            # 更新统计
            self.stats.add_request(response)
            
            return response
            
        except Exception as e:
            # 创建错误响应
            error_response = LLMResponse(
                content="",
                model=kwargs.get("model", ""),
                request_id=f"error_{int(time.time())}",
                response_time=time.time() - start_time,
                error=str(e),
                success=False
            )
            
            # 更新统计
            self.stats.add_request(error_response)
            
            return error_response
    
    async def generate_batch(self, prompts: List[str], **kwargs) -> List[LLMResponse]:
        """批量生成响应
        
        Args:
            prompts: 提示词列表
            **kwargs: 生成参数
            
        Returns:
            响应列表
        """
        if not self.provider:
            error_response = LLMResponse(
                content="",
                error="LLM提供商未初始化",
                success=False
            )
            return [error_response] * len(prompts)
        
        # 检查缓存
        responses = []
        uncached_prompts = []
        uncached_indices = []
        
        for i, prompt in enumerate(prompts):
            cache_key = self._create_cache_key(prompt, **kwargs)
            cached_response = self._get_from_cache(cache_key)
            
            if cached_response:
                responses.append(cached_response)
            else:
                responses.append(None)  # 占位符
                uncached_prompts.append(prompt)
                uncached_indices.append(i)
        
        # 批量处理未缓存的提示词
        if uncached_prompts:
            try:
                uncached_responses = await self.provider.generate_batch(uncached_prompts, **kwargs)
                
                # 处理响应并填充结果
                for j, response in enumerate(uncached_responses):
                    original_index = uncached_indices[j]
                    
                    # 处理响应
                    if response.success:
                        try:
                            response = self.processor.process_response(response)
                        except ProcessingError as e:
                            print(f"[WARN] 响应处理失败: {e}")
                    
                    # 保存到缓存
                    cache_key = self._create_cache_key(uncached_prompts[j], **kwargs)
                    self._save_to_cache(cache_key, response)
                    
                    # 更新统计
                    self.stats.add_request(response)
                    
                    responses[original_index] = response
                    
            except Exception as e:
                # 为所有未缓存的请求创建错误响应
                error_response = LLMResponse(
                    content="",
                    error=str(e),
                    success=False
                )
                
                for index in uncached_indices:
                    responses[index] = error_response
                    self.stats.add_request(error_response)
        
        return responses
    
    def refresh_config(self):
        """刷新配置并重新初始化提供商"""
        try:
            self.config_manager.refresh_config()
            self._initialize_provider()
            print("[OK] LLM配置已刷新")
        except Exception as e:
            print(f"[ERROR] 配置刷新失败: {e}")
    
    def get_provider_status(self) -> Dict[str, Any]:
        """获取提供商状态"""
        if not self.provider:
            return {
                "status": "未初始化",
                "provider": None,
                "model": None,
                "config_valid": False
            }
        
        try:
            model_info = self.provider.get_model_info()
            config_summary = self.provider.get_config_summary()
            
            return {
                "status": "已就绪",
                "provider": model_info.provider,
                "model": model_info.name,
                "config_valid": True,
                "model_info": model_info.to_dict(),
                "config": config_summary,
                "stats": self.stats.to_dict(),
                "cache_size": len(self._cache)
            }
        except Exception as e:
            return {
                "status": "错误",
                "provider": None,
                "model": None,
                "config_valid": False,
                "error": str(e)
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取请求统计"""
        return self.stats.to_dict()
    
    def reset_stats(self):
        """重置统计"""
        self.stats.reset()
        print("统计已重置")
    
    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        print("缓存已清空")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """获取缓存信息"""
        total_entries = len(self._cache)
        expired_entries = sum(1 for entry in self._cache.values() if entry.is_expired())
        
        return {
            "enabled": self.cache_enabled,
            "total_entries": total_entries,
            "expired_entries": expired_entries,
            "size_limit": self.cache_size_limit,
            "ttl_seconds": self.cache_ttl,
            "hit_rate": self._calculate_cache_hit_rate()
        }
    
    def _calculate_cache_hit_rate(self) -> float:
        """计算缓存命中率（简化版本）"""
        # 这里简化实现，实际项目中可以维护更详细的统计
        if self.stats.total_requests == 0:
            return 0.0
        
        # 假设缓存命中的请求响应时间接近0
        fast_responses = sum(1 for _ in range(min(100, len(self._cache))))
        return fast_responses / max(1, self.stats.total_requests) * 100
    
    def set_cache_config(self, enabled: bool = None, size_limit: int = None, ttl: int = None):
        """设置缓存配置"""
        if enabled is not None:
            self.cache_enabled = enabled
        
        if size_limit is not None:
            self.cache_size_limit = max(1, size_limit)
            # 如果当前缓存超过新限制，清理旧条目
            while len(self._cache) > self.cache_size_limit:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
        
        if ttl is not None:
            self.cache_ttl = max(60, ttl)  # 最小1分钟
        
        print(f"缓存配置已更新: enabled={self.cache_enabled}, "
              f"size_limit={self.cache_size_limit}, ttl={self.cache_ttl}")
    
    def estimate_cost(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """估算请求成本（基于token数量）"""
        if not self.provider:
            return {"error": "提供商未初始化"}
        
        try:
            # 估算token数量
            prompt_tokens = self.provider.estimate_tokens(prompt)
            max_tokens = kwargs.get('max_tokens', 1000)
            
            model_info = self.provider.get_model_info()
            
            # 简化的成本估算（实际需要根据具体提供商定价）
            pricing = model_info.pricing
            
            if pricing:
                prompt_cost = prompt_tokens * pricing.get('input', 0) / 1000
                completion_cost = max_tokens * pricing.get('output', 0) / 1000
                total_cost = prompt_cost + completion_cost
            else:
                prompt_cost = completion_cost = total_cost = 0
            
            return {
                "prompt_tokens": prompt_tokens,
                "max_completion_tokens": max_tokens,
                "total_tokens": prompt_tokens + max_tokens,
                "estimated_cost": {
                    "prompt": prompt_cost,
                    "completion": completion_cost,
                    "total": total_cost,
                    "currency": "USD"
                }
            }
            
        except Exception as e:
            return {"error": f"成本估算失败: {e}"}
    
    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        if not self.provider:
            return {
                "healthy": False,
                "error": "提供商未初始化"
            }
        
        try:
            # 发送简单的测试请求
            test_prompt = "Hello, test."
            response = await self.generate(test_prompt, max_tokens=10, temperature=0.1)
            
            return {
                "healthy": response.success,
                "response_time": response.response_time,
                "error": response.error if not response.success else None,
                "model": response.model,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                "healthy": False,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
