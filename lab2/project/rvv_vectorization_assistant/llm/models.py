"""LLM模块数据模型定义"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from datetime import datetime
import re


@dataclass
class LLMRequest:
    """LLM请求模型"""
    prompt: str
    model: str = ""
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    stop: Optional[List[str]] = None
    request_id: str = field(default_factory=lambda: f"req_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}")
    metadata: Dict[str, Any] = field(default_factory=dict)
    # 新增字段用于数据记录和监控
    timestamp: datetime = field(default_factory=datetime.now)
    source_module: str = ""           # 调用来源模块
    request_type: str = ""            # 请求类型
    context: Dict[str, Any] = field(default_factory=dict)  # 请求上下文
    parameters: Dict[str, Any] = field(default_factory=dict)  # 模型参数
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        data = {
            "prompt": self.prompt,
            "model": self.model,
            "request_id": self.request_id
        }
        
        # 添加可选参数
        if self.max_tokens is not None:
            data["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            data["temperature"] = self.temperature
        if self.top_p is not None:
            data["top_p"] = self.top_p
        if self.stop:
            data["stop"] = self.stop
        if self.metadata:
            data["metadata"] = self.metadata
            
        return data


@dataclass
class LLMResponse:
    """LLM响应模型"""
    content: str
    model: str = ""
    finish_reason: str = ""
    request_id: str = ""
    response_time: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)
    raw_response: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    success: bool = True
    # 新增字段用于数据记录和监控
    timestamp: datetime = field(default_factory=datetime.now)
    usage: Dict[str, int] = field(default_factory=dict)  # 兼容旧字段名
    
    def get_code(self) -> Optional[str]:
        """从响应中提取代码块"""
        if not self.content or not self.success:
            return None
            
        # 匹配代码块 ```c ... ``` 或 ```cpp ... ```
        code_pattern = r'```(?:c|cpp|C)\s*\n(.*?)\n```'
        matches = re.findall(code_pattern, self.content, re.DOTALL)
        
        if matches:
            # 返回最长的代码块
            return max(matches, key=len).strip()
        
        # 如果没有代码块标记，尝试提取看起来像C代码的部分
        lines = self.content.split('\n')
        code_lines = []
        in_code = False
        
        for line in lines:
            stripped = line.strip()
            # 检测C代码特征
            if any(keyword in stripped for keyword in ['#include', 'void ', 'int ', 'float ', 'double ', 
                                                      'for(', 'if(', 'while(', 'return ', '{', '}']):
                in_code = True
                code_lines.append(line)
            elif in_code and stripped:
                code_lines.append(line)
            elif in_code and not stripped:
                code_lines.append(line)  # 保留空行
            elif in_code and stripped.startswith('//'):
                code_lines.append(line)  # 保留注释
            elif in_code:
                break  # 代码块结束
        
        if code_lines:
            return '\n'.join(code_lines).strip()
        
        return None
    
    def get_explanation(self) -> str:
        """获取代码说明（去除代码块后的文本）"""
        if not self.content:
            return ""
        
        # 移除代码块
        content_without_code = re.sub(r'```(?:c|cpp|C)\s*\n.*?\n```', '', self.content, flags=re.DOTALL)
        
        # 清理多余的空行和空格
        lines = [line.strip() for line in content_without_code.split('\n')]
        lines = [line for line in lines if line]
        
        return '\n'.join(lines)
    
    def is_valid_code(self) -> bool:
        """检查是否包含有效的代码"""
        code = self.get_code()
        if not code:
            return False
        
        # 基本的C代码检查
        required_patterns = [
            r'#include\s*<.*?>',  # 包含头文件
            r'(void|int|float|double)\s+\w+\s*\(',  # 函数定义
        ]
        
        for pattern in required_patterns:
            if re.search(pattern, code):
                return True
                
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "content": self.content,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "request_id": self.request_id,
            "response_time": self.response_time,
            "token_usage": self.token_usage,
            "error": self.error,
            "success": self.success,
            "extracted_code": self.get_code(),
            "explanation": self.get_explanation(),
            "is_valid_code": self.is_valid_code()
        }


@dataclass
class ModelInfo:
    """模型信息"""
    name: str
    provider: str
    max_tokens: int = 4096
    context_window: int = 4096
    supports_streaming: bool = False
    pricing: Dict[str, float] = field(default_factory=dict)
    capabilities: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "name": self.name,
            "provider": self.provider,
            "max_tokens": self.max_tokens,
            "context_window": self.context_window,
            "supports_streaming": self.supports_streaming,
            "pricing": self.pricing,
            "capabilities": self.capabilities
        }


@dataclass
class ProviderConfig:
    """提供商配置"""
    base_url: str
    api_key: str
    model: str
    api_format: str = "chat_completions"  # chat_completions | responses
    timeout: int = 300
    max_retries: int = 3
    retry_delay: int = 2
    headers: Dict[str, str] = field(default_factory=dict)
    generation_params: Dict[str, Any] = field(default_factory=dict)
    
    def validate(self) -> bool:
        """验证配置有效性"""
        if not self.base_url or not self.api_key or not self.model:
            return False
        if isinstance(self.api_key, str) and self.api_key.startswith("__MISSING_ENV_VAR_"):
            return False
        if self.api_format not in {"chat_completions", "responses"}:
            return False
        
        if self.timeout <= 0 or self.max_retries < 0 or self.retry_delay < 0:
            return False
            
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "base_url": self.base_url,
            "api_key": "***" if self.api_key else "",  # 隐藏API密钥
            "model": self.model,
            "api_format": self.api_format,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "retry_delay": self.retry_delay,
            "headers": self.headers,
            "generation_params": self.generation_params
        }


@dataclass
class RequestStats:
    """请求统计信息"""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_tokens: int = 0
    total_response_time: float = 0.0
    error_types: Dict[str, int] = field(default_factory=dict)
    
    def add_request(self, response: LLMResponse):
        """添加请求统计"""
        self.total_requests += 1
        self.total_response_time += response.response_time
        
        if response.success:
            self.successful_requests += 1
            if response.token_usage:
                self.total_tokens += response.token_usage.get('total_tokens', 0)
        else:
            self.failed_requests += 1
            if response.error:
                error_type = response.error.split(':')[0] if ':' in response.error else response.error
                self.error_types[error_type] = self.error_types.get(error_type, 0) + 1
    
    @property
    def success_rate(self) -> float:
        """成功率"""
        if self.total_requests == 0:
            return 0.0
        return self.successful_requests / self.total_requests
    
    @property
    def average_response_time(self) -> float:
        """平均响应时间"""
        if self.total_requests == 0:
            return 0.0
        return self.total_response_time / self.total_requests
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "success_rate": self.success_rate,
            "total_tokens": self.total_tokens,
            "average_response_time": self.average_response_time,
            "error_types": self.error_types
        }
    
    def reset(self):
        """重置统计"""
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.total_tokens = 0
        self.total_response_time = 0.0
        self.error_types.clear()


@dataclass
class CacheEntry:
    """缓存条目"""
    key: str
    response: LLMResponse
    timestamp: datetime
    ttl: int = 3600  # 缓存生存时间（秒）
    
    def is_expired(self) -> bool:
        """检查是否过期"""
        return (datetime.now() - self.timestamp).total_seconds() > self.ttl
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "key": self.key,
            "response": self.response.to_dict(),
            "timestamp": self.timestamp.isoformat(),
            "ttl": self.ttl,
            "is_expired": self.is_expired()
        }


@dataclass
class LLMLogEntry:
    """LLM日志条目 - 用于数据记录器"""
    request_id: str
    timestamp: datetime
    source_module: str         # 来源模块：generator/knowledge/etc
    request_type: str          # 请求类型：initial_gen/fix_gen/rag_query/etc
    model: str
    prompt_length: int
    response_length: int
    response_time: float
    token_usage: Dict[str, int]
    success: bool
    error_message: Optional[str]
    request_content: str = ""  # 完整请求内容（可选）
    response_content: str = "" # 完整响应内容（可选）
    context_info: Dict[str, Any] = field(default_factory=dict)  # 上下文信息
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "request_id": self.request_id,
            "timestamp": self.timestamp.isoformat(),
            "source_module": self.source_module,
            "request_type": self.request_type,
            "model": self.model,
            "prompt_length": self.prompt_length,
            "response_length": self.response_length,
            "response_time": self.response_time,
            "token_usage": self.token_usage,
            "success": self.success,
            "error_message": self.error_message,
            "request_content": self.request_content,
            "response_content": self.response_content,
            "context_info": self.context_info
        } 
