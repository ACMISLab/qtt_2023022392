"""OpenAI兼容的LLM提供商实现"""

import asyncio
import aiohttp
import json
import time
import hashlib
import logging
from typing import Dict, Any, List, Optional, Union
from dataclasses import asdict

from .models import LLMRequest, LLMResponse, ModelInfo, ProviderConfig
from shared.exceptions import (
    LLMException, AuthenticationError, NetworkError, TimeoutError,
    InvalidResponseError, TokenLimitError, ConfigurationError,
    create_exception_from_response, create_exception_from_error
)

logger = logging.getLogger(__name__)

class OpenAICompatibleProvider:
    """OpenAI兼容的LLM提供商"""
    
    def __init__(self, config: ProviderConfig):
        """初始化提供商
        
        Args:
            config: 提供商配置
        """
        self.config = config
        self._session = None
        self._model_info = None
        
        # 验证配置
        if not self.config.validate():
            raise ConfigurationError("提供商配置无效")
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        await self._ensure_session()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        await self.close()
    
    async def _ensure_session(self):
        """确保HTTP会话已创建"""
        # 检查会话是否需要重新创建
        need_new_session = False
        
        if self._session is None or self._session.closed:
            need_new_session = True
        else:
            # 检查会话是否在当前事件循环中
            try:
                current_loop = asyncio.get_running_loop()
                # 如果会话的事件循环与当前不同，需要重新创建
                if hasattr(self._session, '_loop') and self._session._loop != current_loop:
                    need_new_session = True
                    # 标记旧会话为已关闭，避免异步close警告
                    try:
                        # 获取连接器并强制同步关闭
                        connector = getattr(self._session, '_connector', None) or getattr(self._session, 'connector', None)
                        if connector and hasattr(connector, '_close'):
                            try:
                                connector._close()
                            except Exception:
                                pass
                        
                        # 标记会话为已关闭
                        if hasattr(self._session, '_closed'):
                            self._session._closed = True
                    except:
                        pass
                    self._session = None
            except RuntimeError:
                # 没有运行中的事件循环，保持现有会话
                pass
        
        if need_new_session:
            # 从配置中获取超时时间，不使用默认值
            if not self.config.timeout or self.config.timeout <= 0:
                raise ValueError("配置文件中的 'llm.timeout' 必须是大于0的数值")
            timeout_seconds = self.config.timeout
            timeout = aiohttp.ClientTimeout(total=timeout_seconds)
            
            # 优化连接池配置，增加连接复用
            connector = aiohttp.TCPConnector(
                limit=100,              # 总连接池大小
                limit_per_host=20,      # 每个主机的连接数（增加以支持并发）
                keepalive_timeout=300,  # 保持连接300秒
                enable_cleanup_closed=True,  # 自动清理关闭的连接
                ttl_dns_cache=300,      # DNS缓存5分钟
                use_dns_cache=True      # 启用DNS缓存
            )
            
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "RVV-Optimizer/1.0",
                "Connection": "keep-alive"  # 明确要求保持连接
            }
            headers.update(self.config.headers)
            
            self._session = aiohttp.ClientSession(
                timeout=timeout,
                connector=connector,
                headers=headers
            )
    
    async def close(self):
        """关闭HTTP会话，确保资源完全释放"""
        if self._session and not self._session.closed:
            try:
                logger.debug("开始关闭 aiohttp 会话...")
                
                # 等待所有挂起的请求完成
                await asyncio.sleep(0.1)
                
                # 获取连接器引用（在关闭会话前）
                connector = getattr(self._session, '_connector', None) or getattr(self._session, 'connector', None)
                
                # 关闭会话
                await self._session.close()
                
                # 等待会话关闭完成
                await asyncio.sleep(0.1)
                
                # 如果连接器存在且未关闭，显式关闭它
                if connector and not getattr(connector, '_closed', False):
                    try:
                        logger.debug("显式关闭连接器...")
                        await connector.close()
                        # 等待连接器完全关闭
                        await asyncio.sleep(0.1)
                        logger.debug("连接器已成功关闭")
                    except Exception as connector_error:
                        logger.debug(f"关闭连接器时出错（可忽略）: {connector_error}")
                
                logger.debug("HTTP会话已成功关闭")
                
            except Exception as e:
                # 忽略关闭时的错误，但记录日志
                logger.debug(f"关闭会话时出现错误（可忽略）: {e}")
                
                # 尝试强制关闭连接器
                try:
                    connector = getattr(self._session, '_connector', None) or getattr(self._session, 'connector', None)
                    if connector and not getattr(connector, '_closed', False):
                        logger.debug("尝试强制关闭连接器...")
                        await connector.close()
                        await asyncio.sleep(0.05)
                        logger.debug("强制关闭连接器完成")
                except Exception as connector_error:
                    logger.debug(f"强制关闭连接器时出错（可忽略）: {connector_error}")
                    
            finally:
                self._session = None

    def __del__(self):
        """析构函数，确保资源清理"""
        if self._session and not self._session.closed:
            logger.warning("OpenAICompatibleProvider 被销毁时会话未正确关闭，这可能导致资源泄漏")
            # 注意：在析构函数中不能调用异步方法，只能强制关闭
            try:
                # 获取连接器
                connector = getattr(self._session, '_connector', None) or getattr(self._session, 'connector', None)
                
                # 强制同步关闭连接器（如果存在）
                if connector and hasattr(connector, '_close'):
                    # 直接调用内部的同步关闭方法
                    try:
                        connector._close()
                    except Exception:
                        pass
                
                # 标记会话为已关闭，避免后续访问
                if hasattr(self._session, '_closed'):
                    self._session._closed = True
                
                # 清空会话引用
                self._session = None
                
            except Exception as e:
                logger.debug(f"析构函数中强制关闭会话时出错（可忽略）: {e}")
                # 确保会话引用被清空
                self._session = None
    
    def _build_messages(self, prompt: str) -> List[Dict[str, str]]:
        """构建消息格式"""
        return [
            {
                "role": "system",
                "content": "你是一个RISC-V RVV向量内置函数优化专家。请严格按照要求生成高质量的C代码。"
            },
            {
                "role": "user", 
                "content": prompt
            }
        ]
    
    def _build_request_payload(self, request: LLMRequest) -> Dict[str, Any]:
        """构建请求载荷"""
        model = request.model or self.config.model

        if getattr(self.config, "api_format", "chat_completions") == "responses":
            # NOTE: Some OpenAI-compatible gateways require `input` to be a list of message objects
            # (not a plain string). Use the structured form for compatibility.
            payload = {
                "model": model,
                "instructions": "你是一个RISC-V RVV向量内置函数优化专家。请严格按照要求生成高质量的C代码。",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": request.prompt},
                        ],
                    }
                ],
                "stream": True,  # Some gateways require SSE streaming for Responses
            }
        else:
            messages = self._build_messages(request.prompt)
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,  # 暂不支持流式
            }
        
        # 添加生成参数
        generation_params = self.config.generation_params.copy()
        
        # 请求级别的参数覆盖配置级别的参数
        if request.max_tokens is not None:
            generation_params["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            generation_params["temperature"] = request.temperature
        if request.top_p is not None:
            generation_params["top_p"] = request.top_p
        if request.stop:
            generation_params["stop"] = request.stop
        
        if getattr(self.config, "api_format", "chat_completions") == "responses":
            # Responses API uses max_output_tokens; also supports "reasoning": {"effort": ...}
            if "max_tokens" in generation_params and "max_output_tokens" not in generation_params:
                generation_params["max_output_tokens"] = generation_params.pop("max_tokens")
            # Stop sequences are not part of the minimal Responses adapter used here.
            generation_params.pop("stop", None)
            # Some gateways only accept a minimal subset of parameters for Responses.
            generation_params.pop("temperature", None)
            generation_params.pop("top_p", None)
            reasoning_effort = generation_params.pop("reasoning_effort", None)
            if reasoning_effort:
                payload["reasoning"] = {"effort": str(reasoning_effort)}

        payload.update(generation_params)
        
        return payload

    async def _read_sse_responses_payload(self, response: aiohttp.ClientResponse) -> Dict[str, Any]:
        """Parse a Responses API SSE stream into a best-effort JSON dict."""
        chunks: List[str] = []
        final_obj: Optional[Dict[str, Any]] = None
        saw_any_event = False
        seen_types: List[str] = []

        def _extract_text_from_event(obj: Dict[str, Any]) -> str:
            # Common shapes:
            # - {"type": "...delta", "delta": "text"}
            # - {"type": "...delta", "delta": {"text": "text"}}
            # - {"type": "...delta", "text": "text"}
            # - {"output_text": "text"}
            delta = obj.get("delta")
            if isinstance(delta, str):
                return delta
            if isinstance(delta, dict):
                txt = delta.get("text") or delta.get("output_text")
                if isinstance(txt, str):
                    return txt

            if isinstance(obj.get("text"), str):
                return str(obj.get("text"))
            if isinstance(obj.get("output_text"), str):
                return str(obj.get("output_text"))

            content = obj.get("content")
            if isinstance(content, list):
                out = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") in {"output_text", "text"} and isinstance(part.get("text"), str):
                        out.append(str(part.get("text")))
                if out:
                    return "".join(out)

            return ""

        while not response.content.at_eof():
            raw = await response.content.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            if not line.startswith("data:"):
                continue

            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break

            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue

            if not isinstance(obj, dict):
                continue
            saw_any_event = True

            # Some gateways send the full response object in a wrapping event.
            if isinstance(obj.get("response"), dict):
                final_obj = obj["response"]

            # OpenAI-style event objects often have `type` and `delta`.
            evt_type = str(obj.get("type") or "")
            if evt_type:
                seen_types.append(evt_type)
            if evt_type.endswith(".delta"):
                txt = _extract_text_from_event(obj)
                if txt:
                    chunks.append(txt)

            # Some gateways stream `output_text` directly.
            if isinstance(obj.get("output_text"), str):
                final_obj = obj

            # Completion events: stop reading once the overall response is completed.
            # Do NOT stop on sub-events like `response.output_text.done`, which can appear
            # before `response.completed`.
            if evt_type in {"response.completed", "response.done", "response.failed"}:
                if isinstance(obj.get("response"), dict):
                    final_obj = obj["response"]
                break

            if isinstance(final_obj, dict) and str(final_obj.get("status") or "") in {"completed", "failed"}:
                break

        if final_obj is not None:
            # If we only got deltas but the final object has no output_text, synthesize it.
            if not isinstance(final_obj.get("output_text"), str) and chunks:
                final_obj = dict(final_obj)
                final_obj["output_text"] = "".join(chunks)
            return final_obj

        # Fallback: if we saw no SSE events at all, return a minimal error-like payload.
        if not saw_any_event and not chunks:
            return {"error": {"message": "SSE stream contained no events"}}

        # If we saw events but extracted nothing, include event types for debugging/triage.
        if saw_any_event and not chunks and final_obj is None:
            return {"error": {"message": "SSE stream produced no text", "seen_types": seen_types[:50]}}

        return {"output_text": "".join(chunks)}

    async def _poll_responses_until_complete(self, response_obj: Dict[str, Any]) -> Dict[str, Any]:
        """Poll `GET /responses/{id}` until the response is completed or output becomes available."""
        if not isinstance(response_obj, dict):
            return response_obj

        resp_id = response_obj.get("id")
        if not resp_id:
            return response_obj

        base = str(self.config.base_url or "").rstrip("/")
        url = f"{base}/responses/{resp_id}"

        start = time.time()
        deadline = start + max(1, int(self.config.timeout or 30))
        delay = 0.5

        while time.time() < deadline:
            status = str(response_obj.get("status") or "")
            out_text = response_obj.get("output_text")
            out = response_obj.get("output")

            if status and status not in {"in_progress", "queued"}:
                return response_obj
            if isinstance(out_text, str) and out_text.strip():
                return response_obj
            if isinstance(out, list) and len(out) > 0:
                return response_obj

            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 3.0)

            async with self._session.get(url) as r:
                body = await r.text()
                if r.status != 200:
                    try:
                        data = json.loads(body)
                    except json.JSONDecodeError:
                        data = {"error": {"message": f"无效的JSON响应: {body[:200]}..."}}
                    raise create_exception_from_response(r.status, data)

                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError:
                    parsed = None

                if isinstance(parsed, dict):
                    response_obj = parsed

        return response_obj
    
    async def _make_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """发送HTTP请求"""
        await self._ensure_session()

        if getattr(self.config, "api_format", "chat_completions") == "responses":
            url = f"{self.config.base_url.rstrip('/')}/responses"
        else:
            url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        
        try:
            async with self._session.post(url, json=payload) as response:
                # Check HTTP status first; error responses are usually JSON (not SSE).
                if response.status != 200:
                    response_text = await response.text()
                    try:
                        response_data = json.loads(response_text)
                    except json.JSONDecodeError:
                        response_data = {"error": {"message": f"无效的JSON响应: {response_text[:200]}..."}}
                    raise create_exception_from_response(response.status, response_data)

                api_format = getattr(self.config, "api_format", "chat_completions")
                is_stream = bool(payload.get("stream"))
                if api_format == "responses" and is_stream:
                    data = await self._read_sse_responses_payload(response)
                    if isinstance(data, dict) and str(data.get("status") or "") in {"in_progress", "queued"}:
                        return await self._poll_responses_until_complete(data)
                    return data

                # Non-streaming JSON response.
                response_text = await response.text()
                try:
                    parsed = json.loads(response_text)
                    if isinstance(parsed, dict):
                        return parsed
                    return {"error": {"message": f"无效的JSON响应类型: {type(parsed).__name__}"}}
                except json.JSONDecodeError:
                    return {"error": {"message": f"无效的JSON响应: {response_text[:200]}..."}}
                
        except asyncio.TimeoutError:
            raise TimeoutError(f"请求超时({self.config.timeout}秒)")
        except aiohttp.ClientError as e:
            raise create_exception_from_error(e, "HTTP请求失败")
    
    def _parse_response(self, response_data: Dict[str, Any], request: LLMRequest) -> LLMResponse:
        """解析响应数据"""
        logger.debug(f"开始解析响应数据: {response_data}") 
        
        try:
            if not isinstance(response_data, dict):
                raise InvalidResponseError("LLM响应格式无效", response_data={"raw": response_data})

            # 检查错误（Responses API 的完整响应对象可能包含 `"error": null`）
            error_info = response_data.get('error')
            if error_info:
                if not isinstance(error_info, dict):
                    raise InvalidResponseError("LLM返回的 error 字段格式无效", response_data=response_data)

                error_message = error_info.get('message', '未知错误')
                error_code = error_info.get('code', 'unknown')
                logger.error(f"LLM API返回错误: {error_message} (code: {error_code})")

                if 'authentication' in str(error_message).lower() or error_code == 'invalid_api_key':
                    raise AuthenticationError(str(error_message))
                elif 'token' in str(error_message).lower() or 'limit' in str(error_message).lower():
                    raise TokenLimitError(str(error_message))
                else:
                    raise InvalidResponseError(str(error_message), response_data=response_data)
            
            api_format = getattr(self.config, "api_format", "chat_completions")
            if api_format == "responses":
                content = ""
                finish_reason = "unknown"

                if isinstance(response_data.get("output_text"), str):
                    content = response_data.get("output_text", "").strip()
                else:
                    # Best-effort extraction from Responses output blocks
                    out = response_data.get("output") or []
                    for item in out:
                        if not isinstance(item, dict):
                            continue
                        for part in (item.get("content") or []):
                            if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                                content += str(part.get("text") or "")
                    content = content.strip()

                if not content:
                    raise InvalidResponseError("LLM返回空内容", response_data=response_data)

                usage = response_data.get("usage") or {}
                prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
                completion_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
                total_tokens = usage.get("total_tokens", (prompt_tokens + completion_tokens)) or 0

                return LLMResponse(
                    content=content,
                    success=True,
                    model=request.model,
                    token_usage={
                        "prompt_tokens": int(prompt_tokens),
                        "completion_tokens": int(completion_tokens),
                        "total_tokens": int(total_tokens),
                    },
                    finish_reason=finish_reason,
                )

            # chat_completions
            choices = response_data.get('choices', [])
            logger.debug(f"响应包含 {len(choices)} 个选择")
            
            if not choices:
                raise InvalidResponseError("LLM返回空内容", response_data=response_data)
            
            # 获取第一个选择
            choice = choices[0]
            message = choice.get('message', {})
            content = message.get('content', '').strip()
            finish_reason = choice.get('finish_reason', 'unknown')
            
            logger.debug(f"提取的内容: {content}, finish_reason: {finish_reason}")
            
            # 处理空内容
            if not content:
                logger.warning("LLM返回空内容，但标记为成功")
                usage = response_data.get("usage") or {}
                return LLMResponse(
                    content="",
                    success=True,
                    model=request.model,
                    token_usage={
                        'prompt_tokens': usage.get('prompt_tokens', 0),
                        'completion_tokens': usage.get('completion_tokens', 0),
                        'total_tokens': usage.get('total_tokens', 0)
                    },
                    finish_reason=finish_reason
                )
            
            # 提取token使用情况
            usage = response_data.get('usage') or {}
            prompt_tokens = usage.get('prompt_tokens', 0)
            completion_tokens = usage.get('completion_tokens', 0)
            total_tokens = usage.get('total_tokens', prompt_tokens + completion_tokens)
            
            logger.debug(f"Token使用情况 - prompt: {prompt_tokens}, completion: {completion_tokens}, total: {total_tokens}")
            
            return LLMResponse(
                content=content,
                success=True,
                model=request.model,
                token_usage={
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': total_tokens
                },
                finish_reason=finish_reason
            )
            
        except (AuthenticationError, TokenLimitError, InvalidResponseError):
            raise
        except Exception as e:
            logger.exception("解析响应时发生未预期错误")
            raise InvalidResponseError(f"解析响应失败: {str(e)}", response_data=response_data)
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """生成响应"""
        # 创建请求对象
        request = LLMRequest(
            prompt=prompt,
            model=kwargs.get("model", self.config.model),
            max_tokens=kwargs.get("max_tokens"),
            temperature=kwargs.get("temperature"),
            top_p=kwargs.get("top_p"),
            stop=kwargs.get("stop"),
            metadata=kwargs.get("metadata", {})
        )
        
        start_time = time.time()
        last_error = None
        
        logger.debug(f"开始生成响应，模型: {request.model}, 提示词长度: {len(prompt)}")
        
        # 重试逻辑
        for attempt in range(self.config.max_retries + 1):
            try:
                logger.debug(f"尝试第 {attempt + 1} 次请求")
                
                # 构建请求载荷
                payload = self._build_request_payload(request)
                
                # 发送请求
                response_data = await self._make_request(payload)
                
                # 解析响应
                response = self._parse_response(response_data, request)
                response.response_time = time.time() - start_time
                
                logger.debug(f"请求成功完成，响应状态: success={response.success}, 内容长度: {len(response.content)}")
                return response
                
            except (NetworkError, TimeoutError, InvalidResponseError) as e:
                last_error = e
                logger.warning(f"第 {attempt + 1} 次尝试失败: {type(e).__name__}: {str(e)}")
                
                # 如果是最后一次尝试，直接抛出异常
                if attempt == self.config.max_retries:
                    logger.error(f"重试耗尽，最后错误: {str(e)}")
                    break
                
                # 等待后重试
                if self.config.retry_delay > 0:
                    retry_delay = self.config.retry_delay * (2 ** attempt)
                    logger.debug(f"等待 {retry_delay} 秒后重试")
                    await asyncio.sleep(retry_delay)  # 指数退避
                    
            except (AuthenticationError, TokenLimitError) as e:
                # 这些错误不需要重试
                logger.error(f"认证或token限制错误，不重试: {type(e).__name__}: {str(e)}")
                response = LLMResponse(
                    content="",
                    model=request.model,
                    request_id=request.request_id,
                    response_time=time.time() - start_time,
                    error=str(e),
                    success=False
                )
                return response
            except Exception as e:
                # 处理其他未预期的异常
                logger.error(f"未预期的异常: {type(e).__name__}: {str(e)}")
                last_error = e
                
                if attempt == self.config.max_retries:
                    break
                
                # 等待后重试
                if self.config.retry_delay > 0:
                    retry_delay = self.config.retry_delay * (2 ** attempt)
                    logger.debug(f"等待 {retry_delay} 秒后重试")
                    await asyncio.sleep(retry_delay)
        
        # 重试耗尽，返回失败响应
        error_message = f"重试{self.config.max_retries}次后仍然失败"
        if last_error:
            error_message += f": {str(last_error)}"
        
        logger.error(f"生成响应最终失败: {error_message}")
        
        return LLMResponse(
            content="",
            model=request.model,
            request_id=request.request_id,
            response_time=time.time() - start_time,
            error=error_message,
            success=False
        )
    
    async def generate_batch(self, prompts: List[str], **kwargs) -> List[LLMResponse]:
        """批量生成响应"""
        # 创建并发任务
        tasks = []
        for prompt in prompts:
            task = self.generate(prompt, **kwargs)
            tasks.append(task)
        
        # 并发执行
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常
        result = []
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                # 异常转换为失败响应
                error_response = LLMResponse(
                    content="",
                    model=kwargs.get("model", self.config.model),
                    request_id=f"batch_{i}",
                    error=str(response),
                    success=False
                )
                result.append(error_response)
            else:
                result.append(response)
        
        return result
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """验证配置有效性"""
        required_fields = ["base_url", "api_key", "model"]
        
        for field in required_fields:
            if field not in config or not config[field]:
                return False
        
        # 验证URL格式
        base_url = config["base_url"]
        if not (base_url.startswith("http://") or base_url.startswith("https://")):
            return False
        
        return True
    
    def get_model_info(self) -> ModelInfo:
        """获取模型信息"""
        if self._model_info is None:
            # 根据模型名称推断信息
            model_name = self.config.model
            
            # DeepSeek模型信息
            if "deepseek" in model_name.lower():
                self._model_info = ModelInfo(
                    name=model_name,
                    provider="DeepSeek",
                    max_tokens=8192,
                    context_window=32768,
                    supports_streaming=True,
                    capabilities=["chat", "code_generation", "text_completion"]
                )
            # OpenAI模型信息
            elif any(model in model_name.lower() for model in ["gpt-3.5", "gpt-4"]):
                context_window = 16384 if "gpt-4" in model_name.lower() else 4096
                self._model_info = ModelInfo(
                    name=model_name,
                    provider="OpenAI",
                    max_tokens=4096,
                    context_window=context_window,
                    supports_streaming=True,
                    capabilities=["chat", "code_generation", "text_completion"]
                )
            # 通用模型信息
            else:
                self._model_info = ModelInfo(
                    name=model_name,
                    provider="Unknown",
                    max_tokens=4096,
                    context_window=4096,
                    supports_streaming=False,
                    capabilities=["chat", "text_completion"]
                )
        
        return self._model_info
    
    def get_config_summary(self) -> Dict[str, Any]:
        """获取配置摘要"""
        return self.config.to_dict()
    
    def estimate_tokens(self, text: str) -> int:
        """估算文本token数量（粗略估计）"""
        # 简单估算：中文字符按2个token，英文单词按1个token，标点符号按1个token
        chinese_chars = len([c for c in text if '\u4e00' <= c <= '\u9fff'])
        english_words = len(text.split()) - chinese_chars
        
        return chinese_chars * 2 + english_words
    
    def create_cache_key(self, prompt: str, **kwargs) -> str:
        """创建缓存键"""
        # 将提示词和参数组合成唯一键
        key_data = {
            "prompt": prompt,
            "model": kwargs.get("model", self.config.model),
            "max_tokens": kwargs.get("max_tokens"),
            "temperature": kwargs.get("temperature"),
            "top_p": kwargs.get("top_p")
        }
        
        # 移除None值
        key_data = {k: v for k, v in key_data.items() if v is not None}
        
        # 生成哈希
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()
