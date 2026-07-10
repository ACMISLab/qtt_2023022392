"""LLM模块对外接口"""

import asyncio
import sys
import os
from typing import Dict, Any, List, Optional, Union
import atexit
import logging
import threading
import concurrent.futures

# 添加项目根目录到系统路径，确保在直接运行时也能正确导入
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from .client import LLMClient
from .models import LLMResponse, LLMRequest, LLMLogEntry, ModelInfo, RequestStats
from shared.exceptions import LLMException, ConfigurationError, LLMDataError, LLMMonitorError
from .processors import ResponseProcessor, CodeQuality
from .data_logger import LLMDataLogger
from .performance_monitor import PerformanceMonitor
from .directory_manager import LLMDirectoryManager

logger = logging.getLogger(__name__)

class LLMManager:
    """LLM管理器 - 对外统一接口"""
    
    def __init__(self, config_manager=None, directory_manager=None):
        """初始化LLM管理器
        
        Args:
            config_manager: 配置管理器实例。现在是必需的。
            directory_manager: LLM目录管理器实例，如果未提供则自动创建
        """
        if config_manager is None:
            raise ConfigurationError("LLMManager在初始化时必须提供config_manager实例。")

        # 每个LLMManager实例都有自己的客户端
        self._client = LLMClient(config_manager)
        
        # 初始化目录管理器
        if directory_manager is None:
            self.directory_manager = LLMDirectoryManager(config_manager)
        else:
            self.directory_manager = directory_manager
        
        # 初始化数据记录器和性能监控器
        self.config = config_manager
        self.data_logger = LLMDataLogger(config_manager, self.directory_manager)
        self.perf_monitor = PerformanceMonitor(config_manager)
        self.processor = ResponseProcessor()
        
        # 预热连接，避免首次调用时的连接建立延迟
        self._warmup_connection()
    
    def _warmup_connection(self):
        """预热连接，避免首次调用延迟"""
        try:
            # 检查是否已有运行中的事件循环
            try:
                loop = asyncio.get_running_loop()
                # 如果有运行中的循环，延迟预热到实际调用时
                logger.debug("检测到运行中的事件循环，将在首次调用时预热连接")
                return
            except RuntimeError:
                # 没有运行中的循环，可以安全地创建新循环
                pass
            
            # 在新的事件循环中预热连接
            logger.debug("开始预热 LLM 连接...")
            asyncio.run(self._async_warmup())
            logger.debug("LLM 连接预热完成")
            
        except Exception as e:
            logger.warning(f"连接预热失败，将在首次调用时建立连接: {e}")
    
    async def _async_warmup(self):
        """异步预热连接"""
        try:
            # 确保会话已建立
            # 修复属性访问：_provider -> provider
            await self._client.provider._ensure_session()
            logger.debug("LLM 会话预热成功")
        except Exception as e:
            logger.warning(f"异步预热失败: {e}")
            raise
    
    def check_connection_health(self) -> bool:
        """检查连接健康状态
        
        Returns:
            bool: 连接是否健康
        """
        try:
            # 检查客户端是否存在
            if not self._client:
                logger.debug("LLM客户端未初始化")
                return False
            
            # 检查提供商是否存在
            if not hasattr(self._client, 'provider') or not self._client.provider:
                logger.debug("LLM提供商未初始化")
                return False
            
            # 检查会话状态
            if hasattr(self._client.provider, '_session'):
                session = self._client.provider._session
                if session is None:
                    logger.debug("HTTP会话未创建")
                    return False
                
                if session.closed:
                    logger.debug("HTTP会话已关闭")
                    return False
                
                # 检查会话是否在正确的事件循环中
                try:
                    current_loop = asyncio.get_running_loop()
                    if hasattr(session, '_loop') and session._loop != current_loop:
                        logger.debug("HTTP会话在不同的事件循环中")
                        return False
                except RuntimeError:
                    # 没有运行中的事件循环，这是正常的
                    pass
            
            # 检查配置是否有效
            if hasattr(self._client.provider, 'config'):
                config = self._client.provider.config
                if not config or not hasattr(config, 'validate') or not config.validate():
                    logger.debug("提供商配置无效")
                    return False
            
            logger.debug("连接健康检查通过")
            return True
            
        except Exception as e:
            logger.debug(f"检查连接健康状态时出错: {e}")
            return False
    
    def cleanup(self):
        """清理所有后台资源，如性能监控器。"""
        logger.info("正在清理LLMManager资源...")
        if self.perf_monitor:
            self.perf_monitor.shutdown()
        
        # 如果还有其他需要清理的资源，也在这里调用
        self.close()
        logger.info("LLMManager资源清理完成。")

    def _run_async_safely_with_factory(self, coro_factory, timeout=None):
        """使用协程工厂函数安全地运行异步操作
        
        Args:
            coro_factory: 协程工厂函数，每次调用都返回新的协程对象
            timeout: 超时时间（秒）
            
        Returns:
            协程的执行结果
            
        Raises:
            RuntimeError: 当协程执行失败时
            TimeoutError: 当协程执行超时时
            LLMException: 当LLM调用失败时
        """
        try:
            # 首先尝试检测当前的事件循环状态
            try:
                current_loop = asyncio.get_running_loop()
                logger.debug(f"检测到运行中的事件循环: {current_loop}")
                # 有运行中的循环，必须使用新线程执行
                logger.debug("使用新线程执行异步操作以避免事件循环冲突")
                return self._run_in_new_thread_with_factory(coro_factory, timeout)
            except RuntimeError:
                # 没有运行中的循环，可以直接在当前线程中创建新循环
                logger.debug("当前线程无运行中的事件循环，直接创建新循环执行")
                return self._run_in_current_thread_with_factory(coro_factory, timeout)
                
        except Exception as e:
            # 捕获所有异常并提供详细的错误信息
            error_msg = f"直接执行异步操作失败: {type(e).__name__}: {str(e)}"
            logger.error(f"[_run_async_safely_with_factory] - {error_msg}")
            
            # 根据异常类型决定是否重新抛出或包装异常
            if isinstance(e, (asyncio.TimeoutError, concurrent.futures.TimeoutError)):
                raise TimeoutError(f"异步操作超时: {str(e)}") from e
            elif isinstance(e, LLMException):
                # 直接重新抛出LLM异常
                raise
            else:
                # 包装其他异常为LLM异常
                raise LLMException(f"异步操作执行失败: {error_msg}") from e

    def _run_in_current_thread_with_factory(self, coro_factory, timeout=None):
        """在当前线程中使用协程工厂函数运行协程（创建新的事件循环）
        
        Args:
            coro_factory: 协程工厂函数，每次调用都返回新的协程对象
            timeout: 超时时间（秒）
            
        Returns:
            协程的执行结果
            
        Raises:
            RuntimeError: 当协程执行失败时
            TimeoutError: 当协程执行超时时
        """
        new_loop = None
        try:
            logger.debug("在当前线程中创建新事件循环执行异步操作")
            
            # 创建新的事件循环
            new_loop = asyncio.new_event_loop()
            # 临时设置为当前线程的事件循环
            old_loop = None
            try:
                old_loop = asyncio.get_event_loop()
            except RuntimeError:
                pass  # 没有现有循环，这是预期的
                
            asyncio.set_event_loop(new_loop)
            
            try:
                # 创建新的协程对象
                coro = coro_factory()
                if timeout:
                    coro = asyncio.wait_for(coro, timeout=timeout)
                
                # 执行协程
                result = new_loop.run_until_complete(coro)
                logger.debug("当前线程中异步操作执行成功")
                return result
                
            finally:
                # 恢复原来的事件循环（如果有的话）
                if old_loop:
                    asyncio.set_event_loop(old_loop)
                else:
                    asyncio.set_event_loop(None)
                    
        except Exception as e:
            error_msg = f"当前线程中异步操作执行失败: {type(e).__name__}: {str(e)}"
            logger.error(error_msg)
            
            if isinstance(e, asyncio.TimeoutError):
                raise TimeoutError(f"当前线程中异步操作超时: {str(e)}") from e
            else:
                raise RuntimeError(error_msg) from e
                
        finally:
            # 清理新创建的事件循环
            if new_loop:
                try:
                    # 尽量在关闭事件循环前关闭与该 loop 绑定的 aiohttp 会话，
                    # 避免 Windows 上出现 "Fatal error on SSL transport / Event loop is closed" 噪声日志。
                    try:
                        provider = getattr(getattr(self, "_client", None), "provider", None)
                        session = getattr(provider, "_session", None)
                        session_loop = getattr(session, "_loop", None)
                        if session and not session.closed and session_loop is new_loop:
                            new_loop.run_until_complete(
                                asyncio.wait_for(provider.close(), timeout=2.0)
                            )
                    except Exception:
                        pass

                    # 取消所有未完成的任务
                    pending = asyncio.all_tasks(new_loop)
                    if pending:
                        for task in pending:
                            task.cancel()
                        
                        # 等待任务取消完成（短超时）
                        try:
                            new_loop.run_until_complete(
                                asyncio.wait_for(
                                    asyncio.gather(*pending, return_exceptions=True),
                                    timeout=1.0  # 1秒超时
                                )
                            )
                        except:
                            pass  # 忽略清理错误
                    
                    # 关闭事件循环
                    new_loop.close()
                    logger.debug("新事件循环已清理")
                    
                except Exception as cleanup_e:
                    logger.warning(f"清理事件循环时出错: {cleanup_e}")

    def _run_in_new_thread_with_factory(self, coro_factory, timeout=None):
        """在新线程中使用协程工厂函数运行协程
        
        Args:
            coro_factory: 协程工厂函数，每次调用都返回新的协程对象
            timeout: 超时时间（秒）
            
        Returns:
            协程的执行结果
        """
        import concurrent.futures
        import threading
        
        result = None
        exception = None
        
        def run_in_thread():
            """线程执行函数"""
            nonlocal result, exception
            new_loop = None
            try:
                # 创建新的事件循环
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                
                # 在新线程中创建新的协程对象
                coro = coro_factory()
                if timeout:
                    coro = asyncio.wait_for(coro, timeout=timeout)
                
                # 执行协程
                result = new_loop.run_until_complete(coro)
                 
            except Exception as e:
                exception = e
                logger.error(f"线程中执行协程失败: {e}")
            finally:
                # 简化资源清理
                if new_loop:
                    try:
                        # 尽量在关闭事件循环前关闭与该 loop 绑定的 aiohttp 会话，
                        # 避免 Windows 上出现 "Fatal error on SSL transport / Event loop is closed" 噪声日志。
                        try:
                            provider = getattr(getattr(self, "_client", None), "provider", None)
                            session = getattr(provider, "_session", None)
                            session_loop = getattr(session, "_loop", None)
                            if session and not session.closed and session_loop is new_loop:
                                new_loop.run_until_complete(
                                    asyncio.wait_for(provider.close(), timeout=2.0)
                                )
                        except Exception:
                            pass

                        # 取消所有未完成的任务
                        pending = asyncio.all_tasks(new_loop)
                        for task in pending:
                            task.cancel()
                        
                        # 等待任务取消完成（短超时）
                        if pending:
                            try:
                                new_loop.run_until_complete(
                                    asyncio.wait_for(
                                        asyncio.gather(*pending, return_exceptions=True),
                                        timeout=1.0  # 1秒超时
                                    )
                                )
                            except:
                                pass  # 忽略清理错误
                        
                        # 关闭事件循环
                        new_loop.close()
                        
                    except Exception:
                        pass  # 忽略清理错误
                    finally:
                        # 重置线程的事件循环
                        try:
                            asyncio.set_event_loop(None)
                        except:
                            pass
        
        # 使用线程池执行
        with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="LLM-Async") as executor:
            try:
                future = executor.submit(run_in_thread)
                # 等待结果，设置合理的超时时间（比LLM超时稍长）
                future.result(timeout=600)  # 10分钟超时，确保能支持5分钟的LLM调用
                
                if exception:
                    raise exception
                return result
                
            except concurrent.futures.TimeoutError:
                logger.error("线程执行超时，强制终止")
                # 尝试取消future
                future.cancel()
                raise TimeoutError("异步操作在新线程中执行超时")
            except Exception as e:
                logger.error(f"线程池执行失败: {e}")
                raise

    def _run_async_safely(self, coro):
        """安全地运行异步协程，处理事件循环冲突
        
        Args:
            coro: 要执行的协程对象
            
        Returns:
            协程的执行结果
            
        Raises:
            RuntimeError: 当协程执行失败时
            TimeoutError: 当协程执行超时时
        """
        import inspect
        
        # 检查传入的是否是协程对象
        if not inspect.iscoroutine(coro):
            logger.error(f"传入的对象不是协程: {type(coro)}")
            raise ValueError(f"Expected coroutine, got {type(coro)}")
        
        # 检查协程是否已经被等待过
        if hasattr(coro, 'cr_await') and coro.cr_await is not None:
            logger.error("检测到协程已被等待，这会导致 'cannot reuse already awaited coroutine' 错误")
            raise RuntimeError("Cannot reuse already awaited coroutine")
        
        # 直接使用新线程执行，避免事件循环冲突
        logger.debug("使用新线程执行异步操作")
        return self._run_in_new_thread(coro)

    def _run_in_new_thread(self, coro):
        """在新线程中运行协程
        
        Args:
            coro: 要执行的协程对象
            
        Returns:
            协程的执行结果
        """
        import concurrent.futures
        import threading
        import signal
        
        result = None
        exception = None
        
        def run_in_thread():
            """线程执行函数"""
            nonlocal result, exception
            new_loop = None
            try:
                # 创建新的事件循环
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                
                # 执行协程
                result = new_loop.run_until_complete(coro)
                
            except Exception as e:
                exception = e
                logger.error(f"线程中执行协程失败: {e}")
            finally:
                # 简化资源清理
                if new_loop:
                    try:
                        # 取消所有未完成的任务
                        pending = asyncio.all_tasks(new_loop)
                        for task in pending:
                            task.cancel()
                        
                        # 等待任务取消完成（短超时）
                        if pending:
                            try:
                                new_loop.run_until_complete(
                                    asyncio.wait_for(
                                        asyncio.gather(*pending, return_exceptions=True),
                                        timeout=1.0  # 1秒超时
                                    )
                                )
                            except:
                                pass  # 忽略清理错误
                        
                        # 关闭事件循环
                        new_loop.close()
                        
                    except Exception:
                        pass  # 忽略清理错误
                    finally:
                        # 重置线程的事件循环
                        try:
                            asyncio.set_event_loop(None)
                        except:
                            pass
        
        # 使用线程池执行
        with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="LLM-Async") as executor:
            try:
                future = executor.submit(run_in_thread)
                # 等待结果，设置合理的超时时间（比LLM超时稍长）
                future.result(timeout=600)  # 10分钟超时，确保能支持5分钟的LLM调用
                
                if exception:
                    raise exception
                return result
                
            except concurrent.futures.TimeoutError:
                logger.error("线程执行超时，强制终止")
                # 尝试取消future
                future.cancel()
                raise TimeoutError("异步操作在新线程中执行超时")
            except Exception as e:
                logger.error(f"线程池执行失败: {e}")
                raise

    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口，自动清理资源"""
        self.close()
        return False  # 不抑制异常
    
    def __del__(self):
        """析构函数，确保资源清理"""
        if hasattr(self, '_client') and self._client is not None:
            logger.warning("LLMManager 被销毁时未正确关闭，这可能导致资源泄漏。建议使用 with 语句或手动调用 close()")

    def close(self):
        """清理资源，应由创建者调用
        
        确保所有异步资源都被正确清理，避免资源泄漏
        """
        if self._client:
            try:
                logger.debug("开始清理LLM客户端资源...")
                
                # 设置较短的超时时间用于清理操作
                cleanup_timeout = 5  # 5秒超时，更短的时间避免阻塞
                
                # 检查是否有活跃的会话需要关闭
                if (hasattr(self._client, 'provider') and 
                    hasattr(self._client.provider, '_session') and 
                    self._client.provider._session and 
                    not self._client.provider._session.closed):
                    
                    logger.debug("检测到活跃的 aiohttp 会话，尝试安全关闭...")
                    
                    try:
                        # 尝试安全地关闭异步客户端
                        self._run_async_safely(
                            asyncio.wait_for(
                                self._client.__aexit__(None, None, None),
                                timeout=cleanup_timeout
                            )
                        )
                        logger.debug("LLM客户端资源清理完成")
                        
                    except asyncio.TimeoutError:
                        logger.warning(f"LLM客户端清理超时（{cleanup_timeout}秒），强制关闭会话")
                        # 强制关闭会话，不等待
                        try:
                            if (hasattr(self._client.provider, '_session') and 
                                self._client.provider._session and 
                                not self._client.provider._session.closed):
                                # 强制同步关闭连接器，避免协程警告
                                session = self._client.provider._session
                                if hasattr(session, '_connector') and session._connector:
                                    session._connector.close()
                                # 设置会话为None，避免后续访问
                                self._client.provider._session = None
                                logger.debug("强制关闭 aiohttp 会话完成")
                        except Exception as force_close_error:
                            logger.debug(f"强制关闭会话时出错（可忽略）: {force_close_error}")
                            
                    except Exception as e:
                        logger.warning(f"关闭LLM客户端时发生错误: {e}")
                        # 尝试强制关闭会话
                        try:
                            if (hasattr(self._client.provider, '_session') and 
                                self._client.provider._session and 
                                not self._client.provider._session.closed):
                                # 强制同步关闭连接器，避免协程警告
                                session = self._client.provider._session
                                if hasattr(session, '_connector') and session._connector:
                                    session._connector.close()
                                # 设置会话为None，避免后续访问
                                self._client.provider._session = None
                                logger.debug("异常情况下强制关闭 aiohttp 会话")
                        except Exception as force_close_error:
                            logger.debug(f"异常情况下强制关闭会话时出错（可忽略）: {force_close_error}")
                else:
                    logger.debug("没有活跃的 aiohttp 会话需要关闭")
                    
            except Exception as e:
                logger.warning(f"清理LLM客户端资源时发生意外错误: {e}")
            finally:
                self._client = None
                
        # 清理其他资源
        if hasattr(self, 'perf_monitor') and self.perf_monitor:
            try:
                self.perf_monitor.shutdown()
            except Exception as e:
                logger.debug(f"清理性能监控器时出错: {e}")
                
        logger.debug("LLMManager 资源清理完成")

    def generate(self, prompt: str, source_module: str = "", request_type: str = "", 
                 context: Dict[str, Any] = None, **kwargs) -> LLMResponse:
        """统一的LLM生成接口（同步）
        
        Args:
            prompt: 提示词
            source_module: 调用模块 (generator/knowledge/etc)
            request_type: 请求类型 (initial_gen/fix_gen/rag_query/etc)
            context: 请求上下文信息
            **kwargs: 其他生成参数
        """
        import time
        import uuid
        from datetime import datetime
        import hashlib
        from shared.run_log import RunInfo, runlog
        
        # 1. 创建请求对象
        request = LLMRequest(
            request_id=str(uuid.uuid4()),
            model=self.config.get_config('llm.model'),
            prompt=prompt,
            parameters=self._get_model_parameters(),
            timestamp=datetime.now(),
            source_module=source_module,
            request_type=request_type,
            context=context or {}
        )
        
        # 2. 记录请求开始
        self.data_logger.log_request_start(request)
        try:
            prompt_hash = hashlib.sha256(prompt.encode("utf-8", errors="ignore")).hexdigest()[:12]
            runlog.log_info(
                RunInfo(
                    component=self.__class__.__name__,
                    function="generate",
                    event="llm_request_start",
                    message="llm request start",
                    data={
                        "request_id": request.request_id,
                        "model": request.model,
                        "source_module": source_module,
                        "request_type": request_type,
                        "prompt_length": len(prompt or ""),
                        "prompt_hash": prompt_hash,
                    },
                ),
                config_manager=self.config,
            )
        except Exception:
            prompt_hash = ""
        
        # 获取超时配置，优先使用传入的timeout参数，否则使用配置文件中的设置
        timeout_seconds = kwargs.get('timeout', self.config.get_config('llm.timeout') or 300)
        max_retries = kwargs.get('max_retries', self.config.get_config('llm.max_retries') or 3)
        
        logger.info(f"LLM调用配置 - 超时: {timeout_seconds}秒, 最大重试: {max_retries}次")
        logger.debug(f"提示词预览: {prompt}")
        
        for attempt in range(max_retries + 1):
            try:
                # 3. 调用LLM（带超时控制）
                start_time = time.time()
                try:
                    runlog.log_info(
                        RunInfo(
                            component=self.__class__.__name__,
                            function="generate",
                            event="llm_attempt_start",
                            message="llm attempt start",
                            data={
                                "request_id": request.request_id,
                                "attempt": attempt + 1,
                                "max_retries": max_retries,
                                "timeout_seconds": timeout_seconds,
                            },
                        ),
                        config_manager=self.config,
                    )
                except Exception:
                    pass
                logger.info(f"LLM调用开始 (尝试 {attempt + 1}/{max_retries + 1})，超时设置: {timeout_seconds}秒")
                
                # 使用asyncio.wait_for添加超时控制
                logger.debug(f"准备执行异步 LLM 调用...")
                
                # 检查连接健康状态
                if not self.check_connection_health():
                    logger.debug("连接不健康，尝试重新建立连接...")
                    try:
                        # 安全地重新建立连接
                        if hasattr(self._client, 'provider') and hasattr(self._client.provider, '_ensure_session'):
                            self._run_async_safely(self._client.provider._ensure_session())
                    except Exception as conn_e:
                        logger.warning(f"重新建立连接失败: {conn_e}")
                
                # 关键修复：每次重试都创建新的协程对象，避免重用已等待的协程
                # 使用工厂函数而不是直接创建协程，确保每次调用都是全新的协程
                def create_fresh_coroutine_factory():
                    """协程工厂函数，每次调用都返回新的协程对象"""
                    async def fresh_coroutine():
                        return await self._client.generate(prompt, **kwargs)
                    return fresh_coroutine()
                
                # 在 _run_async_safely 内部创建协程，避免传递已创建的协程
                raw_response = self._run_async_safely_with_factory(
                    create_fresh_coroutine_factory,
                    timeout=timeout_seconds
                )
                response_time = time.time() - start_time
                logger.info(f"LLM调用成功，耗时: {response_time:.2f}秒")
                logger.debug(f"原始响应状态: success={raw_response.success}, content_length={len(raw_response.content) if raw_response.content else 0}")
                
                # 4. 处理响应
                raw_response.response_time = response_time
                raw_response.request_id = request.request_id
                raw_response.timestamp = datetime.now()
                if not hasattr(raw_response, 'usage'):
                    raw_response.usage = getattr(raw_response, 'token_usage', {})
                
                # 记录原始响应的详细信息
                logger.debug(f"原始响应详情: model={getattr(raw_response, 'model', 'unknown')}, finish_reason={getattr(raw_response, 'finish_reason', 'unknown')}, error={getattr(raw_response, 'error', 'none')}")
                
                response = self.processor.process_response(raw_response)
                logger.debug(f"响应处理完成，最终状态: success={response.success}")
                
                # 特殊处理：如果响应成功但内容为空，尝试重新生成
                if response.success and not response.content.strip():
                    logger.warning("LLM响应成功但内容为空，可能需要重新生成")
                    
                    # 如果还有重试机会，标记为失败以触发重试
                    if attempt < max_retries:
                        logger.info("将重新尝试生成非空响应")
                        # 等待一下再重试
                        time.sleep(1)
                        continue
                    else:
                        logger.warning("已达到最大重试次数，返回空响应")
                        # 最后一次尝试，即使为空也返回
                
                # 5. 记录成功响应
                self.data_logger.log_response(request, response, success=response.success)
                try:
                    runlog.log_info(
                        RunInfo(
                            component=self.__class__.__name__,
                            function="generate",
                            event="llm_request_end",
                            message="llm request end",
                            data={
                                "request_id": request.request_id,
                                "success": bool(response.success),
                                "response_time": getattr(response, "response_time", 0.0),
                                "content_length": len(response.content or ""),
                                "error": response.error or "",
                            },
                        ),
                        config_manager=self.config,
                    )
                except Exception:
                    pass
                
                # 6. 更新性能监控
                if response.success:
                    self.perf_monitor.record_success(request, response)
                else:
                    self.perf_monitor.record_failure(request, Exception("响应处理失败"))
                
                return response
                
            except asyncio.TimeoutError as e:
                elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
                error_msg = f"LLM调用超时 (尝试 {attempt + 1}/{max_retries + 1})，已等待 {elapsed_time:.2f}秒"
                logger.warning(error_msg)
                try:
                    runlog.log_info(
                        RunInfo(
                            component=self.__class__.__name__,
                            function="generate",
                            event="llm_attempt_timeout",
                            message=error_msg,
                            data={"request_id": request.request_id, "attempt": attempt + 1, "elapsed_time": elapsed_time},
                        ),
                        config_manager=self.config,
                    )
                except Exception:
                    pass
                
                if attempt < max_retries:
                    # 还有重试机会，等待一段时间后重试
                    retry_delay = 2 ** attempt  # 指数退避
                    logger.info(f"等待 {retry_delay} 秒后重试...")
                    time.sleep(retry_delay)
                    continue
                else:
                    # 最后一次尝试失败，抛出异常
                    logger.error(f"LLM调用最终超时失败，总耗时: {elapsed_time:.2f}秒")
                    error_response = LLMResponse(
                        request_id=request.request_id,
                        content="",
                        usage={},
                        response_time=elapsed_time,
                        success=False,
                        error=error_msg,
                        timestamp=datetime.now()
                    )
                    
                    self.data_logger.log_response(request, error_response, success=False)
                    self.perf_monitor.record_failure(request, e)
                    
                    raise LLMException(f"LLM调用超时，已重试 {max_retries} 次: {error_msg}") from e
                    
            except Exception as e:
                elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
                error_msg = str(e)
                try:
                    runlog.log_info(
                        RunInfo(
                            component=self.__class__.__name__,
                            function="generate",
                            event="llm_attempt_exception",
                            message=error_msg,
                            data={
                                "request_id": request.request_id,
                                "attempt": attempt + 1,
                                "elapsed_time": elapsed_time,
                                "exception_type": type(e).__name__,
                            },
                        ),
                        config_manager=self.config,
                    )
                except Exception:
                    pass
                
                # 特殊处理协程重用错误
                if "cannot reuse already awaited coroutine" in error_msg or "Coroutine reuse error" in error_msg:
                    logger.error(f"检测到协程重用错误，这通常是由于异步操作管理不当导致的: {error_msg}")
                    # 对于协程重用错误，我们不进行重试，直接失败
                    error_response = LLMResponse(
                        request_id=request.request_id,
                        content="",
                        usage={},
                        response_time=elapsed_time,
                        success=False,
                        error=f"协程重用错误: {error_msg}",
                        timestamp=datetime.now()
                    )
                    
                    self.data_logger.log_response(request, error_response, success=False)
                    self.perf_monitor.record_failure(request, e)
                    
                    raise LLMException(f"协程重用错误，无法重试: {error_msg}") from e
                
                # 特殊处理事件循环相关错误
                if "Event loop is closed" in error_msg:
                    logger.error(f"事件循环已关闭，LLM调用失败: {error_msg}")
                    # 对于事件循环关闭错误，尝试创建新的协程对象重试
                    if attempt < max_retries:
                        logger.debug("尝试在新事件循环中重新执行...")
                        try:
                            # 创建新的协程工厂函数用于重试
                            def create_retry_coroutine_factory():
                                """为重试创建新的协程工厂函数"""
                                async def retry_coroutine():
                                    return await self._client.generate(prompt, **kwargs)
                                return retry_coroutine()
                            
                            raw_response = self._run_async_safely_with_factory(
                                create_retry_coroutine_factory,
                                timeout=timeout_seconds
                            )
                            
                            response_time = time.time() - start_time
                            logger.info(f"在新事件循环中LLM调用成功，耗时: {response_time:.2f}秒")
                            
                            # 处理响应
                            raw_response.response_time = response_time
                            raw_response.request_id = request.request_id
                            raw_response.timestamp = datetime.now()
                            if not hasattr(raw_response, 'usage'):
                                raw_response.usage = getattr(raw_response, 'token_usage', {})
                            
                            response = self.processor.process_response(raw_response)
                            
                            # 记录成功响应
                            self.data_logger.log_response(request, response, success=True)
                            self.perf_monitor.record_success(request, response)
                            
                            return response
                            
                        except Exception as retry_e:
                            logger.error(f"在新事件循环中重试也失败: {retry_e}")
                            error_msg = f"事件循环错误: {retry_e}"
                            # 继续到下面的通用错误处理
                
                full_error_msg = f"LLM调用失败 (尝试 {attempt + 1}/{max_retries + 1}): {error_msg}"
                logger.error(full_error_msg)
                logger.debug(f"异常详情: {type(e).__name__}: {str(e)}")
                
                if attempt < max_retries:
                    # 还有重试机会，等待一段时间后重试
                    retry_delay = 2 ** attempt  # 指数退避
                    logger.info(f"等待 {retry_delay} 秒后重试...")
                    time.sleep(retry_delay)
                    continue
                else:
                    # 最后一次尝试失败，抛出异常
                    logger.error(f"LLM调用最终失败，总耗时: {elapsed_time:.2f}秒")
                    error_response = LLMResponse(
                        request_id=request.request_id,
                        content="",
                        usage={},
                        response_time=elapsed_time,
                        success=False,
                        error=error_msg,
                        timestamp=datetime.now()
                    )
                    
                    self.data_logger.log_response(request, error_response, success=False)
                    self.perf_monitor.record_failure(request, e)
                    
                    raise LLMException(f"LLM调用失败，已重试 {max_retries} 次: {full_error_msg}") from e
    
    def _get_model_parameters(self) -> Dict[str, Any]:
        """获取模型参数"""
        try:
            return {
                'model': self.config.get_config('llm.model'),
                'temperature': self.config.get_config('llm.temperature') or 0.1,
            'max_tokens': self.config.get_config('llm.max_tokens') or 2048,
            'top_p': self.config.get_config('llm.top_p') or 0.9
            }
        except:
            return {
                'model': 'gpt-4',
                'temperature': 0.1,
                'max_tokens': 2048,
                'top_p': 0.9
            }

    async def generate_async(self, prompt: str, **kwargs) -> LLMResponse:
        """生成响应（异步接口）"""
        # 直接使用客户端，避免每次都重新建立连接
        return await self._client.generate(prompt, **kwargs)
    
    def generate_batch(self, prompts: List[str], **kwargs) -> List[LLMResponse]:
        """批量生成响应（同步接口）"""
        return self._run_async_safely(self.generate_batch_async(prompts, **kwargs))
    
    async def generate_batch_async(self, prompts: List[str], **kwargs) -> List[LLMResponse]:
        """批量生成响应（异步接口）"""
        # 直接使用客户端，避免每次都重新建立连接
        return await self._client.generate_batch(prompts, **kwargs)

    def health_check(self) -> Dict[str, Any]:
        """健康检查（同步接口）"""
        return self._run_async_safely(self.health_check_async())

    async def health_check_async(self) -> Dict[str, Any]:
        """健康检查（异步接口）"""
        # 直接使用客户端，避免每次都重新建立连接
        return await self._client.health_check()
            
    # 其他方法保持不变...
    def get_status(self) -> Dict[str, Any]:
        """获取LLM状态"""
        return self._client.get_provider_status()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取请求统计"""
        return self._client.get_stats()
    
    def reset_stats(self):
        """重置统计"""
        self._client.reset_stats()
    
    def clear_cache(self):
        """清空缓存"""
        self._client.clear_cache()
    
    def get_cache_info(self) -> Dict[str, Any]:
        """获取缓存信息"""
        return self._client.get_cache_info()
    
    def set_cache_config(self, **kwargs):
        """设置缓存配置"""
        self._client.set_cache_config(**kwargs)
    
    def refresh_config(self):
        """刷新配置"""
        self._client.refresh_config()
    
    def estimate_cost(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """估算请求成本"""
        return self._client.estimate_cost(prompt, **kwargs)
    
    def get_performance_report(self) -> Dict[str, Any]:
        """获取性能报告"""
        return self.perf_monitor.get_performance_report()
    
    def get_data_statistics(self, time_range: str = '24h', source_module: Optional[str] = None) -> Dict[str, Any]:
        """获取数据统计"""
        return self.data_logger.get_statistics(time_range, source_module)
    
    def export_performance_data(self, output_path: str) -> bool:
        """导出性能数据"""
        return self.perf_monitor.export_metrics(output_path)
    
    def export_log_data(self, output_path: str, format: str = 'json', time_range: str = '30d') -> bool:
        """导出日志数据"""
        return self.data_logger.export_data(output_path, format, time_range)
    
    def reset_performance_metrics(self):
        """重置性能指标"""
        self.perf_monitor.reset_metrics()
    
    def get_hourly_performance(self, hours_back: int = 24) -> Dict[str, Any]:
        """获取分时段性能统计"""
        return self.perf_monitor.get_hourly_stats(hours_back)
    
    def get_connection_stats(self) -> Dict[str, Any]:
        """获取连接统计信息
        
        Returns:
            Dict[str, Any]: 连接统计信息
        """
        stats = {
            "connection_healthy": self.check_connection_health(),
            "session_exists": False,
            "session_closed": True
        }
        
        try:
            if hasattr(self._client, 'provider') and hasattr(self._client.provider, '_session'):
                session = self._client.provider._session
                stats["session_exists"] = session is not None
                if session:
                    stats["session_closed"] = session.closed
                    stats["connector_info"] = {
                        "limit": getattr(session.connector, '_limit', 'unknown'),
                        "limit_per_host": getattr(session.connector, '_limit_per_host', 'unknown')
                    }
        except Exception as e:
            stats["error"] = str(e)
        
        return stats

    def diagnose_performance(self) -> Dict[str, Any]:
        """诊断性能问题
        
        Returns:
            Dict[str, Any]: 诊断结果
        """
        diagnosis = {
            "connection_stats": self.get_connection_stats(),
            "performance_stats": self.get_performance_report(),
            "system_info": self._get_system_diagnostics(),
            "recommendations": [],
            "severity": "info"  # info, warning, error, critical
        }
        
        # 基于统计信息提供建议
        conn_stats = diagnosis["connection_stats"]
        if not conn_stats.get("connection_healthy", False):
            diagnosis["recommendations"].append("连接不健康，建议重启 LLM 管理器")
            diagnosis["severity"] = "warning"
        
        if conn_stats.get("session_closed", True):
            diagnosis["recommendations"].append("HTTP会话已关闭，可能需要重新初始化连接")
            diagnosis["severity"] = "warning"
        
        perf_stats = diagnosis["performance_stats"]
        avg_response_time = perf_stats.get("avg_response_time", 0)
        if avg_response_time > 30:
            diagnosis["recommendations"].append("平均响应时间过长，建议检查网络连接")
            if avg_response_time > 60:
                diagnosis["severity"] = "error"
            else:
                diagnosis["severity"] = "warning"
        
        # 检查错误率
        error_rate = perf_stats.get("error_rate", 0)
        if error_rate > 0.1:  # 10%错误率
            diagnosis["recommendations"].append(f"错误率过高({error_rate:.1%})，建议检查LLM服务状态")
            if error_rate > 0.5:  # 50%错误率
                diagnosis["severity"] = "critical"
            else:
                diagnosis["severity"] = "error"
        
        # 检查系统资源
        system_info = diagnosis["system_info"]
        if system_info.get("memory_usage_percent", 0) > 90:
            diagnosis["recommendations"].append("系统内存使用率过高，可能影响性能")
            diagnosis["severity"] = "warning"
        
        return diagnosis

    def _get_system_diagnostics(self) -> Dict[str, Any]:
        """获取系统诊断信息
        
        Returns:
            Dict[str, Any]: 系统诊断信息
        """
        import platform
        import time
        
        try:
            # 尝试导入psutil以获取更详细的系统信息
            import psutil
            memory_info = psutil.virtual_memory()
            cpu_percent = psutil.cpu_percent(interval=1)
            
            system_info = {
                "timestamp": time.time(),
                "platform": platform.system(),
                "python_version": platform.python_version(),
                "memory_usage_percent": memory_info.percent,
                "memory_available_mb": memory_info.available / (1024 * 1024),
                "cpu_usage_percent": cpu_percent,
                "thread_count": threading.active_count(),
                "has_running_loop": self._has_running_event_loop()
            }
        except ImportError:
            # psutil 不可用时的回退方案
            system_info = {
                "timestamp": time.time(),
                "platform": platform.system(),
                "python_version": platform.python_version(),
                "thread_count": threading.active_count(),
                "has_running_loop": self._has_running_event_loop(),
                "note": "系统资源信息不可用，需要安装psutil库"
            }
        
        return system_info

    def _has_running_event_loop(self) -> bool:
        """检查是否有运行中的事件循环
        
        Returns:
            bool: 是否有运行中的事件循环
        """
        try:
            asyncio.get_running_loop()
            return True
        except RuntimeError:
            return False


# 导出主要类和函数
__all__ = [
    # 主要类
    'LLMManager',
    'LLMResponse',
    'ModelInfo',
    'RequestStats',
    'CodeQuality',
    'LLMException',
]
