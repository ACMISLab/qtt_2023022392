"""
编译器管理器模块 - 简化版

负责处理编译器调用，支持本地和远程（SSH）执行模式。
用于向量化分析的编译需求。
"""

import subprocess
import shutil
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging
import tempfile
import sys
import hashlib

from .ast_models import ProcessResult, CompilerConfig
from shared.run_log import RunInfo, runlog

# 尝试导入远程执行模块
try:
    from remote import RemoteExecutionManager
    REMOTE_EXECUTION_AVAILABLE = True
except ImportError:
    REMOTE_EXECUTION_AVAILABLE = False
    RemoteExecutionManager = None


class CompilerManager:
    """
    编译器管理器

    功能：
    - 编译 C/C++ 文件为汇编代码
    - 支持本地和远程 SSH 执行模式
    - 提供向量化报告支持
    """

    def __init__(self, config_manager=None, enable_remote: bool = None):
        """
        初始化编译器管理器

        Args:
            config_manager: 配置管理器实例，可选
            enable_remote: 是否启用远程执行模式。None表示自动判断
        """
        self.logger = logging.getLogger(__name__)
        self.config_manager = config_manager
        self.default_config = CompilerConfig()

        self._available_compilers: Dict[str, bool] = {}
        self._compiler_versions: Dict[str, str] = {}

        self.remote_execution_enabled = False
        self.remote_manager: Optional[RemoteExecutionManager] = None

        if enable_remote is None:
            enable_remote = sys.platform == 'win32'

        if enable_remote:
            self._initialize_remote_execution()

        self._initialize_compilers()

    def _initialize_remote_execution(self):
        """初始化远程执行功能"""
        if not REMOTE_EXECUTION_AVAILABLE:
            self.logger.warning("远程执行模块不可用")
            return

        try:
            remote_enabled = False
            if self.config_manager:
                try:
                    remote_config = self.config_manager.get_config('remote_execution')
                    if remote_config and remote_config.get('enabled'):
                        remote_enabled = True
                except Exception as e:
                    self.logger.debug(f"获取远程执行配置失败: {e}")

            if remote_enabled or sys.platform == 'win32':
                self.remote_manager = RemoteExecutionManager(
                    config_manager=self.config_manager,
                    enabled=True
                )
                if self.remote_manager.enabled:
                    self.remote_execution_enabled = True
                    self.logger.info("[COMPILER_MANAGER] 远程执行模式已启用")
                else:
                    self.logger.warning("[COMPILER_MANAGER] 远程执行初始化失败")
        except Exception as e:
            self.logger.error(f"初始化远程执行失败: {e}")

    def _initialize_compilers(self):
        """初始化编译器，检查可用性"""
        try:
            self.logger.info("初始化编译器管理器...")

            if self.remote_execution_enabled and self.remote_manager:
                self._check_remote_compilers()
            else:
                self._check_local_compilers()

            available_count = sum(1 for available in self._available_compilers.values() if available)
            if available_count == 0:
                self.logger.warning("未发现任何可用的编译器")
            else:
                self.logger.info(f"发现 {available_count} 个可用编译器")

        except Exception as e:
            self.logger.error(f"初始化编译器时发生错误: {e}")

    def _check_local_compilers(self):
        """检查本地编译器可用性"""
        compilers_to_check = ["gcc", "g++", "clang", "clang++"]

        for compiler in compilers_to_check:
            is_available, version = self._check_single_compiler(compiler)
            self._available_compilers[compiler] = is_available
            if is_available:
                self._compiler_versions[compiler] = version
                self.logger.info(f"发现可用编译器: {compiler} ({version})")

    def _check_remote_compilers(self):
        """检查远程服务器上的编译器可用性"""
        if not self.remote_manager or not self.remote_manager.ssh_executor:
            self.logger.warning("远程执行器不可用，跳过远程编译器检查")
            return

        compilers_to_check = ["gcc", "g++", "clang", "clang++"]

        for compiler in compilers_to_check:
            is_available, version = self._check_remote_compiler(compiler)
            self._available_compilers[compiler] = is_available
            if is_available:
                self._compiler_versions[compiler] = version
                self.logger.info(f"发现远程可用编译器: {compiler} ({version})")

    def _check_remote_compiler(self, compiler_name: str) -> Tuple[bool, Optional[str]]:
        """检查远程编译器可用性"""
        try:
            result = self.remote_manager.ssh_executor.execute_remote_command(
                f"which {compiler_name} && {compiler_name} --version | head -1",
                timeout=30
            )

            if result.get('success') and result.get('stdout'):
                lines = result['stdout'].strip().split('\n')
                version = lines[-1] if lines else "unknown"
                return True, version
            return False, None
        except Exception as e:
            self.logger.debug(f"检查远程编译器 {compiler_name} 时发生错误: {e}")
            return False, None

    def _check_single_compiler(self, compiler_name: str) -> Tuple[bool, Optional[str]]:
        """检查单个本地编译器的可用性"""
        try:
            if not shutil.which(compiler_name):
                return False, None

            result = subprocess.run(
                [compiler_name, "--version"],
                capture_output=True,
                text=True,
                timeout=10
            )

            if result.returncode == 0:
                version_line = result.stdout.strip().split('\n')[0]
                return True, version_line
            else:
                return False, None

        except (subprocess.TimeoutExpired, subprocess.SubprocessError, FileNotFoundError):
            return False, None
        except Exception as e:
            self.logger.debug(f"检查编译器 {compiler_name} 时发生错误: {e}")
            return False, None

    def get_available_compilers(self) -> Dict[str, bool]:
        """获取可用编译器列表"""
        return self._available_compilers.copy()

    def get_compiler_version(self, compiler_name: str) -> Optional[str]:
        """获取编译器版本信息"""
        return self._compiler_versions.get(compiler_name)

    def is_compiler_available(self, compiler_name: str) -> bool:
        """检查指定编译器是否可用"""
        return self._available_compilers.get(compiler_name, False)

    def get_preferred_compiler(self, compiler_config: Optional[CompilerConfig] = None) -> Optional[str]:
        """获取首选编译器"""
        if compiler_config and compiler_config.compiler_type:
            preferred = compiler_config.compiler_type
            if self.is_compiler_available(preferred):
                return preferred

        default_preferred = self.default_config.compiler_type
        if self.is_compiler_available(default_preferred):
            return default_preferred

        priority_order = ["gcc", "clang", "g++", "clang++"]

        for compiler in priority_order:
            if self.is_compiler_available(compiler):
                return compiler

        return None

    def compile_to_assembly(
        self,
        source_file: Path,
        output_file: Optional[Path] = None,
        compiler_config: Optional[CompilerConfig] = None
    ) -> ProcessResult:
        """
        编译 C/C++ 文件为汇编代码

        Args:
            source_file: 源文件路径
            output_file: 输出汇编文件路径，可选（默认使用临时文件）
            compiler_config: 编译器配置，可选

        Returns:
            ProcessResult: 编译结果
        """
        try:
            runlog.log_info(
                RunInfo(
                    component=self.__class__.__name__,
                    function="compile_to_assembly",
                    event="enter",
                    message="compile to assembly",
                    data={
                        "source_file": str(source_file),
                        "output_file": str(output_file) if output_file else "",
                        "remote_execution_enabled": self.remote_execution_enabled,
                    },
                ),
                config_manager=self.config_manager,
            )
            self.logger.info(f"开始编译文件: {source_file}")

            source_path = Path(source_file)
            if not source_path.exists():
                result = ProcessResult.error_result(f"源文件不存在: {source_path}")
                runlog.log_info(
                    RunInfo(
                        component=self.__class__.__name__,
                        function="compile_to_assembly",
                        event="exit",
                        message="source file missing",
                        data={"success": False, "error": result.message},
                    ),
                    config_manager=self.config_manager,
                )
                return result

            if source_path.suffix.lower() not in ['.c', '.cpp', '.cc', '.cxx']:
                result = ProcessResult.error_result(f"不支持的文件类型: {source_path.suffix}")
                runlog.log_info(
                    RunInfo(
                        component=self.__class__.__name__,
                        function="compile_to_assembly",
                        event="exit",
                        message="unsupported suffix",
                        data={"success": False, "error": result.message, "suffix": source_path.suffix},
                    ),
                    config_manager=self.config_manager,
                )
                return result

            config = compiler_config or self.default_config
            config = self._adjust_compiler_for_language(source_path, config)

            compiler = self.get_preferred_compiler(config)
            if not compiler:
                result = ProcessResult.error_result("没有可用的编译器")
                runlog.log_info(
                    RunInfo(
                        component=self.__class__.__name__,
                        function="compile_to_assembly",
                        event="exit",
                        message="no compiler available",
                        data={"success": False, "error": result.message},
                    ),
                    config_manager=self.config_manager,
                )
                return result

            if output_file is None:
                temp_dir = tempfile.gettempdir()
                output_file = Path(temp_dir) / f"{source_path.stem}_vectorization.s"

            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            compile_command = self._build_compile_command(
                compiler, source_path, output_path, config
            )

            self.logger.debug(f"编译命令: {' '.join(compile_command)}")
            compile_cmd_str = " ".join(str(x) for x in compile_command)
            compile_cmd_hash = hashlib.sha256(compile_cmd_str.encode("utf-8", errors="ignore")).hexdigest()[:12]
            runlog.log_info(
                RunInfo(
                    component=self.__class__.__name__,
                    function="compile_to_assembly",
                    event="compile_command",
                    message="compile command built",
                    data={
                        "compiler": compiler,
                        "compile_command_hash": compile_cmd_hash,
                        "compile_command_preview": compile_cmd_str[:512],
                    },
                ),
                config_manager=self.config_manager,
            )

            source_code = None
            if self.remote_execution_enabled:
                source_code = self._read_source_file(source_path)

            compile_result = self._execute_compile_command(
                compile_command,
                source_code=source_code,
                source_filename=source_path.name
            )

            if not compile_result.success:
                runlog.log_info(
                    RunInfo(
                        component=self.__class__.__name__,
                        function="compile_to_assembly",
                        event="exit",
                        message="compile command failed",
                        data={
                            "success": False,
                            "error": compile_result.message,
                            "compile_command_hash": compile_cmd_hash,
                        },
                    ),
                    config_manager=self.config_manager,
                )
                return compile_result

            if self.remote_execution_enabled:
                return self._handle_remote_compile_result(
                    compile_result, output_path, source_file, compiler, config, compile_command
                )

            if not output_path.exists():
                result = ProcessResult.error_result(
                    "编译完成但未生成汇编文件",
                    error_details=f"期望的输出文件: {output_path}"
                )
                runlog.log_info(
                    RunInfo(
                        component=self.__class__.__name__,
                        function="compile_to_assembly",
                        event="exit",
                        message="assembly missing",
                        data={"success": False, "error": result.message, "output_path": str(output_path)},
                    ),
                    config_manager=self.config_manager,
                )
                return result

            if output_path.stat().st_size == 0:
                result = ProcessResult.error_result(
                    "生成的汇编文件为空",
                    error_details="可能是编译器配置问题或源文件内容问题"
                )
                runlog.log_info(
                    RunInfo(
                        component=self.__class__.__name__,
                        function="compile_to_assembly",
                        event="exit",
                        message="assembly empty",
                        data={"success": False, "error": result.message, "output_path": str(output_path)},
                    ),
                    config_manager=self.config_manager,
                )
                return result

            self.logger.info(f"编译成功，输出文件: {output_path}")

            compile_data = compile_result.data

            result = ProcessResult.success_result(
                f"成功编译为汇编代码: {output_path}",
                data={
                    "source_file": str(source_file),
                    "output_file": str(output_file),
                    "compiler": compiler,
                    "compiler_version": self.get_compiler_version(compiler),
                    "compile_command": compile_command,
                    "config": config.to_dict(),
                    "stdout": compile_data.get("stdout", ""),
                    "stderr": compile_data.get("stderr", ""),
                    "returncode": compile_data.get("returncode", 0)
                }
            )
            runlog.log_info(
                RunInfo(
                    component=self.__class__.__name__,
                    function="compile_to_assembly",
                    event="exit",
                    message="compile succeeded",
                    data={
                        "success": True,
                        "output_path": str(output_path),
                        "compile_command_hash": compile_cmd_hash,
                        "returncode": compile_data.get("returncode", 0),
                        "stderr_length": len(compile_data.get("stderr", "") or ""),
                    },
                ),
                config_manager=self.config_manager,
            )
            return result

        except Exception as e:
            error_msg = f"编译过程中发生错误: {str(e)}"
            self.logger.error(error_msg, exc_info=True)
            runlog.log_info(
                RunInfo(
                    component=self.__class__.__name__,
                    function="compile_to_assembly",
                    event="exception",
                    message=str(e),
                    data={"success": False, "error": error_msg, "exception_type": type(e).__name__},
                ),
                config_manager=self.config_manager,
            )
            return ProcessResult.error_result(error_msg, error_details=str(e))

    def compile_with_vectorization_report(
        self,
        source_file: Path,
        compiler_config: Optional[CompilerConfig] = None
    ) -> Tuple[bool, str, str]:
        """
        编译文件并获取向量化报告

        Args:
            source_file: 源文件路径
            compiler_config: 编译器配置，可选

        Returns:
            Tuple[bool, str, str]: (是否成功, 汇编输出路径, 向量化报告/错误信息)
        """
        try:
            runlog.log_info(
                RunInfo(
                    component=self.__class__.__name__,
                    function="compile_with_vectorization_report",
                    event="enter",
                    message="compile with vectorization report",
                    data={"source_file": str(source_file)},
                ),
                config_manager=self.config_manager,
            )
            config = compiler_config or self.default_config

            # 添加向量化报告标志
            report_flags = ["-fopt-info-vec", "-fopt-info-vec-missed"]
            modified_config = CompilerConfig(
                compiler_type=config.compiler_type,
                architecture=config.architecture,
                optimization_level=config.optimization_level,
                additional_flags=config.additional_flags + report_flags,
                language_type=config.language_type
            )

            result = self.compile_to_assembly(source_file, compiler_config=modified_config)

            if result.success:
                output_file = result.data.get("output_file", "")
                stderr = result.data.get("stderr", "")
                runlog.log_info(
                    RunInfo(
                        component=self.__class__.__name__,
                        function="compile_with_vectorization_report",
                        event="exit",
                        message="compile succeeded",
                        data={"success": True, "output_file": output_file, "vec_report_length": len(stderr or "")},
                    ),
                    config_manager=self.config_manager,
                )
                return True, output_file, stderr
            else:
                # Preserve compiler diagnostics (especially remote stderr) instead of only returning
                # the high-level message. This is critical for debugging suite runs.
                error_text = result.error_details or result.message
                runlog.log_info(
                    RunInfo(
                        component=self.__class__.__name__,
                        function="compile_with_vectorization_report",
                        event="exit",
                        message="compile failed",
                        data={
                            "success": False,
                            "error": result.message,
                            "error_details_length": len(result.error_details or ""),
                        },
                    ),
                    config_manager=self.config_manager,
                )
                return False, "", error_text

        except Exception as e:
            self.logger.error(f"编译向量化报告时发生错误: {e}")
            runlog.log_info(
                RunInfo(
                    component=self.__class__.__name__,
                    function="compile_with_vectorization_report",
                    event="exception",
                    message=str(e),
                    data={"success": False, "exception_type": type(e).__name__},
                ),
                config_manager=self.config_manager,
            )
            return False, "", str(e)

    def _read_source_file(self, source_path: Path) -> Optional[str]:
        """读取源文件内容"""
        encodings = ['utf-8', 'latin-1', 'cp1252', 'gbk']
        for encoding in encodings:
            try:
                with open(source_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue

        try:
            with open(source_path, 'r', encoding='latin-1') as f:
                return f.read()
        except Exception as e:
            self.logger.warning(f"读取源文件内容失败: {e}")
            return None

    def _build_compile_command(
        self,
        compiler: str,
        source_file: Path,
        output_file: Path,
        config: CompilerConfig
    ) -> List[str]:
        """构建编译命令"""
        command = [compiler]
        command.extend(config.get_compile_flags())
        command.extend([str(source_file), "-o", str(output_file)])
        return command

    def _adjust_compiler_for_language(
        self,
        source_file: Path,
        config: CompilerConfig
    ) -> CompilerConfig:
        """根据源文件语言类型调整编译器配置"""
        is_cpp = source_file.suffix.lower() in ['.cpp', '.cc', '.cxx', '.C']

        if is_cpp:
            return CompilerConfig(
                compiler_type="g++",
                architecture=config.architecture,
                optimization_level=config.optimization_level,
                additional_flags=config.additional_flags + ["-std=c++17"],
                language_type="cpp"
            )

        return config

    def _execute_compile_command(
        self,
        command: List[str],
        source_code: Optional[str] = None,
        source_filename: Optional[str] = None
    ) -> ProcessResult:
        """执行编译命令（支持本地和远程）"""
        if self.remote_execution_enabled and self.remote_manager:
            return self._execute_remote_compile(command, source_code, source_filename)

        return self._execute_local_compile(command)

    def _execute_local_compile(self, command: List[str]) -> ProcessResult:
        """执行本地编译命令"""
        try:
            self.logger.debug(f"执行本地编译命令: {' '.join(command)}")

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode == 0:
                return ProcessResult.success_result(
                    "编译命令执行成功",
                    data={
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                        "returncode": result.returncode
                    }
                )
            else:
                return ProcessResult.error_result(
                    f"编译失败 (返回码: {result.returncode})",
                    error_details=f"编译器输出:\n{result.stderr}"
                )

        except subprocess.TimeoutExpired:
            return ProcessResult.error_result(
                "编译超时",
                error_details="编译过程超过60秒"
            )
        except FileNotFoundError:
            return ProcessResult.error_result(f"编译器不存在: {command[0]}")
        except Exception as e:
            return ProcessResult.error_result(f"执行编译命令时发生错误: {str(e)}")

    def _execute_remote_compile(
        self,
        command: List[str],
        source_code: Optional[str] = None,
        source_filename: Optional[str] = None
    ) -> ProcessResult:
        """执行远程编译命令"""
        try:
            self.logger.debug(f"执行远程编译命令: {' '.join(command)}")

            if source_code and source_filename:
                upload_result = self.remote_manager.upload_source(source_code, source_filename)
                if not upload_result.get('success'):
                    return ProcessResult.error_result(
                        "上传源文件失败",
                        error_details=upload_result.get('error', '未知错误')
                    )

            result = self.remote_manager.execute_command(
                command,
                source_code=source_code,
                source_filename=source_filename,
                timeout=120
            )

            if result.get('success'):
                return ProcessResult.success_result(
                    "远程编译命令执行成功",
                    data={
                        "stdout": result.get('stdout', ''),
                        "stderr": result.get('stderr', ''),
                        "returncode": result.get('returncode', 0),
                        "remote_execution": True
                    }
                )
            else:
                return ProcessResult.error_result(
                    f"远程编译失败 (返回码: {result.get('returncode', -1)})",
                    error_details=f"编译器输出:\n{result.get('stderr', '')}"
                )

        except Exception as e:
            return ProcessResult.error_result(f"远程编译异常: {str(e)}")

    def _handle_remote_compile_result(
        self,
        compile_result: ProcessResult,
        output_path: Path,
        source_file: Path,
        compiler: str,
        config: CompilerConfig,
        compile_command: List[str]
    ) -> ProcessResult:
        """处理远程编译结果"""
        self.logger.info("远程编译成功，开始下载汇编文件")
        compile_data = compile_result.data

        remote_output_filename = output_path.name
        remote_output_path = f"{self.remote_manager.ssh_executor.remote_temp_dir}/{remote_output_filename}"

        download_result = self.remote_manager.ssh_executor.download_file(
            remote_output_path,
            remote_output_filename
        )

        if download_result.get('success'):
            local_assembly_path = Path(download_result['local_path'])
            self.logger.info(f"汇编文件下载成功: {local_assembly_path}")

            return ProcessResult.success_result(
                f"远程编译成功，汇编文件已下载",
                data={
                    "source_file": str(source_file),
                    "output_file": str(local_assembly_path),
                    "compiler": compiler,
                    "compiler_version": self.get_compiler_version(compiler),
                    "compile_command": compile_command,
                    "config": config.to_dict(),
                    "stdout": compile_data.get("stdout", ""),
                    "stderr": compile_data.get("stderr", ""),
                    "returncode": compile_data.get("returncode", 0),
                    "remote_execution": True
                }
            )
        else:
            self.logger.warning(f"汇编文件下载失败: {download_result.get('error', '未知错误')}")
            return ProcessResult.success_result(
                f"远程编译成功（汇编文件不可用）",
                data={
                    "source_file": str(source_file),
                    "output_file": str(output_path),
                    "compiler": compiler,
                    "compiler_version": self.get_compiler_version(compiler),
                    "compile_command": compile_command,
                    "config": config.to_dict(),
                    "stdout": compile_data.get("stdout", ""),
                    "stderr": compile_data.get("stderr", ""),
                    "returncode": compile_data.get("returncode", 0),
                    "remote_execution": True,
                    "assembly_download_failed": True
                }
            )
