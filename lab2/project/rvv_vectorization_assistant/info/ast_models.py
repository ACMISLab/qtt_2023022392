"""
Info 模块数据模型

定义编译器和汇编分析模块使用的核心数据结构
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any


@dataclass
class ProcessResult:
    """处理结果"""
    success: bool                       # 是否成功
    message: str                        # 结果消息
    data: Optional[Any] = None          # 结果数据
    error_details: Optional[str] = None # 错误详情

    def __post_init__(self):
        """数据验证"""
        if not self.message or not self.message.strip():
            raise ValueError("结果消息不能为空")

        self.message = self.message.strip()

    @classmethod
    def success_result(cls, message: str, data: Any = None) -> 'ProcessResult':
        """创建成功结果"""
        return cls(success=True, message=message, data=data)

    @classmethod
    def error_result(cls, message: str, error_details: str = None, data: Any = None) -> 'ProcessResult':
        """创建错误结果"""
        return cls(success=False, message=message, error_details=error_details, data=data)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        result = {
            "success": self.success,
            "message": self.message
        }

        if self.data is not None:
            if hasattr(self.data, 'to_dict'):
                result["data"] = self.data.to_dict()
            else:
                result["data"] = self.data

        if self.error_details:
            result["error_details"] = self.error_details

        return result


@dataclass
class CompilerConfig:
    """编译器配置"""
    compiler_type: str = "gcc"  # gcc or clang
    architecture: str = "rv64gcv_zvfh"
    optimization_level: str = "O3"
    additional_flags: List[str] = field(default_factory=list)
    language_type: str = "c"  # c or cpp

    def __post_init__(self):
        """数据验证"""
        valid_compilers = ["gcc", "g++", "clang", "clang++"]
        if self.compiler_type not in valid_compilers:
            raise ValueError(f"编译器类型必须是 {valid_compilers} 之一")

        self.compiler_type = self.compiler_type.strip().lower()
        self.architecture = self.architecture.strip()
        self.optimization_level = self.optimization_level.strip()

        if not self.optimization_level.startswith('O'):
            self.optimization_level = f"O{self.optimization_level}"

        if not isinstance(self.additional_flags, list):
            self.additional_flags = []

    def get_compile_flags(self) -> List[str]:
        """获取完整的编译标志"""
        flags = ["-S", f"-march={self.architecture}", f"-{self.optimization_level}"]
        flags.extend(self.additional_flags)
        return flags

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "compiler_type": self.compiler_type,
            "architecture": self.architecture,
            "optimization_level": self.optimization_level,
            "additional_flags": self.additional_flags
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CompilerConfig':
        """从字典创建实例"""
        return cls(
            compiler_type=data.get("compiler_type", "gcc"),
            architecture=data.get("architecture", "rv64gcv_zvfh"),
            optimization_level=data.get("optimization_level", "O3"),
            additional_flags=data.get("additional_flags", [])
        )


# 常量定义
DEFAULT_MIN_VECTOR_INSTRUCTIONS = 3
DEFAULT_VECTOR_INSTRUCTION_PATTERN = r"^\s*v\w+"
DEFAULT_COMPILER_FLAGS = ["-S", "-march=rv64gcv_zvfh", "-O3"]
