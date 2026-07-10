"""
Info 模块 - 简化版向量化分析

提供编译和汇编分析功能，用于检测代码是否成功向量化。

主要功能：
- 编译 C 代码并获取向量化报告
- 分析汇编代码中的向量指令
- 检测函数是否成功向量化
"""

from .compiler_manager import CompilerManager
from .assembly_analyzer import AssemblyAnalyzer, create_assembly_analyzer
from .ast_models import ProcessResult, CompilerConfig

__all__ = [
    'CompilerManager',
    'CompilerConfig',
    'AssemblyAnalyzer',
    'create_assembly_analyzer',
    'ProcessResult'
]
