"""
汇编代码分析器 - 简化版

提供汇编文件解析和向量指令统计功能
"""

import re
import logging
from pathlib import Path
from typing import Dict, Optional, Any

from .ast_models import ProcessResult
from shared.run_log import RunInfo, runlog


class AssemblyAnalyzer:
    """
    汇编代码分析器

    功能：
    - 解析汇编文件
    - 统计向量指令数量
    - 判断代码是否向量化
    """

    def __init__(self):
        """初始化汇编代码分析器"""
        self.logger = logging.getLogger(__name__)

        # 汇编代码分析的正则表达式模式
        self.patterns = {
            'function_label': r'^([a-zA-Z_][a-zA-Z0-9_]*):',
            'instruction': r'^\s*([a-zA-Z][a-zA-Z0-9.]*)\s+',
            'comment': r'^\s*[#;]',
            'assembly_line': r'^\s*[a-zA-Z][a-zA-Z0-9.]*\s+',
            'vector_instruction': r'^\s*v[a-zA-Z0-9.]+\s*'
        }

        self.logger.debug("汇编代码分析器初始化完成")

    def parse_assembly_file(self, assembly_file: Path) -> ProcessResult:
        """
        解析汇编文件，返回汇编内容和基本结构信息

        Args:
            assembly_file: 汇编文件路径

        Returns:
            ProcessResult: 包含汇编内容和结构信息的结果
        """
        self.logger.info(f"开始解析汇编文件: {assembly_file}")

        try:
            if not assembly_file.exists():
                return ProcessResult.error_result(f"汇编文件不存在: {assembly_file}")

            if not assembly_file.is_file():
                return ProcessResult.error_result(f"路径不是文件: {assembly_file}")

            assembly_content = self._read_assembly_file(assembly_file)
            if assembly_content is None:
                return ProcessResult.error_result(f"无法读取汇编文件: {assembly_file}")

            if not assembly_content.strip():
                return ProcessResult.error_result(f"汇编文件为空: {assembly_file}")

            structure_info = self._analyze_assembly_structure(assembly_content)

            result_data = {
                'assembly_content': assembly_content,
                'file_path': str(assembly_file),
                'structure_info': structure_info,
                'content_length': len(assembly_content),
                'line_count': len(assembly_content.splitlines())
            }

            self.logger.info(
                f"汇编文件解析成功: {assembly_file} "
                f"({result_data['line_count']} 行, {result_data['content_length']} 字符)"
            )

            return ProcessResult.success_result(
                f"成功解析汇编文件: {assembly_file.name}",
                data=result_data
            )

        except Exception as e:
            error_msg = f"解析汇编文件时发生未预期错误: {assembly_file} - {str(e)}"
            self.logger.error(error_msg, exc_info=True)
            return ProcessResult.error_result(error_msg, error_details=str(e))

    def count_vector_instructions(self, assembly: str) -> int:
        """
        统计汇编代码中的向量指令数量

        Args:
            assembly: 汇编代码字符串

        Returns:
            int: 向量指令数量
        """
        if not assembly:
            runlog.log_info(
                RunInfo(
                    component=self.__class__.__name__,
                    function="count_vector_instructions",
                    event="exit",
                    message="empty assembly",
                    data={"count": 0},
                )
            )
            return 0

        count = 0
        vector_pattern = re.compile(self.patterns['vector_instruction'])

        for line in assembly.splitlines():
            if vector_pattern.match(line):
                count += 1

        self.logger.debug(f"统计到 {count} 条向量指令")
        runlog.log_info(
            RunInfo(
                component=self.__class__.__name__,
                function="count_vector_instructions",
                event="exit",
                message="counted vector instructions",
                data={"count": count, "assembly_length": len(assembly)},
            )
        )
        return count

    def is_vectorized(self, assembly: str, min_instructions: int = 3) -> bool:
        """
        判断汇编代码是否已向量化

        Args:
            assembly: 汇编代码字符串
            min_instructions: 判定为向量化的最小向量指令数量

        Returns:
            bool: 是否已向量化
        """
        count = self.count_vector_instructions(assembly)
        is_vec = count >= min_instructions
        self.logger.debug(f"向量化检测: {count} 条向量指令, 阈值 {min_instructions}, 结果: {is_vec}")
        runlog.log_info(
            RunInfo(
                component=self.__class__.__name__,
                function="is_vectorized",
                event="exit",
                message="vectorization decision",
                data={"vector_instruction_count": count, "min_instructions": min_instructions, "is_vectorized": is_vec},
            )
        )
        return is_vec

    def get_assembly_statistics(self, assembly_content: str) -> Dict[str, Any]:
        """
        获取汇编代码的统计信息

        Args:
            assembly_content: 汇编文件内容

        Returns:
            Dict[str, Any]: 统计信息
        """
        try:
            structure_info = self._analyze_assembly_structure(assembly_content)

            statistics = {
                'file_info': {
                    'total_lines': structure_info['total_lines'],
                    'empty_lines': structure_info['empty_lines'],
                    'comment_lines': structure_info['comment_count'],
                    'code_lines': (
                        structure_info['total_lines'] -
                        structure_info['empty_lines'] -
                        structure_info['comment_count']
                    )
                },
                'function_info': {
                    'function_count': structure_info['function_count'],
                    'functions': structure_info['functions']
                },
                'instruction_info': {
                    'total_instructions': structure_info['instruction_count'],
                    'vector_instructions': structure_info['vector_instruction_count'],
                    'has_vector_instructions': structure_info['has_vector_instructions']
                }
            }

            return statistics

        except Exception as e:
            self.logger.error(f"获取汇编统计信息时发生错误: {str(e)}")
            return {
                'error': f"统计信息获取失败: {str(e)}",
                'file_info': {},
                'function_info': {},
                'instruction_info': {}
            }

    def _read_assembly_file(self, assembly_file: Path) -> Optional[str]:
        """读取汇编文件内容"""
        encodings = ['utf-8', 'latin-1', 'cp1252']

        for encoding in encodings:
            try:
                with open(assembly_file, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
            except Exception as e:
                self.logger.error(f"读取汇编文件失败: {e}")
                return None

        return None

    def _analyze_assembly_structure(self, assembly_content: str) -> Dict[str, Any]:
        """分析汇编文件的基本结构"""
        lines = assembly_content.splitlines()

        structure_info = {
            'total_lines': len(lines),
            'function_count': 0,
            'instruction_count': 0,
            'comment_count': 0,
            'empty_lines': 0,
            'functions': [],
            'has_vector_instructions': False,
            'vector_instruction_count': 0
        }

        for line_num, line in enumerate(lines, 1):
            stripped_line = line.strip()

            if not stripped_line:
                structure_info['empty_lines'] += 1
                continue

            if re.match(self.patterns['comment'], line):
                structure_info['comment_count'] += 1
                continue

            function_match = re.match(self.patterns['function_label'], stripped_line)
            if function_match:
                function_name = function_match.group(1)
                structure_info['functions'].append({
                    'name': function_name,
                    'line_number': line_num
                })
                structure_info['function_count'] += 1
                continue

            if re.match(self.patterns['assembly_line'], line):
                structure_info['instruction_count'] += 1

                if re.match(self.patterns['vector_instruction'], line):
                    structure_info['has_vector_instructions'] = True
                    structure_info['vector_instruction_count'] += 1

        return structure_info


def create_assembly_analyzer() -> AssemblyAnalyzer:
    """创建汇编代码分析器实例"""
    return AssemblyAnalyzer()


# 常量定义
DEFAULT_ASSEMBLY_PATTERNS = {
    'function_label': r'^([a-zA-Z_][a-zA-Z0-9_]*):',
    'instruction': r'^\s*([a-zA-Z][a-zA-Z0-9.]*)\s+',
    'comment': r'^\s*[#;]',
    'assembly_line': r'^\s*[a-zA-Z][a-zA-Z0-9.]*\s+',
    'vector_instruction': r'^\s*v[a-zA-Z0-9.]+\s+'
}

DEFAULT_MIN_VECTOR_INSTRUCTIONS = 3
