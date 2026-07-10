"""
向量化失败信息映射知识库模块

该模块提供向量化失败信息的关键词提取、映射和解决方案输出功能。
"""

import sys
import argparse
import logging
from pathlib import Path
from typing import Optional

from .keyword_extractor import KeywordExtractor, ExtractionResult
from .mapping_engine import MappingEngine
from .solution_provider import SolutionProvider
from shared.exceptions import KnowledgeResultError

__version__ = "1.0.0"


class VectorizationFailureAnalyzer:
    """向量化失败信息分析器主类"""
    
    def __init__(self, config_manager=None, silent: bool = False):
        """
        初始化分析器，加载所有必要的组件
        
        Args:
            config_manager: 配置管理器（简化版中用于保持接口一致，可为 None）
            silent: 是否静默初始化（不打印加载信息）
        """
        # 兼容旧调用方式：VectorizationFailureAnalyzer(True)
        if isinstance(config_manager, bool) and silent is False:
            silent = config_manager
            config_manager = None

        self.config_manager = config_manager
        self.silent = silent
        self.logger = logging.getLogger(__name__)
        self.keyword_extractor = KeywordExtractor()
        self.mapping_engine = MappingEngine()
        self.solution_provider = SolutionProvider()
        
        # 获取当前模块所在目录
        self.module_dir = Path(__file__).parent
        
        # 默认配置文件路径（在data目录下）
        self.data_dir = self.module_dir / "data"
        self.mapping_rules_file = self.data_dir / "mapping_rules.json"
        self.knowledge_base_file = self.data_dir / "Prior_Knowledge_of_Vector_Optimization.md"
        
        # 初始化组件
        self._initialize_components()
    
    def _print(self, message: str):
        """根据silent模式决定是否打印信息"""
        if not self.silent:
            print(message)
    
    def _initialize_components(self):
        """初始化各个组件，加载配置文件"""
        initialization_errors = []
        
        try:
            # 加载映射规则
            if self.mapping_rules_file.exists():
                try:
                    self.mapping_engine.load_mapping_rules(str(self.mapping_rules_file))
                    self._print(f"[OK] 映射规则已加载: {self.mapping_rules_file}")
                except Exception as e:
                    error_msg = f"映射规则加载失败: {e}"
                    initialization_errors.append(error_msg)
                    self._print(f"[WARN] {error_msg}")
            else:
                error_msg = f"映射规则文件不存在: {self.mapping_rules_file}"
                initialization_errors.append(error_msg)
                self._print(f"[WARN] {error_msg}")
                self._print("  将使用空的映射规则，可能影响分析准确性")
            
            # 加载知识库
            if self.knowledge_base_file.exists():
                try:
                    self.solution_provider.load_knowledge_base(str(self.knowledge_base_file))
                    self._print(f"[OK] 知识库已加载: {self.knowledge_base_file}")
                except Exception as e:
                    error_msg = f"知识库加载失败: {e}"
                    initialization_errors.append(error_msg)
                    self._print(f"[WARN] {error_msg}")
                    self._print("  将使用默认解决方案")
            else:
                error_msg = f"知识库文件不存在: {self.knowledge_base_file}"
                initialization_errors.append(error_msg)
                self._print(f"[WARN] {error_msg}")
                self._print("  将使用默认解决方案")
        
        except Exception as e:
            error_msg = f"初始化组件时发生未预期错误: {e}"
            initialization_errors.append(error_msg)
            self._print(f"[WARN] {error_msg}")
            self._print("  将使用默认配置继续运行")
        
        # 存储初始化错误供后续使用
        self.initialization_errors = initialization_errors

    def get_optimization_guidance(self, vectorization_report: str) -> str:
        """
        从编译器向量化报告中提取问题类型并生成优化指导。

        该方法为简化版编排器提供统一接口：输入一段向量化失败信息/报告，
        输出结构化的优化建议文本。

        Raises:
            KnowledgeResultError: 当知识库处理流程发生异常时抛出。
        """
        failure_message = vectorization_report or ""
        try:
            extraction = self.keyword_extractor.extract_with_details(failure_message)
            keywords = extraction.keywords
            problem_types = self.mapping_engine.map_keywords_to_types(keywords)

            if not problem_types:
                best_matches = self.mapping_engine.get_best_matches(keywords)
                problem_types = [t for t, _ in best_matches] if best_matches else []
            else:
                best_matches = self.mapping_engine.get_best_matches(keywords)

            solutions = self.solution_provider.get_solutions(problem_types)
            guidance = self.solution_provider.format_output(solutions)

            # Store debug info for external artifact writer (best-effort; no exceptions)
            try:
                self.last_guidance_debug = {
                    "input_length": len(failure_message),
                    "compiler_type": getattr(extraction, "compiler_type", ""),
                    "keywords": keywords,
                    "problem_types": problem_types,
                    "best_matches": best_matches,
                    "solution_types": list(solutions.keys()) if isinstance(solutions, dict) else [],
                }
            except Exception:
                self.last_guidance_debug = None
            return guidance or ""
        except Exception as e:
            self.logger.error("生成优化指导失败: %s", e, exc_info=True)
            raise KnowledgeResultError(f"知识库指导生成失败: {e}") from e

    def optimize_guidance(self, vectorization_code: str, failure_info: str, detailed_guidance: str, llm_manager=None) -> str:
        """
        使用LLM优化向量化指导内容，选择最优解决方案

        Args:
            vectorization_code: 向量化失败的代码段
            failure_info: 向量化失败信息
            detailed_guidance: 详细的向量化指导内容
            llm_manager: LLM管理器实例

        Returns:
            优化后的向量化指导内容
        """
        try:
            if not llm_manager:
                # 如果没有提供LLM管理器，抛出错误
                raise ValueError("LLM管理器不可用，无法进行指导优化")

            # 导入必要的模块
            from prompts import PromptManager, PromptCategory
            from prompts.directory_manager import PromptsDirectoryManager

            # 尝试获取配置管理器
            try:
                from config import get_config_manager
                config_manager = get_config_manager()
            except ImportError:
                config_manager = None

            # 创建prompt管理器
            prompts_directory_manager = PromptsDirectoryManager(config_manager)
            prompt_manager = PromptManager(config_manager, prompts_directory_manager)

            # 获取优化指导的prompt模板
            template = prompt_manager.get_template(PromptCategory.KNOWLEDGE, "vectorization_guidance_optimization")
            if not template:
                raise ValueError("未找到向量化指导优化模板")

            # 准备模板参数
            template_params = {
                'vectorization_code': vectorization_code.strip(),
                'failure_info': failure_info.strip(),
                'detailed_guidance': detailed_guidance.strip()
            }

            # 生成prompt
            prompt = template.format(**template_params)

            if not self.silent:
                print("正在使用LLM优化向量化指导...")

            # 调用LLM
            try:
                response = llm_manager.generate(
                    prompt=prompt,
                    source_module="knowledge_base",
                    request_type="guidance_optimization",
                    temperature=0.1,  # 较低的温度确保输出稳定
                    max_tokens=1000   # 限制输出长度
                )

                if response and response.success and response.content and response.content.strip():
                    if not self.silent:
                        print("[OK] LLM优化完成")
                    return response.content.strip()
                else:
                    error_msg = response.error if response else "无响应"
                    raise ValueError(f"LLM返回空结果或失败: {error_msg}")

            except Exception as llm_error:
                raise ValueError(f"LLM调用失败: {llm_error}")

        except Exception as e:
            raise ValueError(f"指导优化过程出错: {e}")


    def analyze(self, failure_message: str, verbose: bool = False) -> str:
        """
        分析单条失败信息，返回完整的分析结果
        
        Args:
            failure_message: 编译器失败信息
            verbose: 是否显示详细处理过程
            
        Returns:
            格式化的分析结果字符串
        """
        try:
            # 输入验证
            if not failure_message:
                return self._format_error_result("输入的失败信息为空")
            
            failure_message = failure_message.strip()
            if not failure_message:
                return self._format_error_result("输入的失败信息只包含空白字符")
            
            if len(failure_message) > 10000:  # 防止过长输入
                return self._format_error_result("输入的失败信息过长（超过10000字符）")
            
            # 步骤1: 关键词提取
            if verbose:
                print("正在提取关键词...")
            try:
                extraction_result = self.keyword_extractor.extract_with_details(failure_message)
            except Exception as e:
                return self._format_error_result(f"关键词提取失败: {e}")
            
            if not extraction_result or not extraction_result.keywords:
                return self._format_no_keywords_result(failure_message, extraction_result)
            
            # 步骤2: 问题类型映射
            if verbose:
                print("正在映射问题类型...")
            try:
                problem_types = self.mapping_engine.map_keywords_to_types(extraction_result.keywords)
            except Exception as e:
                return self._format_error_result(f"问题类型映射失败: {e}")
            
            if not problem_types:
                return self._format_no_mapping_result(failure_message, extraction_result)
            
            # 步骤3: 获取解决方案
            if verbose:
                print("正在获取解决方案...")
            try:
                solutions = self.solution_provider.get_solutions(problem_types)
            except Exception as e:
                # 即使解决方案获取失败，也要返回已识别的问题类型
                return self._format_partial_result(failure_message, extraction_result, problem_types, f"解决方案获取失败: {e}")
            
            # 步骤4: 格式化输出
            return self._format_complete_result(failure_message, extraction_result, problem_types, solutions)
            
        except Exception as e:
            return self._format_error_result(f"分析过程中发生未预期错误: {str(e)}")
    
    def analyze_file(self, file_path: str, verbose: bool = False) -> str:
        """
        分析文件中的失败信息
        
        Args:
            file_path: 包含失败信息的文件路径
            verbose: 是否显示详细处理过程
            
        Returns:
            分析结果字符串
        """
        try:
            file_path_obj = Path(file_path)
            if not file_path_obj.exists():
                return f"错误: 文件不存在 - {file_path}"
            
            with open(file_path_obj, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if not content.strip():
                return f"错误: 文件为空 - {file_path}"
            
            if verbose:
                print(f"正在分析文件: {file_path}")
            return self.analyze(content, verbose)
            
        except Exception as e:
            return f"读取文件时发生错误: {str(e)}"
    
    def get_system_info(self) -> str:
        """获取系统信息"""
        info_lines = [
            f"映射规则文件: {self.mapping_rules_file}",
            f"知识库文件: {self.knowledge_base_file}",
            f"映射规则状态: {'已加载' if self.mapping_engine.get_mapping_rules() else '未加载'}",
            f"知识库状态: {'已加载' if self.solution_provider.knowledge_base else '未加载'}",
            "支持的编译器类型: clang, gcc",
            "支持的问题类型: 11种向量化失败模式" 
        ]
        return '\n'.join(info_lines)
    
    def _format_error_result(self, error_message: str) -> str:
        """格式化错误结果"""
        result_lines = [
            f"分析失败: {error_message}",
            "建议检查输入信息格式",
            "确保输入包含有效的编译器失败信息"
        ]

        # 如果有初始化错误，也显示出来
        if hasattr(self, 'initialization_errors') and self.initialization_errors:
            result_lines.extend([
                "系统初始化问题:",
                *[f"{error}" for error in self.initialization_errors]
            ])

        return '\n'.join(result_lines)
    
    def _format_partial_result(self, failure_message: str, extraction_result, problem_types: list, error_message: str) -> str:
        """格式化部分结果（当解决方案获取失败时）"""
        result_lines = [
            "提取的关键词:",
            *[f"{keyword}" for keyword in (extraction_result.keywords if extraction_result else [])],
            "识别的问题类型:",
            *[f"{problem_type}" for problem_type in problem_types],
            f"解决方案获取失败: {error_message}",
        ]
        return '\n'.join(result_lines)
    
    def _format_no_keywords_result(self, failure_message: str, extraction_result) -> str:
        """格式化无关键词提取结果"""
        result_lines = [
            "未能从失败信息中提取到有效关键词"
        ]
        return '\n'.join(result_lines)
    
    def _format_no_mapping_result(self, failure_message: str, extraction_result) -> str:
        """格式化无映射结果"""
        result_lines = [
            "提取的关键词:",
            *[f"{keyword}" for keyword in (extraction_result.keywords if extraction_result else [])]
        ]
        return '\n'.join(result_lines)
    
    def _format_complete_result(self, failure_message: str, extraction_result, problem_types: list, solutions: dict) -> str:
        """格式化完整分析结果"""
        result_lines = [
            "提取的关键词:",
            *[f"{keyword}" for keyword in extraction_result.keywords],
            "识别的问题类型:",
            *[f"{problem_type}" for problem_type in problem_types]
        ]

        # 添加解决方案详情（使用清理后的格式）
        solution_output = self.solution_provider.format_output(solutions)
        # 清理解决方案输出中的装饰性内容
        clean_solution_lines = []
        for line in solution_output.split('\n'):
            line = line.strip()
            if line and not line.startswith('=') and not line.startswith('-') and len(line) > 3:
                clean_solution_lines.append(line)

        result_lines.extend(clean_solution_lines)

        return '\n'.join(result_lines)


def create_cli_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        description="向量化失败信息映射知识库工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 分析单条失败信息
  python -m vec_opt "remark: loop not vectorized: unsafe dependent memory operations"
  
  # 分析文件中的失败信息
  python -m vec_opt --file vec_opt/tsvc_vec_failed_clang.log
  
  # 显示系统信息
  python -m vec_opt --info
        """
    )
    
    # 互斥参数组：要么分析消息，要么分析文件，要么显示信息
    group = parser.add_mutually_exclusive_group(required=True)
    
    group.add_argument(
        'message',
        nargs='?',
        help='要分析的向量化失败信息'
    )
    
    group.add_argument(
        '--file', '-f',
        type=str,
        help='包含失败信息的文件路径'
    )
    
    group.add_argument(
        '--info', '-i',
        action='store_true',
        help='显示系统信息'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='输出结果到文件（可选）'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='显示详细处理过程'
    )
    
    return parser


def main():
    """命令行主函数"""
    parser = create_cli_parser()
    args = parser.parse_args()
    
    try:
        # 创建分析器实例
        analyzer = VectorizationFailureAnalyzer(silent=not args.verbose)
        
        # 根据参数执行相应操作
        if args.info:
            result = analyzer.get_system_info()
        elif args.file:
            result = analyzer.analyze_file(args.file, args.verbose)
        elif args.message:
            result = analyzer.analyze(args.message, args.verbose)
        else:
            parser.print_help()
            return 1
        
        # 输出结果
        if args.output:
            try:
                with open(args.output, 'w', encoding='utf-8') as f:
                    f.write(result)
                print(f"结果已保存到: {args.output}")
            except Exception as e:
                print(f"保存文件时发生错误: {e}", file=sys.stderr)
                print(result)
        else:
            print(result)
        
        return 0
        
    except KeyboardInterrupt:
        print("\n用户中断操作", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"程序执行时发生错误: {e}", file=sys.stderr)
        return 1


__all__ = [
    "KeywordExtractor", 
    "ExtractionResult",
    "MappingEngine",
    "SolutionProvider", 
    "VectorizationFailureAnalyzer",
    "main"
]
