#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
解决方案输出器模块 - SolutionProvider

从向量化知识库中提取和输出解决方案信息
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from shared.exceptions import InitializationError, KnowledgeResultError


@dataclass
class Technique:
    """解决技术数据结构"""
    name: str
    description: str
    code_example: str


@dataclass
class Solution:
    """解决方案数据结构"""
    problem_type: str
    characteristics: List[str]
    optimization_goal: str
    techniques: List[Technique]
    boundary_conditions: List[str]
    implementation_notes: List[str]


class SolutionProvider:
    """解决方案输出器类"""
    
    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.knowledge_base: Dict[str, Solution] = {}
        
    def load_knowledge_base(self, kb_file: str) -> None:
        """从知识库文件加载解决方案"""
        try:
            kb_path = Path(kb_file)
            if not kb_path.exists():
                raise InitializationError(
                    f"知识库文件不存在: {kb_file}",
                    component="vec_opt.knowledge_base",
                )

            content = kb_path.read_text(encoding='utf-8')
            self.knowledge_base = self._parse_markdown_knowledge_base(content)

            if not self.knowledge_base:
                raise KnowledgeResultError("知识库解析结果为空")

        except (InitializationError, KnowledgeResultError) as e:
            self.logger.error("加载知识库失败: %s", e, exc_info=True)
            self._load_default_solutions()
            raise
        except Exception as e:
            self.logger.error("加载知识库失败: %s", e, exc_info=True)
            self._load_default_solutions()
            raise KnowledgeResultError(f"知识库加载异常: {e}") from e
    
    def _parse_markdown_knowledge_base(self, content: str) -> Dict[str, Solution]:
        """解析markdown格式的知识库"""
        solutions = {}
        
        # 按二级标题分割各个问题类型
        sections = re.split(r'\n## (.+?)(?=\n)', content)
        
        for i in range(1, len(sections), 2):
            if i + 1 < len(sections):
                problem_type = sections[i].strip()
                section_content = sections[i + 1]
                
                solution = self._parse_solution_section(problem_type, section_content)
                if solution:
                    solutions[problem_type] = solution
                    
        return solutions
    
    def _parse_solution_section(self, problem_type: str, content: str) -> Optional[Solution]:
        """解析单个解决方案章节"""
        try:
            # 提取问题特征
            characteristics = self._extract_section_content(content, "### 问题特征")
            
            # 提取优化目标
            optimization_goal_list = self._extract_section_content(content, "### 优化目标")
            optimization_goal = ' '.join(optimization_goal_list) if optimization_goal_list else ""
            
            # 提取解决技术
            techniques = self._extract_techniques(content)
            
            # 提取边界条件
            boundary_conditions = self._extract_section_content(content, "### 不可向量化的边界条件")
            
            # 提取实施要点
            implementation_notes = self._extract_section_content(content, "### 实施要点")
            
            return Solution(
                problem_type=problem_type,
                characteristics=characteristics,
                optimization_goal=optimization_goal,
                techniques=techniques,
                boundary_conditions=boundary_conditions,
                implementation_notes=implementation_notes
            )
            
        except Exception as e:
            self.logger.warning(
                "解析解决方案章节失败: %s (%s)",
                problem_type,
                e,
                exc_info=True,
            )
            return None
    
    def _extract_section_content(self, content: str, section_header: str) -> List[str]:
        """提取章节内容"""
        pattern = rf'{re.escape(section_header)}\n(.*?)(?=\n### |\n## |\Z)'
        match = re.search(pattern, content, re.DOTALL)
        
        if not match:
            return []
            
        section_text = match.group(1).strip()
        
        # 按行分割并过滤空行
        lines = [line.strip() for line in section_text.split('\n') if line.strip()]
        
        # 移除markdown格式标记并合并内容
        cleaned_lines = []
        current_item = ""
        
        for line in lines:
            # 移除列表标记
            clean_line = re.sub(r'^[-*+]\s+', '', line)
            
            # 如果是新的列表项或者是普通段落
            if line.startswith(('-', '*', '+')) or not current_item:
                if current_item:
                    cleaned_lines.append(current_item.strip())
                current_item = clean_line
            else:
                # 继续当前项目
                current_item += " " + clean_line
        
        # 添加最后一个项目
        if current_item:
            cleaned_lines.append(current_item.strip())
                
        return cleaned_lines
    
    def _extract_techniques(self, content: str) -> List[Technique]:
        """提取解决技术"""
        techniques = []
        
        # 查找解决技术章节
        tech_pattern = r'### 解决技术\n(.*?)(?=\n### |\n## |\Z)'
        tech_match = re.search(tech_pattern, content, re.DOTALL)
        
        if not tech_match:
            return techniques
            
        tech_content = tech_match.group(1)
        
        # 按四级标题分割各个技术
        tech_sections = re.split(r'\n#### (\d+\.\s+.+?)\n', tech_content)
        
        for i in range(1, len(tech_sections), 2):
            if i + 1 < len(tech_sections):
                tech_name = tech_sections[i].strip()
                tech_detail = tech_sections[i + 1]
                
                # 提取描述和代码示例
                description, code_example = self._parse_technique_detail(tech_detail)
                
                technique = Technique(
                    name=tech_name,
                    description=description,
                    code_example=code_example
                )
                techniques.append(technique)
                
        return techniques
    
    def _parse_technique_detail(self, detail: str) -> tuple[str, str]:
        """解析技术详情，提取描述和代码示例"""
        # 查找代码块
        code_pattern = r'```c\n(.*?)\n```'
        code_matches = re.findall(code_pattern, detail, re.DOTALL)
        
        # 合并所有代码示例
        code_example = '\n\n'.join(code_matches) if code_matches else ""
        
        # 移除代码块，剩余部分作为描述
        description_text = re.sub(code_pattern, '', detail, flags=re.DOTALL)
        
        # 清理描述文本
        description_lines = []
        for line in description_text.split('\n'):
            line = line.strip()
            if line and not line.startswith('#'):
                description_lines.append(line)
                
        description = ' '.join(description_lines)
        
        return description, code_example
    
    def get_solutions(self, problem_types: List[str]) -> Dict[str, Solution]:
        """根据问题类型获取解决方案"""
        # 检查消融模式：A2模式不使用知识库，返回简单解决方案
        try:
            from knowledge.ablation_utils import (
                should_use_knowledge_base,
                get_simple_solution,
            )
        except ImportError:
            should_use_kb = True
        else:
            should_use_kb = should_use_knowledge_base()

        if not should_use_kb:
            # A2模式：返回简化的解决方案
            simple_solution = Solution(
                problem_type="A2_simplified",
                characteristics=["A2消融模式"],
                optimization_goal="简化指导",
                techniques=[
                    Technique(
                        name="简化建议",
                        description=get_simple_solution(),
                        code_example="// A2模式：使用简化指导",
                    )
                ],
                boundary_conditions=["A2模式禁用详细知识库"],
                implementation_notes=["A2消融实验模式"],
            )
            return {problem_types[0] if problem_types else "default": simple_solution}

        solutions = {}

        for problem_type in problem_types:
            if problem_type in self.knowledge_base:
                solutions[problem_type] = self.knowledge_base[problem_type]
            else:
                # 返回默认的未知问题类型解决方案
                solutions[problem_type] = self._get_default_solution(problem_type)

        return solutions
    
    def format_output(self, solutions: Dict[str, Solution]) -> str:
        """格式化输出结果"""
        if not solutions:
            return "未找到匹配的解决方案。"
            
        output_lines = []
        
        for problem_type, solution in solutions.items():
            output_lines.append(f"=== {problem_type} ===")
            output_lines.append("")
            
            # 问题特征
            if solution.characteristics:
                output_lines.append("问题特征:")
                for char in solution.characteristics:
                    output_lines.append(f"  • {char}")
                output_lines.append("")
            
            # 优化目标
            if solution.optimization_goal:
                output_lines.append("优化目标:")
                output_lines.append(f"  {solution.optimization_goal}")
                output_lines.append("")
            
            # 解决技术
            if solution.techniques:
                output_lines.append("解决技术:")
                for i, technique in enumerate(solution.techniques, 1):
                    output_lines.append(f"  {i}. {technique.name}")
                    if technique.description:
                        output_lines.append(f"     描述: {technique.description}")
                    if technique.code_example:
                        output_lines.append("     代码示例:")
                        for code_line in technique.code_example.split('\n'):
                            if code_line.strip():
                                output_lines.append(f"       {code_line}")
                    output_lines.append("")
            
            # 边界条件
            if solution.boundary_conditions:
                output_lines.append("不可向量化的边界条件:")
                for condition in solution.boundary_conditions:
                    output_lines.append(f"  • {condition}")
                output_lines.append("")
            
            # 实施要点
            if solution.implementation_notes:
                output_lines.append("实施要点:")
                for note in solution.implementation_notes:
                    output_lines.append(f"  • {note}")
                output_lines.append("")
            
            output_lines.append("-" * 60)
            output_lines.append("")
        
        return '\n'.join(output_lines)
    
    def _get_default_solution(self, problem_type: str) -> Solution:
        """获取默认解决方案"""
        return Solution(
            problem_type=problem_type,
            characteristics=["未知问题类型，无法提供具体特征描述"],
            optimization_goal="需要进一步分析具体的向量化失败原因",
            techniques=[
                Technique(
                    name="通用分析建议",
                    description="建议查看完整的编译器输出信息，或咨询向量化专家",
                    code_example="// 请提供更多上下文信息以获得具体建议"
                )
            ],
            boundary_conditions=["问题类型未识别，无法确定边界条件"],
            implementation_notes=["建议使用更详细的编译器诊断信息进行分析"]
        )
    
    def _load_default_solutions(self) -> None:
        """加载内置默认解决方案"""
        # 这里可以定义一些基本的默认解决方案
        default_solution = self._get_default_solution("默认解决方案")
        self.knowledge_base["默认解决方案"] = default_solution
