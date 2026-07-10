"""
映射引擎模块 - 将关键词映射到问题类型
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from shared.exceptions import InitializationError, KnowledgeResultError


class MappingEngine:
    """映射引擎类，负责将关键词映射到向量化问题类型"""
    
    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.mapping_rules: Dict[str, Dict[str, Any]] = {}
        
    def load_mapping_rules(self, rules_file: str) -> None:
        """从JSON文件加载映射规则
        
        Args:
            rules_file: 映射规则文件路径
            
        Raises:
            InitializationError: 规则文件不存在或无法读取
            KnowledgeResultError: 规则文件格式错误
        """
        rules_path = Path(rules_file)
        if not rules_path.exists():
            raise InitializationError(
                f"映射规则文件不存在: {rules_file}",
                component="vec_opt.mapping_rules",
            )

        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                self.mapping_rules = json.load(f)
            self.logger.info(
                "映射规则加载完成: %s (规则数=%d)",
                rules_path,
                len(self.mapping_rules),
            )
        except json.JSONDecodeError as e:
            raise KnowledgeResultError(
                f"映射规则文件格式错误: {e}",
            ) from e
        except OSError as e:
            raise InitializationError(
                f"映射规则文件读取失败: {e}",
                component="vec_opt.mapping_rules",
            ) from e
    
    def map_keywords_to_types(self, keywords: List[str]) -> List[str]:
        """将关键词映射到问题类型
        
        Args:
            keywords: 提取的关键词列表
            
        Returns:
            匹配的问题类型列表，按匹配得分排序
        """
        if not keywords:
            return []
            
        # 获取最佳匹配
        matches = self.get_best_matches(keywords)
        
        # 返回问题类型列表
        return [match[0] for match in matches if match[1] > 0]
    
    def get_best_matches(self, keywords: List[str]) -> List[Tuple[str, int]]:
        """计算匹配得分并排序
        
        Args:
            keywords: 关键词列表
            
        Returns:
            (问题类型, 匹配得分)的元组列表，按得分降序排列
        """
        if not self.mapping_rules:
            return []
            
        scores: Dict[str, int] = {}
        
        # 将关键词转换为小写，便于匹配
        keywords_lower = [kw.lower() for kw in keywords]
        
        for problem_type, rule_data in self.mapping_rules.items():
            score = 0
            rule_keywords = rule_data.get('keywords', [])
            priority = rule_data.get('priority', 1)
            
            # 计算匹配得分
            for rule_keyword in rule_keywords:
                rule_keyword_lower = rule_keyword.lower()
                
                # 精确匹配
                if rule_keyword_lower in keywords_lower:
                    score += 2 * priority
                    continue
                
                # 模糊匹配 - 检查关键词是否包含规则关键词
                for keyword in keywords_lower:
                    if rule_keyword_lower in keyword or keyword in rule_keyword_lower:
                        score += 1 * priority
                        break
                        
                # 正则匹配 - 处理带有特殊字符的关键词
                try:
                    # 直接使用规则中的正则表达式
                    pattern = rule_keyword_lower
                    for keyword in keywords_lower:
                        if re.search(pattern, keyword):
                            score += 1 * priority
                            break
                except re.error:
                    # 如果正则表达式有问题，跳过
                    continue
            
            if score > 0:
                scores[problem_type] = score
        
        # 按得分降序排序
        sorted_matches = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_matches
    
    def get_mapping_rules(self) -> Dict[str, Dict[str, Any]]:
        """获取当前加载的映射规则
        
        Returns:
            映射规则字典
        """
        return self.mapping_rules.copy()
    
    def add_mapping_rule(self, problem_type: str, keywords: List[str], priority: int = 1) -> None:
        """添加新的映射规则
        
        Args:
            problem_type: 问题类型名称
            keywords: 关键词列表
            priority: 优先级，默认为1
        """
        self.mapping_rules[problem_type] = {
            'keywords': keywords,
            'priority': priority
        }
