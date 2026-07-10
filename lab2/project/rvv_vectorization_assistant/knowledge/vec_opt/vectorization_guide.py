"""
向量化优化指导生成器 - 一个文件搞定所有功能
"""
import re
from typing import Dict, List, Optional


class VectorizationGuide:
    """向量化优化指导生成器"""

    def __init__(self, prompt_manager, llm_manager):
        self.prompt_manager = prompt_manager
        self.llm_manager = llm_manager
        self.knowledge_data = self._load_knowledge()
        self.last_prompt: Optional[str] = None
    
    def _load_knowledge(self) -> Dict:
        """加载知识库"""
        try:
            with open("knowledge/vec_opt/data/data.md", 'r', encoding='utf-8') as f:
                content = f.read()
            
            knowledge = {}
            # 匹配：## 数字.数字 TYPE_ID（中文名）
            pattern = r'## \d+\.\d+ ([A-Z\-/]+)（([^）]+)）(.*?)(?=## \d+\.\d+|\Z)'
            matches = re.findall(pattern, content, re.DOTALL)
            
            for type_id, chinese_name, type_content in matches:
                # 提取各部分内容
                brief = re.search(r'### 简要定义\s*\n(.*?)(?=### |---|\Z)', type_content, re.DOTALL)
                usage = re.search(r'### 使用条件\s*\n(.*?)(?=### |---|\Z)', type_content, re.DOTALL)
                forbidden = re.search(r'### 禁用条件\s*\n(.*?)(?=### |---|\Z)', type_content, re.DOTALL)
                strategy = re.search(r'### 优化方案\s*\n(.*?)(?=### |---|\Z)', type_content, re.DOTALL)
                template = re.search(r'### 代码优化模板\s*\n(.*?)(?=---|\Z)', type_content, re.DOTALL)
                
                knowledge[type_id] = {
                    'chinese_name': chinese_name,
                    'brief_definition': brief.group(1).strip() if brief else '',
                    'usage_conditions': usage.group(1).strip() if usage else '',
                    'forbidden_conditions': forbidden.group(1).strip() if forbidden else '',
                    'optimization_strategy': strategy.group(1).strip() if strategy else '',
                    'code_template': template.group(1).strip() if template else ''
                }
            
            return knowledge
        except Exception as e:
            print(f"加载知识库失败: {e}")
            return {}
    
    def _get_problem_types_list(self) -> str:
        """获取问题类型列表"""
        lines = []
        for i, (type_id, content) in enumerate(self.knowledge_data.items(), 1):
            lines.append(f"{i}. {type_id}: {content['brief_definition']}")
        return "\n".join(lines)
    
    def _classify_problem(self, function_code: str, failure_info: str) -> tuple:
        """分类问题类型"""
        # 使用 prompt_manager 获取并格式化模板
        from prompts.models import PromptCategory
        problem_types_list = self._get_problem_types_list()
        prompt = self.prompt_manager.get_prompt(
            PromptCategory.KNOWLEDGE,
            "vectorization_top2_classifier",
            function_code=function_code,
            failure_info=failure_info,
            problem_types_list=problem_types_list
        )
        # 保存prompt，供测试脚本写入结果文件
        self.last_prompt = prompt

        # 确保prompt是字符串
        if not isinstance(prompt, str):
            print(f"[WARN] prompt类型: {type(prompt)}, 值: {prompt}")
            prompt = str(prompt) if prompt is not None else ""

        # 调用LLM
        response = self.llm_manager.generate(prompt).content

        # 确保response是字符串
        if not isinstance(response, str):
            response = str(response) if response is not None else ""

        # 解析结果
        match = re.search(r"最匹配类型[：:][\[]?([A-Z\-/]+)[\]]?.*?备选类型[：:][\[]?([A-Z\-/]+)[\]]?", response)
        if match:
            primary = match.group(1).strip()
            secondary = match.group(2).strip()
            return primary, secondary, response

        return None, None, response
    
    def generate_guidance(self, function_code: str, failure_info: str, language_type: str = 'c') -> str:
        """生成完整的优化指导

        Args:
            function_code: 函数代码
            failure_info: 失败信息
            language_type: 语言类型 ('c' 或 'cpp')
        """
        # 检查消融模式：A2模式不使用知识库，返回简单的默认指导
        try:
            from knowledge.ablation_utils import (
                should_use_knowledge_base,
                get_simple_guidance,
            )
        except ImportError:
            should_use_kb = True
        else:
            should_use_kb = should_use_knowledge_base()

        if not should_use_kb:
            return get_simple_guidance()

        # 1. 分类
        primary_type, secondary_type, analysis = self._classify_problem(function_code, failure_info)

        if not primary_type or primary_type not in self.knowledge_data:
            return "❌ 无法识别问题类型，建议保持标量实现"
        
        # 2. 获取知识内容
        primary_content = self.knowledge_data[primary_type]
        
        # 3. 生成指导
        guidance = f"""# 🎯 向量化优化指导

## 📊 分析结果
{analysis}

---

## 🚨 识别的问题类型：{primary_type}（{primary_content['chinese_name']}）

### 📝 问题定义
{primary_content['brief_definition']}

### ✅ 使用条件
{primary_content['usage_conditions']}

### ❌ 禁用条件
{primary_content['forbidden_conditions']}

### 🔧 优化方案
{primary_content['optimization_strategy']}

### 💻 代码模板
{primary_content['code_template']}
"""
        
        # 4. 添加备选类型
        if secondary_type and secondary_type in self.knowledge_data:
            secondary_content = self.knowledge_data[secondary_type]
            guidance += f"""
---

## 🔄 备选类型：{secondary_type}（{secondary_content['chinese_name']}）
{secondary_content['brief_definition']}
"""
        
        return guidance


def create_vectorization_guide(config_manager):
    """创建向量化指导生成器"""
    from prompts.prompt_manager import PromptManager
    from llm import LLMManager
    
    prompt_manager = PromptManager(config_manager)
    llm_manager = LLMManager(config_manager)
    
    return VectorizationGuide(prompt_manager, llm_manager)
