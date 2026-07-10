"""LLM响应处理器"""

import re
import json
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

from .models import LLMResponse
from shared.exceptions import ProcessingError


@dataclass
class CodeQuality:
    """代码质量评估结果"""
    score: float  # 0-100分
    has_includes: bool
    has_functions: bool
    has_rvv_intrinsics: bool
    has_comments: bool
    line_count: int
    issues: List[str]
    suggestions: List[str]


class ResponseProcessor:
    """LLM响应处理器"""
    
    def __init__(self):
        """初始化处理器"""
        # RVV内置函数模式（RVV 1.0标准，必须有__riscv_前缀）
        self.rvv_patterns = [
            r'__riscv_vle\d+_v',      # 向量加载
            r'__riscv_vse\d+_v',      # 向量存储
            r'__riscv_vfadd_vv',      # 向量浮点加法
            r'__riscv_vfmul_vv',      # 向量浮点乘法
            r'__riscv_vfsub_vv',      # 向量浮点减法
            r'__riscv_vfredsum_vs',   # 向量归约求和
            r'__riscv_vsetvl',        # 设置向量长度
            r'__riscv_vmv_v_v',       # 向量移动
            r'__riscv_vf\w+_v[vfs]',  # 向量浮点运算
            r'__riscv_v\w+_mask',     # 掩码操作
            r'__riscv_v\w+',          # 其他RVV函数
        ]
        
        # C代码特征模式
        self.c_patterns = {
            'includes': r'#include\s*<[^>]+>',
            'functions': r'(void|int|float|double|static)\s+\w+\s*\([^)]*\)\s*\{',
            'for_loops': r'for\s*\([^)]*\)\s*\{',
            'variables': r'(int|float|double|size_t|uint\d+_t)\s+\w+',
            'comments': r'//.*?$|/\*.*?\*/',
            'rvv_types': r'(vfloat\d+m\d+_t|vuint\d+m\d+_t|vint\d+m\d+_t|size_t)',
        }
    
    def process_response(self, response: LLMResponse) -> LLMResponse:
        """处理响应"""
        if not response.success:
            return response
        
        try:
            # 提取和清理代码
            code = self._extract_and_clean_code(response.content)
            if code:
                # 更新响应中的代码
                response.content = self._reconstruct_content(response.content, code)
            
            # 验证代码质量
            quality = self._assess_code_quality(code or response.content)
            
            # 添加质量评估到响应中
            if not hasattr(response, 'metadata'):
                response.metadata = {}
            response.metadata['code_quality'] = quality
            
            return response
            
        except Exception as e:
            raise ProcessingError(f"响应处理失败: {str(e)}", "response_processing", response.content)
    
    def _extract_and_clean_code(self, content: str) -> Optional[str]:
        """提取并清理代码"""
        # 提取代码块
        code_blocks = re.findall(r'```(?:c|cpp|C)\s*\n(.*?)\n```', content, re.DOTALL)
        
        if code_blocks:
            # 选择最长的代码块
            code = max(code_blocks, key=len)
        else:
            # 尝试识别内联代码
            code = self._extract_inline_code(content)
        
        if not code:
            return None
        
        # 清理代码
        return self._clean_code(code)
    
    def _extract_inline_code(self, content: str) -> Optional[str]:
        """提取内联代码（没有代码块标记的情况）"""
        lines = content.split('\n')
        code_lines = []
        in_code_section = False
        
        for line in lines:
            stripped = line.strip()
            
            # 检测代码开始的标志
            if not in_code_section:
                if any(pattern in stripped for pattern in ['#include', 'void ', 'int main', 'float ', 'double ']):
                    in_code_section = True
                    code_lines.append(line)
                    continue
            
            # 在代码部分内
            if in_code_section:
                # 如果遇到明显的非代码行，结束代码提取
                if stripped and not any(char in stripped for char in ['{', '}', ';', '(', ')', '#', '//']):
                    if not re.search(r'[a-zA-Z_]\w*\s*[=\+\-\*\/]', stripped):
                        break
                
                code_lines.append(line)
        
        if code_lines and len(code_lines) > 2:  # 至少要有几行代码
            return '\n'.join(code_lines)
        
        return None
    
    def _clean_code(self, code: str) -> str:
        """清理代码"""
        lines = code.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # 移除行尾空格
            line = line.rstrip()
            
            # 跳过空行（开头和结尾的）
            if not line and (not cleaned_lines or not any(cleaned_lines[-5:])):
                continue
            
            # 修复常见的缩进问题
            if line.startswith('    '):
                pass  # 保持4空格缩进
            elif line.startswith('\t'):
                line = line.replace('\t', '    ')  # 制表符转换为4个空格
            
            cleaned_lines.append(line)
        
        # 移除结尾的空行
        while cleaned_lines and not cleaned_lines[-1]:
            cleaned_lines.pop()
        
        return '\n'.join(cleaned_lines)
    
    def _reconstruct_content(self, original_content: str, cleaned_code: str) -> str:
        """重构内容，用清理后的代码替换原代码"""
        # 查找代码块
        code_block_pattern = r'```(?:c|cpp|C)\s*\n.*?\n```'
        
        if re.search(code_block_pattern, original_content, re.DOTALL):
            # 替换代码块
            new_code_block = f'```c\n{cleaned_code}\n```'
            return re.sub(code_block_pattern, new_code_block, original_content, flags=re.DOTALL)
        else:
            # 如果没有代码块，添加代码块
            return f"{original_content}\n\n```c\n{cleaned_code}\n```"
    
    def _assess_code_quality(self, code: str) -> CodeQuality:
        """评估代码质量"""
        if not code:
            return CodeQuality(
                score=0.0,
                has_includes=False,
                has_functions=False,
                has_rvv_intrinsics=False,
                has_comments=False,
                line_count=0,
                issues=["没有找到代码"],
                suggestions=["请确保LLM生成了有效的C代码"]
            )
        
        lines = [line.strip() for line in code.split('\n') if line.strip()]
        line_count = len(lines)
        
        # 检查各种特征
        has_includes = bool(re.search(self.c_patterns['includes'], code))
        has_functions = bool(re.search(self.c_patterns['functions'], code))
        has_comments = bool(re.search(self.c_patterns['comments'], code, re.MULTILINE))
        
        # 检查RVV内置函数
        has_rvv_intrinsics = any(re.search(pattern, code) for pattern in self.rvv_patterns)
        
        # 评分系统
        score = 0.0
        issues = []
        suggestions = []
        
        # 基础结构评分（60分）
        if has_includes:
            score += 15
        else:
            issues.append("缺少必要的头文件包含")
            suggestions.append("添加 #include <riscv_vector.h> 等必要头文件")
        
        if has_functions:
            score += 25
        else:
            issues.append("没有找到函数定义")
            suggestions.append("确保包含完整的函数实现")
        
        if line_count >= 10:
            score += 20
        elif line_count >= 5:
            score += 10
        else:
            issues.append("代码太短，可能不完整")
            suggestions.append("生成更完整的实现代码")
        
        # RVV优化评分（30分）
        if has_rvv_intrinsics:
            score += 30
            # 检查RVV使用的深度
            rvv_count = sum(1 for pattern in self.rvv_patterns if re.search(pattern, code))
            if rvv_count >= 3:
                score += 10  # 奖励分
        else:
            issues.append("没有使用RVV内置函数")
            suggestions.append("使用RVV内置函数进行向量化优化")
        
        # 代码质量评分（10分）
        if has_comments:
            score += 5
        else:
            suggestions.append("添加注释提高代码可读性")
        
        # 检查常见问题
        if 'malloc' in code and 'free' not in code:
            issues.append("可能存在内存泄漏")
            suggestions.append("确保每个malloc都有对应的free")
        
        if 'for(' in code or 'for (' in code:
            if not has_rvv_intrinsics:
                issues.append("存在循环但未使用向量化")
                suggestions.append("考虑使用RVV内置函数替换循环")
        
        # 检查RVV类型使用
        if re.search(self.c_patterns['rvv_types'], code):
            score += 5  # 奖励使用正确的RVV类型
        
        # 确保分数在0-100范围内
        score = max(0.0, min(100.0, score))
        
        return CodeQuality(
            score=score,
            has_includes=has_includes,
            has_functions=has_functions,
            has_rvv_intrinsics=has_rvv_intrinsics,
            has_comments=has_comments,
            line_count=line_count,
            issues=issues,
            suggestions=suggestions
        )
    
    def extract_function_signature(self, code: str) -> Optional[Dict[str, Any]]:
        """提取函数签名信息"""
        if not code:
            return None
        
        # 匹配函数定义
        function_pattern = r'(static\s+)?(void|int|float|double|[a-zA-Z_]\w*)\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)\s*\{'
        match = re.search(function_pattern, code)
        
        if not match:
            return None
        
        static_qualifier = match.group(1) is not None
        return_type = match.group(2)
        function_name = match.group(3)
        params_str = match.group(4).strip()
        
        # 解析参数
        parameters = []
        if params_str and params_str != 'void':
            param_parts = [p.strip() for p in params_str.split(',')]
            for param in param_parts:
                param = param.strip()
                if param:
                    # 简单的参数解析
                    parts = param.split()
                    if len(parts) >= 2:
                        param_type = ' '.join(parts[:-1])
                        param_name = parts[-1]
                        parameters.append({
                            'type': param_type,
                            'name': param_name
                        })
        
        return {
            'is_static': static_qualifier,
            'return_type': return_type,
            'name': function_name,
            'parameters': parameters,
            'parameter_count': len(parameters)
        }