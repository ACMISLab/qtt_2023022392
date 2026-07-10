"""
向量化失败信息关键词提取器模块

该模块负责从clang或gcc编译器输出的向量化失败信息中提取关键词，
支持不同编译器的消息格式识别和噪声信息过滤。
"""

import re
from typing import List
from dataclasses import dataclass


@dataclass
class ExtractionResult:
    """关键词提取结果"""
    keywords: List[str]
    compiler_type: str
    cleaned_message: str


class KeywordExtractor:
    """关键词提取器类"""
    
    # 关键词提取规则，覆盖11种问题类型
    KEYWORD_PATTERNS = {
        # 数据类型相关
        "data_type": [
            r"unsupported\s+.*?type|unsupported.*?data.*?type|unsupported",
            r"mixed\s+precision|mixed.*?precision", 
            r"complex\s+number|complex.*?number",
            r"long\s+double|long.*?double",
            r"integer\s+division|integer.*?division",
            r"transcendental",
            r"different\s+types",
            r"Cannot\s+SLP\s+vectorize\s+list",
            r"unsupported\s+data-type",
            r"unsupported\s+use\s+in\s+stmt",
            r"type\s+cast"
        ],
        # 依赖相关
        "dependency": [
            r"data\s+dependenc|data.*?dependenc",
            r"carried\s+dependenc|carried.*?dependenc", 
            r"read\s+after\s+write|read.*?after.*?write",
            r"write\s+after\s+read|write.*?after.*?read",
            r"backward\s+dependenc|backward.*?dependenc",
            r"recurrence",
            r"unsafe\s+dependent|dependent\s+memory",
            r"possible\s+dependence\s+between\s+data-refs",
            r"dependence\s+between\s+data-refs",
            r"dependence\s+present",
            r"vectorization-unsafe",
            r"failed\s+explicitly\s+specified\s+loop\s+vectorization",
            r"not\s+enough\s+data-refs\s+in\s+basic\s+block"
        ],
        # 分支相关
        "branch": [
            r"control\s+flow|control.*?flow",
            r"conditional",
            r"switch\s+statement|switch.*?statement",
            r"early\s+exit|early.*?exit",
            r"break",
            r"continue", 
            r"unpredictable\s+branch|unpredictable.*?branch",
            r"loop\s+control\s+flow\s+is\s+not\s+understood",
            r"LoopContainsSwitch",
            r"complex\s+control\s+flow",
            r"exit\s+condition"
        ],
        # 访存相关
        "memory": [
            r"indirect\s+access|indirect.*?access",
            r"gather",
            r"scatter",
            r"non[\-\s]contiguous",
            r"complex\s+access|complex.*?access",
            r"stride",
            r"non[\-\s]unit[\-\s]stride",
            r"complicated\s+access\s+pattern",
            r"multiple\s+types",
            r"indirect\s+memory\s+lookup",
            r"reverse\s+data\s+access",
            r"unaligned\s+access"
        ],
        # 循环边界相关
        "loop_bound": [
            r"variable\s+bound|variable.*?bound",
            r"non[\-\s]constant[\-\s]bound",
            r"triangular",
            r"dynamic\s+bound|dynamic.*?bound",
            r"unknown\s+trip\s+count|unknown.*?trip.*?count",
            r"inner-loop\s+count\s+not\s+invariant",
            r"number\s+of\s+iterations\s+cannot\s+be\s+computed"
        ],
        # 嵌套循环相关
        "nested_loop": [
            r"nested\s+loop|nested.*?loop",
            r"multiple\s+statement|multiple.*?statement",
            r"complex\s+structure|complex.*?structure",
            r"interleaved\s+update|interleaved.*?update",
            r"cross\s+iteration|cross.*?iteration",
            r"multiple\s+nested\s+loops",
            r"loop\s+nest\s+containing\s+two\s+or\s+more\s+consecutive\s+inner\s+loops\s+cannot\s+be\s+vectorized"
        ],
        # 归约相关
        "reduction": [
            r"reduction",
            r"sum",
            r"max",
            r"min", 
            r"argmax",
            r"argmin",
            r"prefix\s+sum|prefix.*?sum",
            r"scan",
            r"accumulate"
        ],
        # 函数调用相关
        "function_call": [
            r"function\s+call|function.*?call",
            r"side\s+effect|side.*?effect",
            r"pure\s+function|pure.*?function",
            r"inline\s+fail|inline.*?fail",
            r"procedure\s+call|procedure.*?call",
            r"call\s+instruction\s+cannot\s+be\s+vectorized",
            r"CantVectorizeLibcall",
            r"loop\s+contains\s+a\s+call\s+that\s+cannot\s+be\s+vectorized",
            r"call\s+inside\s+loop",
            r"function\s+call\s+cannot\s+be\s+vectorized",
            r"clobbers\s+memory|statement\s+clobbers",
            r"external\s+call",
            r"unknown\s+function"
        ],
        # 收益相关
        "cost_benefit": [
            r"short\s+loop|short.*?loop",
            r"low\s+arithmetic\s+intensity|low.*?arithmetic.*?intensity",
            r"cost\s+model|cost.*?model",
            r"insufficient\s+benefit|insufficient.*?benefit",
            r"overhead",
            r"not\s+beneficial|not.*?beneficial",
            r"beneficial",
            r"cost\s+\d+\s+and\s+threshold",
            r"vectorization\s+was\s+impossible",
            r"vectorization\s+is\s+not\s+profitable",
            r"not\s+profitable",
            r"vectorization\s+is\s+not\s+beneficial",
            r"cost\s+is\s+too\s+high",
            r"not\s+enough\s+iterations",
            r"not\s+profitable\s+to\s+vectorize",
            r"impossible\s+with\s+available\s+vectorization\s+factors",
            r"SLP\s+vectorize\s+list"
        ],
        # 语句依赖相关
        "statement": [
            r"statement\s+reorder|statement.*?reorder",
            r"temporary\s+variable|temporary.*?variable",
            r"WAR\s+dependenc|WAR.*?dependenc",
            r"WAW\s+dependenc|WAW.*?dependenc",
            r"false\s+dependenc|false.*?dependenc"
        ],
        # 别名相关
        "alias": [
            r"alias|aliasing",
            r"pointer\s+overlap|pointer.*?overlap",
            r"runtime\s+check|runtime.*?check",
            r"memory\s+overlap|memory.*?overlap"
        ]
    }
    
    # 编译器特征模式
    COMPILER_PATTERNS = {
        "clang": [
            r"remark:",
            r"Cannot SLP vectorize",
            r"vectorization was impossible",
            r"List vectorization was possible",
            r"not beneficial with cost",
            r"slp-vectorizer",
            r"clang"
        ],
        "gcc": [
            r"missed:",
            r"couldn't vectorize loop",
            r"not vectorized:",
            r"note:.*missed optimization",
            r"gcc"
        ]
    }
    
    # 噪声信息模式
    NOISE_PATTERNS = [
        r"^\s*$",  # 空行
        r"^[\d\s\-\+\*\/\=]+$",  # 纯数字和符号
        r"^\s*[\(\)\[\]\{\}]+\s*$",  # 纯括号
        r"^\s*[,\.;:]+\s*$",  # 纯标点
        r"^\s*\d+:\d+:\s*$",  # 行号格式
        r"^\s*\^+\s*$",  # 指示符
        r"^\s*~+\s*$"   # 波浪线
    ]
    
    def __init__(self) -> None:
        """初始化关键词提取器"""
        self._compile_patterns()
    
    def _compile_patterns(self) -> None:
        """编译正则表达式模式以提高性能"""
        self.compiled_keyword_patterns = {}
        for category, patterns in self.KEYWORD_PATTERNS.items():
            self.compiled_keyword_patterns[category] = [
                re.compile(pattern, re.IGNORECASE) for pattern in patterns
            ]
        
        self.compiled_compiler_patterns = {}
        for compiler, patterns in self.COMPILER_PATTERNS.items():
            self.compiled_compiler_patterns[compiler] = [
                re.compile(pattern, re.IGNORECASE) for pattern in patterns
            ]
        
        self.compiled_noise_patterns = [
            re.compile(pattern, re.IGNORECASE) for pattern in self.NOISE_PATTERNS
        ]
    
    def extract_keywords(self, failure_message: str) -> List[str]:
        """
        从失败信息中提取关键词
        
        Args:
            failure_message: 编译器失败信息
            
        Returns:
            提取到的关键词列表
        """
        if not failure_message or not failure_message.strip():
            return []
        
        # 清理消息
        cleaned_msg = self.clean_message(failure_message)
        if not cleaned_msg:
            return []
        
        keywords = set()
        
        # 遍历所有关键词模式进行匹配
        for category, patterns in self.compiled_keyword_patterns.items():
            for pattern in patterns:
                # 使用search而不是findall来查找匹配
                match = pattern.search(cleaned_msg)
                if match:
                    # 获取匹配的文本
                    matched_text = match.group(0)
                    # 清理匹配的文本
                    keyword = re.sub(r'[\-\s]+', ' ', matched_text.strip())
                    keyword = re.sub(r'\s+', ' ', keyword)
                    if keyword:
                        keywords.add(keyword.lower())
        
        return list(keywords)
    
    def clean_message(self, message: str) -> str:
        """
        清理消息，过滤噪声信息
        
        Args:
            message: 原始消息
            
        Returns:
            清理后的消息
        """
        if not message:
            return ""
        
        lines = message.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            
            # 跳过空行
            if not line:
                continue
            
            # 检查是否为噪声信息
            is_noise = False
            for noise_pattern in self.compiled_noise_patterns:
                if noise_pattern.match(line):
                    is_noise = True
                    break
            
            if not is_noise:
                cleaned_lines.append(line)
        
        # 合并清理后的行
        cleaned_message = ' '.join(cleaned_lines)
        
        # 移除多余的空格
        cleaned_message = re.sub(r'\s+', ' ', cleaned_message)
        
        return cleaned_message.strip()
    
    def detect_compiler_type(self, message: str) -> str:
        """
        检测编译器类型
        
        Args:
            message: 编译器消息
            
        Returns:
            编译器类型 ('clang', 'gcc', 'unknown')
        """
        if not message:
            return "unknown"
        
        message_lower = message.lower()
        
        # 检查clang特征
        for pattern in self.compiled_compiler_patterns["clang"]:
            if pattern.search(message_lower):
                return "clang"
        
        # 检查gcc特征
        for pattern in self.compiled_compiler_patterns["gcc"]:
            if pattern.search(message_lower):
                return "gcc"
        
        return "unknown"
    
    def extract_with_details(self, failure_message: str) -> ExtractionResult:
        """
        提取关键词并返回详细结果
        
        Args:
            failure_message: 编译器失败信息
            
        Returns:
            包含关键词、编译器类型和清理后消息的结果
        """
        compiler_type = self.detect_compiler_type(failure_message)
        cleaned_message = self.clean_message(failure_message)
        keywords = self.extract_keywords(failure_message)
        
        return ExtractionResult(
            keywords=keywords,
            compiler_type=compiler_type,
            cleaned_message=cleaned_message
        )
