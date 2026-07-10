"""
Knowledge模块 - 向量化知识库

提供向量化失败分析和解决方案的知识库支持。
"""

from .vec_opt import VectorizationFailureAnalyzer
from .rvv_intrinsics import RVVIntrinsicsKnowledge, get_rvv_knowledge

__all__ = [
    'VectorizationFailureAnalyzer',
    'RVVIntrinsicsKnowledge',
    'get_rvv_knowledge',
]
