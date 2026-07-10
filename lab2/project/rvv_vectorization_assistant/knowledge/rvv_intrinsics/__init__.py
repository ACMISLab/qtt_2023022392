"""
RVV Intrinsics 知识库模块

提供 RISC-V Vector Extension intrinsics 的查询功能。
数据来源：rvv.json (15000+ intrinsics)
"""

import json
import re
import logging
import difflib
from pathlib import Path
from typing import List, Dict, Any, Optional


class RVVIntrinsicsKnowledge:
    """RVV Intrinsics 知识库类"""

    def __init__(self, silent: bool = False):
        """
        初始化 RVV Intrinsics 知识库

        Args:
            silent: 是否静默初始化（不打印加载信息）
        """
        self.logger = logging.getLogger(__name__)
        self.silent = silent
        self.intrinsics: List[Dict[str, Any]] = []
        self.categories: Dict[str, List[Dict[str, Any]]] = {}
        self.name_index: Dict[str, Dict[str, Any]] = {}
        self._vectorization_cache: Dict[tuple[str, tuple[str, ...]], Dict[str, List[Dict[str, Any]]]] = {}

        # 数据文件路径
        self.module_dir = Path(__file__).parent
        self.data_file = self.module_dir / "data" / "rvv.json"

        # 加载数据
        self._load_data()

    def _print(self, message: str):
        """根据 silent 模式决定是否打印信息"""
        if not self.silent:
            print(message)

    def _load_data(self):
        """加载 RVV intrinsics 数据"""
        if not self.data_file.exists():
            self._print(f"[WARN] RVV intrinsics 数据文件不存在: {self.data_file}")
            return

        try:
            # 尝试不同编码
            for encoding in ['utf-8-sig', 'utf-8', 'utf-16']:
                try:
                    with open(self.data_file, 'r', encoding=encoding) as f:
                        self.intrinsics = json.load(f)
                    break
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue

            if not self.intrinsics:
                self._print(f"[WARN] 无法解析 RVV intrinsics 数据文件")
                return

            # 构建索引
            self._build_indices()

            self._print(f"[OK] RVV intrinsics 知识库已加载: {len(self.intrinsics)} 条记录")

        except Exception as e:
            self._print(f"[WARN] 加载 RVV intrinsics 数据失败: {e}")

    def _build_indices(self):
        """构建查询索引"""
        for item in self.intrinsics:
            # 提取函数名
            intrinsic = item.get('intrinsic', '')
            match = re.search(r'(__riscv_\w+)', intrinsic)
            if match:
                func_name = match.group(1)
                self.name_index[func_name] = item

            # 按类别索引
            categories = item.get('category', [])
            for cat in categories:
                if cat not in self.categories:
                    self.categories[cat] = []
                self.categories[cat].append(item)

    def search_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """
        按函数名查询 intrinsic

        Args:
            name: intrinsic 函数名（如 __riscv_vle32_v_f32m1）

        Returns:
            匹配的 intrinsic 信息，未找到返回 None
        """
        # 精确匹配
        if name in self.name_index:
            return self.name_index[name]

        # 模糊匹配
        name_lower = name.lower()
        for func_name, item in self.name_index.items():
            if name_lower in func_name.lower():
                return item

        return None

    def get_prototype(self, name: str) -> Optional[str]:
        """
        Return the full C prototype string for an intrinsic, if present in the DB.

        Example value (from rvv.json):
          "vfloat32m1_t __riscv_vfadd_vv_f32m1(vfloat32m1_t a, vfloat32m1_t b, size_t vl)"
        """
        item = self.name_index.get((name or "").strip())
        if not item:
            return None
        proto = (item.get("intrinsic") or "").strip()
        return proto or None

    def format_intrinsic_signatures(self, names: List[str], max_items: int = 80) -> str:
        """
        Format a list of intrinsic prototypes as prompt-ready text.
        Unknown names are skipped.
        """
        def _normalize_prompt_prototype(proto: str) -> str:
            return (
                (proto or "")
                .replace("float32_t", "float")
                .replace("float64_t", "double")
                .replace("float16_t", "_Float16")
            )

        out: List[str] = []
        seen = set()
        for n in names or []:
            nn = (n or "").strip()
            if not nn or nn in seen:
                continue
            seen.add(nn)
            proto = self.get_prototype(nn)
            if proto:
                out.append(f"- {_normalize_prompt_prototype(proto)}")
            if len(out) >= int(max_items):
                break
        return "\n".join(out).strip()

    def closest_allowed_intrinsics(
        self,
        name: str,
        allowed_symbols: List[str],
        n: int = 5,
    ) -> List[str]:
        """
        Suggest closest intrinsic names from the allowed toolchain symbol set.
        """
        target = (name or "").strip()
        if not target:
            return []
        allowed = [s for s in (allowed_symbols or []) if s in self.name_index]
        if not allowed:
            return []
        return difflib.get_close_matches(target, allowed, n=int(n), cutoff=0.6)

    def build_minimal_allowed_signatures(
        self,
        *,
        data_type: str,
        allowed_symbols: Optional[List[str]] = None,
        max_items: int = 120,
    ) -> str:
        """
        Build a compact, high-utility signature block filtered by data type.
        This is meant for the *first* optimization prompt (on-demand injection).
        """
        allowed_set = set(allowed_symbols or [])
        grouped = self.get_intrinsics_for_vectorization(
            data_type=data_type,
            operations=["setvl", "load", "store", "add", "sub", "mul", "reduce"],
        )
        names: List[str] = []
        for op in ["setvl", "load", "store", "add", "sub", "mul", "reduce"]:
            for item in grouped.get(op, []) or []:
                intrinsic = (item.get("intrinsic") or "").strip()
                m = re.search(r"(__riscv_[A-Za-z0-9_]+)", intrinsic)
                if not m:
                    continue
                nm = m.group(1)
                if allowed_set and nm not in allowed_set:
                    continue
                names.append(nm)
                if len(names) >= int(max_items):
                    break
            if len(names) >= int(max_items):
                break
        return self.format_intrinsic_signatures(names, max_items=max_items)

    def search_by_category(self, category: str) -> List[Dict[str, Any]]:
        """
        按类别查询 intrinsics

        Args:
            category: 类别名称（如 "Memory|Load", "Arithmetic|Add"）

        Returns:
            匹配的 intrinsics 列表
        """
        # 精确匹配
        if category in self.categories:
            return self.categories[category]

        # 模糊匹配
        results = []
        category_lower = category.lower()
        for cat, items in self.categories.items():
            if category_lower in cat.lower():
                results.extend(items)

        return results

    def search_by_operation(self, operation: str) -> List[Dict[str, Any]]:
        """
        按操作类型查询 intrinsics

        Args:
            operation: 操作类型关键词（如 "load", "store", "add", "mul", "reduce"）

        Returns:
            匹配的 intrinsics 列表
        """
        results = []
        operation_lower = operation.lower()

        for item in self.intrinsics:
            intrinsic = item.get('intrinsic', '').lower()
            description = item.get('description', '').lower()
            categories = [c.lower() for c in item.get('category', [])]

            # 检查是否匹配
            if (operation_lower in intrinsic or
                operation_lower in description or
                any(operation_lower in cat for cat in categories)):
                results.append(item)

        return results[:50]  # 限制返回数量

    def get_intrinsics_for_vectorization(
        self,
        data_type: str = "float32",
        operations: Optional[List[str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        获取向量化所需的 intrinsics

        Args:
            data_type: 数据类型（float16, float32, float64, int32, int64 等）
            operations: 需要的操作列表（load, store, add, sub, mul, reduce 等）

        Returns:
            按操作类型分组的 intrinsics 字典
        """
        if operations is None:
            operations = ['load', 'store', 'add', 'sub', 'mul', 'reduce', 'setvl']

        cache_key = (data_type, tuple(operations))
        cached = self._vectorization_cache.get(cache_key)
        if cached is not None:
            return {op: items[:] for op, items in cached.items()}

        # 数据类型映射
        type_patterns = {
            'float16': ['f16', 'float16'],
            'float32': ['f32', 'float32'],
            'float64': ['f64', 'float64'],
            'int8': ['i8', 'int8'],
            'int16': ['i16', 'int16'],
            'int32': ['i32', 'int32'],
            'int64': ['i64', 'int64'],
            'uint8': ['u8', 'uint8'],
            'uint16': ['u16', 'uint16'],
            'uint32': ['u32', 'uint32'],
            'uint64': ['u64', 'uint64'],
        }

        type_pattern = type_patterns.get(data_type, [data_type])

        results = {}
        for op in operations:
            op_results = []
            for item in self.intrinsics:
                intrinsic = item.get('intrinsic', '')
                categories = item.get('category', [])

                # 检查数据类型
                type_match = any(tp in intrinsic.lower() for tp in type_pattern)
                if not type_match:
                    continue

                # 检查操作类型
                op_match = False
                op_lower = op.lower()

                if op_lower == 'load':
                    op_match = any('Load' in cat for cat in categories) or 'vle' in intrinsic
                elif op_lower == 'store':
                    op_match = any('Store' in cat for cat in categories) or 'vse' in intrinsic
                elif op_lower == 'add':
                    op_match = 'vadd' in intrinsic or 'vfadd' in intrinsic
                elif op_lower == 'sub':
                    op_match = 'vsub' in intrinsic or 'vfsub' in intrinsic
                elif op_lower == 'mul':
                    op_match = 'vmul' in intrinsic or 'vfmul' in intrinsic
                elif op_lower == 'reduce':
                    op_match = any('Reduce' in cat for cat in categories) or 'vredu' in intrinsic or 'vfred' in intrinsic
                elif op_lower == 'setvl':
                    op_match = 'vsetvl' in intrinsic
                else:
                    op_match = op_lower in intrinsic.lower()

                if op_match:
                    op_results.append(item)

            # 限制每个操作的结果数量
            results[op] = op_results[:10]

        self._vectorization_cache[cache_key] = results
        return {op: items[:] for op, items in results.items()}

    def format_intrinsic_info(self, item: Dict[str, Any]) -> str:
        """
        格式化 intrinsic 信息为可读字符串

        Args:
            item: intrinsic 数据项

        Returns:
            格式化的字符串
        """
        lines = []
        lines.append(f"函数: {item.get('intrinsic', 'N/A')}")
        lines.append(f"类别: {', '.join(item.get('category', []))}")

        instruction = item.get('instruction', '')
        if instruction:
            lines.append(f"指令: {instruction[:100]}...")

        return '\n'.join(lines)

    def get_optimization_hints(self, data_type: str = "float32") -> str:
        """
        获取向量化优化提示

        Args:
            data_type: 数据类型

        Returns:
            优化提示字符串
        """
        intrinsics = self.get_intrinsics_for_vectorization(data_type)

        hints = []
        hints.append(f"## RVV Intrinsics 参考 ({data_type})")
        hints.append("")

        for op, items in intrinsics.items():
            if items:
                hints.append(f"### {op.capitalize()}")
                for item in items[:3]:  # 每个操作最多显示3个
                    func_match = re.search(r'(__riscv_\w+)', item.get('intrinsic', ''))
                    if func_match:
                        hints.append(f"- `{func_match.group(1)}`")
                hints.append("")

        return '\n'.join(hints)

    def get_categories(self) -> List[str]:
        """获取所有类别列表"""
        return sorted(self.categories.keys())

    def get_stats(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        return {
            'total_intrinsics': len(self.intrinsics),
            'total_categories': len(self.categories),
            'indexed_functions': len(self.name_index),
            'data_file': str(self.data_file),
            'loaded': len(self.intrinsics) > 0
        }


# 模块级别的便捷函数
_knowledge_instance: Optional[RVVIntrinsicsKnowledge] = None


def get_rvv_knowledge(silent: bool = True) -> RVVIntrinsicsKnowledge:
    """
    获取 RVV 知识库单例实例

    Args:
        silent: 是否静默初始化

    Returns:
        RVVIntrinsicsKnowledge 实例
    """
    global _knowledge_instance
    if _knowledge_instance is None:
        _knowledge_instance = RVVIntrinsicsKnowledge(silent=silent)
    return _knowledge_instance


__all__ = [
    'RVVIntrinsicsKnowledge',
    'get_rvv_knowledge'
]
