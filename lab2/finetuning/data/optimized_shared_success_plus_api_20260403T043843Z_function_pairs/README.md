# optimized_shared_success_plus_api_20260403T043843Z 函数配对展示

本目录由 `../export_optimized_function_pairs.py` 从
`../dataset/optimized_shared_success_plus_api_20260403T043843Z/dataset.jsonl` 生成。

用途：按“一对函数一个 `.c` 文件”的形式展示训练数据中的标量函数和对应 RVV 优化函数，便于人工阅读、抽查和汇报材料引用。

导出规则：

- 仅导出 `task_type == "rewrite"` 的函数改写样本。
- 每个 `.c` 文件包含数据来源注释、原始标量函数和 RVV 优化函数。
- 标量函数放在 `#if 0 ... #endif` 中，保持原签名和原文，避免与 RVV 函数同名导致重复定义。
- RVV 优化函数为数据集 `response` 中的函数级代码。
- `manifest.csv` 记录文件名、record id、sample_id、split、source、source_origin 等回溯字段。

统计：

- 输入记录总数：8375
- 导出的 rewrite 函数对：7336
- 跳过的 API 符号/原型辅助样本：1039
- split 分布：{'test': 112, 'train': 6601, 'val': 623}
- source 分布：{'canonical_rewrite': 3, 'project_codenet_fp16_reverse_last300_seed_dir': 281, 'selected_pair': 2, 'teacher_rewrite': 7050}
