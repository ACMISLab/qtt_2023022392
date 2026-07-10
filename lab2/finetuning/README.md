# RVV-Coder 模型微调文件说明

本目录保存 RVV-Coder SFT 微调相关的最小化文件、使用的数据和训练结果。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `data/dataset/optimized_shared_success_plus_api_20260403T043843Z` | 本次微调实际使用的训练、验证、测试数据 |
| `repro/configs/train_plus_api_20260403_fullrepro.json` | 微调配置 |
| `repro/scripts/run_train.sh` | 微调启动脚本 |
| `repro/rvv_sft` | 微调脚本依赖的 Python 包 |
| `repro/env` | 训练环境依赖说明 |
| `models/rvv_sft_plus_api_20260403_fullrepro` | 模型训练结果、checkpoint、adapter、日志和指标 |

## 如何训练

进入 `lab2/finetuning/repro` 后执行：

```bash
export QWEN_MODEL_PATH=/path/to/Qwen2.5-Coder-7B-Instruct
bash scripts/run_train.sh
```

训练脚本默认使用：

```text
配置文件: configs/train_plus_api_20260403_fullrepro.json
训练数据: ../data/dataset/optimized_shared_success_plus_api_20260403T043843Z
输出目录: ../models
运行名称: rvv_sft_plus_api_20260403_fullrepro
```

主要训练设置：

```text
基础模型: Qwen2.5-Coder-7B-Instruct
LoRA r / alpha / dropout: 64 / 128 / 0.05
LoRA 目标模块: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
最大序列长度: 6144
全局 batch size: 32
学习率: 1e-4
计划训练 epoch: 4
```

## 最佳 Checkpoint

训练日志记录的最佳 checkpoint 为：

```text
models/rvv_sft_plus_api_20260403_fullrepro/checkpoints/checkpoint-450
```

对应记录：

```text
best global step: 450
best metric: 0.10512205958366394
final global step: 600
final train loss: 0.10197540452082952
```
