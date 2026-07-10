# Lab2 现场演示 Demo

本目录用于现场演示的小样本实验，覆盖当前阶段要展示的两块主要内容：

- RVV-Coder 微调效果：独立 `.c` case，单次 prompt，对比 `Qwen2.5-Coder-7B-Instruct` 与 `RVV-Coder`。
- Lab2 主实验方法：复用 lab2 已有脚本，跑 `s3113` 与 `HalfvecL2SquaredDistanceDefault` 两个代表函数。

## 目录

| 路径                              | 作用                                                                 |
| --------------------------------- | -------------------------------------------------------------------- |
| `model_registry.json`           | 模型注册表，只保存模型名、base_url、api_format、环境变量名           |
| `finetune_cases/`               | 三个 standalone C case，均含 `main`、reference、target、计时和校验 |
| `scripts/run_finetune_demo.py`  | 调用 RVVCode模型，生成 RVV 代码，并在 Milk-V 上编译运行              |
| `scripts/run_lab2_demo.py`      | 封装 lab2 Exp1/Exp3 小样本运行                                       |
| `scripts/render_demo_report.py` | 汇总 prompt、命令、结果为 `demo/results/现场演示汇总.md`           |
| `results/`                      | 运行输出、prompt、response、候选 C 文件、日志、CSV 和 Markdown       |

## 环境变量

`demo/.env` 保存LLM key：

```text
DASHSCOPE_API_KEY=...
RVVCODER_API_KEY=...
```

模型名、`base_url`、`api_format`、采样参数和超时参数统一放在 `demo/model_registry.json`，不再复制到 `.env`。脚本启动时会自动读取 `demo/.env`。

Milk-V 远程配置：

```powershell
$env:MILKV_HOST="root@172.19.101.29"
$env:MILKV_SSH_KEY="C:/Users/30747/.ssh/id_rsa_milkv"
```

## 运行命令

1. RVV-Coder 微调效果

   ```
   python demo\scripts\run_finetune_demo.py --case masked_affine_sum,stencil3_energy,weighted_l2_clip --models base7b,rvv_coder
   ```
2. Lab2 主实验方法，跑 `s3113` 与 `HalfvecL2SquaredDistanceDefault` 两个代表函数，并生成结果

```
python demo\scripts\run_lab2_demo.py
```

生成的汇总报告：

```text
demo/results/现场演示汇总.md
```
