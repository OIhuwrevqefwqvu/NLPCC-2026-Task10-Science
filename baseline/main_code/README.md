# Track 1 主要代码包

> 从 `baseline/` 自动导出，供实验报告引用与代码审阅  
> 生成时间：2026-07-07 09:46 UTC  
> 复现：`python scripts/build_main_code_pack.py`

## 目录结构

```
main_code/
├── run.py                 # 主入口 CLI（推理 + 评估）
├── src/                   # 核心推理管线
│   ├── data_loader.py     # JSONL 加载
│   ├── evidence_builder.py# 证据展平
│   ├── infer.py           # 检索 + 分类 + 写预测
│   ├── llm.py             # DeepSeek API
│   ├── prompt.py          # Flat prompt
│   ├── retrieval/         # BM25 / Dense / Hybrid RRF
│   ├── rerank/            # Cross-Encoder
│   ├── agents/            # Cascade / Conditional / Agentic
│   ├── grace/             # E10 GRACE
│   └── vision/            # OCR 缓存
├── finetune/              # E8 / E11 QLoRA
│   ├── train_lora.py
│   ├── infer_lora.py
│   ├── infer_probe_lora.py
│   └── configs/
├── encoder/               # E9 DeBERTa
│   ├── train.py
│   ├── infer.py
│   └── configs/
├── scripts/               # 数据构建、实验脚本、分析
└── offline_eval/
    └── evaluate.py        # 官方评估脚本（副本）
```

共导出 **92** 个源文件。

## 快速运行（需在 baseline 根目录配置环境与数据）

本目录为**代码快照**；完整运行仍建议使用 `baseline/` 原目录（含 `outputs/`、`data/`、`.env`）。

```bash
# 在 baseline/ 下
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_hybrid.jsonl \
  --retrieval hybrid --mode sentence --resume
```

## 模块说明

| 模块 | 职责 | 相关实验 |
|------|------|----------|
| `src/infer.py` | 统一推理入口 | E5/E6/P3/E7/E10 |
| `src/retrieval/hybrid.py` | Hybrid RAG | E5 |
| `src/agents/` | 多阶段验证 | P3/E7 |
| `src/grace/` | GRACE 方法 | E10 |
| `finetune/` | QLoRA 微调 | E8/E11 |
| `encoder/` | DeBERTa 分类 | E9 |
| `scripts/split_dev.py` | dev300 划分 | 全部 |
| `scripts/run_e*.sh` | 一键实验 | E8–E11 |

## 关联文档

- 实验报告资料包：`../experiment_report/README.md`
- 代码架构说明：`../experiment_report/03_code_architecture.md`

---

*维护：`baseline/scripts/build_main_code_pack.py`*
