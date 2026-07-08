# 03 — 代码架构与模块

## 1. 目录结构

```
baseline/
├── run.py                      # 主入口 CLI（推理 + 可选 eval）
├── experiment_report/          # 本资料包（实验报告用）
├── src/                        # 核心推理管线
│   ├── data_loader.py          # JSONL → Track1Record
│   ├── evidence_builder.py     # bundle → EvidenceDoc
│   ├── infer.py                # 检索 + 分类 + 写预测
│   ├── llm.py                  # DeepSeek API 客户端
│   ├── prompt.py               # Flat record/sentence prompt
│   ├── retriever.py            # BM25 兼容层
│   ├── retrieval/              # BM25 / Dense / Hybrid / RRF
│   ├── rerank/                 # Cross-Encoder 重排
│   ├── agents/                 # Cascade / Conditional / Agentic
│   ├── grace/                  # E10 GRACE
│   ├── vision/                 # OCR 缓存与融合
│   └── pipeline/               # retrieve_rerank 组合
├── finetune/                   # E8 / E11 QLoRA
│   ├── train_lora.py
│   ├── infer_lora.py
│   ├── infer_probe_lora.py     # E11
│   ├── dataset_builder.py
│   ├── probe_dataset_builder.py
│   └── configs/                # yaml 配置
├── encoder/                    # E9 DeBERTa
│   ├── train.py
│   ├── infer.py
│   └── dataset_builder.py
├── scripts/                    # 数据构建、分析、一键脚本
│   ├── split_dev.py
│   ├── analyze_report.py
│   ├── build_experiment_report_pack.py
│   ├── run_e9.sh / run_e10.sh / run_e11.sh
│   └── run_e8_v2a.sh
├── outputs/                    # 预测、日志、checkpoint、图表
└── docs/                       # 详细设计文档
```

## 2. 推理主流程（`src/infer.py`）

```
Track1Record
  → flatten_evidence()
  → HybridRetriever / BM25Retriever
  → [可选] CrossEncoderReranker
  → select_evidence_for_record()   # text 全保留 + top-k caption
  → 分类器：
       flat / cascade / hybrid / agentic / grace
  → PredictionRecord → JSONL
```

**sentence 模式**：每句独立检索 + 独立 LLM 调用（E5 及大部分实验）。

## 3. 检索模块（RAG — Retrieve）

| 组件 | 文件 | 模型 |
|------|------|------|
| BM25 | `src/retrieval/bm25.py` | 稀疏检索 |
| Dense | `src/retrieval/dense.py` | BGE-small + SPECTER（sentence-transformers） |
| Hybrid | `src/retrieval/hybrid.py` | BM25 + 2×Dense → RRF → top-k |
| Rerank | `src/rerank/cross_encoder.py` | ms-marco-MiniLM-L-6-v2 |

Embedding 在 `DenseRetriever._build_index()` 中 **按 claim 在线 encode**，不预存磁盘。

## 4. 分类模块（RAG — Generate）

| 分类器 | 路径 | 实验 |
|--------|------|------|
| Flat 5-class | `src/prompt.py` + `src/llm.py` | E5, E6 |
| Cascade | `src/agents/cascade.py` | P3 |
| Conditional | `src/agents/conditional.py` | P3.5 |
| Agentic | `src/agents/agentic.py` | E7, E7′ |
| GRACE | `src/grace/` | E10 |
| LoRA | `finetune/infer_lora.py` | E8 |
| Probe LoRA | `finetune/infer_probe_lora.py` | E11 |
| DeBERTa | `encoder/infer.py` | E9 |

## 5. 评估与分析

| 工具 | 路径 |
|------|------|
| 官方评估 | `../offline_eval/evaluate.py` |
| 报告分析 | `scripts/analyze_report.py` |
| Agentic 分析 | `scripts/analyze_agentic.py` |
| GRACE 分析 | `scripts/analyze_grace.py` |

## 6. 关键 CLI 参数（`run.py`）

| 参数 | 说明 |
|------|------|
| `--retrieval hybrid` | 启用 Hybrid RAG |
| `--mode sentence` | 逐句检索+分类 |
| `--rerank` | Cross-Encoder 重排 |
| `--classifier flat/cascade/hybrid/agentic/grace` | 分类策略 |
| `--use-ocr` | 拼接 OCR 文本 |
| `--resume` | 断点续跑 |
| `--eval --gold` | 推理后自动评估 |

## 7. 环境依赖

- Python 3.10+
- PyTorch + sentence-transformers + rank_bm25
- DeepSeek API（`.env` 中 `DEEPSEEK_API_KEY`）
- 本地模型：`Qwen2.5-3B-Instruct`、`deberta-v3-base`（微调实验）
