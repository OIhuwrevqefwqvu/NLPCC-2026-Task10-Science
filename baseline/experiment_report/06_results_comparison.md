# 06 — 实验结果对比

> 自动生成时间：2026-07-07 09:42 UTC
> 复现：`python scripts/build_experiment_report_pack.py`

## 1. dev300 主结果总表（seed=42, n=300 claims, 1538 sentences）

| ID | 方法 | 检索 | 分类器 | 训练 | Score | Macro-F1 | PEM | 句准确率 | 状态 |
|----|------|------|--------|------|------:|---------:|----:|---------:|------|
| E5 | Hybrid + Flat LLM | Hybrid top-5 | flat sentence | — | 0.493 | 0.285 | 0.700 | 0.937 | complete |
| E6 | + CrossEncoder Rerank | Hybrid+CE | flat sentence | — | 0.492 | 0.283 | 0.700 | 0.936 | complete |
| E7′ | Agentic (conservative) | Hybrid top-5 | agentic conservative | — | 0.472 | 0.254 | 0.690 | 0.938 | complete |
| E5+OCR | Flat + full OCR | Hybrid top-5 | flat + OCR | — | 0.465 | 0.263 | 0.667 | 0.930 | complete |
| E8 v2a | LoRA + class balance | — | QLoRA Qwen2.5-3B | train3033 | 0.451 | 0.215 | 0.687 | 0.938 | complete |
| E8 v1 | LoRA 5-class (no balance) | — | QLoRA Qwen2.5-3B | train3033 | 0.438 | 0.194 | 0.683 | 0.938 | complete |
| E9 | DeBERTa-v3 + Hybrid RAG | Hybrid top-5 | DeBERTa-v3-base | train3033 | 0.438 | 0.194 | 0.683 | 0.938 | complete |
| P3.5 | Conditional verify | Hybrid+CE | hybrid | — | 0.421 | 0.289 | 0.553 | 0.854 | complete |
| P3 v2 | Cascade + flat fallback | Hybrid+CE | cascade | — | 0.416 | 0.310 | 0.523 | 0.839 | complete |
| P3 v1 | Cascade (early) | Hybrid+CE | cascade | — | 0.289 | 0.255 | 0.323 | 0.711 | complete |
| E11 | Guideline Probe LoRA | Hybrid top-5 | 4× probe QLoRA | train3033 | 0.237 | 0.218 | 0.257 | 0.637 | complete |
| E10 | GRACE | Hybrid top-5 | grace full | — | 0.227 | 0.353 | 0.100 | 0.575 | complete |
| E7 | Agentic (full) | Hybrid top-5 | agentic full | — | 0.129 | 0.206 | 0.053 | 0.609 | complete |
| E10′ | GRACE conservative | Hybrid top-5 | grace conservative | — | — | — | — | — | partial |
| E10−W | GRACE w/o witness | Hybrid top-5 | grace no-witness | — | — | — | — | — | partial |

**当前最优（dev300）**：E5 — Score **0.493**

## 2. 与 E5 基线差值（ΔScore）

| ID | ΔScore | ΔMacro-F1 | ΔPEM | 解读 |
|----|-------:|----------:|-----:|------|
| E6 | -0.001 | -0.002 | +0.000 | ↓ |
| P3 v1 | -0.203 | -0.030 | -0.377 | ↓ |
| P3 v2 | -0.076 | +0.024 | -0.177 | ↓ |
| P3.5 | -0.071 | +0.004 | -0.147 | ↓ |
| E5+OCR | -0.028 | -0.022 | -0.033 | ↓ |
| E7 | -0.363 | -0.080 | -0.647 | ↓ |
| E7′ | -0.020 | -0.031 | -0.010 | ↓ |
| E8 v1 | -0.054 | -0.092 | -0.017 | ↓ |
| E8 v2a | -0.042 | -0.070 | -0.013 | ↓ |
| E9 | -0.054 | -0.092 | -0.017 | ↓ |
| E10 | -0.266 | +0.068 | -0.600 | ↓ |
| E11 | -0.256 | -0.068 | -0.443 | ↓ |

## 3. E0 全量基线（不可与 dev300 直接比绝对分）

| ID | 数据 | 模式 | Score（参考） |
|----|------|------|-------------:|
| E0 | traindev 3333 | BM25 + record flat | 0.376 |

## 4. 输出文件索引

| ID | 预测文件 | 评估日志 |
|----|----------|----------|
| E5 | `outputs/dev300_hybrid.jsonl` | `outputs/dev300_hybrid_eval.txt` |
| E6 | `outputs/dev300_hybrid_rerank.jsonl` | `outputs/dev300_hybrid_rerank_eval.txt` |
| P3 v1 | `outputs/dev300_cascade.jsonl` | `outputs/dev300_cascade_eval.txt` |
| P3 v2 | `outputs/dev300_cascade_v2.jsonl` | `outputs/dev300_cascade_v2_eval.txt` |
| P3.5 | `outputs/dev300_conditional.jsonl` | `outputs/dev300_conditional_eval.txt` |
| E5+OCR | `outputs/dev300_hybrid_ocr.jsonl` | `outputs/dev300_e5_ocr_eval.txt` |
| E7 | `outputs/dev300_agentic.jsonl` | `outputs/dev300_agentic_eval.txt` |
| E7′ | `outputs/dev300_e7p_conservative.jsonl` | `outputs/dev300_e7p_conservative_eval_result.json` |
| E8 v1 | `outputs/dev300_lora_qwen3b.jsonl` | `outputs/e8_lora_eval.txt` |
| E8 v2a | `outputs/dev300_lora_v2a_qwen3b.jsonl` | `outputs/e8_v2a_lora_eval.txt` |
| E9 | `outputs/dev300_encoder_deberta.jsonl` | `outputs/e9_encoder_eval.txt` |
| E10 | `outputs/dev300_grace.jsonl` | `outputs/e10_grace_eval.txt` |
| E10′ | `outputs/dev300_grace_conservative.jsonl` | `—` |
| E10−W | `outputs/dev300_grace_nowitness.jsonl` | `—` |
| E11 | `outputs/dev300_lora_e11_probe.jsonl` | `outputs/e11_probe_lora_eval.txt` |

## 5. 图表

| 图 | 说明 |
|----|------|
| [fig1](figures/fig1_all_experiments_metrics.png) | 全实验 Score/Macro-F1/PEM |
| [fig2](figures/fig2_focus_metrics.png) | E5/E8/E10 重点对比 |
| [fig3](figures/fig3_confusion_heatmaps.png) | 混淆矩阵 |
| [fig4](figures/fig4_per_class_f1.png) | 各类 F1 |
| [fig5](figures/fig5_evidence_strata.png) | Evidence 分层 |
| [fig6](figures/fig6_e10_override.png) | E10 override 转移 |
