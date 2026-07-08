# 05 — 实验运行指南

> 所有 dev300 实验统一 gold：`outputs/dev_split_300/dev.jsonl`  
> 工作目录：`baseline/`

## 0. 环境准备

```bash
cd baseline
export HF_ENDPOINT=https://hf-mirror.com
# DeepSeek API（E5/E6/P3/E7/E10）
# 在 .env 中配置 DEEPSEEK_API_KEY
```

---

## 1. 数据划分（首次）

```bash
python scripts/split_dev.py \
  --source ../data/traindev-track-1.jsonl \
  --output-dir outputs/dev_split_300 \
  --dev-size 300 --seed 42
```

---

## 2. E0 — 全量 BM25 + Record

```bash
python run.py \
  --input ../data/traindev-track-1.jsonl \
  --output outputs/traindev_predictions.jsonl \
  --retrieval bm25 --mode record --resume
```

---

## 3. E5 — Hybrid + Flat（主基线）

```bash
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_hybrid.jsonl \
  --retrieval hybrid --mode sentence --resume \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

---

## 4. E6 — + Rerank

```bash
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_hybrid_rerank.jsonl \
  --retrieval hybrid --mode sentence --rerank --resume \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

---

## 5. P3 — Cascade

```bash
bash scripts/run_dev300_p3.sh          # v1
# v2 见 docs/P3_CASCADE_V2_RESULTS.md
python run.py ... --classifier cascade --rerank
```

---

## 6. P3.5 — Conditional

```bash
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_conditional.jsonl \
  --retrieval hybrid --classifier hybrid --rerank --resume \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

---

## 7. E5+OCR

```bash
# 先建 OCR 缓存
python scripts/build_ocr_cache.py

python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_hybrid_ocr.jsonl \
  --retrieval hybrid --mode sentence --use-ocr --resume \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

---

## 8. E7 / E7′ — Agentic

```bash
# E7 full
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_agentic.jsonl \
  --classifier agentic --retrieval hybrid --mode sentence --resume \
  --eval --gold outputs/dev_split_300/dev.jsonl

# E7′ conservative
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_e7p_conservative.jsonl \
  --classifier agentic --agentic-mode conservative \
  --retrieval hybrid --mode sentence --resume \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

---

## 9. E8 — LoRA Qwen2.5-3B

```bash
# v2a（推荐）
bash scripts/run_e8_v2a.sh build
bash scripts/run_e8_v2a.sh train
bash scripts/run_e8_v2a.sh infer
bash scripts/run_e8_v2a.sh eval
```

---

## 10. E9 — DeBERTa Encoder

```bash
bash scripts/run_e9.sh build
bash scripts/run_e9.sh train
bash scripts/run_e9.sh infer
bash scripts/run_e9.sh eval
```

---

## 11. E10 — GRACE

```bash
bash scripts/run_e10.sh infer --resume
bash scripts/run_e10.sh eval

# Ablation（部分未完成）
bash scripts/run_e10.sh infer-conservative --resume
bash scripts/run_e10.sh infer-nowitness --resume
bash scripts/run_e10.sh analyze
```

---

## 12. E11 — Probe LoRA

```bash
bash scripts/run_e11.sh build
bash scripts/run_e11.sh train
bash scripts/run_e11.sh infer
bash scripts/run_e11.sh eval
```

---

## 13. 分析与报告

```bash
# 混淆矩阵、分层、图表
python scripts/analyze_report.py

# 同步 experiment_report/ 资料包
python scripts/build_experiment_report_pack.py

# Agentic / GRACE 决策分析
python scripts/analyze_agentic.py
python scripts/analyze_grace.py
```

---

## 14. 实验编号速查

| ID | 输出预测文件 | 一键脚本 |
|----|-------------|----------|
| E5 | `dev300_hybrid.jsonl` | `run.py` |
| E6 | `dev300_hybrid_rerank.jsonl` | `run.py --rerank` |
| P3 v2 | `dev300_cascade_v2.jsonl` | `run_dev300_p3.sh` |
| E7 | `dev300_agentic.jsonl` | `run.py --classifier agentic` |
| E8 v2a | `dev300_lora_v2a_qwen3b.jsonl` | `run_e8_v2a.sh` |
| E9 | `dev300_encoder_deberta.jsonl` | `run_e9.sh` |
| E10 | `dev300_grace.jsonl` | `run_e10.sh` |
| E11 | `dev300_lora_e11_probe.jsonl` | `run_e11.sh` |

完整设计表：`docs/PAPER_EXPERIMENTS.md`
