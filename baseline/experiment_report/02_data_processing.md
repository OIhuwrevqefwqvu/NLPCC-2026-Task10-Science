# 02 — 数据处理流程

## 1. 总体流程

```
官方 JSONL (traindev / testp1)
    │
    ▼
load_jsonl()                    ← src/data_loader.py
    │
    ▼
flatten_evidence()              ← src/evidence_builder.py
    │
    ├── [可选] split_dev.py     → dev300 + train3033
    ├── [可选] build_*_dataset  → LoRA / Encoder / Probe SFT JSONL
    │
    ▼
推理：检索 → 拼 prompt → 分类
    │
    ▼
predictions.jsonl  →  offline_eval
```

**说明**：没有独立的「embedding 数据集」预处理；BGE/SPECTER embedding 在 **检索运行时按 claim 在线计算**。

## 2. 原始数据文件

| 文件 | 路径 | 说明 |
|------|------|------|
| Train+Dev | `data/traindev-track-1.jsonl` | 3333 条，含 gold |
| Test P1 | `data/testp1-track-1.jsonl` | 提交用，无 gold |
| Dev 300 | `outputs/dev_split_300/dev.jsonl` | 本地评估 |
| Train 3033 | `outputs/dev_split_300/train.jsonl` | 微调训练池 |

## 3. 单条记录结构

```json
{
  "id": "track1-000001",
  "claim_text": "整段 claim...",
  "evidence_bundle": [
    {"type": "text", "text": ["..."]},
    {"type": "image", "image_caption": ["Figure 1: ..."], "img_path": "..."},
    {"type": "table", "table_caption": ["Table 1: ..."]}
  ],
  "sentence_label": [
    {"sentence": "...", "types": ["Supported"]}
  ]
}
```

## 4. 证据展平规则

| bundle.type | 使用字段 | 未使用 |
|-------------|----------|--------|
| text | `text` | — |
| image | `image_caption` | `img_path`（默认不读图） |
| table | `table_caption` | 表格结构化内容 |

每个非空片段 → 一条 `EvidenceDoc(doc_id, text, source_type)`。

## 5. dev 划分

```bash
cd baseline
python scripts/split_dev.py \
  --source ../data/traindev-track-1.jsonl \
  --output-dir outputs/dev_split_300 \
  --dev-size 300 \
  --seed 42
```

## 6. RAG 推理时的证据合并（E5 策略）

1. **所有 text 类型证据始终保留**
2. 叠加 Hybrid 检索 top-5 的 image/table caption
3. 按 `doc_id` 去重
4. 格式化为 LLM evidence block

检索 query（sentence 模式）：**当前待分类句子**。

## 7. 微调数据构建差异

| 实验 | 脚本 | 证据模式 | 特殊处理 |
|------|------|----------|----------|
| E8 v1/v2a | `scripts/build_lora_dataset_v2a.py` | full_bundle | 负类过采样 |
| E9 | `scripts/build_encoder_dataset.py` | hybrid_top5 | class_weight 训练 |
| E11 | `scripts/build_probe_dataset.py` | hybrid_top5 | 每句 4 条 probe 样本 |

## 8. 多模态 OCR（P4）

- 脚本：`scripts/build_ocr_cache.py`
- dev300 350 图已 Tesseract 缓存 → `outputs/ocr_cache.jsonl`
- E5+OCR：caption + OCR 全文拼接（Score 下降，未采用）

## 9. 相关代码索引

| 模块 | 文件 |
|------|------|
| 加载 | `src/data_loader.py` |
| 证据 | `src/evidence_builder.py` |
| 划分 | `scripts/split_dev.py` |
| 代表性分析 | `scripts/analyze_dev_split.py` |
| Prompt 格式化 | `src/prompt.py` |
| LoRA 数据集 | `finetune/dataset_builder.py` |
| Probe 数据集 | `finetune/probe_dataset_builder.py` |
| Encoder 数据集 | `encoder/dataset_builder.py` |
