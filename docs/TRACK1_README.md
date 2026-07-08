# Track 1 数据准备与运行说明

## 1. 脚本位置

- `track1/prepare.py`：从 Track 1 训练开发集生成训练/验证数据和统计信息。

## 2. 运行方式

```bash
python track1/prepare.py \
  --source data/traindev-track-1.jsonl \
  --train-output outputs/track1/train.jsonl \
  --val-output outputs/track1/val.jsonl \
  --stats-output outputs/track1/stats.json \
  --val-split 0.1 \
  --seed 42
```

## 3. 输出说明

- `outputs/track1/train.jsonl`：训练样本。
- `outputs/track1/val.jsonl`：验证样本。
- `outputs/track1/stats.json`：统计信息，包括标签分布、句子数和证据类型。

## 4. 生成样本格式

每行 JSON 具有以下字段：

- `id`：样本唯一标识。
- `claim_text`：完整陈述段落。
- `sentences`：段落中每个句子的列表。
- `evidence_bundle`：原始证据材料包。
- `labels`：每个句子的标签列表。

### 示例

```json
{
  "id": "track1-000001",
  "claim_text": "...",
  "sentences": ["句子1", "句子2"],
  "evidence_bundle": [...],
  "labels": ["Supported", "Unsupported Entity"]
}
```

## 5. 评估说明

`offline_eval` 已支持 Track 1 评测。预测文件应包含：

```json
{
  "id": "track1-000001",
  "labels": ["Supported", "Unsupported Entity"]
}
```

调用评测脚本：

```bash
python offline_eval/evaluate.py --track 1 --gold outputs/track1/val.jsonl --pred outputs/track1/pred.jsonl --match id
```

## 6. 推荐后续步骤

- 实现 `track1/train.py`：训练句子级分类模型
- 实现 `track1/predict.py`：对验证集或测试集生成预测结果
- 进一步扩展：将 `evidence_bundle` 融入模型输入或实现多模态证据融合

---
文件位置：docs/TRACK1_README.md