# Track 1 数据准备说明

## 1. 任务输入与训练集结构

Track 1 的训练开发数据集位于 `data/traindev-track-1.jsonl`，每条记录包含：

- `claim_text`：完整陈述段落。
- `evidence_bundle`：一个证据材料包，可能包含文本、表格或图像。
- `sentence_label`：本段落中每个句子的标注信息。

其中 `sentence_label` 的每个条目格式为：

```json
{
  "sentence": "...",
  "types": ["Supported"]
}
```

`types` 通常为一个标签，但评测允许一个句子具有多个合法标签。

## 2. 预处理目标

目标是把 Track 1 训练集处理为可直接用于训练模型的标准化格式，同时保留句子顺序、证据信息和标签。

推荐输出：

- `outputs/track1/train.jsonl`
- `outputs/track1/val.jsonl`

每行推荐结构：

```json
{
  "id": "track1-000001",
  "claim_text": "...",
  "sentences": ["句子1", "句子2", ...],
  "evidence_bundle": [...],
  "labels": ["Supported", "Unsupported Entity", ...]
}
```

## 3. 详细处理流程

### 3.1 读取与 ID 规范化

- 读取 `data/traindev-track-1.jsonl` 每行 JSON。
- 如果记录自带 `id`，使用它；如果缺失，则按 `track1-000001` 生成稳定 ID。
- `claim_text`、`evidence_bundle` 和 `sentence_label` 必须有效，否则抛错。

### 3.2 句子与标签提取

- 遍历 `sentence_label`；确保每个 item 是对象并包含字符串 `sentence`。
- 取 `sentence` 文本作为 `sentences` 列表元素。
- 取 `types[0]` 或第一个合法标签作为 `labels`。如果 `types` 为空或格式不对，应报错。
- 保持原句序列表现，不要打乱顺序。

### 3.3 证据材料处理

- 对 `evidence_bundle` 中每个 item：
  - 如果 `type` 是 `text`，保留 `text` 字段。
  - 如果是 `table`，保留 `table_caption` 与可用 `text` 描述。
  - 如果是 `image`，保留 `image_caption` 和 `img_path`。
- 证据文本可做简单清洗：去除多余空白、normalize Unicode。
- 如果后续需要多模态训练，可额外准备 `image_root` 与图像描述。

### 3.4 train/val 划分

- 建议随机拆分 `train/val`，比例推荐 90/10。
- 为保证评估稳定，可固定随机种子。
- 如果数据集中存在同一篇论文多条记录，建议按样本级划分即可；若需要更严格，可按分组信息划分，但 Track 1 通常按记录划分足够。

### 3.5 统计信息

建议生成一个 `outputs/track1/stats.json`，包含：

- 样本总数
- 句子总数
- 每类标签计数
- 平均句子数
- 证据材料类型分布

## 4. 评价输入与输出格式

### 4.1 训练输入

训练输入可直接使用上述 `outputs/track1/train.jsonl`。

### 4.2 推理输出格式

最终预测结果应与 `offline_eval` 接口兼容，Track 1 预测文件每条可为：

```json
{
  "id": "track1-000001",
  "labels": ["Supported", "Unsupported Entity", ...]
}
```

也可采用兼容格式：

```json
{
  "id": "track1-000001",
  "sentence_label": [
    {"label": "Supported"},
    {"label": "Unsupported Entity"}
  ]
}
```

## 5. 离线评估说明

使用仓库现有评测脚本进行评估：

```bash
python offline_eval/evaluate.py --track 1 --gold outputs/track1/val.jsonl --pred outputs/track1/pred.jsonl --match id
```

推荐先用小批验证数据跑通：
- 验证 `id` 唯一性
- 验证样本数一致
- 验证 `labels` 列表长度与 `sentences` 数量一致

## 6. 后续可选扩展

### 6.1 证据文本增强

- 将 `evidence_bundle` 文本拼接到每个句子输入中
- 或者先做 evidence encoding，再与句子表示融合

### 6.2 多模态信息

- 图像：若需要，可使用 `image_caption` 或外部视觉模型提取特征
- 表格：可把 `table_caption` 转为文本描述，或提取表格关键列内容

### 6.3 段落级一致性

- 因为 PEM 要求段落整体正确，可增加段落级约束，例如 CRF 或结构化解码
- 作为论文创新点，可讨论“句子分类 + 段落一致性校正”

## 7. 建议文件结构

- `track1/prepare.py`：生成 `outputs/track1/train.jsonl`、`outputs/track1/val.jsonl`、`stats.json`
- `track1/train.py`：基于 `claim_text + sentence + evidence` 的句子分类训练脚本
- `track1/predict.py`：生成 Track1 预测结果文件
- `docs/TRACK1_IMPLEMENTATION.md`：总体说明
- `docs/TRACK1_DATA_PREP.md`：本数据准备说明

---
文件位置：docs/TRACK1_DATA_PREP.md