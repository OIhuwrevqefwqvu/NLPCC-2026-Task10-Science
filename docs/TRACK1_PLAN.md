# Track 1 完整实现方案

## 1. 任务定义

Track 1 的目标是判断 AI 生成的科学陈述段落是否忠实于给定证据材料。

每个样本包含：

- **证据材料（Evidence bundle）**：来自公开 NLP 论文的结果段落，可能包括文本、表格和图像。
- **陈述段落（Claim paragraph）**：通常包含 2-4 个句子，用于总结或解释证据材料。

系统需要对段落中的每个句子输出一个标签：

| 标签 | 描述 |
|---|---|
| `Supported` | 该句子被证据材料充分支持。 |
| `Unsupported Causal Mechanistic` | 该句子引入了证据不支持的因果或机制性解释。 |
| `Unsupported Entity` | 该句子提及了证据不支持的数据集、指标、模型变体、基线或相关科学实体。 |
| `Scope Overgeneralization` | 该句子将结论推广到超出证据所支持的范围。 |
| `Contradiction` | 该句子与证据直接矛盾。 |

> 注：每个句子有一个主要标签；极少数情况下一个句子可能有多个标签，评测时预测命中任一标签即视为正确。

## 2. 数据格式

Track 1 训练开发数据格式为 JSONL，每条记录包含：

```json
{
  "claim_text": "string — 陈述段落",
  "evidence_bundle": [
    {"type": "text", "text": "结果段落文本 ..."},
    {"type": "table", "table_caption": ["Table 3: ..."], "img_path": "images/xxx.jpg"},
    {"type": "image", "image_caption": ["Figure 1: ..."], "img_path": "images/xxx.jpg"}
  ],
  "sentence_label": [
    {"sentence": "句子文本 ...", "types": ["Supported"]},
    {"sentence": "句子文本 ...", "types": ["Unsupported Entity"]}
  ]
}
```

字段说明：

- `claim_text`：完整陈述段落。
- `evidence_bundle`：证据项列表，每个项包含 `type` 和对应内容字段。
- `sentence_label`：逐句标注列表，每个条目包含 `sentence` 和 `types`。

> 测试阶段，`sentence_label.types` 将被隐去，参赛者仅收到 `claim_text`、`evidence_bundle` 和句子切分结果。

证据图像文件在 `images.zip`（train-dev）和 `images-testp1.zip`（Phase 1 测试集）中，解压到 `data/images/` 下。

## 3. Track 1 实现步骤

### 3.1 数据准备

1. 下载并解压训练数据和图像：

```bash
unzip data/images.zip -d data/images/
```

2. 运行数据准备脚本：

```bash
python track1/prepare.py \
  --source data/traindev-track-1.jsonl \
  --train-output outputs/track1/train.jsonl \
  --val-output outputs/track1/val.jsonl \
  --stats-output outputs/track1/stats.json \
  --val-split 0.1 \
  --seed 42
```

3. 检查统计结果：

```bash
cat outputs/track1/stats.json
```

输出文件包含：
- `outputs/track1/train.jsonl`
- `outputs/track1/val.jsonl`
- `outputs/track1/stats.json`

### 3.2 模型训练

#### 基线模型

- 任务：句子级 5 类分类。
- 输入模板：

```text
Claim: {claim_text}
Sentence: {sentence}
Evidence: {evidence_text}
```

其中 `evidence_text` 由 `evidence_bundle` 中的文本、表格 caption、图像 caption 拼接而成。

#### 推荐模型

- `deberta-v3-large`
- `roberta-large`
- `bert-base-chinese`

#### 训练命令

```bash
python track1/train.py \
  --train-data outputs/track1/train.jsonl \
  --val-data outputs/track1/val.jsonl \
  --model-name deberta-v3-large \
  --output-dir outputs/track1/model \
  --batch-size 8 \
  --lr 2e-5 \
  --epochs 3 \
  --max-length 512
```

### 3.3 预测与评估

1. 运行预测：

```bash
python track1/predict.py \
  --model-dir outputs/track1/model \
  --input outputs/track1/val.jsonl \
  --output outputs/track1/pred.jsonl \
  --batch-size 8 \
  --max-length 512
```

2. 评估结果：

```bash
python offline_eval/evaluate.py --track 1 --gold outputs/track1/val.jsonl --pred outputs/track1/pred.jsonl --match id
```

### 3.4 重点指标

- `macro_f1`
- `pem`
- `score = (macro_f1 + pem) / 2`

## 4. 进阶增强方向

### 4.1 证据感知增强

- 使用 `evidence_bundle` 中 `text`、`table_caption`、`image_caption` 作为辅助输入。
- 将证据文本与句子共同编码，提升对证据依赖性的理解。

### 4.2 段落级一致性

- 训练模型后可加入段落级后处理，提升 PEM。
- 例如：CRF、规则校正、标签组合约束。

### 4.3 多模态支持

- 初期可先用 `image_caption` 和 `table_caption` 文本。
- 若条件允许，可使用视觉模型抽取图像特征。

### 4.4 论文价值点

- 证据融合方案（Evidence Fusion）比单纯句子分类更有科研价值。
- 段落级一致性和 PEM 作为核心对比指标。
- 解释性分析（attention 可视化、证据-句子关联）可以增强论文展示。

## 5. 推荐文件结构

- `track1/prepare.py`：数据准备脚本
- `track1/model.py`：数据集、标签映射、文本构造
- `track1/train.py`：训练脚本
- `track1/predict.py`：预测脚本
- `docs/TRACK1_FULL_IMPLEMENTATION.md`：完整实现方案
- `docs/TRACK1_DATA_PREP.md`：数据准备说明
- `docs/TRACK1_README.md`：Track1 运行说明

## 6. 你现在应做的事情

1. 运行 `track1/prepare.py`，生成训练/验证数据。
2. 运行 `track1/train.py`，训练句子级分类模型。
3. 运行 `track1/predict.py`，生成预测文件。
4. 运行 `offline_eval`，验证 `macro_f1` 和 `pem`。

---
文件位置：docs/TRACK1_PLAN.md