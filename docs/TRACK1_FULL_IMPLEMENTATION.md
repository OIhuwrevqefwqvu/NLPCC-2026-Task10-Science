# Track 1 全量实现方案

## 1. 任务概述
Track 1 是面向实验结果陈述级忠实性的判定任务。系统输入每条样本包含：

- `claim_text`：一个 AI 生成的陈述段落
- `evidence_bundle`：一个或多个证据材料，可能包含文本、表格、图像
- `sentence_label`：段落中每句的标签

系统需要输出段落中每个句子的标签，标签集为：

- `Supported`
- `Unsupported Causal Mechanistic`
- `Unsupported Entity`
- `Scope Overgeneralization`
- `Contradiction`

评测指标：

- 句子级 `Macro-F1`
- 段落级 `PEM`（Paragraph Exact Match）
- 最终分数 `score = (Macro-F1 + PEM) / 2`

因此，Track1 的核心实现目标是：

1. 做好句子级分类。
2. 提升段落级一致性，保证整段预测尽可能完全正确。

## 2. 项目目录与当前结构

当前项目中与 Track1 相关的核心文件和目录如下：

- `data/traindev-track-1.jsonl`：Track1 训练/开发集原始数据。
- `data/images.zip`：Track1 训练阶段的图像证据文件。
- `data/images-testp1.zip` / `data/images-testp2.zip`：Track1 测试阶段对应图像数据。
- `offline_eval/`：官方离线评测工具，支持 Track1 评估。
- `baseline_prompting/`：提示基线套件，可用于快速验证数据格式。
- `track1/prepare.py`：我们新建的 Track1 数据准备脚本。
- `docs/TRACK1_IMPLEMENTATION.md`：Track1 实现思路说明。
- `docs/TRACK1_DATA_PREP.md`：Track1 数据准备细节说明。
- `docs/TRACK1_README.md`：Track1 运行说明。

## 3. 数据处理与准备

### 3.1 数据源

- 训练/开发集：`data/traindev-track-1.jsonl`
- 样本格式包含 `claim_text`、`evidence_bundle`、`sentence_label`

### 3.2 目标格式

我们将训练数据转换为可直接训练的 JSONL 样本，输出：

- `outputs/track1/train.jsonl`
- `outputs/track1/val.jsonl`
- `outputs/track1/stats.json`

每条样本结构建议如下：

```json
{
  "id": "track1-000001",
  "claim_text": "...",
  "sentences": ["句子1", "句子2", ...],
  "evidence_bundle": [...],
  "labels": ["Supported", "Unsupported Entity", ...]
}
```

### 3.3 数据准备脚本

`track1/prepare.py` 的功能：

- 读取原始 JSONL 文件
- 生成稳定 `id`
- 提取句子与标签
- 保留 `evidence_bundle`
- 按 `train/val` 拆分
- 输出统计信息

脚本示例：

```bash
python track1/prepare.py \
  --source data/traindev-track-1.jsonl \
  --train-output outputs/track1/train.jsonl \
  --val-output outputs/track1/val.jsonl \
  --stats-output outputs/track1/stats.json \
  --val-split 0.1 \
  --seed 42
```

### 3.4 统计与验证

`outputs/track1/stats.json` 应包含：

- 样本数
- 句子总数
- 平均每样本句子数
- 标签分布
- 证据类型分布

这一步保证数据结构正确、标签数量与句子数量一致。

## 4. 基线模型设计

### 4.1 基础分类方式

最稳定的 baseline 思路是：

- 对每个句子单独预测标签
- 输入由以下部分组成：
  - `claim_text`
  - 当前 `sentence`
  - `evidence_bundle` 文本拼接
- 输出 5 类 softmax 预测

训练目标：交叉熵损失。

### 4.2 输入格式建议

推荐输入模板：

```text
[CLS] claim_text [SEP] sentence [SEP] evidence_text [SEP]
```

其中 `evidence_text` 可以由：
- `text` 字段直接拼接
- `table_caption` 转为文本
- `image_caption` 转为文本

### 4.3 推荐模型

- 主要模型：`deberta-v3-large`
- 备选模型：`roberta-large`、`bert-base-chinese`

为了比赛效果和后续论文，建议优先用 `deberta-v3-large` 作为主线。

## 5. 进阶增强方案

Track1 的论文价值点应放在“证据感知”与“段落一致性”上。

### 5.1 证据感知输入

不要只把 evidence 当成纯文本拼接，而是让模型显式看到它：

- 证据文本单独编码后与句子表示融合
- 用 `claim_text + sentence` 作为 query，对 evidence 进行 cross-attention
- 或使用 Transformer 模型附加 evidence segment

### 5.2 多模态增强

`evidence_bundle` 中可能包含：
- 文本段落
- 表格 caption
- 图像 caption + 图像路径

实现方式：
- 优先使用 `image_caption` 和 `table_caption` 的文本形式
- 若条件允许，可加入图像模型特征（CLIP、ViT）

### 5.3 段落级一致性

由于 `PEM` 要求整段全部正确，建议在模型后处理阶段做一致性校正：

- 句子级分类后再用段落级 CRF 进行微调
- 或利用 label 关联规则进行后处理
- 也可以在训练时加入段落级损失或正则

### 5.4 解释性与可视化

比赛和保研展示中，解释性非常加分：

- 输出 attention 热力图，说明句子与证据的匹配
- 记录模型为每个句子选择的证据来源

## 6. 训练与推理流程

### 6.1 训练流程

1. 运行 `track1/prepare.py`，生成训练数据。
2. 实现 `track1/train.py`，训练句子分类模型。
3. 保存 checkpoint 和模型配置。

### 6.2 推理流程

1. 实现 `track1/predict.py`。
2. 输入验证集/测试集 JSONL。
3. 输出预测文件：

```json
{
  "id": "track1-000001",
  "labels": ["Supported", "Unsupported Entity", ...]
}
```

### 6.3 评估流程

使用官方评测脚本：

```bash
python offline_eval/evaluate.py --track 1 --gold outputs/track1/val.jsonl --pred outputs/track1/pred.jsonl --match id
```

主要关注：

- `macro_f1`
- `pem`
- `score`

## 7. 具体文件与模块建议

建议继续补齐以下模块：

- `track1/train.py`：训练脚本
- `track1/predict.py`：推理脚本
- `track1/utils.py`：数据读取、文本拼接、标签映射
- `track1/model.py`：模型定义、输入编码、损失函数

## 8. 推荐实验方案

### 8.1 基线实验
- `deberta-v3-large` 基线
- 只拼接 `evidence_text` 的简单版本
- 适配 `outputs/track1/train.jsonl` 与 `outputs/track1/val.jsonl`

### 8.2 证据增强实验
- 证据文本独立编码后融合
- 对比 `claim_text+sentence` 与 `claim_text+sentence+evidence`

### 8.3 段落一致性实验
- 基础句子分类 vs 段落级校正
- 分析 PEM 提升是否明显

### 8.4 多模态实验（可选）
- 只使用 `image_caption`
- 使用视觉特征结合文本

## 9. 运行示例

### 9.1 数据准备

```bash
python track1/prepare.py \
  --source data/traindev-track-1.jsonl \
  --train-output outputs/track1/train.jsonl \
  --val-output outputs/track1/val.jsonl \
  --stats-output outputs/track1/stats.json \
  --val-split 0.1 \
  --seed 42
```

### 9.2 评估示例

```bash
python offline_eval/evaluate.py --track 1 --gold outputs/track1/val.jsonl --pred outputs/track1/pred.jsonl --match id
```

## 10. 关键建议

- **先把 baseline 做稳**：数据准备与简单句子分类先跑通。
- **再做证据增强**：这是 Track1 最重要的科研点。
- **不要一开始就做复杂视觉特征**：优先用 caption 文本。
- **把 PEM 当成核心指标**：如果只追 Macro-F1，可能漏掉整段一致性问题。

---
文件位置：docs/TRACK1_FULL_IMPLEMENTATION.md