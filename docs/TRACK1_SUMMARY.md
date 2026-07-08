# Track1 说明文档

## 1. 任务概述
Track1 是 NLPCC 2026 Shared Task 10 的一个子任务，目标是给定一个 claim 和其候选句子，以及相关证据，判断该句子的分类结果。主要输出为每个句子的 label 列表，支持多种证据融合方式。

### 1.1 任务类型
- 句子级分类
- 多标签/多类预测
- 输入包含 claim 文本、候选 sentence、证据文本、表格标题、图像标题、图像路径等
- 评估指标包括句子级 macro F1、段落严格匹配率（paragraph exact match, PEM）和综合得分

## 2. 输入数据格式
### 2.1 JSONL 文件结构
Track1 训练/验证数据以 JSONL 文件保存，每行一个 JSON 对象。示例字段如下：

- `id`: 样本唯一标识字符串
- `claim_text`: claim 原文
- `sentences`: 句子列表，或者单个 `claim_sentence`
- `labels`: 句子级 label 列表，用于训练
- `evidence_bundle`: 证据结构列表，支持文本、表格、图像等
- `text_evidence`: 可选的纯文本证据列表或字符串
- `table_caption`: 可选的表格标题列表或字符串
- `figure_caption`: 可选的图像标题列表或字符串

### 2.2 证据字段兼容
代码支持以下证据字段：
- `text_evidence`
- `table_caption`
- `figure_caption`
- 旧 schema 兼容：`evidence_bundle`

`evidence_bundle` 内部元素类型：
- `{"type": "text", "text": ...}`
- `{"type": "table", "table_caption": ...}`
- `{"type": "image", "img_path": ..., "image_caption": ...}`

### 2.3 图像证据路径
当 `evidence_bundle` 中包含 `type == "image"` 时，代码会提取 `img_path` / `image_path` / `img` 并保存为 `figure_path`，用于后续视觉特征加载。

## 3. 训练数据生成与处理方式
### 3.1 `Track1SentenceDataset`
`track1/dataset.py` 实现了 `Track1SentenceDataset`，其核心处理逻辑如下：

- 读取 JSONL 数据
- 对每个 sample 按 `sentences` 拆分成单个句子样本
- 将 `claim_text` / `claim_sentence` 和句子拼接成输入文本
- 构建 evidence 文本：
  - 优先读取 `text_evidence`, `table_caption`, `figure_caption`
  - 否则回退到 `evidence_bundle`
- 对每个句子样本生成 label 索引
- 支持 `separate_claim_evidence=True`：claim 与 evidence 分别 tokenized
- 支持 `use_visual=True`：加载图像并进行标准化处理

### 3.2 输入构造方式
对于每个样本，构造的文本输入如下：

```
Claim: <claim_text>
Sentence: <candidate_sentence>
Evidence: <evidence_text>
```

`evidence_text` 由多个证据字段拼接，段落间用 `\n` 或 ` \n ` 分隔。

### 3.3 图像预处理
如果 `use_visual=True`，在 `__getitem__` 中：
- 解析 `figure_path`
- 优先按样本 file path 解析
- 尝试从 `data/` 目录或当前源目录查找图像
- 使用 PIL + torchvision transforms：
  - Resize(256)
  - CenterCrop(224)
  - ToTensor()
  - Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
- 生成 shape 为 `(3, 224, 224)` 的图像 tensor
- 图像加载失败时用零张量替代

### 3.4 `collate_fn`
`collate_fn(batch)` 支持：
- token IDs padded 到同一长度
- attention mask padded
- claim/evidence 分离输入
- 如果 batch 包含 `figure`，则将图像张量堆叠成 `(B, 3, 224, 224)`
- 将 label 张量堆叠为 `(B,)`

## 4. 模型结构
### 4.1 标签映射
`track1/labels.py` 定义了 Track1 的 5 类标签：

- Supported
- Unsupported Causal Mechanistic
- Unsupported Entity
- Scope Overgeneralization
- Contradiction

以及 `LABEL2ID`, `ID2LABEL` 映射。

### 4.2 编码器
#### 4.2.1 `HFEncoder`
`track1/builder.py` 中的 `HFEncoder`：
- 使用 `transformers.AutoModel.from_pretrained(model_name)` 加载 DeBERTa
- 将输入送入模型，取 `last_hidden_state`
- 对 attention mask 加权平均得到 `(B, D)` pooled embedding

#### 4.2.2 `LiteEncoder`
用于 debug 或 fallback：
- `nn.Embedding(vocab_size, hidden_size)`
- 对 token embedding 按 mask 求平均

#### 4.2.3 `VisualEncoder`
用于图片特征：
- `torchvision.models.resnet18(weights=None)` 作为 backbone
- 去掉 `fc`，输出 512 维向量
- 通过线性层投影到隐藏维度 `hidden_size`

### 4.3 证据融合模块
#### 4.3.1 `EvidenceFusionModel`
`track1/model.py` 实现了 evidence fusion 模型：
- 使用 `EvidenceEncoder(hidden_size)` 编码多模态证据
- 使用 `fusion` 模块融合 claim embedding 与 evidence embeddings
- 最终经过 `Classifier` 输出 logits

#### 4.3.2 `EvidenceEncoder`
`track1/evidence_encoder.py` 支持：
- `text_embeddings`
- `table_embeddings`
- `figure_embeddings`

它会对输入做投影，并输出形状统一的 modality embeddings。

### 4.4 融合策略
`track1/fusion.py` 提供三种 fusion：

- `MeanFusion`
  - 对所有 evidence 向量求平均
- `AttentionFusion`
  - 以 claim 向量为 query，对 evidence 向量做 multi-head attention
  - 输出与 claim 拼接后投影
- `HMEFFusion`
  - 先对 evidence modality 向量做自注意力
  - 再对 claim 与 evidence memory 做 cross-attention
  - 最终 projection 得到融合向量

### 4.5 分类头
`track1/classifier.py` 定义了分类头，接受融合向量并输出 5 类 logits。

### 4.6 损失函数
`track1/loss.py` 包含：
- `FocalLoss`：带 gamma 调节与可选 alpha class weight
- 默认使用 `cross_entropy`

## 5. 训练流程
### 5.1 基本训练流程
训练脚本 `track1/train.py` 或实验管理器 `experiments/run_experiment.py` 的主要流程：

1. 构建 tokenizer，优先使用本地 `models/deberta-v3-base`
2. 构建 `Track1SentenceDataset`
3. 通过 `DataLoader` 生成 batch
4. 对每个 batch：
   - tokenized claim 与 evidence
   - 使用 HF encoder 计算 claim/evidence pooled embedding
   - 如果启用视觉，则用 `VisualEncoder` 编码图像
   - 将文本 embedding、视觉 embedding 传入 `EvidenceFusionModel`
   - 计算 logits 和损失
   - 反向传播并更新参数
5. 训练后进行验证，并保存模型权重

### 5.2 训练超参
当前支持的训练参数：

- `--model-name` / `encoder`: 本地 DeBERTa 模型路径或 HuggingFace 名称
- `--fusion`: `mean`, `attention`, `hmef`
- `--batch-size`
- `--lr`
- `--epochs`
- `--max-length`
- `--class-weight`
- `--focal-loss`
- `--focal-gamma`
- `--device`
- `--use_hf`（实验配置中使用 HF 模式）
- `--use_visual`（实验管理器支持图像特征）

### 5.3 已配置实验
`experiments/configs/deberta_ablation.yaml` 中定义了：
- `deberta_mean`
- `deberta_attention`
- `deberta_hmef`

每个实验默认：
- `encoder: ./models/deberta-v3-base`
- `use_hf: true`
- `epochs: 2`
- `batch_size: 8`
- `lr: 2e-5`
- `class_weight: true`
- `focal_loss: true`
- `focal_gamma: 2`
- `max_length: 256`

## 6. 评估方式
### 6.1 预测输出格式
预测文件应为 JSONL，每个记录包含：

- `id`
- `labels`: 预测 label 列表

示例：
```json
{"id": "sample1", "labels": ["Supported", "Contradiction"]}
```

### 6.2 评估脚本
`offline_eval/evaluate.py` 提供官方 Track1 评估逻辑，核心指标：

- `macro_f1`
- `pem` (paragraph exact match)
- `score = (macro_f1 + pem) / 2`

### 6.3 细节说明
- gold 记录期望包含 `sentence_label`，每个 sentence 的 labels 可能是 `types` 列表
- 预测记录可以包含 `labels` 或兼容 `sentence_label`
- 评估会将每个句子预测与 gold 句子匹配，并统计正确数
- `pem` 计算：当一个 sample 中所有句子都预测正确时，该 sample 记作 1，否则 0

## 7. Track1 的解决方案思路
### 7.1 总体思路
- 将 claim 与 candidate sentence 统一编码，并基于 evidence 信息做判定
- 采用多模态融合：文本特征与图像特征联合建模
- 使用 DeBERTa 作为文本编码 backbone，提高语义表示能力
- 用可插拔融合层对不同 evidence 模态进行对比实验
- 采用 class-weight + focal loss 处理类别不平衡

### 7.2 具体策略
1. 文本输入拆分
   - 每个 sentence 作为一个独立训练样本
   - claim 与 sentence 分离编码，避免拼接长度过大
2. 证据信息融合
   - 文本证据直接拼接为 `evidence_text`
   - 图像证据提取 caption 并加载图像 tensor
3. 句子级分类
   - 对每个句子输出 5 类 logits
   - 训练时按句子索引读取 `labels`
4. 评估
   - 主要看 macro F1，兼顾段落级 exact match
   - 结果输出既用于对比不同融合策略，也可用于提交

### 7.3 现有方案优势
- 兼容多证据字段，能处理文本、表格标题、图像标题和图像路径
- 架构模块化，支持三种 fusion 方案
- 与官方评估脚本对接，结果可信
- 支持本地 `deberta-v3-base` 离线加载，适配无外网环境

## 8. 当前进展
### 8.1 已完成
- `Track1SentenceDataset` 已完成新旧 schema 兼容
- `collate_fn` 已支持图像 tensor 堆叠
- `EvidenceFusionModel` 与 `EvidenceEncoder` 已搭建完毕
- `fusion.py` 已实现 `MeanFusion`, `AttentionFusion`, `HMEFFusion`
- `experiments/run_experiment.py` 现已支持本地 `deberta-v3-base` 加载
- `results.csv` 已修复为追加模式，避免覆盖历史结果
- 本地 `models/deberta-v3-base` 能在训练脚本中加载

### 8.2 当前状态
- 当前实验流程已能在 GPU/CPU 上实际跑通 DeBERTa 消融实验
- 训练结果目录会保存每个实验的 `config.yaml`, `train.log`, `metrics.json`, `model_epoch*.pt`
- 当前 `use_visual` 机制已初步接入，但需要进一步验证与完整实验配置

### 8.3 已验证事项
- 本地模型目录可被 `AutoTokenizer.from_pretrained(..., use_fast=False)` 加载
- `HFEncoder` 可以从本地 DeBERTa 权重加载并执行 forward
- 训练循环已正常执行，模型未再 fallback 到 LiteEncoder

## 9. 当前问题与后续工作
### 9.1 需要补强的点
- `VisualEncoder` 需要进一步在配置和实验流程中完整接入
- `track1/train.py` 与 `experiments/run_experiment.py` 需要统一本地 tokenizer/模型加载策略
- 需要增加验证集的可视化分析输出（如 `confusion_matrix.csv`、`per_class_f1.md`）
- 需要补充单元测试覆盖 `Track1SentenceDataset`、`fusion.py`、`experiments/run_experiment.py`

### 9.2 未来计划
1. 修复 `AutoTokenizer` 加载回退逻辑，保证离线加载稳定
2. 在实验配置中增加 `use_visual: true`，跑通图像融合实验
3. 运行 `deberta_ablation.yaml` 三种 fusion 对比
4. 汇总实验指标，生成 `summary.csv` 和 `analysis.md`
5. 撰写最终 Track1 报告，说明最佳融合方案与参数

## 10. 关键参数与运行命令
### 10.1 核心数据处理参数
- `max_length`: 文本序列最大长度，默认 256/512
- `batch_size`: 训练 batch size，实验默认 8
- `lr`: 学习率，实验默认 `2e-5`
- `epochs`: 训练轮数，实验默认 2
- `class_weight`: 是否启用类别权重
- `focal_loss`: 是否启用 FocalLoss
- `focal_gamma`: FocalLoss gamma，默认 2
- `use_visual`: 是否启用图像输入

### 10.2 建议命令
```bash
cd /root/autodl-tmp/my_projects/NLPCC-2026-Task10-Science
PYTHONPATH=. python experiments/run_experiment.py \
  --config experiments/configs/deberta_ablation.yaml \
  --train-data outputs/track1/train.jsonl \
  --val-data outputs/track1/val.jsonl \
  --output-dir experiments/output/deberta_ablation \
  --device cuda
```

如果需要，我可以继续补全这份文档的“图像融合实验配置版”，并把`use_visual`部分直接写进 `experiments/configs/deberta_ablation.yaml`。