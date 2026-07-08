# Track 1 训练与推理详细说明

## 1. 目的
本文件说明如何从 Track1 数据准备到模型训练再到预测推理，按每一步生成对应的输出和文档说明。

## 2. 环境依赖

需要安装：

- `torch`
- `transformers`
- `tqdm`

安装示例：

```bash
pip install torch transformers tqdm
```

## 3. 目录结构

关键文件：

- `track1/prepare.py`：生成训练/验证数据
- `track1/model.py`：数据集、标签映射与输入构造工具
- `track1/train.py`：训练模型
- `track1/predict.py`：生成 Track1 预测文件
- `docs/TRACK1_DATA_PREP.md`：数据准备说明
- `docs/TRACK1_IMPLEMENTATION.md`：任务与模型设计说明
- `docs/TRACK1_README.md`：Track1 运行说明
- `docs/TRACK1_FULL_IMPLEMENTATION.md`：整体实施方案

## 4. 步骤一：数据准备

### 操作说明

运行：

```bash
python track1/prepare.py \
  --source data/traindev-track-1.jsonl \
  --train-output outputs/track1/train.jsonl \
  --val-output outputs/track1/val.jsonl \
  --stats-output outputs/track1/stats.json \
  --val-split 0.1 \
  --seed 42
```

### 产生结果

- 训练集：`outputs/track1/train.jsonl`
- 验证集：`outputs/track1/val.jsonl`
- 统计信息：`outputs/track1/stats.json`

### 文档说明

相关文档：
- `docs/TRACK1_DATA_PREP.md`
- `docs/TRACK1_README.md`

## 5. 步骤二：训练模型

### 操作说明

训练命令示例：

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

### 产生结果

- 模型 checkpoint：`outputs/track1/model/`
- `config.json`, `pytorch_model.bin`, tokenizer 文件

### 文档说明

训练细节包括：
- `transformers` 模型加载
- `Track1SentenceDataset` 数据构建
- 交叉熵损失
- 验证集准确率监控

## 6. 步骤三：推理与评估

### 推理命令

```bash
python track1/predict.py \
  --model-dir outputs/track1/model \
  --input outputs/track1/val.jsonl \
  --output outputs/track1/pred.jsonl \
  --batch-size 8 \
  --max-length 512
```

### 评估命令

```bash
python offline_eval/evaluate.py --track 1 --gold outputs/track1/val.jsonl --pred outputs/track1/pred.jsonl --match id
```

### 评估说明

注意：
- `gold` 文件必须包含 `id` 字段
- `pred` 文件也必须包含 `id` 且与 `gold` 对齐
- 预测输出的 `labels` 数量必须与 `sentences` 数量一致

## 7. 后续拓展说明

### 7.1 证据增强

可将 `evidence_bundle` 中的 captions 和文本直接拼接到模型输入中，或单独编码后与句子融合。

### 7.2 段落一致性

为了提高 PEM，建议：
- 增加段落级后处理模块
- 或用结构化解码保证同一段落标签组合一致

### 7.3 多模态

如果你想进一步强化，可以将图像 `image_caption` 或外部视觉特征纳入训练。

## 8. 文档生成说明

本文件为 Track1 训练和推理的一步一步说明。每完成一个阶段，可同步更新：

- `docs/TRACK1_DATA_PREP.md`
- `docs/TRACK1_TRAINING.md`
- `docs/TRACK1_FULL_IMPLEMENTATION.md`

---
文件位置：docs/TRACK1_TRAINING.md