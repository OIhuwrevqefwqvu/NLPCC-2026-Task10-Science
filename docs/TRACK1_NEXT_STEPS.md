# Track 1 下一步操作

## 1. 当前状态

你当前已完成：

- `track1/prepare.py` 已完成并可执行
- `track1/model.py` 已完成并可执行
- `track1/train.py` 已完成并可执行
- `track1/predict.py` 已完成并可执行
- `docs/TRACK1_PLAN.md` / `docs/TRACK1_DATA_PREP.md` / `docs/TRACK1_TRAINING.md` / `docs/TRACK1_README.md` 已存在

未完成：

- 运行数据准备脚本生成训练/验证数据
- 运行训练脚本训练模型
- 运行预测脚本生成预测结果
- 运行 `offline_eval` 评测并验证 Macro-F1 / PEM

## 2. 环境安装

先安装模型训练依赖：

```bash
pip install torch transformers tqdm
```

如果你使用 GPU，并且已经安装了 CUDA 版本，请确保 `torch` 与 CUDA 版本兼容。

## 3. 第一步：数据准备

`track1/prepare.py` 不能直接单独运行，必须带上参数；如果只运行 `python track1/prepare.py`，会报错提示缺少必需参数。

使用原始 Track 1 开发集生成训练集和验证集：

```bash
python track1/prepare.py \
  --source data/traindev-track-1.jsonl \
  --train-output outputs/track1/train.jsonl \
  --val-output outputs/track1/val.jsonl \
  --stats-output outputs/track1/stats.json \
  --val-split 0.1 \
  --seed 42
```

如果你想查看参数说明，可以运行：

```bash
python track1/prepare.py --help
```

确认输出文件是否生成：

- `outputs/track1/train.jsonl`
- `outputs/track1/val.jsonl`
- `outputs/track1/stats.json`

如果需要快速验证，可执行：

```bash
head -n 3 outputs/track1/train.jsonl | sed -n '1,20p'
cat outputs/track1/stats.json
```

## 4. 第二步：训练模型

训练命令示例：

```bash
python track1/train.py \
  --train-data outputs/track1/train.jsonl \
  --val-data outputs/track1/val.jsonl \
  --model-name bert-base-chinese \
  --output-dir outputs/track1/model \
  --batch-size 8 \
  --lr 2e-5 \
  --epochs 3 \
  --max-length 512
```

如果你希望使用更强模型，将 `--model-name` 改为 `deberta-v3-large` 或 `roberta-large`。

训练输出：

- `outputs/track1/model/config.json`
- `outputs/track1/model/pytorch_model.bin`
- `outputs/track1/model/tokenizer.json`
- 其他 tokenizer 文件

## 5. 第三步：生成预测

使用训练好的模型对验证集生成预测：

```bash
python track1/predict.py \
  --model-dir outputs/track1/model \
  --input outputs/track1/val.jsonl \
  --output outputs/track1/pred.jsonl \
  --batch-size 8 \
  --max-length 512
```

预测输出：

- `outputs/track1/pred.jsonl`

输出格式：

```json
{
  "id": "track1-000001",
  "labels": ["Supported", "Unsupported Entity", ...]
}
```

## 6. 第四步：离线评估

使用现有评测脚本验证预测结果：

```bash
python offline_eval/evaluate.py --track 1 --gold outputs/track1/val.jsonl --pred outputs/track1/pred.jsonl --match id
```

如果评测脚本有额外参数，请参考 `offline_eval/README.md` 或 `python offline_eval/evaluate.py --help`。

## 7. 结果检查

请重点核对：

- `outputs/track1/pred.jsonl` 中每个样本 `id` 与 `outputs/track1/val.jsonl` 对应
- 每条预测的 `labels` 数量与原样本 `sentences` 数量一致
- 评测结果包含 `Macro-F1` 和 `PEM`

## 8. 继续研发方向

完成以上四步后，推荐继续做：

- 使用 `deberta-v3-large` 或 `roberta-large` 训练更强模型
- 将 `evidence_bundle` 文本增强到输入中
- 添加段落级一致性后处理以提升 PEM
- 生成多模态说明文档，标记 `table_caption` / `image_caption` 处理方式

## 9. 文档链接

- `docs/TRACK1_DATA_PREP.md`
- `docs/TRACK1_TRAINING.md`
- `docs/TRACK1_README.md`
- `docs/TRACK1_PLAN.md`
