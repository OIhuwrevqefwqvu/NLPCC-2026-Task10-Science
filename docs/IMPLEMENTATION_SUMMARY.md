# Implementation Summary

## 1. 项目总体目标

本项目面向 NLPCC 2026 Shared Task 10 的 Track 1，实现了一套可复现的 EvidenceFusion 句子级别分类实验框架。目标是构建一个：

- 支持证据多模态输入（文本、表格标题、图像标题）的句子级判定系统
- 支持多种融合策略的可插拔模型架构
- 兼容离线调试与在线 HF 模型训练两种模式
- 提供实验管理器、日志导出和分析模块

## 2. 已实现模块一览

### 2.1 数据与数据集

文件：`track1/dataset.py`

实现内容：

- `Track1SentenceDataset`
  - 直接读取 JSONL 格式数据
  - 支持新 schema 字段：
    - `text_evidence`
    - `table_caption`
    - `figure_caption`
    - `claim_sentence`
  - 向后兼容旧 schema：`evidence_bundle`
  - 按句子拆分输入，并构建单句训练样本
  - 支持 `separate_claim_evidence=True` 的 tokenization
- `build_evidence_text_from_fields`
  - 将多种证据字段融合成统一文本输入
- `collate_fn`
  - 支持联合输入和分离 claim/evidence 输入
  - 支持自动 padding

### 2.2 模型骨架

文件：
- `track1/fusion.py`
- `track1/loss.py`
- `track1/model.py`
- `track1/builder.py`

已实现内容：

- `MeanFusion`
  - 将多模态向量取平均
- `AttentionFusion`
  - 使用多头注意力融合证据模态向量
- `HMEFFusion`
  - 分层融合：先做模态自注意力，再做 claim 与证据记忆的交叉注意力
- `FocalLoss`
  - 支持 gamma 调整
  - 支持可选 alpha 加权
- `EvidenceFusionModel`
  - 以 claim embedding 和 evidence embedding 为输入
  - 通过 fusion 生成最终句子分类向量
- `builder.py`
  - 提供 fusion 构建函数
  - 支持轻量 debug 模型与 HF 模型构建切换

### 2.3 训练与评估

文件：`track1/train.py`

实现内容：

- 基于 HF 模型的训练管线，支持以下功能：
  - `--train-data` / `--val-data`
  - `--model-name`
  - `--fusion`（`mean` / `attention` / `hmef`）
  - `--batch-size` / `--lr` / `--epochs` / `--max-length`
- 使用 `Track1SentenceDataset` 进行句子级样本构建
- 通过 HF encoder 获取 claim 与 evidence 的 pooled embedding
- 将 pooled embedding 送入 `EvidenceFusionModel`
- 计算交叉熵损失并优化
- 在每个 epoch 结束后使用 `offline_eval.evaluate_track1` 进行验证
- 保存最佳模型权重与 `config.json`

### 2.4 实验管理器

文件：`experiments/run_experiment.py`

实现内容：

- 支持多实验配置执行：读取 `experiments/configs/experiments.yaml`
- 支持两种模式：
  - HF 模式：加载 `AutoTokenizer` + `HFEncoder`
  - Debug 模式：`FakeTokenizer` + `LiteEncoder`
- 支持融合方式开关：`fusion` 参数
- 支持实验参数自动转换：
  - `lr` / `focal_gamma` 转为 `float`
  - `epochs` 转为 `int`
- 训练循环、验证循环、模型 checkpoint 保存
- 结果日志自动导出：
  - `results.csv`
  - `results.md`
- 预测格式兼容 `offline_eval`，并自动转换标签字符串
- 兼容旧 gold 格式，自动将 legacy `labels` 转换成 `sentence_label`

### 2.5 分析工具

文件：`analysis/analysis.py`

实现内容：

- `confusion_matrix`
  - 生成 Track1 标签级别混淆矩阵
- `per_class_f1`
  - 计算每个类别的 precision/recall/f1
- `save_confusion_csv`
  - 导出 CSV 格式混淆矩阵
- `save_per_class_md`
  - 导出 Markdown 格式每类指标报告
- `extract_error_cases`
  - 根据 gold/pred 对齐，抽取错误预测案例

### 2.6 任务评估脚本

文件：`offline_eval/evaluate.py`

实现内容：

- Track1 和 Track2 官方评估工具
- Track1 支持：
  - `labels` / `sentence_label` 两种预测输入格式
  - 计算 sentence-level accuracy、macro-F1、paragraph exact match、综合 score
- 兼容 id 匹配与 line 匹配

## 3. 当前已完成功能清单

- ✅ Track1 数据读取与 schema 兼容处理
- ✅ 句子级样本构建与分句训练数据生成
- ✅ 多模态证据文本构建（文本+表格标题+图像标题）
- ✅ 可插拔 fusion 策略：Mean / Attention / HMEF
- ✅ EvidenceFusion 模型骨架与分类头
- ✅ HF encoder + pooled embedding 训练管线
- ✅ 训练脚本与验证脚本
- ✅ 实验管理器：自动运行多组实验并记录结果
- ✅ 结果输出：CSV / Markdown
- ✅ 预测与 gold 格式兼容处理
- ✅ 分析模块：confusion matrix、每类 F1、错误案例抽取
- ✅ Offline offline_eval 官方评估适配

## 4. 当前项目结构

- `track1/`
  - `dataset.py`：Track1 数据集与 collate
  - `fusion.py`：融合策略
  - `loss.py`：FocalLoss 等损失模块
  - `model.py`：EvidenceFusionModel
  - `builder.py`：模型与融合构造器
  - `train.py`：训练/验证入口
- `experiments/`
  - `run_experiment.py`：实验管理与结果记录
  - `configs/experiments.yaml`：实验配置（encoder/fusion/超参）
- `analysis/`
  - `analysis.py`：分析与报告工具
- `offline_eval/`
  - `evaluate.py`：官方评估逻辑
- `outputs/track1/`
  - 存放训练数据与模型输出

## 5. 示例运行方式

### 5.1 训练模型

```bash
PYTHONPATH=. python -m track1.train \
  --train-data outputs/track1/train.jsonl \
  --val-data outputs/track1/val.jsonl \
  --model-name microsoft/deberta-v3-base \
  --fusion hmef \
  --output-dir outputs/track1/model_hmef \
  --batch-size 8 --epochs 3 --max-length 512
```

### 5.2 运行实验管理器

```bash
PYTHONPATH=. python experiments/run_experiment.py \
  --train-data outputs/track1/train.jsonl \
  --val-data outputs/track1/val.jsonl \
  --output-dir experiments/output \
  --device cpu
```

### 5.3 生成分析报告

当前分析模块已完成基础导出功能，但需要在实验管线中进一步接入。可在后续补充脚本调用。

## 6. 当前限制与后续建议

- ⚠️ HF 模型下载依赖网络/代理；当前离线调试已经支持 `FakeTokenizer` + `LiteEncoder`。
- ⚠️ `track1/train.py` 目前直接使用 HF 模型计算 pooled embedding，尚未将 `EncoderWrapper.load_pretrained` 完整统一。
- ⚠️ 实验结果分析需要把 `analysis/analysis.py` 与 `experiments/run_experiment.py` 的输出进一步集成，生成完整 markdown 报告。
- 下一步建议：
  1. 完善 class weight / FocalLoss 配置与训练支持
  2. 将 `experiments/run_experiment.py` 输出补全为 `confusion_matrix.csv`、`per_class_f1.md`、`error_cases.jsonl`
  3. 增加单元测试覆盖 `Track1SentenceDataset` 和 `Fusion` 模块

## 7. 结论

当前项目已经完成了 Track1 句子级分类实验的关键框架：

- 数据读取与 schema 兼容
- 模型构建与多种 fusion 策略
- 可运行训练和验证流程
- 统一实验管理与记录
- 基础分析工具

如果你希望，我也可以继续直接生成“当前完成功能清单”的中文 README 版，或把这个实现总结进一步扩展成完整的“实验报告模板”。
