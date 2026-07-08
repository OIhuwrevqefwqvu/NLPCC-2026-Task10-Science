## 项目当前状态与详细执行计划

本文档记录截至 2026-07-03 的已完成工作、当前阻塞点、以及后续的逐步、可执行计划（含命令和验收标准）。目标是尽快在离线环境下成功运行 DeBERTa-v3-base 的 fusion 消融实验并验证 HMEF。

**一、已完成工作（复盘）**
- **数据与数据加载**: 已实现 `Track1SentenceDataset`，支持新字段与向后兼容，包含 `collate_fn` 与 `build_evidence_text_from_fields`。
- **EvidenceFusion 架构**: 实现了模块化融合层：`MeanFusion`、`AttentionFusion`、`HMEFFusion`，并在 `track1/fusion.py` 中可选调用。
- **HMEF**: 已实现基本 HMEF 模块并集成到模型中。
- **损失与加权**: 添加了 `FocalLoss`，训练脚本支持 `--class-weight` 与 `--focal-loss` 参数。
- **实验管理器**: `experiments/run_experiment.py` 支持多实验编排、保存 `config.yaml`、`metrics.json` 与绘图（若安装 `matplotlib`）。
- **配置**: 提供了 `experiments/configs/deberta_ablation.yaml`，包含 `mean`、`attention`、`hmef` 的设置与 class weight 配置。
- **本地模型准备**: 本地目录 `models/deberta-v3-base` 已存在，包含 `config.json`、`pytorch_model.bin`、`spm.model`、`tokenizer_config.json` 等；缺少 HF 默认的 `tokenizer.json`/`vocab.txt` 等（DeBERTa 使用 SentencePiece）。

**二、当前阻塞 / 风险（关键点）**
- AutoTokenizer/AutoModel 在无外网环境下若使用远程模型名会尝试联网，导致失败。必须让代码使用本地路径 `models/deberta-v3-base`。
- 现有本地模型缺少某些 tokenizer 快速/常规文件，但包含 `spm.model`（SentencePiece），因此需要确保 `AutoTokenizer.from_pretrained(local_dir, use_fast=False)` 或 `SentencePieceTokenizer` 能被正确触发。
- 实验输出（`experiments/output/...`）为空的原因是训练在模型加载阶段失败，中断运行。

**三、总体目标（验收标准）**
- 能在本地离线环境成功加载 DeBERTa-v3-base 的 tokenizer 与模型。
- 运行 `experiments/run_experiment.py` 中的 DeBERTa 消融配置并产出：每个实验的 `model.pt`（或 checkpoint）、`metrics.json`、`train.log`、以及 `loss_curve.png`/`f1_curve.png`（若可画图）。
- 输出包含 `metrics.json` 的最终 score >= 基线（如 CPU debug 版本），并能完成 HMEF 与其它融合方式的对比分析报告。

**四、详细逐步计划（可直接执行）**

步骤 0（短期准备，预估 0.5h）
- 目标：确认并记录当前文件与路径状态。
- 验证命令：
```
ls -la models/deberta-v3-base
python -c "from pathlib import Path; print(list(Path('models/deberta-v3-base').glob('*')))
```
- 验收：能看到 `spm.model`, `config.json`, `pytorch_model.bin`, `tokenizer_config.json`。

步骤 1（核心修复：模型/分词器加载，预估 0.5–1h）
- 目标：修改代码使训练/实验管理器在离线环境下使用本地模型目录。修改点：
  - `track1/train.py`、`track1/builder.py`、`experiments/run_experiment.py` 中调用 `AutoTokenizer.from_pretrained(...)` / `AutoModel.from_pretrained(...)` 的位置，传入本地路径（`models/deberta-v3-base`）或让命令行/配置支持覆盖 `encoder` 字段为本地路径。
  - 对于 SentencePiece-based tokenizer，确保调用时 `use_fast=False` 或直接传入 `spm.model`：
```
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('models/deberta-v3-base', use_fast=False)
```
- 验收：以下检查脚本能成功运行并打印加载信息：
```
python - <<'PY'
from transformers import AutoTokenizer, AutoModel
tk = AutoTokenizer.from_pretrained('models/deberta-v3-base', use_fast=False)
print(type(tk))
model = AutoModel.from_pretrained('models/deberta-v3-base')
print(model.config.hidden_size)
PY
```

步骤 2（补强：Tokenizer 回退与检查，预估 1h）
- 目标：在代码中添加健壮性检查与回退：
  - 若 `AutoTokenizer.from_pretrained(local_dir)` 抛异常，则尝试：
    - `from tokenizers import SentencePieceBPETokenizer` 或使用 `transformers` 的 `PreTrainedTokenizerFast.from_pretrained`（若可用）
    - 最后回退到项目内 `FakeTokenizer`（准确但低保真）并记录警告。
- 验收：训练脚本能在缺少快速 tokenizer 文件时仍启动（若回退会打印警告），并在日志中写明采用策略。

步骤 3（执行实验：DeBERTa 消融，预估每实验 1–6h 取决于设备）
- 目标：用 `experiments/configs/deberta_ablation.yaml` 运行三种 fusion 设置（`mean`, `attention`, `hmef`）。
- 推荐运行命令（示例，使用 CPU）：
```
python -m experiments.run_experiment --config experiments/configs/deberta_ablation.yaml --train-data outputs/track1/train.jsonl --val-data outputs/track1/val.jsonl --output-dir experiments/output/deberta_ablation --device cpu
```
- 若 GPU 可用，替换 `--device cuda` 并确保 `batch_size` 合理调大。
- 验收：每个实验子目录包含 `train.log`, `config.yaml`, `model.pt`（最佳或最后 checkpoint），`metrics.json`，以及 `loss_curve.png`、`f1_curve.png`（若安装 `matplotlib`）。

步骤 4（收集与分析，预估 1h）
- 目标：汇总 `metrics.json` 并生成对比表格/图表，重点指标为 `macro_f1`, `pem`, `score`。
- 自动化脚本（可放到 `experiments/`）：读取所有子目录的 `metrics.json` 并输出 `experiments/output/deberta_ablation/summary.csv`。
- 验收：生成 `summary.csv`，包含每个实验的主要指标与配置字段。

步骤 5（撰写分析报告并更新文档，预估 1h）
- 目标：基于 Step 4 的结果，撰写短报告，包含：
  - HMEF 与其他融合的对比（定量 + 关键观察）
  - 错误分析（若有）和后续建议（如调整融合超参、更多 evidence 扩增等）
- 输出：`experiments/output/deberta_ablation/analysis.md`，并将关键结论合并到 `docs/IMPLEMENTATION_SUMMARY.md`。

步骤 6（后续扩展，可选）
- 在本地 DeBERTa 基础上尝试更强 encoder（若许可）或更多 evidence 拼接/预处理实验。

**五、具体代码/配置变更建议（可直接 patch）**
- 在 `experiments/configs/deberta_ablation.yaml` 中，将 `encoder` 字段替换为本地路径：
```
encoder: "models/deberta-v3-base"
```
- 在 `experiments/run_experiment.py` 中，确保创建 `HFEncoder` 时，传递的模型名可以是本地目录（不做远程强制）。在 `AutoTokenizer.from_pretrained()` 加上 `use_fast=False` 的尝试分支。

示例修复片段（伪代码）：
```
try:
    tokenizer = AutoTokenizer.from_pretrained(exp.get('encoder'), use_fast=False)
except Exception:
    logger.warning('AutoTokenizer failed; falling back to FakeTokenizer')
    tokenizer = FakeTokenizer([args.train_data, args.val_data])
```

**六、时间线与优先级**
- 优先级 A（必须立即）：步骤 1、2（修复本地加载与 tokenizer 回退）。
- 优先级 B（在 A 完成后）：步骤 3（运行实验），Step 4、5 是输出与分析。
- 里程碑：
  - M1（T+0.5–1h）：本地模型能被加载并通过小脚本验证。
  - M2（T+1–2h）：实验能启动并跑完 1 个 epoch（或快速 debug run）。
  - M3（T+若干小时）：完成全部消融实验并产出分析报告。

**七、风险与缓解**
- 风险：模型文件不完整导致 tokenizer 初始化失败。缓解：优先使用 `use_fast=False` 并实现回退策略（FakeTokenizer）。
- 风险：训练耗时较长或内存/磁盘不足。缓解：先用 `--no-hf` 或 `use_hf=false` 在 LiteEncoder 上做快速 smoke tests，并用小数据集/少 epoch 验证流程。

---
文档由自动化脚本生成并写入 `docs/CURRENT_PLAN.md`，下一步我可以：
1) 现在实现代码修改（`AutoTokenizer` 回退与本地路径优先），并运行小规模验证；或
2) 仅按计划给出补丁并让你审阅。

祝进展顺利 — 需要我现在开始实现 Step 1 吗？
