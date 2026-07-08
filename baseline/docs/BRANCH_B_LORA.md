# E8: LoRA Instruction Tuning（论文主实验）

> 实验编号 **E8** · 详见 `docs/PAPER_EXPERIMENTS.md`  
> **训练进度快照**：2026-07-05 09:16 · step **~2027 / 3003（~67%）** · 续训运行中

## 训练进度（实时）

| 项目 | 状态 |
|------|------|
| **总步数** | 3003（3 epoch × 16009 samples / effective batch 16） |
| **当前步数** | ~2027 / 3003（**~67%**） |
| **当前 epoch** | ~2.0 / 3 |
| **已保存 checkpoint** | `checkpoint-1600`（暂停点）→ `checkpoint-1800` → `checkpoint-2000` |
| **final adapter** | 尚未生成（训练完成后写入 `outputs/lora/checkpoints/qwen25_3b/final/`） |
| **dev300 评估** | 未跑（等 `final/` 后执行 `bash scripts/run_e8_lora_eval.sh`） |
| **进程** | `python finetune/train_lora.py ... --resume-from checkpoint-1600` |
| **日志** | `outputs/lora/train.log` |

### checkpoint-2000 指标（step 2000 eval）

| 指标 | 值 |
|------|-----|
| train loss | 1.066 |
| train token accuracy | 0.751 |
| eval loss | 1.602 |
| eval token accuracy | 0.678 |
| learning rate | ~6.9e-5（warmup 后衰减中） |

### 时间线

| 时间 | 事件 |
|------|------|
| 2026-07-04 | 首次启动 QLoRA，跑到 checkpoint-1600（~53%，step 1654） |
| 2026-07-05 凌晨 | 用户暂停训练 |
| 2026-07-05 08:46 | 从 checkpoint-1600 续训；修复 torch 2.5 无法 `torch.load` optimizer/rng 的问题 |
| 2026-07-05 09:01 | 保存 checkpoint-1800 |
| 2026-07-05 09:15 | 保存 checkpoint-2000 |
| 2026-07-05 09:16+ | 继续向 step 3003 推进，预计剩余 ~1h |

### 续训修复（2026-07-05）

cu121 环境 **torch 最高 2.5.1**，新版 transformers 要求 torch≥2.6 才能加载 `.pt` checkpoint。已在 `finetune/train_lora.py` 加入本地可信 checkpoint 续训补丁：

1. 关闭 `check_torch_load_is_safe`（import_utils / utils / trainer 三处）
2. 将 `torch.load(..., weights_only=True)` 降级为 `weights_only=False`（仅用于本地 optimizer / rng_state）

推理侧同类问题见 `src/utils/torch_compat.py`（加载 SPECTER2 等非 safetensors 权重）。

```bash
# 续训
bash scripts/run_2026_experiments.sh e8-resume

# 训练完成后评估
bash scripts/run_e8_lora_eval.sh
```

---

## 目标

在 **train3033** 上对开源 LLM 做 **QLoRA SFT**，prompt 与 **E5 flat** 完全对齐，验证集用 **dev300** + `offline_eval`。

与 E7 Agentic（API 无训练）并列，同为论文 **§5 Main Results** 核心行。

## 已完成工作（脚手架 → 训练）

| 阶段 | 内容 | 产出 |
|------|------|------|
| 脚手架 | `finetune/` 目录、config、prompt 对齐 E5 | `train_lora.py`, `infer_lora.py`, `dataset_builder.py` |
| 数据 | train3033 → SFT messages；多标签取最严重负类 | `outputs/lora/train_sft.jsonl`（16009）, `dev_sft.jsonl`（1538） |
| 模型 | 本地 Qwen2.5-3B-Instruct + 4-bit QLoRA | `/root/autodl-tmp/models/Qwen2.5-3B-Instruct` |
| 训练 v1 | 3 epoch SFT，跑到 step 1654 暂停 | `checkpoint-1600` |
| 续训修复 | torch 2.5 加载 `.pt` checkpoint 补丁 | `finetune/train_lora.py` `_allow_torch_load_for_resume()` |
| 训练 v2 | 2026-07-05 从 1600 续训 | `checkpoint-1800`, `checkpoint-2000`，进行中 |
| 评估脚本 | dev300 推理 + offline_eval | `scripts/run_e8_lora_eval.sh`（**未执行**） |

**尚未完成**：step 3003 跑满 → 保存 `final/` → dev300 出 Score/Macro-F1/PEM。

## E8 v2a（当前主线：先治塌缩，无 Hybrid）

| 组件 | 设置 |
|------|------|
| 证据 | **full bundle**（与 v1 相同，便于对比） |
| 平衡 | **先 balance 再 materialize**（~1050 训练句） |
| 监督 | **label-only**（无短推理，变量更少） |
| Hybrid | **不做**（留给 E8 v3） |

```bash
bash scripts/run_e8_v2a.sh all
```

产出：`outputs/lora/v2a/`、`outputs/dev300_lora_v2a_qwen3b.jsonl`

## E8 v3（条件实验：v2a 负类 recall > 0 后再跑）

在 v2a 最优配置上加 Hybrid top-5（复用 `build_lora_dataset_v2.py` + `run_e8_v2.sh`）。

---

## E8 v2（已搁置：Hybrid+平衡+短推理一体）

变量混杂，不利于论文因果；见分步 v2a → v3。

---

针对 E8 v1「全 Supported 塌缩」的三项修复：

| 组件 | E8 v1 | **E8 v2** |
|------|-------|-----------|
| 证据 | full bundle flatten | **Hybrid top-5**（与 E5 相同 BM25+BGE+SPECTER+RRF） |
| 采样 | 全量 (~94% Supported) | **先平衡再检索**：负类 150/类 + Supported 4×上限，仅 ~1050 句跑 Hybrid |
| 监督 | 仅输出 label | **Reason + Label** 两行短模板推理 |
| 推理 | full bundle | **hybrid_top5** + `parse_short_label` |

### 命令

```bash
# 1. 构建 SFT（train3033 较慢，需 GPU/encoder）
bash scripts/run_e8_v2.sh build

# 2. QLoRA 训练
bash scripts/run_e8_v2.sh train

# 3. dev300 推理 + 评估
bash scripts/run_e8_v2.sh infer
bash scripts/run_e8_v2.sh eval

# 或一键（耗时长）
bash scripts/run_e8_v2.sh all
```

### 产出路径

| 文件 | 说明 |
|------|------|
| `outputs/lora/v2/train_sft.jsonl` | 平衡后训练集 |
| `outputs/lora/v2/dev_sft.jsonl` | dev300 hybrid 证据（不 balance） |
| `outputs/lora/checkpoints/qwen25_3b_v2/final/` | adapter |
| `outputs/dev300_lora_v2_qwen3b.jsonl` | 预测 |
| `finetune/configs/qwen25_3b_lora_v2.yaml` | 超参 |

### 实现文件

- `finetune/evidence_hybrid.py` — 句级 hybrid 检索
- `finetune/balance.py` — 负类过采样
- `finetune/prompts.py` — `format_short_assistant` / `parse_short_label`
- `scripts/build_lora_dataset_v2.py` — 数据构建 CLI
- `scripts/run_e8_v2.sh` — 端到端脚本

---

## 目录结构

```
baseline/finetune/
├── configs/
│   ├── qwen25_3b_lora.yaml    # 默认（~16GB 4-bit）
│   └── qwen25_7b_lora.yaml    # 大模型
├── dataset_builder.py         # JSONL → SFT messages
├── train_lora.py              # TRL SFTTrainer + PEFT
├── infer_lora.py              # 加载 adapter 推理
├── config.py
├── labels.py                  # 多标签 → 单训练标签
├── prompts.py                 # 复用 E5 system/user prompt
└── requirements.txt
```

## 数据划分

| 集合 | 路径 | 规模 |
|------|------|------|
| 训练 | `outputs/dev_split_300/train.jsonl` | 3033 claims / ~16009 sentences |
| 验证 | `outputs/dev_split_300/dev.jsonl` | 300 claims / 1538 sentences |

**注意**：与 `track1/prepare.py` 的 90/10 划分不同，LoRA 统一用 baseline 的 seed=42 划分，便于与 E5（0.493）对比。

### 证据策略（v0 脚手架）

- `full_bundle`：flatten 全部 caption + text（**无检索**，快速建集）
- 后续可扩展：`hybrid_top5` 预检索缓存（对齐 E5 推理管线）

### 多标签 gold

`sentence_label.types` 可能多个；训练取 **最严重负类**（Contradiction > UE > Scope > Causal > Supported）。

## 快速开始

```bash
cd baseline

# 1. 依赖
pip install -r requirements.txt
pip install -r finetune/requirements.txt

# 2. 脚手架冒烟（无需 GPU）
python scripts/test_lora_scaffold.py

# 3. 导出 SFT 数据
python scripts/build_lora_dataset.py

# 4. 检查训练配置（不下载模型）
python finetune/train_lora.py --dry-run

# 5. 训练（需 GPU + HF 模型）
python finetune/train_lora.py --config finetune/configs/qwen25_3b_lora.yaml

# 6. 推理 + 评估
python finetune/infer_lora.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_lora_qwen3b.jsonl \
  --adapter outputs/lora/checkpoints/qwen25_3b/final

python ../offline_eval/evaluate.py \
  --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_lora_qwen3b.jsonl
```

## 默认超参（3B）

| 参数 | 值 |
|------|-----|
| base | Qwen2.5-3B-Instruct |
| LoRA r / α | 16 / 32 |
| 4-bit QLoRA | 是 |
| epochs | 3 |
| lr | 2e-4 |
| max_seq_len | 2048 |
| effective batch | 2 × 8 accum = 16 |

## 与 E5 / track1 DeBERTa 对比

| 路线 | 技术 | dev300 Score |
|------|------|--------------|
| E5 | API LLM + Hybrid Retrieval | **0.493** |
| track1 DeBERTa | 全量微调 EvidenceFusion | ~0.10 |
| Branch B LoRA | QLoRA + E5 prompt | TBD |

## 后续扩展（未实现）

1. **Hybrid 预检索证据**：离线跑 train3033 检索，写入 `evidence_cache.jsonl`
2. **Reasoning SFT**：CoT 格式（claim → evidence → label）
3. **DeepSeek-R1-Distill-7B** 配置
4. **合并 adapter** 导出单文件便于部署
5. **DPO / 对比学习**：hard negative 来自 Agentic override 日志

## 相关文档

- `docs/BRANCH_A_AGENTIC.md` — Branch A
- `docs/DATA_PIPELINE.md` — dev300/train3033 划分
- `docs/IMPLEMENTATION_ROADMAP.md` — 全项目进度
