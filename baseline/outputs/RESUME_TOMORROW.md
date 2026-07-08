# 恢复记录 — 2026-07-05（已恢复）

## 进行中

- **E8 QLoRA** 已从 checkpoint-1600 续训（~53% → 100%），PID 见 `ps aux | grep train_lora`
- **E7′ conservative** dev300 推理中 → `outputs/dev300_e7p_conservative.jsonl`

## E8 续训说明

cu121 环境 torch 最高 2.5.1，`train_lora.py` 已加入本地 checkpoint 续训补丁（`check_torch_load_is_safe` + `weights_only=False`）。

```bash
bash scripts/run_2026_experiments.sh e8-resume
# 或
nohup python finetune/train_lora.py \
  --config finetune/configs/qwen25_3b_lora.yaml \
  --resume-from outputs/lora/checkpoints/qwen25_3b/checkpoint-1600 \
  >> outputs/lora/train.log 2>&1 &
```

训练完成后：

```bash
bash scripts/run_e8_lora_eval.sh
```

## 2026 实验矩阵

```bash
bash scripts/run_2026_experiments.sh help
# b1 | b1-rerank | e7p | e7p-2026 | sel-ocr | e8-resume | e8-eval
```

## 已完成（无需重跑）

- **E5** 基线 → Score **0.493**
- **E7 full** → Score **0.129**（负结果）

## 日志

- E8：`outputs/lora/train.log`
- E7′：`outputs/e7p_conservative.log`
