# 2026 实验重设计

> 对比基线：**B0/E5 legacy** Score 0.493  
> 失败对照：**E7 full** Score 0.129  
> 更新时间：2026-07-05

---

## 1. 实验编号

| ID | 名称 | 检索 profile | 分类器 | 输出 |
|----|------|--------------|--------|------|
| **B0** | E5 legacy | legacy | flat | `dev300_hybrid.jsonl` ✅ 0.493 |
| **B1** | 2026-base | **2026** | flat | `dev300_b1_2026_flat.jsonl` |
| B1+R | 2026 + rerank | 2026 + bge-reranker-v2-m3 | flat | `dev300_b1_2026_rerank.jsonl` |
| **E7′** | conservative agentic | legacy/2026 | agentic conservative | `dev300_e7p_*.jsonl` |
| E7 full | （已完成，negative） | legacy | agentic full | 0.129 |
| **E8** | LoRA Qwen2.5-3B | — | LoRA | `dev300_lora_qwen3b.jsonl` |
| M1 | selective OCR | 2026 | flat + ocr≥80 | `dev300_b1_selocr.jsonl` |

### 检索 profile

| profile | BGE | SPECTER | Rerank |
|---------|-----|---------|--------|
| legacy | bge-small-en-v1.5 | allenai-specter | ms-marco-MiniLM |
| **2026** | **bge-m3** | **specter2_base** | **bge-reranker-v2-m3** |

---

## 2. 运行命令

```bash
cd baseline
chmod +x scripts/run_2026_experiments.sh

# 恢复 E8 训练
bash scripts/run_2026_experiments.sh e8-resume

# B1 新基线
bash scripts/run_2026_experiments.sh b1

# E7′ 保守 Agentic
bash scripts/run_2026_experiments.sh e7p

# E7′ + 2026 检索
bash scripts/run_2026_experiments.sh e7p-2026
```

或手动：

```bash
python run.py --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_b1_2026_flat.jsonl \
  --retrieval hybrid --retrieval-profile 2026 --classifier flat \
  --eval --gold outputs/dev_split_300/dev.jsonl

python run.py ... --classifier agentic --agentic-mode conservative
```

---

## 3. 对比逻辑

| 对比 | 验证 |
|------|------|
| B0 vs B1 | 2026 embedding 是否提升检索/Score |
| B0 vs E7′ | conservative verify 是否优于 E7 full |
| B1 vs E7′-2026 | 完整 2026 栈 |
| B0 vs E8 | LoRA vs API LLM |
| B1 vs M1 | 选择性 OCR |

---

## 4. E7 vs E7′

| | E7 full | E7′ conservative |
|--|---------|------------------|
| suspected_negative | ✅ | ✅ |
| decompose_verify | ✅（误触发多） | ❌ |
| dev300 Score | 0.129 | TBD |

---

## 5. 论文 Table（填数后）

| ID | Score | Macro-F1 | PEM |
|----|-------|----------|-----|
| B0 E5 | 0.493 | 0.285 | 0.700 |
| B1 | — | — | — |
| E7′ | — | — | — |
| E8 | — | — | — |
| E7 full | 0.129 | 0.206 | 0.053 |

---

## 6. 相关文件

- `src/retrieval/profiles.py` — profile 定义
- `run.py` — `--retrieval-profile`, `--agentic-mode`
- `scripts/run_2026_experiments.sh` — 批量入口
