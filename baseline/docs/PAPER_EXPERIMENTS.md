# 论文实验设计（含 E7 Agentic + E8 LoRA）

> 更新时间：2026-07-05  
> 用途：论文 Experiments 章节直接对照；所有 dev300 实验统一 seed=42 划分。

---

## 1. 实验编号总表

| ID | 名称 | 检索 | 分类器 | 训练 | 证据 | 输出文件 | 论文角色 |
|----|------|------|--------|------|------|----------|----------|
| E0 | BM25 + Record | BM25 | flat (record) | — | bundle | `traindev_predictions.jsonl` | 全量弱基线† |
| **E5** | **Hybrid + Flat** | Hybrid | flat (sentence) | — | retrieved top-5 | `dev300_hybrid.jsonl` | **主基线** |
| E6 | + Rerank | Hybrid+CE | flat | — | retrieved | `dev300_hybrid_rerank.jsonl` | Ablation：重排 |
| P3 v2 | Cascade | Hybrid+CE | cascade | — | retrieved | `dev300_cascade_v2.jsonl` | Ablation：多阶段 |
| P3.5 | Conditional | Hybrid+CE | hybrid | — | retrieved | `dev300_conditional.jsonl` | Ablation：rerank 门控 |
| E5+OCR | + Full OCR | Hybrid | flat | — | caption+OCR | `dev300_hybrid_ocr.jsonl` | Ablation：多模态 |
| **E7** | **Agentic Verify** | Hybrid | agentic | — | retrieved | `dev300_agentic.jsonl` | **主实验：按需验证（negative result）** |
| **E8 v1** | **LoRA SFT** | — | LoRA-3B | train3033 | full bundle | `dev300_lora_qwen3b.jsonl` | 塌缩基线 Score **0.438** |
| **E8 v2a** | **LoRA + Balance** | — | LoRA-3B | train3033† | full bundle | `dev300_lora_v2a_qwen3b.jsonl` | **隔离：类别平衡+label-only** |
| E8 v3 | LoRA + Hybrid | Hybrid | LoRA-3B | train3033 | hybrid top-5 | `dev300_lora_v3_qwen3b.jsonl` | 条件：v2a 负类 recall>0 后再跑 |
| ~~E8 v2~~ | ~~LoRA+Hybrid 一体~~ | — | — | — | — | — | **已弃用**（变量混杂，改分步 v2a→v3） |
| **E9** | **Encoder Classifier** | Hybrid | DeBERTa-v3 | train3033† | hybrid top-5 | `dev300_encoder_deberta.jsonl` | **主实验：判别式第三条路线** Score **0.438** |
| R9 | Hybrid-2026 | BM25+BGE-M3+SPECTER2 | flat | — | retrieved | `dev300_hybrid_r9.jsonl` | Ablation：检索现代化（原 E9） |
| **E10** | **GRACE** | Hybrid | guideline-routed checklist | — | hybrid top-5 | `dev300_grace.jsonl` | **核心 Method：Guideline-Routed Asymmetric Checklist** |
| E10−W | GRACE w/o Witness | Hybrid | checklist | — | hybrid top-5 | `dev300_grace_nowitness.jsonl` | Ablation：witness gate（预期复现 E7 趋势） |
| E10−R | GRACE w/o Router | Hybrid | flat-triggered 1-probe | — | hybrid top-5 | TBD | Ablation：Router 必要性 |
| E10-SFT | GRACE + Probe LoRA | Hybrid | checklist + 1.5B adapters | train3033 | hybrid top-5 | TBD | 可选：Week 2 效率/部署行 |
| **E11** | **Guideline Probe LoRA** | Hybrid | 4× binary probe SFT | train3033 | hybrid top-5 | `dev300_lora_e11_probe.jsonl` | **非对称 probe 微调（替代 E8 5-class）** |

† E0 在全量 3333 + record 模式，**不与 dev300 比绝对 Score**。  
‡ E8 v0：训练/推理均用 flatten 全 bundle（未接 Hybrid 检索）；论文中如实写 limitation，E8b 可写 future work。

---

## 2. 论文里怎么写三节实验

### §5.2 Main Results（主表）

**Table 1** 主对比：**E5 vs E10 (GRACE)**；辅以 E8/E9 三范式、E7 negative result；ablation 含 E10−Witness。

```
E5   → RAG + Flat API LLM（prior / 提交基线）
E10  → GRACE（核心 Method：rubric checklist + witness gate）
E8   → RAG + QLoRA（monolithic SFT 塌缩对照）
E9   → RAG + DeBERTa（判别式塌缩对照）
E7   → Agentic decompose（ungrounded override 对照）
E10−W → 无 witness gate（机制 ablation，对标 E7 失败模式）
E6 / P3.5 / E5+OCR → 检索/多阶段 ablation
```

### §5.3 Ablation Studies

| 对比 | 验证的问题 |
|------|------------|
| E5 vs E6 | Rerank 是否有用 |
| E5 vs P3 v2 | Cascade vs Flat |
| E5 vs P3.5 | Rerank 置信度门控 verify |
| E5 vs E5+OCR | 全量 OCR |
| **E5 vs E7** | **关键词+分解 Agentic 是否提升 Score/PEM** |
| **E5 vs E8** | **LoRA 能否接近/超过 API LLM** |
| **E5 vs E9** | **判别式 Encoder  vs 生成式 LLM** |
| **E8 vs E9** | **同任务下生成式微调 vs 判别式微调** |
| **E5 vs E10** | **Flat 5-way vs GRACE falsification protocol** |
| **E10 vs E10−W** | **Witness gate 是否必要（E7 机制对照）** |
| **E7 vs E10** | **Open decompose vs rubric checklist** |

### §5.4 Analysis

| 实验 | 分析内容 | 脚本/产出 |
|------|----------|-----------|
| E7 | trigger 比例、override 正误、vs E5 | `scripts/analyze_agentic.py` → `docs/E7_AGENTIC_ANALYSIS.md` |
| E8 | train loss、per-class F1、与 E5 错误重叠 | `outputs/e8_lora_eval.txt` |
| 共用 | 稀有类 F1、PEM 失败案例 | `docs/RESULTS_ANALYSIS.md` §2.1 |

---

## 3. E7 Agentic — 论文描述模板

**方法（Method §4.5）**

在 E5 flat 之上增加保守 Agentic 层：

1. **flat_direct**：flat=Supported 且无 suspicion 关键词 → 输出与 E5 相同  
2. **suspected_negative**：flat≠Supported → 对该标签做 YES/NO；NO 则 revert Supported  
3. **decompose_verify**：flat=Supported 且含 figure/accuracy/compared 等 → LLM 分解原子 claim → 定向验证  

不依赖 rerank 分数（区别于 P3.5）。

**实验设置**

```bash
HF_HUB_OFFLINE=1 python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_agentic.jsonl \
  --classifier agentic \
  --retrieval hybrid \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

**需报告指标**

- Score / Macro-F1 / PEM / 句准确率（官方 eval）
- flat_direct 占比（= 与 E5 相同路径的比例）
- verify 触发率；corrected vs worsened（`analyze_agentic.py`）
- 平均 LLM 调用次数/句（从 `[infer] agentic:` 日志或 decisions 统计）

---

## 4. E9 Encoder Classifier — 第三条路线

**原则**：与 E5 **同 Hybrid top-5 检索**；训练用 balance-first（同 E8 v2a）；评估 dev300 seed=42。

| 步骤 | 内容 |
|------|------|
| 输入 | `Claim + Sentence + Retrieved Evidence`（DeBERTa 单序列） |
| 模型 | `DeBERTa-v3-base`（本地 `models/deberta-v3-base`） |
| 训练 | 3 epoch，class_weight，~3000 平衡句 |
| 输出 | `outputs/dev300_encoder_deberta.jsonl` |

```bash
bash scripts/run_e9.sh build    # Hybrid 物化 (~10–30 min)
bash scripts/run_e9.sh train    # ~15–30 min on 4090
bash scripts/run_e9.sh infer && bash scripts/run_e9.sh eval
```

**论文叙事**：E9 代表「证据匹配式分类」；与 E5/E8 的「语言模型式分类/推理」形成架构对照。旧 track1 EvidenceFusion（Score ~0.10）因 full bundle + split 不一致而弃用；E9 为 E5 对齐重跑。

---

## 5. E8 LoRA — 分步 Ablation（论文主线）

**原则**：先隔离类别塌缩（v2a），v2a 负类 recall > 0 后再跑 Hybrid（v3）。

| 步骤 | ID | 证据 | 平衡 | 监督 | dev300 Score |
|------|-----|------|------|------|--------------|
| 1 | E8 v1 | full | ✗ | label | **0.438** / F1 **0.194** |
| 2 | **E8 v2a** | full | ✓ 先平衡 | label-only | **0.451** / F1 **0.215** |
| 3 | E8 v3 | hybrid | ✓ | 同 v2a | 条件跑 |

```bash
bash scripts/run_e8_v2a.sh build   # ~1 min → 3000 平衡训练句
bash scripts/run_e8_v2a.sh train   # ~45 min
bash scripts/run_e8_v2a.sh infer && bash scripts/run_e8_v2a.sh eval
```

**v2a 成功标准**：≥2 负类 recall > 0；Macro-F1 > 0.25 → 再启动 E8 v3。

**Limitation**：v2a 故意不对齐 E5 Hybrid，用于隔离平衡效应；v3 再对齐检索。

---

## 5. 论文 Table 1 LaTeX 骨架（填数后直接用）

```latex
\begin{table}[t]
\centering
\caption{Dev300 results (seed=42, $n$=300 claims, 1538 sentences).}
\begin{tabular}{llccccc}
\toprule
ID & Classifier & Train & Score & Macro-F1 & PEM \\
\midrule
E5  & Flat LLM (API)      & --   & 0.493 & 0.285 & 0.700 \\
E8  & LoRA Qwen2.5-3B     & SFT  & 0.451 & 0.215 & 0.687 \\
E9  & DeBERTa-v3 + RAG    & FT   & 0.438 & 0.194 & 0.683 \\
E7  & Agentic (API)       & --   & 0.129 & 0.206 & 0.053 \\
\midrule
E6  & Flat + Rerank       & --   & 0.492 & 0.283 & 0.700 \\
P3.5& Conditional verify  & --   & 0.421 & 0.289 & 0.553 \\
E5+OCR & Flat + full OCR  & --   & 0.465 & 0.263 & 0.667 \\
\bottomrule
\end{tabular}
\end{table}
```

---

## 6. E10 GRACE — 核心 Method（详见 `docs/E10_GRACE.md`）

**一句话**：Supported 为默认假设 H₀；Guideline Router 激活 ≤2 个二元 checklist 探针；仅 witness 校验通过才拒绝 H₀。

**四阶段**：Flat Prior (E5) → Guideline Router → Witnessed Probe Bank (ENT/SCO/CAU/CON) → Asymmetric Fusion

**与 E7 机制差异**：rubric 路由（非关键词 decompose）+ 强制 witness（无 quote 不 override）

```bash
# 实现后
python run.py --classifier grace --retrieval hybrid \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_grace.jsonl \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

---

## 7. 论文叙事：E0–E9 → E10 的故事线

```
Introduction 贡献点：
  (1) 问题重形式化：faithfulness = evidence-grounded falsification
  (2) GRACE：guideline-routed checklist + witness gate + asymmetric fusion
  (3) 系统 ablation（E6/P3/E7/E8/E9）揭示失败根因，非单纯调模型

Discussion：
  - E7：605 override 中 534 改错 → ungrounded verification 失败
  - E8/E9：monolithic 5-way → Supported collapse
  - E10：witness gate 从机制上约束 override；目标 Macro-F1↑ 且 PEM 不崩
  - 提交基线仍为 E5（0.493）；E10 为论文 Method 主结果
```

---

## 8. 跑完实验后的检查清单

- [x] E7：`dev300_agentic.jsonl` 300 条 + Score **0.129**
- [x] E7：`python scripts/analyze_agentic.py` → `docs/E7_AGENTIC_ANALYSIS.md`
- [ ] E8：训练中 ~67%（step 2027/3003）；`final/` + `run_e8_lora_eval.sh` 待完成
- [ ] 更新 `docs/RESULTS_ANALYSIS.md` Table 加入 E7/E8 行
- [ ] 更新 `docs/IMPLEMENTATION_ROADMAP.md` 状态为 ✅
- [ ] Abstract / Conclusion 填入 E7/E8 最终数字

---

## 9. 相关文档

| 文档 | 内容 |
|------|------|
| `docs/RETRIEVAL_AND_SYSTEM_2026.md` | 检索是否过时、E9/E10/E11 升级路线 |
| `docs/PAPER_EXPERIMENTS.md` | **本文档** |
| `docs/E10_GRACE.md` | **E10 方法设计 + 4 probe 草案** |
| `docs/BRANCH_A_AGENTIC.md` | E7 实现细节 |
| `docs/BRANCH_B_LORA.md` | E8 实现细节 |
| `docs/RESULTS_ANALYSIS.md` | 全实验解读 |
| `docs/P3.5_CONVERGENCE_REPORT.md` | P3.5 负结果（E7 对照） |
