# P3 Cascade v2 实验结果与后续计划

> NLPCC 2026 Task 10 Track 1  
> 更新时间：2026-07-04  
> 数据：dev 300（seed=42，`outputs/dev_split_300/dev.jsonl`）

---

## 1. 实验结论（Executive Summary）

| 结论 | 说明 |
|------|------|
| **v2 显著优于 v1** | Score 0.289 → **0.416**（+0.127），Stage1 调优方向正确 |
| **v2 仍未超过 E5** | Score 0.416 vs E5 **0.493**（−0.077），暂不能替代 flat 提交 |
| **Macro-F1 已超过 E5** | v2 **0.310** vs E5 0.285（+0.024），负类识别明显改善 |
| **PEM 仍是短板** | v2 0.523 vs E5 0.700，Supported Recall 损失导致段落全对率下降 |
| **当前最优提交配置** | 仍为 **E5**（Hybrid + sentence + flat 5-class） |

---

## 2. 我们做了什么（P3 v2 改动说明）

P3 v1 的问题：Stage1 问「Is the sentence **fully** supported?」过严，29% 句子误判为 NO；负类 cascade 兜底过多 Contradiction，flat 能识别的 Contradiction（F1=0.46）崩溃至 0.04。

**v2 在 P1+P2 检索栈不变的前提下，只改推理层，共 4 项改动：**

### 2.1 放宽 Stage1（`prompt_cascade.py`）

| 项目 | v1 | v2 |
|------|----|----|
| 问题措辞 | fully supported | **largely supported**（无明确 unsupported 即 YES） |
| System Prompt | 通用 YES/NO | 新增 **`SYSTEM_STAGE1`**，引导「minor details 可差异仍判 YES」 |
| Stage1 歧义默认 | NO（进负类） | **YES**（`default=True`） |

**代码位置**：`src/prompt_cascade.py` → `SYSTEM_STAGE1`、`stage1_supported_prompt()`  
**逻辑位置**：`src/agents/cascade.py` → `classify()` 中 `_yes_no(..., system=SYSTEM_STAGE1, default=True)`

### 2.2 Contradiction 提前判定（`prompt_cascade.py`）

负类 cascade 顺序从 v1 的 Scope → Entity → Causal → Contradiction（兜底），改为 v2：

```
① Contradiction  → 是否与证据直接矛盾？
② Scope Overgeneralization
③ Unsupported Entity
④ Unsupported Causal Mechanistic
⑤ 全部为 NO → flat 5-class 回退（不再默认 Contradiction）
```

**动机**：E5 flat 模式 Contradiction F1=0.46 是唯一能用的负类；v1 将其拆散到 cascade 兜底。

### 2.3 Flat 回退（`cascade.py`）

当负类四步均为 NO 时，不再硬判 Contradiction，而是调用 **E5 同款 flat 5-class**：

```python
# cascade.py _negative_cascade()
for label, question in NEGATIVE_STEPS:
    if self._yes_no(prompt, default=False):
        return label
return self._flat_classify(claim_text, sentence, evidence)  # v2 新增
```

dev300 实测：**105 句**走 flat 回退（占 6.8%）。

### 2.4 负类问题加「clearly」（`prompt_cascade.py`）

所有负类判定问题加入 **clearly** 限定，减少 Supported 句被误标负类：

> Answer YES only if the issue is **clearly** present.

Stage1 歧义 → YES；负类步骤歧义 → NO（`parse_yesno.py` 的 `default` 参数按步骤区分）。

---

## 3. 完整流水线（v2 运行时）

```
claim + evidence_bundle
    ↓
逐句 sentence 模式
    ↓
P1 Hybrid Retrieval（BM25 + BGE + SPECTER → RRF → top-30）
    ↓
P2 Cross-Encoder Rerank（ms-marco → top-5）
    ↓
P3 Stage1: largely supported? ──YES──→ Supported
    │ NO
    ↓
负类 Cascade（Contradiction → Scope → Entity → Causal）
    │ 全 NO
    ↓
Flat 5-class 回退（E5 同款 prompt）
    ↓
[可选 --reflection] 复核
    ↓
{id, labels}
```

**运行命令**：

```bash
cd baseline
export HF_ENDPOINT=https://hf-mirror.com

python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_cascade_v2.jsonl \
  --retrieval hybrid \
  --rerank \
  --classifier cascade \
  --mode sentence \
  --resume

python ../offline_eval/evaluate.py --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_cascade_v2.jsonl \
  --match line
```

---

## 4. 主指标对比（Dev 300）

| 系统 | Score | Macro-F1 | PEM | 句子准确率 | LLM 调用 |
|------|-------|----------|-----|------------|----------|
| **E5** Hybrid flat | **0.493** | 0.285 | **0.700** | **0.937** | 1538 |
| E6 Hybrid + Rerank | 0.492 | 0.283 | 0.700 | 0.936 | 1538 |
| P3 v1 Cascade | 0.289 | 0.255 | 0.323 | 0.711 | 2502 |
| **P3 v2 Cascade** | **0.416** | **0.310** | 0.523 | 0.839 | **2637** |

### 4.1 相对变化

| 对比 | Δ Score | Δ Macro-F1 | Δ PEM | 解读 |
|------|---------|------------|-------|------|
| v2 − v1 | **+0.127** | +0.054 | +0.200 | v2 四项改动有效 |
| v2 − E5 | −0.077 | **+0.024** | −0.177 | 负类更好，Supported/PEM 更差 |
| E6 − E5 | −0.001 | −0.002 | 0 | Rerank 仍无增益 |

### 4.2 Cascade 调用统计（v2，1538 句）

```
stage1_calls     = 1538
supported_early  = 1208  （78.5% 句子 Stage1 直接 Supported）
negative_calls   = 994   （负类 YES/NO 步骤累计）
flat_fallback    = 105   （6.8% 句走 flat 回退）
reflection_calls = 0
total_llm        = 2637  （平均 1.71 次/句，flat 的 1.71×）
```

对比 v1：supported_early 1088→1208（+120），Supported Recall 0.732→0.874。

---

## 5. 各类别 F1 对比

| 标签 | Support | E5 F1 | P3 v1 F1 | **P3 v2 F1** | v2 变化 |
|------|---------|-------|----------|--------------|---------|
| Supported | 1443 | **0.968** | 0.834 | 0.917 | ↑ vs v1，↓ vs E5 |
| Contradiction | 19–23 | **0.458** | 0.036 | **0.239** | ↑ 大幅恢复 |
| Scope Overgen. | 36–45 | 0.000 | 0.171 | **0.127** | ✅ 首次稳定检出 |
| Unsupported Entity | 16–32 | 0.000 | 0.207 | **0.208** | ✅ 高 Recall，低 Precision |
| Unsupported Causal | 11 | 0.000 | 0.027 | **0.057** | 微弱提升 |

### 5.1 关键行为变化

**v2 做对了什么：**
- 五类标签 **全部有非零 F1**（E5 仅 Supported + Contradiction 有效）
- Contradiction 从 v1 的 0.04 恢复到 **0.24**（仍低于 E5 的 0.46）
- Scope 从 E5 的 0 到 v2 的 **0.127**

**v2 仍存在的问题：**
- Supported Recall：E5 **0.991** → v2 **0.874**（FN 仍多，拖累 PEM）
- Entity Precision 仅 **0.126**（119 预测中大量 FP）
- PEM **0.523**：约 48% 段落因单句错误全段失分

---

## 6. 根因分析：为何 v2 Macro-F1 更高但 Score 更低？

官方 Score = **(Macro-F1 + PEM) / 2**，两项权重相等。

```
E5:  Macro-F1 0.285  +  PEM 0.700  →  Score 0.493
v2:  Macro-F1 0.310  +  PEM 0.523  →  Score 0.416
         ↑ +0.025          ↓ −0.177
                              └─ PEM 损失更大，拉低总分
```

**PEM 低的原因**：Cascade 将部分 Supported 句判为负类（尤其 Entity/Scope FP），导致同段内「大部分对、一句错」→ 整段 PEM=0。E5 几乎全猜 Supported，Recall 高、PEM 高，但 Macro-F1 被 Scope/Entity F1=0 拉低。

**本质 trade-off**：
- E5 = 高 Recall Supported + 忽略稀有负类 → 高 PEM、低 Macro-F1
- v2 = 尝试识别负类 + Supported 仍有一定 FN → 高 Macro-F1、低 PEM

---

## 7. 产出文件索引

| 文件 | 说明 |
|------|------|
| `outputs/dev300_cascade_v2.jsonl` | v2 预测（300 条） |
| `outputs/dev300_cascade_v2_eval.txt` | 评估摘要 |
| `outputs/dev300_cascade_v2_eval_result.json` | 完整 per-label 报告 |
| `outputs/dev300_cascade_v2_run.log` | 运行日志 |
| `outputs/dev300_hybrid.jsonl` | E5 对照预测 |
| `outputs/dev_split_300/dev.jsonl` | dev 300 gold |

---

## 8. 接下来怎么做（基于 v2 结果）

### 8.1 当前决策

| 用途 | 推荐配置 | 理由 |
|------|----------|------|
| **报告/论文主结果** | E5 + P3 v2 对比表 | 展示 trade-off 与 ablation |
| **若需单一最优 Score** | **E5**（0.493） | dev300 最高 |
| **若强调负类/ Macro-F1** | P3 v2（0.310 F1） | 五类均有预测 |
| **testp1 重跑** | 暂不自动换 v2 | v2 Score 仍低于 E5 |

### 8.2 优先级 P1：混合策略（最高 ROI）→ **已实现 P3.5**

**P3.5 Hybrid Decision** 已落地，见 `docs/P3.5_HYBRID_DECISION.md`。

| 策略 | 做法 | 状态 |
|------|------|------|
| **route** | Flat → Supported 结束；负类 → Targeted Judge → Cascade | ✅ 已实现，待 dev300 |
| **conditional** | Flat+confidence 阈值路由 | ✅ 已实现，待 dev300 |

```bash
python run.py --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_hybrid_route.jsonl \
  --retrieval hybrid --rerank \
  --classifier hybrid --hybrid-strategy route --resume
```

**验证成功标准**：Score > 0.45 且 PEM > 0.65。

### 8.3 优先级 P2：P3 + Reflection（1 次实验）

Reflection 可能纠正 Stage1 误判与 Entity FP，但 API +1 次/句。

```bash
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_cascade_v2_reflect.jsonl \
  --retrieval hybrid --rerank \
  --classifier cascade --reflection --resume
```

**成功标准**：Score > 0.416 且 PEM > 0.55。

### 8.4 优先级 P3：P4 段内 Verifier

PEM 0.523 说明近一半段落因单句错误全段失分。

- 段落级规则：若 ≥80% 句子为 Supported，对剩余负类句二次 Stage1
- 段内标签一致性：同段不应 Supported 与 Contradiction 频繁交替

**成功标准**：PEM > 0.65 且 Macro-F1 不明显下降。

### 8.5 优先级 P4：补 ablation（论文）

| 实验 | 状态 |
|------|------|
| E5 vs E6 vs P3 v1 vs P3 v2 四行表 | ✅ 数据齐 |
| BM25+sentence vs Hybrid+sentence | ⏳ 未跑 |
| v2 消融：仅 Stage1 / 仅 Contradiction 优先 / 仅 flat 回退 | ⏳ 建议补 |

### 8.6 不建议现在做

- 全量 traindev sentence 反复跑（API 贵，~17547 句）
- 继续堆检索/Rerank（E6−E5 ≈ 0）
- OCR/VLM（caption 仍为主，ROI 低于修 PEM）

---

## 9. 建议时间线（更新于 v2 完成后）

```
Phase 1（1–2 天）
├── [P1] 实现混合策略 A 或 C，dev300 验证
└── [P2] Reflection 跑 1 次（dev300）

Phase 2（2–3 天）
├── 若混合 Score > 0.45 → 试 testp1 全量 1 次
├── [P3] P4 段内 Verifier 原型
└── 更新 RESULTS_ANALYSIS.md 消融表

Phase 3（论文/报告）
├── 主表：E0 / E5 / E6 / P3 v1 / P3 v2
├── 强调：Macro-F1 trade-off + 负类激活
└── 方法图：Retrieve → Rerank → Cascade v2
```

---

## 10. 消融实验表（论文用，截至 2026-07-04）

| System | Retrieval | Rerank | Classifier | Score | Macro-F1 | PEM |
|--------|-----------|--------|------------|-------|----------|-----|
| E0‡ | BM25 | ✗ | record flat | 0.376‡ | 0.268‡ | 0.485‡ |
| E5 | Hybrid | ✗ | sentence flat | **0.493** | 0.285 | **0.700** |
| E6 | Hybrid | ✓ | sentence flat | 0.492 | 0.283 | 0.700 |
| P3 v1 | Hybrid | ✓ | cascade | 0.289 | 0.255 | 0.323 |
| **P3 v2** | Hybrid | ✓ | cascade+flat回退 | **0.416** | **0.310** | 0.523 |

‡ E0 为全量 traindev 3333 record 模式，不与 dev300 同行直接比绝对值。

---

## 11. 相关文档

| 文档 | 内容 |
|------|------|
| `docs/P3_CASCADE.md` | P3 实现说明 |
| `docs/P2_CROSS_ENCODER_RERANK.md` | P2 精排 |
| `docs/RESULTS_ANALYSIS.md` | 全阶段汇总 |
| `docs/DATA_PIPELINE.md` | 数据流 |
| **本文档** | v2 结果 + 后续计划 |

---

*维护：`baseline/docs/P3_CASCADE_V2_RESULTS.md`*
