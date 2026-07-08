# E10: GRACE — Guideline-Routed Asymmetric Checklist Evaluation

> **状态**：方案已确认（2026-07-05）· 待实现  
> 论文角色：**核心 Method 贡献**（E5/E7/E8/E9 为 supporting ablations）

---

## 1. 问题重形式化（论文 §3）

Track 1 不应建模为对称五分类 \(P(y \mid s, E)\)，而应建模为：

- **默认假设** \(H_0\)：句子 \(s\) 被证据 bundle \(E\) **Supported**
- **备择假设** \(H_z\)：\(s\) 违背 guideline 维度 \(z \in \{\text{ENT, SCO, CAU, CON}\}\)
- **可审计约束**：仅当探针输出 **witness** \(w = (\text{evidence\_id}, \text{quote})\) 且 quote 可校验 ⊆ \(E\) 时，才拒绝 \(H_0\)

这与 E7 的本质区别：

| | E7 Agentic | GRACE |
|---|-----------|-------|
| 触发 | 关键词 + flat≠Supported | Guideline Router（rubric 维度） |
| 验证单元 | 开放式 atomic claim 分解 | 官方四类 **二元 checklist** |
| Override 条件 | LLM 说 violated 即可 | **必须有 witness** |
| Prior | flat 可被覆盖 | flat 作 prior；无 witness 不覆盖 |

---

## 2. 系统架构

```
Hybrid Retrieval (冻结 E5 配置: BM25+BGE+SPECTER, top-5)
        ↓
Stage A — Flat Prior (E5 同 prompt, 1× call)
        ↓
Stage B — Guideline Router (1× call, 激活 ≤2 probes)
        ↓
Stage C — Witnessed Probe Bank (0–2× call, 二元 checklist)
        ↓
Stage D — Asymmetric Fusion (确定性规则, 0× call)
        ↓
最终标签 (+ 可选 audit log: probes, witnesses)
```

**Early exit（省 API）**：

1. Flat = `Contradiction` 且 confidence=高（可选：router 也激活 CON）→ 仅跑 CON probe，通过则直接输出  
2. Router 返回 `probes=[]` → 直接 **Supported**（等同 E5 flat_direct 路径的保守扩展）  
3. 所有 probe 均为 `not_violated` 或 `insufficient` → **Supported**

---

## 3. Stage B — Guideline Router

### 3.1 System Prompt（草案）

```
You are a scientific claim verification router for NLPCC Track 1.
Your job is NOT to assign the final label. You only decide which
guideline violation dimensions (if any) warrant a targeted checklist probe.

Default assumption: the sentence is Supported unless a specific violation
dimension is plausibly applicable AND checkable against the evidence.

Activate at most TWO probes from:
- ENT  (Unsupported Entity)
- SCO  (Scope Overgeneralization)
- CAU  (Unsupported Causal Mechanistic)
- CON  (Contradiction)

Return ONLY JSON:
{
  "probes": ["ENT"|"SCO"|"CAU"|"CON", ...],  // 0-2 items
  "rationale": "one sentence"
}
```

### 3.2 User Prompt 模板

```
Claim context:
{claim_text}

Sentence to verify:
{sentence}

Retrieved evidence:
{evidence_block}

Flat prior label (informational only): {flat_label}

Guideline summaries:
- ENT: sentence mentions datasets/metrics/models/baselines/variants not supported by evidence
- SCO: sentence overgeneralizes scope (all/every/always/significantly/best) beyond evidence
- CAU: sentence asserts causal/mechanistic links not supported by evidence
- CON: sentence directly conflicts with evidence (numbers, comparisons, claims)

Which probes to run (max 2)?
```

### 3.3 Router 约束

- `len(probes) <= 2`（硬截断，防 E7 式全量 verify）
- 若 flat = `Contradiction` → 强制包含 `CON`
- 若 flat ∈ 负类 → 优先激活 flat 对应 probe（+ 可选第二 probe）

---

## 4. Stage C — 四个 Witnessed Probe Checklist（Guideline 对齐）

每个 probe 输出统一 JSON schema：

```json
{
  "probe": "ENT|SCO|CAU|CON",
  "verdict": "violated | not_violated | insufficient",
  "witness": {
    "evidence_id": 1,
    "quote": "exact substring from that evidence block",
    "reason": "one sentence explaining why quote supports the verdict"
  }
}
```

**Witness 校验规则（Stage D 前自动执行）**：

1. `evidence_id` ∈ [1, k]  
2. `quote` 为 evidence 文本的 **子串**（normalize 空白后匹配；失败则 verdict 降为 `insufficient`）  
3. `verdict=violated` 但 witness 校验失败 → 视为 `insufficient`（**禁止 override**）

---

### Probe ENT — Unsupported Entity

**Guideline 原文**：*The sentence mentions unsupported datasets, metrics, model variants, baselines, or related scientific entities.*

**Checklist（二元，CheckEval 风格）**：

| # | 问题 | violated 若 |
|---|------|------------|
| E1 | 句中是否断言了具体 **科学实体**（dataset / benchmark / metric / model name / variant / baseline / table or figure ID）？ | 否 → `not_violated`（早停） |
| E2 | 该实体是否在 **任一 evidence block** 中出现或可明确指代？ | 否 → `violated` + witness=evidence 中**缺失**的说明（quote 取最接近的 evidence 片段说明"未提及"） |
| E3 | 若实体出现，句中对实体的 **属性断言**（数字、排名、对比对象）是否与 evidence 一致？ | 不一致 → `violated` |

**典型 positive 模式**（训练/dev 错误分析）：

- 句说 Table 18，evidence 只有 Table 19  
- 句说 CelebA 455 clients，caption 未提及 client 数  
- 句引用 Figure 4(b)，evidence 为 Figure 4 其他子图描述

**Prompt 片段**：

```
ENT Probe — Unsupported Entity

For the sentence below, check whether it mentions scientific entities
(datasets, metrics, model names/variants, baselines, table/figure IDs)
that are NOT adequately supported by the evidence.

Steps:
1. List entities asserted in the sentence.
2. For each entity, check if it appears in evidence OR is clearly inferable.
3. If an entity is missing or its stated properties conflict with evidence,
   verdict = violated and provide witness quote from evidence showing the gap.

If no specific entities are asserted, verdict = not_violated.
If evidence is too sparse to decide, verdict = insufficient.
```

---

### Probe SCO — Scope Overgeneralization

**Guideline 原文**：*The sentence extends the supported scope beyond what the evidence warrants.*

**Checklist**：

| # | 问题 | violated 若 |
|---|------|------------|
| S1 | 句中是否含 **范围/强度标记**（all, every, always, significantly, substantially, best, only, across all, universally, consistently）或 **全称量化**？ | 否 → 检查 S3 |
| S2 | Evidence 是否 **同强度** 支持该量化/比较？ | 否 → `violated` |
| S3 | 句是否将 **局部/单设置** 结果推广到 **general / all datasets / all figures / all tables**？ | 是且 evidence 仅覆盖子集 → `violated` |
| S4 | 句是否做 **跨实验外推**（"all tables in this paper show..." 而 evidence 仅一张表）？ | 是 → `violated` |

**典型 positive 模式**：

- "All tables show..." vs evidence 仅 Table 14  
- "Our method always outperforms..." vs evidence 单 setting  
- "Both X and Y achieve above 97.5%" vs evidence 未覆盖 both

**Prompt 片段**：

```
SCO Probe — Scope Overgeneralization

Check whether the sentence generalizes beyond what the evidence supports.

Focus on:
- Quantifiers: all, every, always, any, entire, universally
- Strength: significantly, substantially, clearly, dramatically
- Cross-setting claims: "all figures/tables/datasets/settings"
- Comparative breadth: claiming superiority across conditions not shown in evidence

verdict = violated ONLY if you can cite evidence showing the claim scope
EXCEEDS what evidence covers (witness = evidence quote showing narrower scope).

If the sentence is a direct reporting of numbers shown in evidence, not_violated.
If evidence cannot establish scope either way, insufficient.
```

---

### Probe CAU — Unsupported Causal Mechanistic

**Guideline 原文**：*The sentence introduces unsupported causal or mechanistic interpretation.*

**Checklist**：

| # | 问题 | violated 若 |
|---|------|------------|
| C1 | 句中是否含 **因果/机制语言**（because, due to, leads to, causes, mechanism, underlying, enables, explains why, results from）？ | 否 → `not_violated` |
| C2 | Evidence 是否 **明确断言** 同因果/机制关系（非仅共现或相关性）？ | 否 → `violated` |
| C3 | 句是否将 **相关性/性能差异** 解释为 **因果机制**（"suggesting an underlying X mechanism"）？ | evidence 无机制描述 → `violated` |

**典型 positive 模式**：

- "reflect a shared underlying representation mechanism" — evidence 只有 accuracy 数字  
- "because X enables Y" — evidence 未讨论 enabling 关系  
- 性能对比句被读成因果解释

**Prompt 片段**：

```
CAU Probe — Unsupported Causal / Mechanistic

Check whether the sentence asserts a causal or mechanistic explanation
NOT supported by the evidence.

Causal cues: because, due to, leads to, causes, enables, explains,
underlying mechanism, results from, attributable to.

Important: Reporting performance numbers or observations is NOT causal.
Only flag when the sentence goes beyond evidence to explain WHY or HOW.

verdict = violated if evidence shows results/correlations but does NOT
support the stated causal/mechanistic link (witness = evidence quote
showing absence of causal claim).

If no causal/mechanistic language, not_violated.
If ambiguous, insufficient.
```

---

### Probe CON — Contradiction

**Guideline 原文**：*The sentence directly conflicts with the evidence.*

**Checklist**：

| # | 问题 | violated 若 |
|---|------|------------|
| K1 | 句中是否有 **可核对事实**（数值、趋势、比较结论、存在性断言）？ | 否 → `not_violated` |
| K2 | Evidence 是否包含 **直接否定** 该事实的内容？ | 是 → `violated` |
| K3 | 数值/趋势/排名是否 **不一致**（方向相反或差异显著）？ | 是 → `violated` |

**注意**：CON 探针标准 **严于** flat 的 Contradiction 预测；需 witness 显示 **直接冲突**，非 merely unsupported。

**Prompt 片段**：

```
CON Probe — Contradiction

Check whether the sentence DIRECTLY CONFLICTS with the evidence.

Contradiction requires explicit conflict, not mere lack of support:
- Opposite trend or conclusion
- Conflicting numbers or rankings
- Sentence asserts X, evidence asserts not-X

Do NOT flag as contradiction if evidence is simply silent.

verdict = violated only with witness quote that contradicts the sentence.
Otherwise not_violated or insufficient.
```

---

## 5. Stage D — Asymmetric Fusion（确定性）

```python
# 伪代码 — 实现时放在 src/grace/fusion.py

def fuse(flat_label, probe_results):
    validated = [p for p in probe_results if witness_ok(p)]

    violated = [p for p in validated if p.verdict == "violated"]

    if not violated:
        return "Supported"  # 含 insufficient / not_violated / witness 失败

    # 多 probe violated — 固定优先级（与 E7 一致，可 ablation）
    priority = ["CON", "ENT", "CAU", "SCO"]
    winner = min(violated, key=lambda p: priority.index(p.probe))

    return PROBE_TO_LABEL[winner]
    # CON → Contradiction
    # ENT → Unsupported Entity
    # CAU → Unsupported Causal Mechanistic
    # SCO → Scope Overgeneralization
```

**关键不变量（论文 Theorem/Claim）**：

> 在无有效 witness 时，GRACE 输出恒为 Supported。  
> 因此 GRACE 对 Supported 的误杀率上界受 probe 触发率 × witness 通过率约束，从机制上避免 E7 的 534 次错误 override。

---

## 6. 实验计划

### 6.1 主表

| ID | 变体 | 论文角色 |
|----|------|----------|
| **E10** | GRACE full | **主方法** |
| E10−Router | 固定跑 flat 对应 1 probe | Router 必要性 |
| E10−Witness | 去掉 witness gate | 应复现 E7 式 PEM↓ |
| E10−Prior | 不用 flat，仅 probe 融合 | 应复现 P3 式 trade-off |
| E10−EarlyExit | 禁用 early exit | 成本/性能 |

### 6.2 成功标准（dev300）

| 指标 | 目标 | 说明 |
|------|------|------|
| Score | ≥ 0.485 | 不明显低于 E5 0.493 |
| Macro-F1 | ≥ 0.30 | 超过 E5 0.285 |
| PEM | ≥ 0.67 | 不低于 E8 0.687 |
| 稀有类 recall | ≥1 类 > 0 | 证明非塌缩 |
| LLM calls/句 | ≤ 1.8× E5 | 可报告成本 |

### 6.3 分析产出

- `docs/E10_GRACE_ANALYSIS.md`：witness 通过率、probe 触发分布、vs E5/E7 错误对比  
- 50 例 case study：witness 正确 / 幻觉被 gate 拦截 / insufficient

---

## 7. 实现清单（确认后执行）

| 模块 | 路径 | 说明 |
|------|------|------|
| Probe prompts | `src/grace/probes.py` | 4 probe + router 模板 |
| Witness 校验 | `src/grace/witness.py` | substring normalize |
| Fusion | `src/grace/fusion.py` | 确定性规则 |
| Classifier | `src/grace/classifier.py` | 接入 run.py |
| 决策日志 | `outputs/dev300_grace_decisions.jsonl` | audit trail |
| 脚本 | `scripts/run_e10.sh` | infer + eval |
| 分析 | `scripts/analyze_grace.py` | 对标 analyze_agentic.py |

```bash
# 预期用法（实现后）
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_grace.jsonl \
  --classifier grace \
  --retrieval hybrid \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

---

## 8. 论文 Contributions（定稿 bullets）

1. **Problem reformulation**：scientific faithfulness as evidence-grounded falsification under extreme class imbalance.  
2. **GRACE protocol**：guideline-routed binary checklist + mandatory witness gate + asymmetric fusion.  
3. **Unified failure analysis**：E5/E7/E8/E9/P3 的失败共享根因（symmetric classification / ungrounded override / monolithic training）。  
4. **Empirical study**：Macro-F1 / auditability vs PEM 的 Pareto，而非 pure label accuracy。

---

## 9. 2 周里程碑

| 阶段 | 天 | 交付 |
|------|-----|------|
| W1-D1–2 | Probe + Router prompt 冻结 | 本文档 §3–4 定稿 |
| W1-D3–4 | API 推理 dev300 | `dev300_grace.jsonl` + 首版指标 |
| W1-D5 | E10−Witness ablation | 验证 gate 必要性 |
| W1-D6–7 | 错误分析 + Router 迭代 | `E10_GRACE_ANALYSIS.md` |
| W2 | 可选 Probe-SFT + 全文表格 | 投稿 draft |

---

## 10. 风险与缓解

| 风险 | 缓解 |
|------|------|
| Score < E5 | 论文叙事转 Pareto；提交仍用 E5 |
| Router 触发过少 | flat≠Supported 时强制激活对应 probe |
| Witness 过严 | normalize Unicode/空白；fuzzy match ablation |
| CON 探针过松 | 单独提高 CON 的 witness 要求 |
| API 成本 | early exit + max 2 probes |
