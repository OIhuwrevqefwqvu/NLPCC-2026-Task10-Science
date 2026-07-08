# Track 1 Baseline 实验结果分析

> NLPCC 2026 Task 10 Track 1 — 全阶段实验汇总与解读  
> 更新时间：2026-07-04

---

## 1. 评估指标说明

Track 1 官方指标（见 `GUIDELINES.md`）：

| 指标 | 含义 |
|------|------|
| **Macro-F1** | 5 类标签 F1 的宏平均，考察各类均衡表现 |
| **PEM** | Paragraph Exact Match：段落内**全部句子**标签正确才算 1 |
| **Score** | `(Macro-F1 + PEM) / 2`，官方排名综合分 |
| **句子准确率** | 单句预测正确比例（非官方主指标，便于调试） |

**标签集合**（5 类）：

- Supported
- Unsupported Causal Mechanistic
- Unsupported Entity
- Scope Overgeneralization
- Contradiction

Gold 允许多标签，预测命中任一 gold 标签即算该句正确。

---

## 2. 实验总览

| ID | 配置 | 数据 | 样本数 | 句子数 | 输出文件 |
|----|------|------|--------|--------|----------|
| E0 | BM25 + record LLM | traindev 全量 | 3333 | 17547 | `traindev_predictions.jsonl` |
| E1 | BM25 + record LLM | dev 子集 | 20 | 130 | `traindev_pred_20.jsonl` |
| E2 | Hybrid + sentence LLM | dev 子集 | 20 | 130 | `traindev_hybrid_20.jsonl` |
| E3 | Hybrid + Rerank + sentence LLM | dev 子集 | 20 | 130 | `traindev_p2_rerank_20.jsonl` |
| E4 | Hybrid + Rerank + Routing† | dev 子集 | 20 | 130 | `traindev_p2_20_live.jsonl` |
| **E5** | **Hybrid + sentence LLM** | **dev 固定 300** | **300** | **1538** | `dev300_hybrid.jsonl` |
| **E6** | **Hybrid + Rerank + sentence LLM** | **dev 固定 300** | **300** | **1538** | `dev300_hybrid_rerank.jsonl` |
| **P3 v1** | **Hybrid + Rerank + Cascade LLM** | **dev 固定 300** | **300** | **1538** | `dev300_cascade.jsonl` |
| **P3 v2** | **Cascade + Stage1调优 + flat回退** | **dev 固定 300** | **300** | **1538** | `dev300_cascade_v2.jsonl` |
| **E7** | **Hybrid + Agentic verify** | **dev 固定 300** | **300** | **1538** | `dev300_agentic.jsonl` |

† E4 使用早期激进 Routing（低分短路为 Unsupported Entity），已废弃为默认策略。

**Dev 300 划分**：`outputs/dev_split_300/dev.jsonl`，seed=42，自 `traindev-track-1.jsonl` 随机抽取 300 条，可复现。  
**代表性分析**：见下文 [§2.1](#21-dev-300-代表性分析)；完整版见 `docs/DATA_PIPELINE.md` §6。

---

## 2.1 Dev 300 代表性分析

> 统计日期：2026-07-04 · 复现：`python scripts/analyze_dev_split.py`

### 2.1.1 一句话结论

**Dev 300 在标签比例、证据结构、段落长度上与全量 traindev 高度一致，适合 E5/E6/P3 等相对比较；但 Causal/Contradiction 绝对数量仅 ~22 句，单类 F1 波动大，Score 不可直接外推到全量或 test。**

### 2.1.2 三集合角色

| 集合 | Claims | 句子 | 占比 | 作用 |
|------|--------|------|------|------|
| traindev 全量 | 3333 | 17547 | 100% | 官方合集；E0 baseline |
| **dev 300** | 300 | 1538 | 9.0% / 8.8% | **本地开发评估**（E5/E6/P3） |
| **train 3033** | 3033 | 16009 | 91.0% / 91.2% | 预留训练池（**当前未用**） |

### 2.1.3 比例代表性：dev300 ≈ 全量

| 维度 | 全量 3333 | dev 300 | train 3033 | 结论 |
|------|-----------|---------|------------|------|
| Supported 标签占比 | 90.45% | 90.53% | 90.44% | ✅ 1.00× |
| Scope | 3.33% | 3.45% | 3.32% | ✅ 1.04× |
| Entity | 3.52% | 3.20% | 3.55% | ✅ 0.91× |
| Causal | 1.52% | 1.38% | 1.53% | ✅ 0.91× |
| Contradiction | 1.19% | 1.44% | 1.16% | ✅ 1.21× |
| 含负类 gold 句子 | 6.3% | 6.2% | 6.3% | ✅ 一致 |
| 每 claim 句子数 | 5.26 | 5.13 | 5.28 | ✅ 一致 |
| evidence 条数/claim | 1.20 | 1.19 | 1.20 | ✅ 一致 |
| bundle ≤ 2 占比 | 97.6% | 97.3% | 97.6% | ✅ 一致 |

各标签 dev/全量 比例偏差均在 **±21%** 以内（Supported 几乎相同）；train3033 与全量一致，说明随机划分**未系统性偏斜**。

### 2.1.4 绝对数量：稀有类样本少

| 标签（gold 句*） | 全量 | dev300 | dev 占全量 |
|------------------|------|--------|------------|
| 含任意负类 | 1109 | **95** | 8.6% |
| Scope | 605 | **55** | 9.1% |
| Entity | 639 | **51** | 8.0% |
| Causal | 276 | **22** | 8.0% |
| Contradiction | 216 | **23** | 10.6% |

\* 一句可多标签，计数可重复。

→ Causal / Contradiction 在 dev300 仅 20+ 句，**差 2–3 句即可让 F1 大幅波动**。

### 2.1.5 对实验解读的影响

| 实验现象 | 是否可信 | 说明 |
|----------|----------|------|
| E5 vs E6 Δ=−0.001 | ✅ | 同 dev、同模式，相对比较有效 |
| E5 Score 0.493 vs E0 全量 0.376 | ❌ 不可比 | 子集、record/sentence 模式均不同 |
| P3 某负类 F1 从 0→0.17 | ⚠️ 趋势可信 | 绝对值波动大，需结合 Score/PEM |
| dev300 最优 → test 最优 | ❓ 未知 | dev 非官方，test 分布未验证 |

### 2.1.6 适用 / 不适用场景

| 场景 | dev300 | 说明 |
|------|--------|------|
| Ablation 对比（E5/E6/P3） | ✅ 推荐 | 固定 seed=42，控制变量 |
| Supported / PEM 大趋势 | ✅ 可用 | 比例代表性好 |
| 稀有类 per-class F1 精确值 | ⚠️ 谨慎 | 样本量过小 |
| 跨实验绝对 Score 排名 | ❌ 避免 | 数据子集/模式不同 |
| 最终比赛成绩预测 | ❌ 不能 | 以 testp1 为准 |

---

## 3. 主指标对比

### 3.1 全量 Traindev（E0）— 初始 Baseline

| 指标 | 值 |
|------|-----|
| **Score** | **0.376** |
| Macro-F1 | 0.268 |
| PEM | 0.485 |
| 句子准确率 | 0.833 |

**配置**：BM25 检索 + DeepSeek `deepseek-v4-pro` + **record 模式**（每条 claim 一次 LLM，JSON 输出 5 类）。

这是目前**唯一在全量 3333 条上评估**的配置，可作为 Codabench 提交基线参考。

---

### 3.2 公平对比：Dev 300（E5 vs E6）— **推荐以此为准**

控制变量：同一 dev、同一 sentence 模式、同一 Hybrid 检索，**仅差 Cross-Encoder Rerank**。

| 配置 | Score | Macro-F1 | PEM | 句子准确率 |
|------|-------|----------|-----|------------|
| E5 Hybrid | **0.493** | **0.285** | 0.700 | **0.937** |
| E6 Hybrid + Rerank | 0.492 | 0.283 | 0.700 | 0.936 |
| **Δ（E6 − E5）** | **−0.001** | **−0.002** | 0.000 | −0.001 |

**解读**：

1. **Cross-Encoder Rerank 在 300 dev 上未带来可测提升**，差异在 0.001 量级，属统计噪声。
2. PEM 完全相同（0.70），说明段落级对错结构未变。
3. **Rerank 可常开**（零 API 成本），但不应期望 Score 提升。

---

### 3.3 公平对比：Dev 300（E5 vs P3 v1 vs P3 v2）

控制变量：同一 dev 300、Hybrid + Rerank、sentence 模式，**仅差分类器**。

| 配置 | Score | Macro-F1 | PEM | 句子准确率 |
|------|-------|----------|-----|------------|
| E5 Hybrid flat | **0.493** | 0.285 | **0.700** | **0.937** |
| P3 v1 Cascade | 0.289 | 0.255 | 0.323 | 0.711 |
| **P3 v2 Cascade** | **0.416** | **0.310** | 0.523 | 0.839 |
| Δ（v2 − E5） | −0.077 | **+0.024** | −0.177 | −0.098 |
| Δ（v2 − v1） | **+0.127** | **+0.054** | **+0.200** | **+0.128** |

**v2 改动摘要**（详见 `docs/P3_CASCADE_V2_RESULTS.md`）：

1. Stage1 放宽为 `largely supported`，歧义默认 YES
2. Contradiction 提前为负类 cascade 第一步
3. 负类全 NO 时 **flat 5-class 回退**（105 句），不再默认 Contradiction
4. 负类问题加 `clearly` 降低 FP

**解读**：

1. **v2 显著优于 v1**（Score +0.127），Stage1 调优有效；**仍未超过 E5**（−0.077）。
2. **Macro-F1 已超过 E5**（0.310 vs 0.285）：五类均有非零 F1；E5 仅 Supported + Contradiction 有效。
3. **PEM 仍是 v2 短板**（0.523 vs E5 0.700）：Supported FN + 负类 FP 导致段落全对率下降。
4. **Contradiction F1 恢复**：v1 0.04 → v2 **0.24**（E5 仍最高 0.46）。
5. **当前决策**：Score 最优仍为 **E5**；研发继续 **混合策略 / Reflection / P4 Verifier**。

> 注：dev300 sentence 模式（~0.49）高于全量 record E0（0.38），不可跨实验直接比绝对值。

---

### 3.4 公平对比：Dev 300（E5 vs E7 Agentic）

| 配置 | Score | Macro-F1 | PEM | 句子准确率 |
|------|-------|----------|-----|------------|
| E5 Hybrid flat | **0.493** | 0.285 | **0.700** | **0.937** |
| **E7 Agentic** | **0.129** | 0.206 | **0.053** | 0.609 |
| **Δ（E7 − E5）** | **−0.364** | −0.079 | **−0.647** | −0.328 |

**机制**（详见 `docs/E7_AGENTIC_ANALYSIS.md`）：

- flat 路径句准确率 93.63%（≈E5）；agentic 最终 60.92%
- verify 触发 666 句（43.3%），其中 decompose 642 句
- override 605 次：**改对 31，改错 534**，净效用 −503
- 主误 override：Supported→Entity 301、Supported→Contradiction 272
- LLM 调用 6350 次（≈4.1× E5）

**结论**：E7 **显著劣于 E5**，关键词触发 decompose 过宽；论文作 negative result，**停止 E7 调优**，提交仍用 E5。

---

### 3.5 小样本 Dev 20（E1–E4）— 仅供参考

| 配置 | Score | Macro-F1 | PEM | 句子准确率 |
|------|-------|----------|-----|------------|
| E1 BM25 + record | **0.207** | **0.315** | 0.10 | 0.692 |
| E2 Hybrid + sentence | 0.186 | 0.272 | 0.10 | **0.838** |
| E3 Hybrid + Rerank | 0.141 | 0.232 | 0.05 | 0.831 |
| E4 Hybrid + Rerank + Routing† | 0.126 | 0.201 | 0.05 | **0.338** |

**解读**：

- 20 条样本波动极大，**E3/E4 相对 E2「更差」的结论不可靠**。
- E4 Routing 将句子准确率从 0.84 跌至 0.34，证明**负类短路策略有害**。
- E1 record 模式 Score 最高，但句子准确率最低——PEM 与单句准确率在此小集上背离。

---

## 4. 各类别 F1 分析

### 4.1 全量 Traindev（E0，n=17547 句）

| 标签 | Support | Predicted | Precision | Recall | F1 |
|------|---------|-----------|-----------|--------|-----|
| Supported | 16438 | 15417 | 0.940 | 0.882 | **0.910** |
| Contradiction | 210 | 304 | 0.319 | 0.462 | 0.377 |
| Unsupported Entity | 225 | 628 | 0.027 | 0.076 | 0.040 |
| Unsupported Causal | 144 | 1196 | 0.007 | 0.056 | 0.012 |
| Scope Overgeneralization | 530 | 2 | 0.000 | 0.000 | **0.000** |

**Gold 标签分布（非互斥计数）**：

- Supported 占绝对多数（~94% 句子级）
- 负类稀少：Scope 530、Entity 225、Causal 144、Contradiction 210

**核心问题**：

```
模型行为 ≈ 「几乎全预测 Supported + 少量 Contradiction/Entity」
Scope Overgeneralization 完全未被识别（predicted=2）
```

Macro-F1 被负类（尤其 Scope F1=0）严重拉低。

---

### 4.2 Dev 300（E5 vs E6）

| 标签 | Support | E5 F1 | E6 F1 |
|------|---------|-------|-------|
| Supported | 1443 | 0.968 | 0.967 |
| Contradiction | 23 | 0.458 | 0.449 |
| Unsupported Entity | 16 | 0.000 | 0.000 |
| Unsupported Causal | 11 | 0.000 | 0.000 |
| Scope Overgeneralization | 45 | 0.000 | 0.000 |

Dev 300 子集上 Supported 比例更高（1443/1538 ≈ 94%），Contradiction 识别尚可（F1≈0.45），**三类负样本 F1 仍为 0**。Rerank 前后各类 F1 几乎不变。

---

### 4.2.1 Dev 300（E5 vs P3 Cascade）

| 标签 | Support | E5 F1 | P3 F1 | P3 Recall |
|------|---------|-------|-------|-----------|
| Supported | 1443 | 0.968 | 0.834 | 0.732 |
| Contradiction | 16 | 0.458 | 0.036 | 0.125 |
| Unsupported Entity | 32 | 0.000 | 0.207 | 0.750 |
| Unsupported Causal | 11 | 0.000 | 0.027 | 0.091 |
| Scope Overgeneralization | 36 | 0.000 | 0.171 | 0.306 |

P3 激活了 Scope / Entity / Causal 预测，但 **以牺牲 Supported Recall 和 Contradiction 识别为代价**。负类 Precision 普遍 <0.12，误报严重。

---

### 4.3 混淆行为归纳

| 现象 | E5 flat | P3 Cascade | 影响指标 |
|------|---------|------------|----------|
| Supported 高召回 | Recall 0.99 | Recall 0.73 | 句子准确率、PEM |
| Supported 误判负类 | FP 83 | FN 387 | PEM ↓↓ |
| Scope 预测 | 从不预测 | 93 预测 / 11 TP | Macro-F1 ↑ 但 Precision 低 |
| Entity 预测 | 从不预测 | 200 预测 / 24 TP | 高 Recall、低 Precision |
| Contradiction | F1≈0.46 | F1≈0.04 | flat 唯一有效负类 |
| 负类兜底 Contradiction | 25 预测 | 94 预测 | 大量 FP |

### 4.4 P3 预测分布（Dev 300）

| 标签 | Gold Support | E5 Predicted | P3 Predicted | P3 TP |
|------|-------------|--------------|--------------|-------|
| Supported | 1443 | 1513 | 1088 | 1056 |
| Scope Overgeneralization | 36 | 0 | 93 | 11 |
| Unsupported Entity | 32 | 0 | 200 | 24 |
| Unsupported Causal | 11 | 0 | 63 | 1 |
| Contradiction | 16 | 25 | 94 | 2 |

**关键数字**：

- P3 有 **450 句**（29.3%）未预测 Supported，其中 gold=Supported 的 FN 占 **387**
- 负类 cascade 共 964 次 LLM 调用，平均每进入负类路径的句子调用 **2.1 次**
- Stage1 early exit：1088/1538 = **70.7%** 直接 Supported

---

## 5. 分阶段结论

### 5.1 P0：BM25 + Record LLM（E0）

| 维度 | 评价 |
|------|------|
| Score | 0.376，可提交基线 |
| 优点 | 实现简单，API 调用少（3333 次/全量） |
| 缺点 | 5 类一次分类，Scope F1=0，负类 FP 高 |
| 定位 | Table 1 Row 1 / 比赛保底方案 |

---

### 5.2 P1：Hybrid Retrieval（E2, E5）

| 维度 | 评价 |
|------|------|
| Dev 300 Score | 0.493（sentence 模式） |
| 优点 | 逐句检索更对齐；本地 embedding 无 API 费 |
| 缺点 | 逐句 LLM，API 量 ≈ 5× record 模式 |
| vs BM25 | 20 条 dev 上句子准确率 0.84 vs 0.69，但 Score 未必更高 |

**结论**：Hybrid 检索**值得保留**作 sentence 流水线底座；是否优于 record 模式需在同 dev 上补 E1'（BM25+sentence）对照。

---

### 5.3 P2：Cross-Encoder Rerank（E3, E6）

| 维度 | 评价 |
|------|------|
| Dev 300 | Score 0.492 vs Hybrid 0.493（**−0.001**） |
| Dev 20 | 看似更差，**样本不足** |
| 费用 | 本地免费 |
| 架构 | 符合现代 RAG，可作论文 ablation |

**结论**：**单独加 Rerank 不能提分**。原因见第 6 节。

---

### 5.4 P2：Confidence Routing（E4）

| 维度 | 评价 |
|------|------|
| API 节省 | 最高 61.5%（激进负类短路） |
| Score | 0.126（dev 20），**严重下降** |
| 原因 | ms-marco 低分 ≠ 语义不支持 |

**结论**：**默认禁用负类短路**；仅探索「高置信 Supported 短路」作省费手段，需 dev 300 单独验证。

---

### 5.5 P3：Cascade + Reflection（dev300 已跑 Cascade）

| 维度 | 评价 |
|------|------|
| Dev 300 Score | 0.289 vs E5 0.493（**−0.204**） |
| Macro-F1 | 0.255 vs E5 0.285（**−0.030**） |
| PEM | 0.323 vs E5 0.700（**−0.377**） |
| 负类 Scope/Entity/Causal | F1 从 0 → 0.17/0.21/0.03 |
| Contradiction | F1 从 0.46 → 0.04（退化） |
| API | 2502 次 / 1538 句 ≈ 1.63× flat |

**结论**：Cascade **验证了负类可分性**，但 Stage1 过严导致 Supported 误杀、PEM 崩溃。**不可直接提交**；下一步：放宽 Stage1、Contradiction 优先判定、或 `--reflection` 复核。

详见 `docs/P3_CASCADE.md`。

---

## 6. 根因分析：为何 Rerank 无效？

### 6.1 证据数量瓶颈

Track 1 大量样本的 `evidence_bundle` 仅含 **1–2 条 caption**：

```
Hybrid top-30 候选池 → 实际只有 1 个 doc → Rerank 无法改变排序
```

Rerank 只在「多 evidence 竞争」时才有意义；当前数据集中此类样本占比有限。

### 6.2 目标不对齐

| 模块优化目标 | 任务所需 |
|--------------|----------|
| BM25 / BGE / SPECTER |  query–doc 语义相似 |
| ms-marco Cross-Encoder | query–passage 相关性 |
| Track 1 标签 | claim 是否被 evidence **逻辑支持** |

**相关性高 ≠ Supported**；**相关性低 ≠ Contradiction**。Rerank 改善的是前者，不直接优化后者。

### 6.3 瓶颈在分类器而非检索

Dev 300 上：

- 句子准确率 **93.7%**（检索+LLM 已能覆盖多数 Supported）
- Macro-F1 仅 **0.285**（负类 F1=0 拉低）

```
                    ┌─────────────────┐
  检索层 (P1/P2)    │  已足够应对     │  句子准确率 ~94%
                    │  Supported 类   │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
  分类层 (LLM)      │  负类识别崩溃   │  Scope/Causal/Entity F1=0
                    │  5-class 一次   │
                    └─────────────────┘
```

**下一步提分必须动分类策略（P3 Cascade），而非继续堆检索。**

### 6.4 P3 Cascade 实测：瓶颈仍在分类，但方向需修正

P3 dev300 结果**验证**了「分类策略比检索更重要」，同时暴露 Cascade 当前实现的副作用：

| 维度 | E5 flat | P3 Cascade | 解读 |
|------|---------|------------|------|
| Supported Recall | 0.991 | 0.732 | Stage1 过严，387 句 Supported 被误杀 |
| Supported Precision | 0.945 | 0.971 | 误杀后 Precision 反升，但 Recall 损失更大 |
| 负类总预测数 | ~25 | ~450 | flat 几乎不预测负类；Cascade 过度预测 |
| Contradiction | F1=0.46 | F1=0.04 | flat 唯一有效负类，Cascade 反而破坏 |
| PEM | 0.70 | 0.32 | 单句误杀导致整段 PEM 崩溃 |

**机制解释**：

```
E5 flat：  「宁可 Supported」→ 高 Recall、负类 F1≈0、Score 0.493
P3 cascade：「Stage1 偏 NO」→ 负类有检出、Supported 误杀、Score 0.289
理想 P3'：「Stage1 偏 YES + 负类精判」→ 保留 E5 的 Supported + 提升负类 F1
```

P3 不是失败实验，而是证明了：**负类可分，但 Stage1 与 Contradiction 顺序需要重调**。

---

## 7. 实验间不可比性说明

以下对比**无效或需谨慎**：

| 对比 | 问题 |
|------|------|
| E0 全量 0.376 vs E5 dev 0.493 | 数据量、子集分布、record vs sentence 均不同 |
| E1 20条 vs E3 20条 | 样本太少，Score 方差大 |
| E0 vs E6 | 检索、模式、数据量全不同 |

**有效对比**：

- ✅ E5 vs E6（dev 300，仅 Rerank on/off）
- ✅ 未来：同 dev 300 上 E0' record vs E5 sentence
- ✅ 未来：P3 Cascade vs E5（同 dev 300）→ **已完成，P3 Score 更低**

---

## 8. 错误类型与典型案例

### 8.1 Scope Overgeneralization 漏检

Gold 含 Scope 的句子常含过度泛化措辞（all, generally, across datasets…），模型仍预测 Supported。

→ 需要 **P3 专用 Scope 判定步骤**，而非更好的 caption 检索。

### 8.2 Unsupported Entity / Causal 混淆

模型倾向 Supported，或将负类笼统归为 Contradiction / Unsupported Entity。

→ 需要 **Cascade 顺序判定**（Scope? → Entity? → Causal? → Contradiction?）。

### 8.3 PEM 低于句子准确率

Dev 300：句子准确率 93.7%，PEM 70.0%。

约 **30% 段落**存在「大部分句子对、一句错」——单句错误即整段 PEM=0。Verifier / 段内一致性检查（P4）可改善 PEM。

---

## 9. 经费与 API 成本

| 实验 | 规模 | 约 LLM 调用 | 相对费用 |
|------|------|-------------|----------|
| E0 record 全量 | 3333 claims | ~3,333 | 低 |
| E5/E6 sentence dev300 | 300 claims, 1538 句 | ~1,538 | 中 |
| P3 Cascade dev300 | 300 claims, 1538 句 | ~2,502 | 中高 |
| E0 sentence 全量（未跑） | 17547 句 | ~17,547 | **高** |
| E4 Routing 激进 | 130 句 | ~50 | 低（但 F1 崩） |

**建议**：

- 开发迭代：**固定 dev 300**，不反复全量
- 最终提交：**record 全量 1 次** 或 dev 验证最优配置后再跑 testp1
- Rerank：**零 API**，可常开
- Routing：**默认关闭负类短路**

---

## 10. 总结论

### 10.1 数字一句话

| 问题 | 答案 |
|------|------|
| 当前最好 dev300 Score？ | **0.493**（E5）；P3 v2 **0.416** |
| P3 v2 相对 v1？ | Score **+0.127**；Macro-F1 **0.310**（超 E5 0.285） |
| P2 Rerank 有没有用？ | Dev 300 上无显著收益（Δ=−0.001） |
| 真正瓶颈？ | **PEM**（v2 0.52 vs E5 0.70）；负类 FP |
| 下一步？ | **混合策略 / Reflection / P4 Verifier**；详见 `P3_CASCADE_V2_RESULTS.md` |

### 10.2 决策建议

| 用途 | 推荐配置 |
|------|----------|
| **Score 最优** | **E5**（Hybrid + sentence + flat，0.493） |
| **Macro-F1 / 负类** | P3 v2（0.310 F1，五类均有预测） |
| **继续研发** | 混合策略、Reflection、P4 段内 Verifier |
| **论文 ablation** | E0 / E5 / E6 / P3 v1 / P3 v2 |
| **暂不建议** | 全量 sentence 反复跑、激进 Routing、VLM |

### 10.3 待跑实验（Backlog）

- [ ] Dev 300：混合策略（flat + cascade 段内混合）
- [x] Dev 300：P3 v2 Cascade（Score 0.416，Macro-F1 0.310）
- [ ] Dev 300：P3 v2 + Reflection
- [ ] Dev 300：BM25+sentence vs Hybrid+sentence
- [ ] Testp1 提交：最优配置全量 1 次

---

## 11. 复现与文件索引

### 11.1 评估命令

```bash
cd baseline

# Dev 300 Hybrid
python ../offline_eval/evaluate.py --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_hybrid.jsonl --match line

# Dev 300 Hybrid + Rerank
python ../offline_eval/evaluate.py --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_hybrid_rerank.jsonl --match line

# Dev 300 Cascade
python ../offline_eval/evaluate.py --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_cascade.jsonl --match line

# 全量 baseline
python ../offline_eval/evaluate.py --track 1 \
  --gold ../data/traindev-track-1.jsonl \
  --pred outputs/traindev_predictions.jsonl --match line
```

### 11.2 文件索引

| 类型 | 路径 |
|------|------|
| Dev 划分 | `outputs/dev_split_300/dev.jsonl` |
| E0 预测 / 报告 | `outputs/traindev_predictions.jsonl`, `traindev_predictions_eval_result.json` |
| E5 预测 / 报告 | `outputs/dev300_hybrid.jsonl`, `dev300_hybrid_eval_result.json` |
| E6 预测 / 报告 | `outputs/dev300_hybrid_rerank.jsonl`, `dev300_hybrid_rerank_eval_result.json` |
| P3 预测 / 报告 | `outputs/dev300_cascade.jsonl`, `dev300_cascade_eval_result.json` |
| P3 实现文档 | `docs/P3_CASCADE.md` |
| 数据处理文档 | `docs/DATA_PIPELINE.md` |
| 对比脚本 | `scripts/run_dev300_compare.sh`, `scripts/split_dev.py`, `scripts/analyze_dev_split.py` |
| P2 实现文档 | `docs/P2_CROSS_ENCODER_RERANK.md` |
| P3 v2 结果与计划 | `docs/P3_CASCADE_V2_RESULTS.md` |
| **本文档** | `docs/RESULTS_ANALYSIS.md` |

---

## 12. 消融实验表（论文用）

| System | Retrieval | Rerank | Classifier | Dev300 Score | Dev300 Macro-F1 | Dev300 PEM |
|--------|-----------|--------|------------|--------------|-----------------|------------|
| Baseline (E0‡) | BM25 | ✗ | record LLM | — | — | — |
| +Hybrid (E5) | Hybrid | ✗ | sentence LLM | 0.493 | 0.285 | 0.700 |
| +Rerank (E6) | Hybrid | ✓ | sentence LLM | 0.492 | 0.283 | 0.700 |
| +Cascade v1 (P3) | Hybrid | ✓ | cascade | 0.289 | 0.255 | 0.323 |
| +Cascade v2 (P3) | Hybrid | ✓ | cascade+flat回退 | **0.416** | **0.310** | 0.523 |

‡ E0 为全量 3333 record 模式，Score=0.376，不与 dev300 同行比较。

---

## 13. 综合结论：我们学到了什么

### 13.1 已验证的事实

1. **Hybrid 检索 + sentence 模式** 是当前 dev300 最优底座（Score 0.493）
2. **Cross-Encoder Rerank** 零 API 成本，可常开，但不提分
3. **Flat 5-class LLM** 几乎只预测 Supported + 少量 Contradiction，Scope/Entity/Causal F1=0
4. **Cascade v2** 激活全部五类负类预测；Macro-F1 0.310 超 E5，但 PEM 0.523 低于 E5 0.700
5. **PEM 是主要失分点**：E5 句子准确率 93.7% 但 PEM 仅 70%——约 30% 段落「一句错全段错」

### 13.2 当前最优配置（2026-07-04）

| 场景 | 推荐 | Dev300 Score | 全量 Score |
|------|------|--------------|------------|
| 比赛提交 | E5/E6 Hybrid + sentence flat | 0.493 | 待跑 testp1 |
| 论文 ablation | E0 / E5 / E6 / P3 四行对比 | — | E0=0.376 |
| 继续研发 | P3' 调优（见 §14） | 目标 >0.493 | — |

### 13.3 Score 分解：为何 P3 更低

官方 Score = (Macro-F1 + PEM) / 2：

| 系统 | Macro-F1 | PEM | Score |
|------|----------|-----|-------|
| E5 | 0.285 | **0.700** | **0.493** |
| P3 | 0.255 | 0.323 | 0.289 |

- Macro-F1 仅差 0.030（负类略有提升，Supported F1 下降）
- **PEM 差 0.377 是主因**——387 句 Supported 被误杀，大量段落从「全对」变「有错」

---

## 14. 接下来应该做什么

> 按优先级排序；开发迭代固定 **dev 300**，避免反复全量 API 调用。

### 优先级 P0：比赛提交（若 deadline 临近）

**目标**：先有一次有效 testp1 提交，保底分数。

```bash
cd baseline
export HF_ENDPOINT=https://hf-mirror.com

# 用 E5 最优配置跑 test 集（或 traindev 全量 sentence，视比赛要求）
python run.py \
  --input ../data/test-track-1.jsonl \
  --output outputs/testp1_hybrid.jsonl \
  --retrieval hybrid \
  --classifier flat \
  --mode sentence \
  --resume
```

- 若 API 预算有限：可先用 **E0 record 全量**（Score 0.376）提交保底
- 若预算允许：E5 sentence 全量（17547 句 ≈ 1538×11 量级 API，需估算费用）

---

### 优先级 P1：混合策略（v2 完成后最高 ROI）

**背景**：v2 Macro-F1 0.310 > E5 0.285，但 Score 0.416 < E5 0.493（PEM 拖累）。

| 方案 | 做法 | 目标 |
|------|------|------|
| A. 段内混合 | 多数句 Supported 时，仅复核孤立负类句 | PEM ↑ |
| B. 仅负类 cascade | flat 判非 Supported 时再 cascade 细分子类 | 保留 E5 Contradiction |
| C. Entity/Scope double-check | 负类 YES 需二次确认 | 减 FP |

**成功标准**：dev300 Score > 0.45，Macro-F1 > 0.30。

详见 `docs/P3_CASCADE_V2_RESULTS.md` §8。

---

### 优先级 P1'：P3 Stage1 调优（✅ v2 已完成）

v2 已实现：放宽 Stage1、Contradiction 优先、flat 回退、歧义默认 YES。  
结果：Score 0.289 → **0.416**；下一步见混合策略。

---

### 优先级 P2：P3 + Reflection

**动机**：Reflection 可能纠正 Stage1 误判，但 API +1 次/句。

```bash
python run.py --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_cascade_reflect.jsonl \
  --retrieval hybrid --rerank --classifier cascade --reflection --resume
```

**成功标准**：Score > P3 baseline（0.289），且 > E5（0.493）才值得全量。

---

### 优先级 P3：P4 Evidence Filter / 段内一致性

**动机**：PEM 0.70 说明 30% 段落因单句错误全段失分。

方向：

- 段落级 Verifier：多数句子 Supported 时，对少数负类预测做二次确认
- Evidence 质量过滤：caption 过短时跳过负类判定
- 段内标签平滑：Contradiction 与 Supported 不应在同段频繁交替

---

### 优先级 P4：补全 Ablation（论文用，非紧急）

| 实验 | 目的 |
|------|------|
| BM25+sentence vs Hybrid+sentence（dev300） | 隔离 P1 Hybrid 收益 |
| E5 record vs E5 sentence（同 dev300） | 隔离 record/sentence 模式差异 |
| 保守 Routing（仅 Supported 短路） | API 节省 vs Score |

---

### 建议时间线

```
Week 1（现在）
├── [P0] testp1 提交（E5 或 E0 保底）
├── [P1] P3 Stage1 调优 × 2–3 轮（dev300）
└── [P2] Reflection 对比 1 次

Week 2
├── [P1] 若 P3' > E5 → 全量 sentence 跑 testp1
├── [P3] P4 段内 Verifier 原型
└── [P4] 补 ablation 表

不建议现在做
├── 全量 sentence LLM 反复跑（API 贵）
├── VLM / OCR（数据以 caption 为主，ROI 低）
└── 继续堆检索模型（P2 已证无效）
```

---

### 决策树（快速参考）

```
deadline 近？
├── 是 → E5/E6 跑 testp1 提交
└── 否 → 调 P3 Stage1（方案 A/B/C）
         ├── Score > 0.493 → 全量 + 提交
         └── Score ≤ 0.493 → 试 Reflection / P4 Verifier
                              └── 仍不行 → E5 提交 + 论文写 P3 负类分析
```

---

*文档维护：`baseline/docs/RESULTS_ANALYSIS.md`*
