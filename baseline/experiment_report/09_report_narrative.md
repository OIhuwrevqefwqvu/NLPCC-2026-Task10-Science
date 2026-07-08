# 09 — 实验报告叙事框架（改进版）

> **用途**：按科研 Story 撰写报告，避免「实验流水账」  
> **配套**：数字引 [06_results_comparison.md](06_results_comparison.md)，图表引 [figures/](figures/)，机理引 [07_analysis_summary.md](07_analysis_summary.md)  
> **原则**：提出问题 → 建立基线 → 定位瓶颈 → 假设 → 验证 → 结论 → 展望

---

## 0. 全文一句话主线（摘要可用）

本文围绕 NLPCC 2026 Task 10 Track 1，先构建 Hybrid RAG + Flat 强基线（E5，Score 0.493），再通过分阶段消融实验验证三类假设：检索是否饱和、多阶段验证能否提升负类识别、本地模型能否替代 API。实验表明，**当前瓶颈不在检索，而在细粒度 evidence-grounded 事实验证**；多阶段方法与 GRACE 可提升 Macro-F1，但 ungrounded/过宽 override 会严重损害 PEM。最终提交采用 E5，论文方法探索以 GRACE/E11 为主线。

---

## 1. 五阶段科研路线（全文总图，建议放 §1.3 或 §3.7 开头）

```
官方任务（Scientific Claim Verification, 5 类标签）
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│ Stage 1：建立基线                                        │
│ 目标：可复现、可对比的强系统                              │
│ 实验：E0（弱基线）→ E5（Hybrid RAG + Flat sentence）      │
│ 结论：E5 dev300 Score 0.493，作为后续统一对照             │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│ Stage 2：检索是否为瓶颈？                                 │
│ 假设 H1：更好的检索/证据 → 更高 Score                    │
│ 实验：E6（+Rerank）、E5+OCR（多模态）                    │
│ 结论：H1 部分 falsify — E6 Δ≈0，OCR Score↓0.028         │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│ Stage 3：推理/验证能否提升负类？                          │
│ 假设 H2：多阶段事实验证 → Macro-F1↑                       │
│ 实验：P3 v2、P3.5、E7、E7′、E10 GRACE                    │
│ 结论：H2 confirm（Macro-F1↑）但 PEM↓↓；E7 激进版 falsify  │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│ Stage 4：本地模型能否替代 API？                           │
│ 假设 H3：微调/判别式模型可接近 E5                         │
│ 实验：E8 v1/v2a（QLoRA）、E9（DeBERTa）、E11（Probe LoRA）│
│ 结论：H3 falsify — 塌缩 Supported，最高 0.451 < E5        │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│ Stage 5：总结与展望                                       │
│ 瓶颈：Fine-grained Evidence Verification                 │
│ 提交：E5；方法：GRACE + Probe 融合 + 合成负样本 + VLM     │
└─────────────────────────────────────────────────────────┘
```

### 五阶段对照表（可原样入正文）

| 阶段 | 目标 | 对应实验 | 核心结论 |
|------|------|----------|----------|
| **Stage 1** | 构建稳定可复现基线 | E0、**E5** | E5 综合分最优（0.493），统一对照 |
| **Stage 2** | 验证检索是否为瓶颈 | E6、E5+OCR | 检索栈接近饱和，继续堆检索收益有限 |
| **Stage 3** | 提升负类识别 | P3、P3.5、E7、E7′、**E10** | Macro-F1↑，PEM↓；需 witness 约束 |
| **Stage 4** | 探索轻量部署 | E8、E9、**E11** | 不平衡 + 任务形式导致塌缩，未超 API |
| **Stage 5** | 定位瓶颈与展望 | 分析 + Future Work | 瓶颈在细粒度验证，非 retrieval |

---

## 2. 核心科学问题（勿写成「baseline 很差」）

**错误表述**：E5 Macro-F1 很低，所以不断试新方法。

**正确表述**：

> E5 在官方综合分 Score 上已达 dev300 最优（0.493），句准确率 93.7%，PEM 0.700。但 per-class 分析显示：除 Contradiction（F1≈0.46）外，Entity/Scope/Causal 的 F1≈0；同时 P3/E10 实验揭示 **Macro-F1 与 PEM 存在显著 trade-off**。因此本研究的核心问题不是「替换一个更差的基线」，而是：**在保持段落级正确率（PEM）的前提下，如何实现细粒度、可审计的负类事实验证。**

---

## 3. 三个假设与验证结论（§3 实验章节的逻辑骨架）

| 假设 | 内容 | 验证实验 | 结论 | 写法关键词 |
|------|------|----------|------|------------|
| **H1** | 检索不足限制性能 | E6、E5+OCR | **部分 falsify** | E6 Score 0.492（Δ−0.001）；OCR 0.465 |
| **H2** | 多阶段验证可提升负类 | P3 v2、P3.5、E7、E10 | **confirm + 风险** | P3 Macro-F1 0.310；E10 0.353；E7 full 0.129 |
| **H3** | 本地模型可替代 API | E8、E9、E11 | **falsify** | 最高 E8 v2a 0.451；E11 0.237 |

**H2 机制细分（必写，体现科研深度）**：

| 方法 | 机制 | Score | Macro-F1 | PEM | 教训 |
|------|------|------:|---------:|----:|------|
| P3 v2 | 固定 Cascade + flat 回退 | 0.416 | 0.310 | 0.523 | 多阶段可挖负类，误杀 Supported |
| E7 full | 开放式 decompose verify | 0.129 | 0.206 | 0.053 | **无 ground 约束的 verify 不可信**（net −503） |
| E7′ | 关闭 decompose | 0.472 | 0.254 | 0.690 | 保守策略接近 E5 |
| E10 GRACE | rubric + **witness** + 非对称融合 | 0.227 | **0.353** | 0.100 | witness 方向对，门槛仍不足（net −561） |

---

## 4. 分章写作模板（复制后扩写）

---

# 第一章 概述

## §1.1 项目背景

**本节目的**：交代「为什么做这个任务」，**不要**写实验。

**开头段模板**：

> 大语言模型在科学文献理解、摘要生成等场景广泛应用，但其输出存在幻觉（Hallucination）风险，生成内容可能与原文证据不一致。检索增强生成（RAG）通过引入外部证据缓解知识缺失，但 **证据是否真正支持生成内容（Faithfulness）** 仍是开放问题。NLPCC 2026 Shared Task 10 Track 1 将这一问题形式化为 **Scientific Claim Verification**：给定 claim 与 evidence bundle，对每句判断 Supported 或四类 guideline violation。

**逻辑链（可做成示意图）**：

```
LLM 广泛应用 → Hallucination → RAG → Faithfulness 问题
    → Scientific Claim Verification → NLPCC Track 1 → 本文工作
```

**收尾句模板**：

> 因此，本项目围绕 NLPCC 2026 Track 1 任务，设计了一套基于 Hybrid Retrieval 与多阶段事实验证的实验框架，对检索增强、推理策略与本地部署三类路线进行系统比较，**目标是在可复现前提下定位系统瓶颈，而非单纯追求单次分数。**

---

## §1.2 研究内容

**本节目的**：写「研究什么问题」，**不要**写具体实验编号。

**三个研究问题模板**：

> 本文主要研究以下三个问题：
>
> **（1）检索增强是否仍是主要性能瓶颈？** Hybrid Retrieval（BM25 + 稠密向量 + RRF）相对 Flat 基线能带来多大增益？进一步叠加 Cross-Encoder 重排或多模态 OCR 是否仍有收益？
>
> **（2）多阶段事实验证是否优于一次性五分类？** Cascade、条件验证、Agentic 分解、GRACE 等非对称 checklist 能否在提升 Macro-F1 的同时保持可接受的 PEM？
>
> **（3）本地轻量模型能否替代 API 大模型？** QLoRA 生成式微调、DeBERTa 判别式分类、Guideline Probe LoRA 在极度类别不平衡下表现如何？

**收尾句**：

> 围绕上述问题，本文设计五阶段消融实验，在固定 dev300 评估协议下逐项验证假设。

---

## §1.3 研究计划与技术路线

**建议直接插入本文 §0 的五阶段图**，配 1 段说明：

> 研究按计划分为五阶段：首先建立 E5 强基线；其次验证检索与多模态（E6、OCR）；再次探索多阶段验证（P3、E7、E10）；进而评估本地模型（E8、E9、E11）；最后综合机理分析并提出改进方向。各阶段均使用 seed=42 的 dev300 子集（300 claims / 1538 sentences）保证可比性。

---

# 第二章 相关技术

**原则**：每项技术 2–3 句 + **一句「与本文关系」**，避免百科式堆砌。

## §2.1 检索技术

| 技术 | 要点 | 与本文 |
|------|------|--------|
| BM25 | 稀疏词项匹配 | E0/E5 检索栈之一 |
| Dense Retrieval | BGE、SPECTER 语义向量 | 在线 encode，按 claim 建索引 |
| Hybrid + RRF | 多路召回融合 | **E5 核心检索模块** |
| Cross-Encoder Rerank | 精排 query-doc 对 | E6 验证「重排是否饱和」 |

**收尾**：本文默认检索配置为 BM25 + BGE-small + allenai-specter → RRF top-5，与 E5 对齐。

## §2.2 大语言模型与 Prompt 分类

- API：**DeepSeek**（E5 及多阶段 verify）
- 本地：**Qwen2.5-3B-Instruct**（E8/E11 QLoRA）
- **Sentence-level** 逐句检索 + 分类（非 record 整段一次）

## §2.3 RAG 在本任务中的含义

> 本文 RAG 指：**Retrieve**（Hybrid 检索 top-5 caption）→ **Augment**（合并 text 证据拼入 prompt）→ **Generate**（LLM/LoRA 输出标签）。Embedding 在检索器内按 claim **在线计算**，无离线向量库预处理。

## §2.4 事实验证相关工作

| 工作 | 关系 |
|------|------|
| FEVER / SciFact | 声明-证据验证范式，SciFact 与本文最接近 |
| GRACE 思想 | 本文 E10：H₀(Supported) + witnessed falsification |
| MiniCheck | **Future Work**：claim-evidence 二元验证再融合 |

**收尾**：本文方法属于 **Evidence-grounded Fact Verification**，后文实验均在此框架下展开。

---

# 第三章 算法实现与实验

**原则**：按**模块**组织，不按 E5/E6/E7 编号流水账。

---

## §3.0 实验协议（必写，防导师质疑可比性）

**模板**：

| 项目 | 设置 |
|------|------|
| 全量数据 | traindev 3333 claims（`traindev-track-1.jsonl`） |
| 开发评估 | dev300，seed=42，300 claims / 1538 sentences |
| 训练池 | train3033（E8/E9/E11，与 dev 互斥） |
| 指标 | Macro-F1、**PEM**（段落全对率）、Score = (Macro-F1+PEM)/2 |
| 复现 | `outputs/*_eval.txt`，`offline_eval/evaluate.py` |

**注意**：E0（全量 record，Score≈0.376）**不可**与 dev300 sentence 模式比绝对分。

---

## §3.1 数据集介绍

**必放标签分布表**：

| 标签 | 全量占比（约） | dev300 句数（约） |
|------|---------------|------------------|
| Supported | 90.5% | — |
| Scope Overgeneralization | 3.3% | 55 |
| Unsupported Entity | 3.5% | 51 |
| Unsupported Causal | 1.5% | 22 |
| Contradiction | 1.2% | 23 |

**要点**：极度不平衡 → Macro-F1 对稀有类敏感、PEM 对 Supported recall 敏感。

---

## §3.2 系统总体框架

**必画图**（见 [03_code_architecture.md](03_code_architecture.md)）：

```
Input (claim + evidence_bundle)
    → Evidence Builder（展平 text/caption）
    → Hybrid Retrieval（BM25+BGE+SPECTER, top-5）
    → [可选] Cross-Encoder Rerank
    → Classifier（Flat / Cascade / Agentic / GRACE / LoRA / Encoder）
    → Prediction JSONL
    → offline_eval（Macro-F1, PEM, Score）
```

---

## §3.3 Baseline 设计（Stage 1）

**为什么 E5**：

| 设计选择 | 理由 |
|----------|------|
| Hybrid 而非 BM25-only | 融合稀疏+语义召回 |
| Sentence 而非 record | 逐句检索更精准 |
| Flat 5-class | 简单、可复现、PEM 高 |

**收尾句**：

> E5（Hybrid RAG + Flat LLM）在 dev300 上取得 Score **0.493**、PEM **0.700**，作为后续所有实验的**统一基线**。E5 的策略是 high Supported recall，因此 Macro-F1 仅 0.285——这是**任务与指标 trade-off 的结果**，而非实现缺陷。

---

## §3.4 检索模块实验（Stage 2，验证 H1）

**只写**：E6、E5+OCR（可选提 B1 2026 未跑）

| 实验 | 方法 | Score | 相对 E5 |
|------|------|------:|--------:|
| E5 | Hybrid + Flat | 0.493 | — |
| E6 | + CrossEncoder Rerank | 0.492 | Δ−0.001 |
| E5+OCR | + Tesseract 全量 OCR | 0.465 | Δ−0.028 |

**小节结论模板**：

> Stage 2 实验**部分否定 H1**：在 E5 已使用 Hybrid top-5 的前提下，Cross-Encoder 重排几乎无增益（Δ≈0），说明 dev300 上检索候选空间已较饱和；全量 OCR 拼接反而引入噪声，Score 下降。瓶颈**不在继续升级 retriever**，而在如何利用有限 evidence 做细粒度判断。

---

## §3.5 分类与验证模块实验（Stage 3，验证 H2）

**分三类写机制，不要混为一谈**：

### （1）Cascade / Conditional（P3、P3.5）

> P3 v2 通过多步 YES/NO + flat 回退，Macro-F1 提升至 **0.310**（+0.025），但 PEM 降至 **0.523**（−0.177）。P3.5 的 rerank 置信度门控未能解决「置信度≠证据充分性」问题（Score 0.421）。

### （2）Agentic（E7 / E7′）

> E7 full 引入开放式 decompose verify，605 次 override 中 **534 次改错**（net −503），Score 跌至 **0.129**——**H2 的激进形式被 falsify**。E7′ 关闭 decompose 后 Score **0.472**，接近 E5，说明误触发是主因。

### （3）GRACE（E10，本文方法探索）

> E10 将问题重形式化为 H₀(Supported) + guideline-routed checklist + witness gate。Macro-F1 达全实验最高 **0.353**，但 717 次 override 中 631 次改错 flat 正确预测，PEM 仅 **0.100**。Witness 拦截 72 次，尚不足以抑制误 override。

**小节结论模板**：

> Stage 3 **确认 H2 的一半**：多阶段验证**能够**提升负类识别（Macro-F1），但**若以牺牲 PEM 为代价则不适合作为提交方案**。从 E7→E10 的演进说明：负类验证需要**可审计约束（witness）**，且 Router 触发阈值需与 E5 flat prior 更保守地融合。

**插图**：fig6 E10 override 转移；表 B override 统计（见 [07_analysis_summary.md](07_analysis_summary.md)）。

---

## §3.6 本地模型实验（Stage 4，验证 H3）

| 实验 | 模型 | 任务形式 | Score | Macro-F1 | 现象 |
|------|------|----------|------:|---------:|------|
| E8 v1 | Qwen2.5-3B QLoRA | 5-class SFT | 0.438 | 0.194 | 塌缩 Supported |
| E8 v2a | + 类别平衡 | 5-class SFT | 0.451 | 0.215 | 略改善 |
| E9 | DeBERTa-v3 | 判别式 + Hybrid | 0.438 | 0.194 | 同 E8 v1 |
| E11 | Qwen2.5-3B QLoRA | **4× binary probe** | 0.237 | 0.218 | 任务重形式化，PEM 仍低 |

**E11 一段话（含模型，可直接用）**：

> E11 将四类负标签拆为四个二元 guideline probe，在 train3033 上构建 64036→1440 平衡样本，证据与 E5 对齐（Hybrid top-5），用 Qwen2.5-3B 4-bit QLoRA 微调；推理时每句跑 4 次 probe，默认 Supported，按 ENT→SCO→CAU→CON 优先级融合。结果表明 probe 路线单独仍不及 E8 v2a（0.451），且 PEM 仅 0.257，说明**任务形式改进必要但不充分**，需与 E5 flat prior  ensemble。

**小节结论模板**：

> Stage 4 **否定 H3**：在 90% Supported 分布下，monolithic 5-way 微调（生成式/判别式）均塌缩；E11 的 probe 设计缓解了对称分类问题，但未解决 PEM。本地部署需结合 **类别重采样 + 与强基线融合**，而非单独替换 API。

---

## §3.7 实验结果综合分析

**必放三张**：

1. **表 A**：主结果总表 → 引 [06_results_comparison.md](06_results_comparison.md) §1  
2. **图 1**：fig1 全实验指标  
3. **图 2（建议新增）**：PEM vs Macro-F1 散点 — E5 右上 PEM，E10 左上 Macro-F1  

**分析段模板**：

> 综合五阶段实验，可以观察到清晰的 **PEM–Macro-F1 trade-off**：E5 与 E10 分别占据两个极端（Score 0.493 vs 0.227）。检索层优化（E6）无法打破该 trade-off；推理层优化（P3/E10）可移动 Macro-F1 但损害 PEM；模型层替换（E8/E9/E11）未超越 API 基线。因此，**当前任务的真正瓶颈是 fine-grained evidence verification under paragraph-level consistency constraint**，而非 retrieval quality。

---

# 第四章 总结与讨论

## §4.1 结论（建议四点）

> **（1）** 在统一 dev300 协议下，Hybrid RAG + Sentence-level Flat 分类（E5）取得最优综合性能（Score 0.493, PEM 0.700），适合作为**比赛提交方案**。
>
> **（2）** Cross-Encoder 重排与全量 OCR 对 E5 增益有限或为负，表明**检索栈在现有数据规模下接近饱和**。
>
> **（3）** 多阶段验证（Cascade、GRACE）可提升 Macro-F1（最高 0.353），但激进 override 会严重降低 PEM；E7 实验 **falsify** 了「开放式 decompose 即可提升验证」的假设。
>
> **（4）** 本地 QLoRA/Encoder/Probe 微调受类别不平衡与任务形式制约，**未能超越 API 基线**；瓶颈在于细粒度、可审计的事实验证，而非单纯换模型。

**收尾**：

> 综合实验结果，本文最终采用 **Hybrid Retrieval + Flat Classification（E5）** 作为提交配置；**GRACE 与 Probe LoRA** 作为方法探索与未来融合方向。

---

## §4.2 未来展望（按优先级，统一「现象→方法→预期」格式）

### P1 — E5 + Probe / MiniCheck 融合（最优先）

> **现象**：E11 probe 单独 Score 0.237，但 Macro-F1 方向与 E10 一致。  
> **方法**：仅当 E5=Supported 且某 probe violated 时 override；或拆为 claim-evidence 二元验证再规则融合。  
> **预期**：在保持 E5 高 PEM 前提下，针对性提升负类 recall。

### P2 — 合成负样本（Synthetic Data）

> **现象**：E8/E9/E11 塌缩，train 中 Supported≈90%。  
> **方法**：LLM 构造 Entity/Scope/Causal 负例，过采样或 contrastive 训练。  
> **预期**：缓解 monolithic 5-way 与 probe 训练的类别偏斜。

### P3 — VLM 替代 OCR

> **现象**：E5+OCR Score 0.465（↓0.028），Tesseract 噪声大。  
> **方法**：图表类 evidence 用 VLM 做 selective verification，而非全量拼接。  
> **预期**：多模态证据利用率提升，避免文本过长干扰 Flat。

### P4 — Reasoning Distillation

> **现象**：API E5 远强于本地 E8（0.493 vs 0.451）。  
> **方法**：强模型生成 witness/推理链，蒸馏至 Qwen2.5-3B。  
> **预期**：本地模型获得可审计推理能力。

### P5 — Program-of-Thought / 结构化抽取

> **现象**：Entity/数值类错误在 E10 转移中占比高（Supported→Entity 467 次）。  
> **方法**：对 claim 中实体、指标、数值结构化抽取 + 规则引擎。  
> **预期**：确定性验证降低 LLM 幻觉式 override。

---

## §4.3 局限（诚实写，加分项）

1. dev300 为本地随机划分，非官方 test；结论需 testp1 交叉验证。  
2. Causal/Contradiction 在 dev300 仅 ~20 句，单类 F1 波动大。  
3. E10′ / E10−W ablation 因 API 中断未完成（63/13 条）。  
4. E0 与 dev300 评估模式不同，不可直接比绝对 Score。

---

## 5. 提交方案 vs 论文方法（避免导师问「到底哪个是你的工作」）

| 角色 | 配置 | 数字 | 说明 |
|------|------|------|------|
| **比赛提交** | E5 Hybrid + Flat | Score 0.493 | 综合分与 PEM 最优 |
| **论文 Method** | GRACE（E10） | Macro-F1 0.353 | 非对称 falsification 框架 |
| **方法延伸** | E11 Probe LoRA | Score 0.237 | 可训练 probe，待与 E5 融合 |

---

## 6. 写作禁忌 checklist

- [ ] 不要按 E5→E6→E7… 流水账，要按 Stage 1–5 叙事  
- [ ] 不要说「baseline 很差所以试了很多方法」  
- [ ] 不要跨 E0 全量与 dev300 比绝对 Score  
- [ ] 不要混淆 PEM 与 MoE（Mixture of Experts）  
- [ ] 不要把 E7 写成「失败」，应写 **hypothesis falsified**  
- [ ] 不要忽略 E11 在 Stage 4 的位置  
- [ ] Future Work 不要写「继续努力」，要挂钩实验现象  

---

## 7. 附录：扩写时引用的本仓库文件

| 需要 | 文件 |
|------|------|
| 数字 | [06_results_comparison.md](06_results_comparison.md) |
| 图表 | [figures/fig1](figures/fig1_all_experiments_metrics.png) – fig6 |
| 机理 | [07_analysis_summary.md](07_analysis_summary.md) |
| 命令 | [05_experiment_procedures.md](05_experiment_procedures.md) |
| 代码 | [../main_code/README.md](../main_code/README.md) |

---

*维护：与 [08_report_outline.md](08_report_outline.md) 互补——08 为章节清单，本文为 Story 叙事与段落模板。*
