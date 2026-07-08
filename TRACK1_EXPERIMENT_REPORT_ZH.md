# NLPCC 2026 Task 10 Track 1 — 实验报告概要

> **赛道**：Track 1 — 面向实验结果的陈述级忠实性判定  
> **评估集**：dev300（seed=42，300 claims / 1538 句）  
> **当前最优**：E5 Hybrid + Flat LLM（Score **0.493**）  
> **文档用途**：技术报告 / 实验报告撰写底稿  
> **更新日期**：2026-07-07

---

## 目录

1. [任务与目标](#1-任务与目标)
2. [整体思路概要](#2-整体思路概要)
3. [系统架构与完整实验流程](#3-系统架构与完整实验流程)
4. [数据处理](#4-数据处理)
5. [方法设计](#5-方法设计)
6. [重点代码实现](#6-重点代码实现)
7. [消融实验与结果](#7-消融实验与结果)
8. [核心发现与局限](#8-核心发现与局限)
9. [2026 时代替代实现思路探索](#9-2026-时代替代实现思路探索)
10. [复现命令与文件索引](#10-复现命令与文件索引)

---

## 1. 任务与目标

### 1.1 任务定义

给定 **证据材料包（evidence bundle）** 与 **陈述段落（claim paragraph）**，对段落内每个句子输出 5 类标签之一：

| 标签 | 含义 |
|------|------|
| `Supported` | 句子被证据充分支持 |
| `Unsupported Entity` | 提及证据不支持的数据集、指标、模型变体、基线等实体 |
| `Scope Overgeneralization` | 将结论推广到超出证据支持的范围 |
| `Unsupported Causal Mechanistic` | 引入证据不支持的因果/机制性解释 |
| `Contradiction` | 与证据直接矛盾 |

Gold 允许多标签；预测命中任一 gold 标签即算该句正确。

### 1.2 官方评估指标

| 指标 | 含义 |
|------|------|
| **Macro-F1** | 5 类 F1 宏平均，考察各类均衡表现 |
| **PEM** | Paragraph Exact Match：段落内**全部**句子标签正确才算 1 |
| **Score** | `(Macro-F1 + PEM) / 2`，官方排名综合分 |

### 1.3 数据特点（影响方法选择）

| 特征 | 数值 | 对方法的影响 |
|------|------|-------------|
| 总样本 | 3333 claims / 17547 句 | 极度类别不平衡 |
| Supported 占比 | ~90% | 模型易塌缩为「全 Supported」 |
| 负类合计 | ~6.3% 句子 | Macro-F1 方差大，dev300 上 Causal/Contradiction 仅 ~20 句 |
| 每 claim evidence 数 | 均值 1.20，97.6% ≤ 2 条 | **检索层收益有限**（候选池常只有 1 个 doc） |
| 多模态 | text + image/table caption | caption 为主；像素信息利用不足 |

### 1.4 实验目标

1. 建立可复现的 **Hybrid RAG + LLM** 强基线（E5）
2. 通过漏斗式 ablation 定位瓶颈（检索 / 重排 / 多阶段推理 / 多模态 / 本地微调）
3. 探索三类验证路线：**API 按需验证（Agentic/GRACE）、QLoRA 微调、判别式 Encoder**
4. 在改进有限的前提下，明确提交配置并记录失败机理

---

## 2. 整体思路概要

### 2.1 核心洞察

Track 1 的本质不是「检索相关段落」，而是 **claim–evidence 逻辑支持关系判定**，且在极端类别不平衡下，官方 Score 同时惩罚：

- **Macro-F1 低**：负类（Entity/Scope/Causal）几乎不被识别
- **PEM 低**：段落内一句错则整段 0

我们采用 **「强基线 → 逐层 ablation → 机制对照」** 策略：

```
E0（BM25 + record 一次性 5-class）
  → P1 Hybrid Retrieval（BM25 + BGE + SPECTER → RRF）
  → P2 Cross-Encoder Rerank（Δ≈0，检索已饱和）
  → E5 Hybrid + Sentence Flat（当前最优 Score 0.493）
  → P3 Cascade / P3.5 Conditional（Macro-F1↑ PEM↓↓）
  → P4 OCR 多模态（legacy OCR 引入噪声）
  → E7 Agentic / E10 GRACE（可审计 falsification，PEM 崩溃）
  → E8/E9/E11 本地模型（负类弱，塌缩 Supported）
```

### 2.2 设计原则

| 原则 | 说明 |
|------|------|
| **默认 Supported 假设** | 90%+ 句子为 Supported；保守策略有利于 PEM |
| **非对称 falsification** | 负类需「有证据地拒绝 H₀」，而非对称 5-class |
| **witness 可审计** | GRACE 要求 quote ⊆ evidence，避免 E7 式无约束 override |
| **固定 dev300 对比** | seed=42，所有 ablation 在同一子集上可比 |
| **决策日志** | 复杂 verify 必须输出 `*_decisions.jsonl` 便于归因 |

### 2.3 当前结论（一句话）

> **检索/重排已饱和；真正瓶颈在分类器对稀有负类的识别，且 Macro-F1 与 PEM 存在显著 trade-off。**  
> 提交配置：**E5 Hybrid + Sentence Flat**；GRACE/E11 等方法在 Macro-F1 上有方向性提升，但 PEM 不足，不宜替代 E5。

---

## 3. 系统架构与完整实验流程

### 3.1 总体流水线

```
┌─────────────────────────────────────────────────────────────────┐
│  官方 JSONL (traindev / test)                                    │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  数据加载 (data_loader.py)                                       │
│  claim_text + evidence_bundle + sentence_label                   │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  证据展平 (evidence_builder.py)                                  │
│  text / image_caption / table_caption → EvidenceDoc 列表         │
│  [可选 P4] OCR 缓存合并 (vision/ocr_cache.py)                    │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  逐句 Hybrid 检索 (retrieval/hybrid.py)                          │
│  BM25 + BGE + SPECTER → RRF → top-5                              │
│  [可选 P2] Cross-Encoder Rerank (rerank/cross_encoder.py)      │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  分类器 (classifier 分支)                                        │
│  flat | cascade | hybrid | agentic | grace | lora | encoder      │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  输出 predictions.jsonl + [可选] decisions.jsonl               │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  离线评测 (offline_eval/evaluate.py)                             │
│  Macro-F1 + PEM + Score + per-class F1 + 混淆矩阵                │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 标准实验流程（从零到报告）

#### 阶段 0：环境准备

```bash
cd baseline
pip install -r requirements.txt
cp .env.example .env   # 配置 DEEPSEEK_API_KEY 等
export HF_ENDPOINT=https://hf-mirror.com  # 可选，加速模型下载
```

#### 阶段 1：数据划分

```bash
python scripts/split_dev.py \
  --source ../data/traindev-track-1.jsonl \
  --output-dir outputs/dev_split_300 \
  --dev-size 300 --seed 42

# 验证代表性
python scripts/analyze_dev_split.py
```

#### 阶段 2：强基线 E5

```bash
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_hybrid.jsonl \
  --retrieval hybrid \
  --classifier flat \
  --mode sentence \
  --resume

python ../offline_eval/evaluate.py --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_hybrid.jsonl --match line
```

#### 阶段 3：逐层 Ablation

按 IMPLEMENTATION_ROADMAP 顺序运行 E6 / P3 / P3.5 / E5+OCR / E7 / E8 / E9 / E10 / E11，每次：

1. `python run.py ...` 生成预测
2. `evaluate.py` 评估
3. 复杂系统额外跑 `scripts/analyze_*.py` 生成决策分析
4. 结果归档至 `docs/` 与 `outputs/report/`

#### 阶段 4：报告生成

```bash
python scripts/analyze_report.py
# 输出：outputs/report/figures/*.png + docs/REPORT_ANALYSIS.md
```

#### 阶段 5：Test 提交

```bash
python run.py \
  --input ../data/testp1-track-1.jsonl \
  --output outputs/testp1_hybrid.jsonl \
  --retrieval hybrid --classifier flat --mode sentence --resume
```

---

## 4. 数据处理

### 4.1 数据文件

| 文件 | 路径 | 用途 |
|------|------|------|
| Train+Dev 全量 | `data/traindev-track-1.jsonl` | 3333 条，含 gold |
| 本地 Dev | `outputs/dev_split_300/dev.jsonl` | 300 条，ablation 评估 |
| 本地 Train | `outputs/dev_split_300/train.jsonl` | 3033 条，E8/E9/E11 训练 |
| Test P1/P2 | `data/testp1-track-1.jsonl` 等 | 比赛提交 |
| 图像 | `data/images/` | 解压 `images.zip` 后使用 |

### 4.2 证据展平逻辑

`evidence_builder.py` 将 `evidence_bundle` 中每条证据转为可检索的 `EvidenceDoc`：

| evidence type | 展平内容 | doc_id 格式 |
|---------------|---------|-------------|
| `text` | `text` 字段原文 | `txt-{bundle_idx}-{cap_idx}` |
| `image` | `image_caption`（可选 + OCR） | `img-{bundle_idx}-{cap_idx}` |
| `table` | `table_caption`（可选 + OCR） | `tbl-{bundle_idx}-{cap_idx}` |

**P4 OCR 融合**（`--ocr`）：

- 离线 Tesseract OCR → `outputs/ocr_cache.jsonl`
- caption 与 OCR 拼接：`{caption}\n\n[OCR extracted text]\n{ocr_text}`
- 支持 `--ocr-min-caption-len` 选择性融合（caption 过短时才加 OCR）

### 4.3 Dev 划分策略

- **方法**：从 traindev 随机 shuffle（seed=42），取前 300 条为 dev，其余 3033 条为 train
- **代表性**：标签比例、证据结构、段落长度与全量偏差 ±21% 以内
- **注意**：Causal/Contradiction 在 dev300 仅 ~20 句，per-class F1 波动大

### 4.4 LoRA / Probe 训练数据构建

| 实验 | 构建脚本 | 要点 |
|------|---------|------|
| E8 monolithic | `scripts/build_lora_dataset_v2.py` | 5-class SFT，E5 同款 prompt |
| E8 v2a | + `finetune/balance.py` | 负类过采样 |
| E11 probe | `scripts/build_probe_dataset.py` | 每句 4 条 probe 样本；Hybrid top-5 证据对齐 E5 |
| E9 encoder | `scripts/build_encoder_dataset.py` | claim+sentence+evidence → 5-class |

---

## 5. 方法设计

### 5.1 E5 — Hybrid + Sentence Flat（主基线 / 拟提交）

**思路**：逐句检索 top-5 证据，单次 LLM 调用直接输出 5 类标签。

**配置**：
- 检索：BM25 + BGE-small-en-v1.5 + allenai-specter → RRF(k=60) → top-5
- 分类：`--classifier flat --mode sentence`
- LLM：DeepSeek API，E5 同款 system/user prompt

**行为特征**：
- Supported Recall ≈ 0.99，句准确率 ~93.7%
- Entity/Scope/Causal F1 ≈ 0（几乎不预测负类）
- Contradiction F1 ≈ 0.46（唯一有效负类）

**为何最优**：在 Score = (Macro-F1 + PEM)/2 公式下，高 PEM（0.700）补偿了低 Macro-F1（0.285）。

---

### 5.2 P2 — Cross-Encoder Rerank（E6）

**思路**：在 Hybrid candidate pool（top-30）上用 ms-marco-MiniLM 重排，取 top-5 送 LLM。

**结果**：Score 0.492 vs E5 0.493（Δ ≈ 0）

**失效原因**：
1. 97%+ 样本 evidence 仅 1–2 条，rerank 无排序空间
2. 相关性分数 ≠ 逻辑支持关系

---

### 5.3 P3 — Cascade 多阶段推理

**思路**：Stage1「是否 Supported?」→ 若 NO，顺序跑 Contradiction / Entity / Scope / Causal 二元探针 → 可选 flat 回退。

**版本演进**：

| 版本 | 关键改动 | Score | Macro-F1 | PEM |
|------|---------|------:|---------:|----:|
| P3 v1 | Stage1 过严 | 0.289 | 0.255 | 0.323 |
| P3 v2 | 放宽 Stage1 + Contradiction 优先 + flat 回退 | 0.416 | **0.310** | 0.523 |

**机理**：激活全部五类预测（Macro-F1↑），但 Supported 误杀 387 句 → PEM 崩溃。

---

### 5.4 P3.5 — Conditional Verification

**思路**：E5 flat 先判；仅当 flat≠Supported 或 rerank 置信度低时触发 text verify。

**结果**：Score 0.421；verify 改错 150 > 改对 15 → **停止调优**

**教训**：rerank sigmoid 分数不能作为「证据充分性」代理。

---

### 5.5 P4 — 多模态 OCR

**思路**：Tesseract 离线 OCR 增强 image/table caption。

**结果**：E5+OCR Score **0.465**（↓0.028）

**结论**：legacy OCR 引入噪声；caption 仍是主信息源。

---

### 5.6 E7 — Agentic 按需验证

**思路**：E5 flat + 关键词触发 decompose/定向 verify，开放式 override。

| 模式 | Score | 机理 |
|------|------:|------|
| E7 Full | **0.129** | 605 次 override：改对 31 / 改错 534 |
| E7′ Conservative | 0.472 | 仅 neg-only verify，接近 E5 |

**失败机理**：decompose 触发 642 句（41.7%）；Supported→Entity（301）、Supported→Contradiction（272）。

---

### 5.7 E10 — GRACE（核心 Method 探索）

**问题重形式化**：非对称 falsification，默认 H₀=Supported，仅在有 witness 时拒绝。

**四阶段**：

```
Stage A: Flat Prior（E5 同 prompt）
Stage B: Guideline Router（激活 ≤2 probes: ENT/SCO/CAU/CON）
Stage C: Witnessed Probe Checklist（二元 + quote ⊆ evidence）
Stage D: Asymmetric Fusion（无 witness → 不 override flat）
```

**结果**：

| 指标 | E5 | E10 GRACE |
|------|---:|----------:|
| Score | **0.493** | 0.227 |
| Macro-F1 | 0.285 | **0.353** |
| PEM | **0.700** | 0.100 |

**机理**：probe_override 45.7%；flat 正确→final 错误 631 次；witness 拦截仅 72 次，不足以抑制 FP override。

**论文价值**：证明了 falsification + witness 方向正确，但 Router 阈值与 fusion 规则需迭代。

---

### 5.8 E8 / E9 — 本地模型对照

| 系统 | 架构 | Score | Macro-F1 | 问题 |
|------|------|------:|---------:|------|
| E8 v1 | Qwen2.5-3B QLoRA 5-class | 0.438 | 0.194 | 几乎全 Supported |
| E8 v2a | + 类别平衡 | 0.451 | 0.215 | Scope F1 略升 |
| E9 | DeBERTa-v3 + Hybrid 证据 | 0.438 | 0.194 | 同 E8 塌缩 |

**共性问题**：极度不平衡 + 单标签训练 → 模型学会「全 Supported」策略。

---

### 5.9 E11 — Guideline Probe LoRA

**思路**：将 4 类负标签转为 4 个二元 probe（violated / not_violated），QLoRA SFT + 非对称融合。

**结果**（dev300）：

| 指标 | E8 v2a | E11 |
|------|-------:|----:|
| Score | 0.451 | **0.237** |
| Macro-F1 | 0.215 | 0.218 |
| PEM | 0.687 | **0.257** |

**结论**：probe 架构方向对，但本地 3B 模型 probe 误触发严重，PEM 崩溃；未达成功标准（Score ≥ 0.47）。

---

## 6. 重点代码实现

### 6.1 入口与配置

| 文件 | 职责 |
|------|------|
| `baseline/run.py` | CLI 入口：检索 / rerank / classifier / OCR / GRACE 开关 |
| `baseline/src/infer.py` | 推理主循环：逐 record → 逐 sentence → 分类 |
| `baseline/src/infer.py::InferConfig` | 全部实验超参 dataclass |

**关键 CLI 参数对照**：

| 参数 | 实验 |
|------|------|
| `--retrieval hybrid` | E5/E6/P3/... |
| `--rerank` | E6 |
| `--classifier flat/cascade/hybrid/agentic/grace` | 分类器选择 |
| `--mode sentence/record` | 逐句 / 逐 claim |
| `--ocr` | P4 |
| `--agentic-mode conservative` | E7′ |
| `--grace-no-witness` | E10−W ablation |

### 6.2 检索层

```python
# baseline/src/retrieval/hybrid.py
# BM25 + BGE + SPECTER → weighted RRF → top_k

class HybridRetriever:
    """Pipeline: BM25 + BGE + SPECTER → RRF → top_k"""
    def retrieve(self, query: str, top_k: int) -> list[EvidenceDoc]:
        ranked_lists = [bm25.search(...), bge.search(...), specter.search(...)]
        fused = reciprocal_rank_fusion(ranked_lists, k=60, weights=[1,1,1])
        return fused[:top_k]
```

- **Profile 切换**：`--retrieval-profile 2026` → BGE-M3 + SPECTER2
- **逐句检索**：每个 sentence 独立 query，与 claim 上下文一起送入 prompt

### 6.3 证据展平

```python
# baseline/src/evidence_builder.py

@dataclass
class EvidenceDoc:
    doc_id: str
    text: str
    source_type: str  # text | image | table
    bundle_index: int
    img_path: str | None = None
    has_ocr: bool = False

def flatten_evidence(evidence_bundle, *, ocr_cache=None, ocr_min_caption_len=0):
    """text/caption → EvidenceDoc；可选 OCR 拼接"""
```

### 6.4 分类器分支

| 分类器 | 实现路径 | 核心逻辑 |
|--------|---------|---------|
| flat | `src/prompt.py` + `src/llm.py` | 单次 5-class LLM |
| cascade | `src/agents/cascade.py` | Stage1 → 负类 cascade → flat 回退 |
| hybrid (P3.5) | `src/agents/conditional.py` | flat + 条件 verify |
| agentic (E7) | `src/agents/agentic.py` | decompose + 定向 verify |
| grace (E10) | `src/grace/classifier.py` | flat → router → probes → fusion |
| lora (E8) | `finetune/infer_lora.py` | 本地 QLoRA 生成 |
| probe lora (E11) | `finetune/infer_probe_lora.py` | 4 probe → fuse |

### 6.5 GRACE 核心模块

| 模块 | 路径 | 职责 |
|------|------|------|
| Router | `src/grace/probes.py` | 决定激活哪些 probe（≤2） |
| Probes | `src/grace/probes.py` | ENT/SCO/CAU/CON 二元 checklist prompt |
| Witness | `src/grace/witness.py` | quote ⊆ evidence 子串校验 |
| Fusion | `src/grace/fusion.py` | 无 witness → Supported；violated 按优先级选标签 |
| Classifier | `src/grace/classifier.py` | 串联四阶段 + 决策日志 |

**Fusion 不变量**：

```python
# src/grace/fusion.py — 伪代码
def fuse_probe_results(flat_label, probe_results, require_witness=True):
    validated = [p for p in probe_results if witness_ok(p) or not require_witness]
    violated = [p for p in validated if p.verdict == "violated"]
    if not violated:
        return "Supported"  # 含 insufficient / witness 失败
    return PROBE_TO_LABEL[priority_pick(violated)]  # CON > ENT > CAU > SCO
```

### 6.6 E11 Probe 融合

```python
# finetune/probe_fusion.py
def fuse_probe_verdicts(verdicts: dict[ProbeId, str]) -> str:
    violated = [p for p in PROBE_PRIORITY if verdicts.get(p) == "violated"]
    if not violated:
        return "Supported"
    return PROBE_TO_LABEL[violated[0]]
```

### 6.7 评测

```bash
python offline_eval/evaluate.py --track 1 \
  --gold <gold.jsonl> --pred <pred.jsonl> --match line
```

输出：Score、Macro-F1、PEM、per-class P/R/F1、混淆矩阵 → `*_eval_result.json`

---

## 7. 消融实验与结果

### 7.1 主实验总表（dev300，seed=42）

| ID | 方法 | Retrieval | Rerank | Classifier | Score | Macro-F1 | PEM | 句准确率 |
|----|------|-----------|--------|------------|------:|---------:|----:|---------:|
| E0‡ | BM25 + record | BM25 | ✗ | record flat | — | — | — | — |
| **E5** | **Hybrid + Flat** | Hybrid | ✗ | sentence flat | **0.493** | 0.285 | **0.700** | **0.937** |
| E6 | + Rerank | Hybrid | ✓ | sentence flat | 0.492 | 0.283 | 0.700 | 0.936 |
| P3 v2 | Cascade | Hybrid | ✓ | cascade | 0.416 | **0.310** | 0.523 | 0.839 |
| P3.5 | Conditional | Hybrid | ✓ | hybrid | 0.421 | 0.289 | 0.553 | 0.854 |
| E5+OCR | + OCR | Hybrid | ✗ | sentence flat | 0.465 | 0.263 | 0.667 | 0.930 |
| E7 | Agentic full | Hybrid | ✗ | agentic | 0.129 | 0.206 | 0.053 | 0.609 |
| E7′ | Agentic conservative | Hybrid | ✗ | agentic | 0.472 | 0.254 | 0.690 | 0.938 |
| E8 v2a | LoRA + balance | — | — | QLoRA 5-class | 0.451 | 0.215 | 0.687 | 0.938 |
| E9 | DeBERTa-v3 | Hybrid | ✗ | encoder | 0.438 | 0.194 | 0.683 | 0.938 |
| E10 | GRACE | Hybrid | ✗ | grace | 0.227 | **0.353** | 0.100 | 0.575 |
| E11 | Probe LoRA | Hybrid | — | 4× probe | 0.237 | 0.218 | 0.257 | 0.637 |

‡ E0 为全量 3333 record 模式，Score=0.376，不与 dev300 直接比绝对值。

### 7.2 消融维度解读

| 消融轴 | 对比 | 结论 |
|--------|------|------|
| **检索** | E0 BM25 → E5 Hybrid | Hybrid + sentence 显著提升（同 dev 未跑 E0'，全量 E0=0.376） |
| **重排** | E5 vs E6 | Δ≈0，检索饱和 |
| **分类策略** | E5 flat vs P3 cascade | Macro-F1 +0.025，PEM −0.177 |
| **多模态** | E5 vs E5+OCR | Score −0.028，OCR 噪声 |
| **Verify 机制** | E5 vs E7 vs E10 | 无 witness 的 open verify 灾难性失败；GRACE witness 不足 |
| **本地训练** | E5 vs E8/E9/E11 | 本地模型 PEM 尚可但 Macro-F1 低；E11 probe 误触发 |

### 7.3 E5 vs E10 类别级对比

| Label | E5 F1 | E10 F1 | 解读 |
|-------|------:|-------:|------|
| Supported | **0.968** | 0.716 | E10 误杀 Supported |
| Contradiction | 0.458 | **0.537** | E10 提升 |
| Entity | 0.000 | 0.151 | E10 激活但 precision 极低 |
| Scope | 0.000 | 0.236 | 同上 |
| Causal | 0.000 | 0.125 | 同上 |

### 7.4 建议论文 Ablation 表（4 行精简版）

| System | Classifier | Score | Macro-F1 | PEM |
|--------|------------|------:|---------:|----:|
| E5 Baseline | flat | **0.493** | 0.285 | **0.700** |
| +Cascade v2 | cascade | 0.416 | 0.310 | 0.523 |
| +GRACE | grace | 0.227 | **0.353** | 0.100 |
| +Probe LoRA | probe×4 | 0.237 | 0.218 | 0.257 |

### 7.5 待跑 Ablation（Backlog）

| ID | 变体 | 目的 |
|----|------|------|
| E10−W | `--grace-no-witness` | 验证 witness gate 必要性（应复现 E7 式 PEM↓） |
| E10−Router | `--grace-skip-router` | Router 必要性 |
| B1 | `--retrieval-profile 2026` | BGE-M3 + SPECTER2 现代化检索 |
| E5+GRACE ensemble | probe 仅 override E5=Supported | 保守组合，目标 PEM≥0.65 |
| BM25+sentence vs Hybrid | 隔离 P1 收益 | 论文 retrieval ablation |

---

## 8. 核心发现与局限

### 8.1 主要发现

1. **E5 是当前最优提交配置**（Score 0.493，PEM 0.700）
2. **检索/重排已饱和**（E6 ≈ E5）；瓶颈在分类器
3. **Flat LLM 策略 ≈「宁可 Supported」**，负类 F1≈0 但 PEM 高
4. **复杂 verify 需可审计约束**（E7 无 witness 失败；GRACE 有 witness 但阈值不足）
5. **Macro-F1 与 PEM 显著 trade-off**（P3/E10 Macro-F1↑ PEM↓↓）
6. **本地微调/Probe LoRA 未能超越 API flat**（E8/E9/E11）
7. **Legacy OCR 无效**；多模态需 VLM 或选择性策略

### 8.2 改进有限的原因

| 根因 | 说明 |
|------|------|
| 极端类别不平衡 | 90% Supported，模型/verify 都倾向保守或误触发 |
| Evidence 规模小 | 97% 样本 ≤2 条 evidence，RAG 增益天花板低 |
| 标签语义重叠 | Entity/Scope/Causal 边界模糊，5-class 一次分类困难 |
| PEM 惩罚机制 | 一句错整段 0，激活负类必然伤害 PEM |
| API vs 本地能力差距 | 3B QLoRA 难以复现 DeepSeek 的 Supported 判断稳定性 |

### 8.3 提交建议

| 优先级 | 配置 | Score | 理由 |
|--------|------|------:|------|
| **首选** | E5 Hybrid + Flat | 0.493 | Score/PEM 双优 |
| 备选 | E7′ Conservative | 0.472 | 接近 E5，可审计 |
| 不推荐 | E7 Full / E10 / E11 | <0.25 | PEM 极低 |

---

## 9. 2026 时代替代实现思路探索

> 鉴于当前改进有限（E5 0.493 仍接近「高 Supported recall + 忽略稀有负类」），以下梳理 2024–2026 主流方法在本任务上的**不同实现路径**及预期 ROI。

### 9.1 思路对比总览

| 路线 | 代表方法 | 与本项目关系 | 预期收益 | 主要风险 |
|------|---------|-------------|---------|---------|
| A. 判别式 NLI/FC | TRUE, SummaC, MiniCheck | 未充分探索 | Macro-F1↑ | PEM↓（负类 FP） |
| B. LLM-as-Judge + Rubric | G-Eval, CheckEval, Prometheus | **GRACE 已部分实现** | 可解释性↑ | 同 E10 PEM 问题 |
| C. 小模型 Probe SFT | E11 方向 | 已实现，效果差 | 部署成本↓ | 3B 能力不足 |
| D. VLM 多模态 | GPT-4o, Qwen2-VL, InternVL | OCR 失败后的下一步 | 表格/图证据↑ | API 成本、幻觉 |
| E. 结构化推理 | TableFactVerification, Program-aided | 未实现 | 数值/Contradiction↑ | 实现复杂 |
| F. 检索现代化 | BGE-M3, ColBERT v2, SPLADE | B1 计划中 | Δ 可能 <0.01 | 证据池太小 |
| G. 训练数据合成 | Self-Instruct, LLM 负样本生成 | 未实现 | 缓解不平衡 | 分布偏移 |
| H. 集成/校准 | E5 + 高置信 probe override | 待实现 | Score 微升 | 工程复杂度 |

---

### 9.2 路线 A：自然语言推理（NLI）/ Faithfulness Classifier

**思路**：将每句 claim 与 evidence 组成 `(premise, hypothesis)` 对，用 NLI 或专门 faithfulness 模型判定。

**2024–2026 代表**：
- **MiniCheck**（Bespoke Labs, 2024）：轻量 claim-evidence 事实核查
- **SummaC** / **TRUE**（ACL 2021–2023，仍有 strong baseline 地位）
- **AlignScore** / **FactScore** 变体

**Track 1 适配**：
```
sentence + retrieved evidence → NLI entailment score
  → entailment 高 → Supported
  → contradiction → Contradiction
  → neutral → 再跑 Entity/Scope/Causal 细分类器（级联）
```

**优势**：本地推理、无 API 成本、可针对 5 类微调  
**风险**：NLI 训练数据与 scientific claim 域差距大；neutral 类对应 3 种负类需额外分类  
**预期**：Macro-F1 可能达 0.30+，但 PEM 需保守阈值（类似 E5 问题）

---

### 9.3 路线 B：Rubric-based LLM Judge（GRACE 增强版）

**思路**：CheckEval / G-Eval 风格——不直接 5-class，而是对官方 guideline 维度逐条打分。

**与本项目 GRACE 的差异与改进**：

| 维度 | 当前 GRACE | 2026 增强方向 |
|------|-----------|--------------|
| Probe 触发 | Router LLM 自由激活 | **仅 flat≠Supported 或关键词命中时触发** |
| Witness | 子串匹配 | **+ 数值/unit 结构化比对** |
| Fusion | violated → override | **仅 override 当 probe confidence=high 且 witness 双源一致** |
| 成本 | 1.8× E5 | **两阶段：7B judge 初筛 + 大模型复核** |

**推荐实验 E12**：
```
E5 flat → 若 label≠Supported → GRACE conservative probe（仅 1 个）
       → 若 probe violated + witness OK → override
       → 否则保持 flat
```
目标：在 E5 PEM 基础上 +Macro-F1，Score > 0.49。

---

### 9.4 路线 C：VLM 端到端 / 选择性视觉验证

**背景**：P4 Tesseract OCR 失败（0.465）；Track 1 允许任意方案，不强制端到端多模态。

**2026 主流做法**：

| 方案 | 模型 | 调用策略 |
|------|------|---------|
| 全量 VLM | Qwen2-VL-7B, InternVL2.5 | 每图 1 次，成本高 |
| **选择性 VLM** | GPT-4o-mini vision | 仅 caption < 80 字符或 flat=Contradiction 且 evidence 含图 |
| **Table Specialist** | TableLLM, TabPedia | 仅 type=table 时解析行列 |

**Prompt 模板**：
```
Given this table/figure image and caption, answer:
Does the following sentence claim something NOT shown or CONTRADICTED by the image?
Sentence: {sentence}
Answer: Supported / Entity / Scope / Causal / Contradiction + quote from image
```

**预期**：对含 table/image 且 caption 稀疏的 ~10% 样本有提升；全量使用 ROI 低。  
**实现入口**：扩展 `src/vision/image_verifier.py`，在 `evidence_builder` 中按需调用。

---

### 9.5 路线 D：结构化数值推理（Program-aided Verification）

**适用场景**：Contradiction 类（数值/趋势/排名不一致）——E5 唯一有效负类（F1≈0.46）。

**思路**：
1. LLM 从 evidence 抽取结构化 tuple：`[(metric, value, model, dataset), ...]`
2. 从 sentence 抽取 claim tuple
3. 确定性规则比对：数值差异 > ε → Contradiction；实体不在 evidence → Entity

**2024–2026 参考**：
- **Program-of-Thoughts** 变体
- **SciFact** / **FEVER** 结构化 pipeline
- **LLM + Python REPL**（ReAct 数值验证）

**Track 1 适配**：
```python
# 伪代码
facts_e = extract_facts(evidence)  # LLM or rule
facts_c = extract_facts(sentence)
if numeric_conflict(facts_c, facts_e):
    return "Contradiction"
if entity_not_in(facts_c.entities, facts_e):
    return "Unsupported Entity"
# fallback → E5 flat
```

**优势**：Contradiction precision 高；可本地运行  
**风险**：scientific text 抽取错误；Scope/Causal 难以结构化

---

### 9.6 路线 E：训练数据合成与课程学习

**问题**：负类仅 6.3%，E8/E11 塌缩 Supported。

**2026 主流做法**：

| 方法 | 做法 |
|------|------|
| **LLM 负样本生成** | 用 GPT/DeepSeek 对 Supported 句做 Entity/Scope/Causal 改写，保持 evidence 不变 |
| **Hard negative mining** | E5 预测 Supported 但 gold≠Supported 的句子 → 过采样 |
| **Multi-task** | 联合 NLI + 5-class + probe 辅助 loss |
| **Focal Loss / Class-balanced** | E8 v2a 已尝试，效果有限 |

**推荐**：
```bash
# 生成合成负样本
for sent in supported_sentences:
    neg = llm.rewrite(sent, violation_type=random.choice([ENT,SCO,CAU,CON]))
    # 保持 evidence_bundle 不变，仅改 sentence_label
```
预期 Macro-F1 +0.05，需验证 test 泛化。

---

### 9.7 路线 F：检索栈现代化（低 ROI 但论文需要）

**已实现基础设施**：`--retrieval-profile 2026` → BGE-M3 + SPECTER2

**进一步可选**：

| 组件 | 升级 | 预期 Δ |
|------|------|--------|
| Sparse | BM25 → SPLADE v3 | +0.001~0.005 |
| Dense | BGE-M3 → E5-mistral / NV-Embed | 边际递减 |
| Rerank | ms-marco → bge-reranker-v2-m3 | E6 已证 ≈0 |
| **Adaptive** | 按 evidence 数量跳过检索 | 省 API，无提分 |

**结论**：论文中作为 modernization ablation 一行即可；**不应作为提分主方向**。

---

### 9.8 路线 G：Agentic RAG 2.0（2025–2026 趋势）

**业界流水线**（顾问文档 `RETRIEVAL_AND_SYSTEM_2026.md` 已对照）：

```
Claim Decomposition → Hybrid Retrieval → Cross-Encoder Rerank
  → Targeted Verification → Reflection → Final Label
```

**本项目实证**：

| 环节 | 状态 | 结果 |
|------|------|------|
| Decomposition | E7 已实现 | **失败**（过宽触发） |
| Hybrid Retrieval | E5 已实现 | 饱和 |
| Rerank | E6 已实现 | Δ≈0 |
| Targeted Verify | E7/E10 已实现 | PEM 崩溃 |
| Reflection | P3 可选 | 未显著改善 |

**2026 改进方向**：
- **Reflection 仅针对低置信句**（非全量）
- **Decomposition 改为 template-based**（仅含 causal cue / quantifier / entity 的句）
- **Tool-use**：数值冲突时调用 calculator，非开放式 decompose

---

### 9.9 路线 H：集成与后处理（最低成本尝试）

**段内一致性平滑**：
- 若段落 4/5 句 Supported，1 句 Contradiction → 复核该句
- Contradiction 与 Supported 不应频繁交替

**E5 + GRACE 保守集成**：
```python
label = e5_flat(sentence)
if label == "Supported" and grace_probe_violated_with_witness(sentence):
    label = grace_label
# 永不 override 非 Supported 的 flat 预测
```

**预期**：Score 0.49–0.50，实现成本 1–2 天。

---

### 9.10 推荐优先级（若继续研发）

| 优先级 | 路线 | 理由 |
|--------|------|------|
| P0 | **E5 提交 test** | 保底分数 |
| P1 | **E12: E5 + 保守 GRACE ensemble** | 最低成本可能超 0.493 |
| P2 | **选择性 VLM**（caption 短 + 含图） | 解决 P4 OCR 失败 |
| P3 | **结构化 Contradiction 检测** | 强化 E5 唯一有效负类 |
| P4 | **合成负样本 + E11 v2 重训** | 缓解不平衡 |
| P5 | B1 检索现代化 ablation | 论文表格一行 |

---

## 10. 复现命令与文件索引

### 10.1 一键脚本

| 脚本 | 用途 |
|------|------|
| `scripts/run_dev300_compare.sh` | E5/E6 对比 |
| `scripts/run_e10.sh` | GRACE 推理+评估 |
| `scripts/run_e11.sh` | Probe LoRA 全流程 |
| `scripts/run_e8_lora_eval.sh` | E8 评估 |
| `scripts/run_2026_experiments.sh` | B1/E7′ 等 2026 实验 |
| `scripts/analyze_report.py` | 生成报告图表 |

### 10.2 核心文档

| 文档 | 内容 |
|------|------|
| `GUIDELINES_ZH.md` | 官方任务指南 |
| `baseline/docs/EXPERIMENT_REPORT.md` | 详细实验报告（含图表） |
| `baseline/docs/IMPLEMENTATION_ROADMAP.md` | 全阶段序号总表 |
| `baseline/docs/DATA_PIPELINE.md` | 数据处理详解 |
| `baseline/docs/E10_GRACE.md` | GRACE 方法设计 |
| `baseline/docs/E11_PROBE_LORA.md` | Probe LoRA 设计 |
| `baseline/docs/RESULTS_ANALYSIS.md` | 全阶段结果解读 |
| **本文档** | 实验报告概要 + 替代思路 |

### 10.3 关键输出

| 输出 | 路径 |
|------|------|
| E5 预测 | `baseline/outputs/dev300_hybrid.jsonl` |
| E10 决策日志 | `baseline/outputs/dev300_grace_decisions.jsonl` |
| E11 评估 | `baseline/outputs/e11_probe_lora_eval.txt` |
| 报告图表 | `baseline/outputs/report/figures/` |
| LoRA checkpoint | `baseline/outputs/lora/checkpoints/qwen25_3b_e11/final/` |

---

## 附录：技术报告必备章节对照

组织方要求技术报告须包含以下内容，本文档对应章节：

| 要求项 | 本文档章节 |
|--------|-----------|
| 训练数据来源及预处理 | §4 数据处理 |
| 模型架构与设计选择 | §5 方法设计、§6 代码实现 |
| 提示策略或检索方案 | §5.1 E5、§5.7 GRACE、§6.2 检索 |
| 训练流程与超参数 | §4.4、§5.8 E8、§5.9 E11 |
| 评测方法及消融实验 | §7 消融实验 |
| 可复现性 | §10 复现命令 |

---

*维护：`TRACK1_EXPERIMENT_REPORT_ZH.md` · 基于 dev300 seed=42 全部实验归档*
