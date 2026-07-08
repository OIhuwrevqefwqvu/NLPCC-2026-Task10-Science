# P2：Cross-Encoder Rerank + Confidence Routing

> NLPCC 2026 Task 10 Track 1 — 阶段 2 实现与实验记录  
> 更新时间：2026-07-04

---

## 1. 背景与目标

### 1.1 P1 遗留问题

P1 实现了 **Hybrid Retrieval**（BM25 + BGE + SPECTER → RRF），但检索结果直接取 top-5 送入 LLM，存在：

- 多路检索融合后的排序未必最利于「句子–证据」语义匹配
- 缺乏精排环节，不符合现代 RAG（Retrieve → **Rerank** → Generate）标准结构
- 逐句 LLM 调用成本高（全量 traindev 约 1.7 万次 API）

### 1.2 P2 目标

| 目标 | 说明 |
|------|------|
| **Cross-Encoder 精排** | Hybrid top-30 → CE 重打分 → top-5 |
| **Confidence Routing** | 高置信样本跳过 LLM，降低 API 费用 |
| **零额外 API** | Rerank 完全本地运行 |
| **可消融** | 通过 CLI 开关独立验证 P1 / P2 贡献 |

---

## 2. 系统架构

### 2.1 整体流水线（P1 + P2）

```
Claim Record
    │
    ▼
Sentence Split（逐句处理）
    │
    ▼
┌─────────────────────────────────────┐
│  P1: Hybrid Retrieval               │
│  BM25 ──┐                             │
│  BGE  ──┼── RRF ──► top-30 candidates│
│  SPECTER┘                             │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  P2: Cross-Encoder Rerank             │
│  (sentence, evidence_i) → score_i    │
│  sort → top-5 evidence               │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  P2: Confidence Routing（可选）       │
│  score ≥ route_high → Supported      │
│  score ≤ route_low  → Unsupported*   │
│  else → 调用 LLM                     │
└─────────────────────────────────────┘
    │
    ▼
DeepSeek LLM 5-class 分类（逐句）
    │
    ▼
{id, labels} JSONL 输出

* route_negative 默认关闭
```

### 2.2 与 P1 的差异

| 维度 | P1 | P2 |
|------|----|----|
| 检索输出 | 直接 top-5 | top-30 候选池 |
| 精排 | 无 | Cross-Encoder |
| LLM 调用 | 每句必调 | 可 Routing 跳过 |
| 默认 retrieval | bm25 / hybrid | hybrid + `--rerank` |

---

## 3. 代码结构

```
baseline/
├── src/
│   ├── retrieval/              # P1（已有）
│   │   ├── bm25.py
│   │   ├── dense.py
│   │   └── hybrid.py
│   ├── rerank/                 # P2 新增
│   │   └── cross_encoder.py    # CrossEncoderReranker
│   ├── routing/                # P2 新增
│   │   └── confidence.py       # route_by_rerank, RoutingStats
│   ├── pipeline/               # P2 新增
│   │   └── retrieve_rerank.py  # retrieve_with_rerank()
│   └── infer.py                # 集成 P2 参数
├── scripts/
│   ├── test_retrieval.py       # P1 检索测试
│   └── test_rerank.py          # P2 精排对比测试
├── run.py                      # CLI 入口
└── docs/
    └── P2_CROSS_ENCODER_RERANK.md  # 本文档
```

---

## 4. 核心模块说明

### 4.1 Cross-Encoder Reranker

**文件**：`src/rerank/cross_encoder.py`

**模型**：`cross-encoder/ms-marco-MiniLM-L-6-v2`（默认，可通过环境变量 `CROSS_ENCODER_MODEL` 覆盖）

**原理**：

- 输入：(query, document) 对，query = 待验证句子，document = 证据 caption 文本
- 输出：相关性分数（ms-marco 尺度约 **[-12, 12]**）
- 对 candidate 池内全部文档打分后重排序，取 top-k

**关键类**：

```python
@dataclass
class RerankResult:
    doc: ScoredDoc       # 原始检索文档 + RRF 分数
    rerank_score: float  # Cross-Encoder 分数
    rank: int

class CrossEncoderReranker:
    def rerank(query, candidates, top_k=5) -> list[RerankResult]
    def rerank_docs(query, candidates, top_k=5) -> (docs, results)
```

**特性**：

- 模型单例缓存，同一进程只加载一次
- batch_size=16，CPU/GPU 均可
- **完全本地，零 API 费用**

### 4.2 Confidence Routing

**文件**：`src/routing/confidence.py`

**策略**（默认保守，经费友好）：

| 条件 | 动作 | 默认 |
|------|------|------|
| `top_score ≥ route_high` 且 `margin ≥ route_margin` | 直接输出 `Supported`，跳过 LLM | ✅ 启用 |
| `top_score ≤ route_low` | 直接输出 `Unsupported Entity` | ❌ 默认关闭 |
| 其他 | 调用 LLM | — |

**默认阈值**（针对 ms-marco 分数尺度校准）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--route-high` | 2.5 | 高相关 Supported 短路 |
| `--route-margin` | 0.5 | top1 与 top2 分差 |
| `--route-low` | -999 | 实质上禁用负类短路 |
| `--route-negative` | off | 显式开启才启用低分短路 |

**统计输出**：

```
[infer] routing: llm=50 supported=0 negative=80 api_saved=61.5%
```

### 4.3 Pipeline 集成

**文件**：`src/pipeline/retrieve_rerank.py`

```python
def retrieve_with_rerank(retriever, query, *, candidate_k=30, top_k=5, reranker=None):
    candidates = retriever.retrieve(query, top_k=candidate_k)  # P1
    if reranker:
        return reranker.rerank_docs(query, candidates, top_k=top_k)  # P2
    ...
```

**文件**：`src/infer.py` — `InferConfig` 数据类统一管理 P2 参数：

```python
@dataclass
class InferConfig:
    retrieval: Literal["bm25", "hybrid"] = "bm25"
    candidate_k: int = 30
    top_k: int = 5
    use_rerank: bool = False
    use_routing: bool = False
    route_high: float = 2.5
    route_low: float = -999.0
    route_margin: float = 0.5
    route_negative: bool = False
```

---

## 5. 使用方法

### 5.1 环境准备

```bash
cd baseline
pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com   # 国内下载 embedding / cross-encoder 模型
# .env 中配置 DEEPSEEK_API_KEY
```

### 5.2 仅测试 Rerank（不调 LLM）

```bash
python scripts/test_rerank.py \
  --index 0 \
  --sentence-index 2 \
  --candidate-k 30 \
  --top-k 5
```

**示例输出**：

```
=== Before rerank (hybrid top-5) ===
1. rrf=0.04918 | Figure 11: Left: an example input...

=== After cross-encoder rerank ===
1. ce=0.4595 | Figure 11: Left: an example input...
```

> 注：当 evidence 只有 1 条时，精排前后顺序不变，但 CE 分数可用于 Routing。

### 5.3 P1 + P2 完整推理

```bash
# Hybrid + Rerank + 逐句 LLM（推荐基线）
python run.py \
  --input ../data/traindev-track-1.jsonl \
  --output outputs/traindev_p2_rerank.jsonl \
  --retrieval hybrid \
  --rerank \
  --candidate-k 30 \
  --top-k 5 \
  --limit 300 \
  --eval --gold ../data/traindev-track-1.jsonl
```

### 5.4 启用 Confidence Routing（省 API）

```bash
python run.py \
  --input ../data/traindev-track-1.jsonl \
  --output outputs/traindev_p2_routed.jsonl \
  --retrieval hybrid \
  --rerank --routing \
  --limit 300
```

### 5.5 CLI 参数一览

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--retrieval` | bm25 / hybrid | hybrid | P1 检索后端 |
| `--rerank` | flag | off | 启用 P2 精排 |
| `--routing` | flag | off | 启用 confidence 短路（自动开启 rerank） |
| `--candidate-k` | int | 30 | 精排前候选池大小 |
| `--top-k` | int | 5 | 精排后送入 LLM 的证据数 |
| `--cross-encoder` | str | ms-marco-MiniLM-L-6-v2 | CE 模型 |
| `--route-high` | float | 2.5 | Supported 短路阈值 |
| `--route-margin` | float | 0.5 | top1-top2 分差 |
| `--route-negative` | flag | off | 低分短路为 Unsupported Entity |
| `--mode` | record / sentence | sentence | hybrid/rerank 强制 sentence |
| `--limit` | int | 全量 | 调试子集 |
| `--resume` | flag | off | 断点续跑 |
| `--dry-run` | flag | off | 跳过 API |

---

## 6. 实验结果

### 6.1 实验设置

| 项目 | 值 |
|------|-----|
| 评估数据 | `traindev-track-1.jsonl` 前 **20 条** |
| 句子数 | 130 |
| 匹配方式 | `--match line` |
| LLM | DeepSeek `deepseek-v4-pro` |
| Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

> ⚠️ 20 条样本量较小，分数波动大，**不能代表全量 traindev 表现**。正式对比应使用 300 条 dev 集。

### 6.2a 公平对比：固定 300 条 dev（seed=42，推荐参考）

**控制变量**：

| 固定项 | 值 |
|--------|-----|
| Dev 划分 | `outputs/dev_split_300/dev.jsonl`（300 条，seed=42） |
| 模式 | sentence（逐句 LLM） |
| 检索 | hybrid |
| LLM | DeepSeek `deepseek-v4-pro` |
| 变量 | 仅 `--rerank` on/off |

**主指标**：

| 配置 | Score | Macro-F1 | PEM | 句子准确率 |
|------|-------|----------|-----|------------|
| **P1 Hybrid** | **0.493** | **0.285** | 0.700 | **0.937** |
| P1 + P2 Hybrid + Rerank | 0.492 | 0.283 | 0.700 | 0.936 |
| **Δ（Rerank − Hybrid）** | **−0.001** | **−0.002** | 0.000 | −0.001 |

**结论（300 dev）**：在公平对比下，**Cross-Encoder Rerank 几乎不改变最终分数**（略低 0.001，可视为噪声）。PEM 相同（0.70），说明段落级对错分布一致。

**各类 F1（300 dev）**：

| 标签 | Hybrid F1 | +Rerank F1 |
|------|-----------|------------|
| Supported | 0.968 | 0.967 |
| Contradiction | 0.458 | 0.449 |
| Scope / Causal / Entity | 0.000 | 0.000 |

**输出文件**：

- 划分：`outputs/dev_split_300/dev.jsonl`
- Hybrid：`outputs/dev300_hybrid.jsonl` / `dev300_hybrid_eval_result.json`
- +Rerank：`outputs/dev300_hybrid_rerank.jsonl` / `dev300_hybrid_rerank_eval_result.json`
- 复现脚本：`scripts/run_dev300_compare.sh`

**为何 Rerank 几乎无效？**

1. 大量样本 `evidence_bundle` 仅 1–2 条 caption，candidate 池内无可交换文档
2. ms-marco 衡量「相关性」，与「Supported / Contradiction」标签不对齐
3. 瓶颈在 LLM 分类（负类 F1=0），不在检索排序

### 6.2 主指标对比（20 条 dev，仅供参考）

| 配置 | Score | Macro-F1 | PEM | 句子准确率 | LLM 调用 |
|------|-------|----------|-----|------------|----------|
| Baseline（BM25 + record LLM） | **0.207** | **0.315** | 0.10 | 0.692 | ~20 次/record |
| P1 Hybrid + sentence LLM | 0.186 | 0.272 | 0.10 | **0.838** | ~130 次 |
| **P2 Hybrid + Rerank + LLM** | 0.141 | 0.232 | 0.05 | 0.831 | ~130 次 |
| P2 + Routing（含负类短路†） | 0.126 | 0.201 | 0.05 | 0.338 | **~50 次（省 61.5%）** |

† 早期实验使用 `--route-low=-2.0` 且默认开启负类短路，已修正为默认关闭。

**输出文件**：

| 实验 | 预测文件 | 评估报告 |
|------|----------|----------|
| P1 Hybrid | `outputs/traindev_hybrid_20.jsonl` | `traindev_hybrid_20_eval_result.json` |
| P2 Rerank | `outputs/traindev_p2_rerank_20.jsonl` | `traindev_p2_rerank_20_eval_result.json` |
| P2 Routing | `outputs/traindev_p2_20_live.jsonl` | `traindev_p2_20_live_eval_result.json` |
| Baseline | `outputs/traindev_pred_20.jsonl` | `traindev_pred_20_eval_result.json` |

### 6.3 各类别 F1 对比（20 条 dev）

#### Supported

| 配置 | Precision | Recall | F1 |
|------|-----------|--------|-----|
| P1 Hybrid | 0.863 | 0.973 | **0.915** |
| P2 Rerank | 0.856 | 0.973 | 0.911 |
| P2 Routing† | 0.771 | 0.336 | 0.468 |

#### Contradiction

| 配置 | Precision | Recall | F1 |
|------|-----------|--------|-----|
| P1 Hybrid | 0.333 | 0.667 | **0.444** |
| P2 Rerank | 0.200 | 0.333 | 0.250 |
| P2 Routing† | 0.500 | 0.333 | 0.400 |

#### Scope Overgeneralization / Causal / Entity

| 配置 | Scope F1 | Causal F1 | Entity F1 |
|------|----------|-----------|-----------|
| P1 Hybrid | 0.000 | 0.000 | 0.000 |
| P2 Rerank | 0.000 | 0.000 | 0.000 |
| P2 Routing† | 0.000 | 0.000 | 0.138（高 FP） |

### 6.4 Routing 行为分析

**激进负类短路实验**（`route_low=-2.0`，默认开启）：

```
routing: llm=50 supported=0 negative=80 api_saved=61.5%
```

- 130 句中 **80 句**被直接判为 `Unsupported Entity`（未调 LLM）
- 其中大量本应为 `Supported` 的句子被误判 → 句子准确率从 0.83 跌至 0.34
- **结论**：ms-marco 低分 ≠ 语义不支持，负类短路不可直接使用

**修正后默认策略**：

- 仅对 **高置信 Supported** 短路（`route_high=2.5`）
- 负类一律走 LLM（`route_negative=False`）
- 预期 API 节省 15–30%（取决于 dev 上 Supported 占比），而非 60%+

---

## 7. 技术细节与调参建议

### 7.1 Cross-Encoder 分数尺度

`ms-marco-MiniLM-L-6-v2` 在科学 caption 上的典型分数：

| 场景 | top_score 范围 |
|------|----------------|
| 句子与 caption 语义相关 | 0.5 ~ 3.0 |
| 弱相关 | -2.0 ~ 0.5 |
| 不相关 | < -2.0 |

初始 `route_high=8.0` 过高，导致 Supported 短路从未触发；已调整为 **2.5**。

### 7.2 候选池大小

| candidate_k | 说明 |
|-------------|------|
| 10 | 快，但召回不足 |
| **30**（默认） | 平衡精度与速度 |
| 50 | 多 evidence bundle 时可考虑 |

### 7.3 后续可替换模型

| 用途 | 当前 | 可升级 |
|------|------|--------|
| Rerank | ms-marco-MiniLM-L-6-v2 | `cross-encoder/nli-deberta-v3-base` |
| Rerank（本地） | — | 本地 `models/deberta-v3-base` 微调 pairwise |

---

## 8. 费用分析

| 组件 | API 费用 | 算力 |
|------|----------|------|
| P1 Hybrid 检索 | ¥0 | CPU，首次需下载 embedding |
| P2 Cross-Encoder | ¥0 | CPU/GPU，模型 ~90MB |
| LLM 逐句分类 | **按 token 计费** | — |
| Routing（保守） | 节省 15–30% LLM | ¥0 |

**全量 traindev 估算**（3333 条 × ~5.3 句/条 ≈ 17547 句）：

| 模式 | LLM 调用次数 | 相对费用 |
|------|-------------|----------|
| 无 Routing | ~17,547 | 100% |
| Supported 短路 20% | ~14,000 | ~80% |
| 激进负类短路 60% | ~7,000 | ~40%（但 F1 大幅下降） |

---

## 9. 已知问题与限制

1. **小样本评估不可靠**：20 条 dev 上 P2 Rerank Score 低于 P1，需 300+ 条验证
2. **单 evidence 样本**：bundle 仅 1 条 caption 时 rerank 无排序变化，CE 仅提供分数
3. **Routing 与标签非对齐**：CE 分数衡量的是「相关性」，不是「支持/不支持」
4. **负类 F1 仍为 0**：P2 只改善检索，不解决 LLM 5 分类偏向 Supported 的问题 → 需 **P3 Cascade**
5. **未使用 DeBERTa 本地微调 reranker**：当前为通用 ms-marco，科学 domain 有提升空间

---

## 10. 与整体路线图的关系

```
[✅ P0] BM25 + DeepSeek baseline          Score 0.376（全量 traindev）
[✅ P1] Hybrid Retrieval                  代码完成，20条 dev 验证
[✅ P2] Cross-Encoder + Routing           代码完成，本文档
[❌ P3] Cascade 两阶段 + Reflection      下一步
[❌ P4] Evidence Filter Agent
[❌ P5] OCR 增强
[❌ P6] VLM LoRA 微调
```

**P2 在架构中的定位**：

> 从「2022 flat RAG」升级到「2023–2024 Retrieve + Rerank」；  
> 推理层（Cascade / Verifier）留给 P3/P4。

---

## 11. 复现命令汇总

```bash
cd /root/autodl-tmp/my_projects/NLPCC-2026-Task10-Science/baseline
export HF_ENDPOINT=https://hf-mirror.com

# 1. 检索 + 精排可视化
python scripts/test_rerank.py --index 0 --sentence-index 2

# 2. P2 推理（20 条 smoke test）
python run.py \
  --input ../data/traindev-track-1.jsonl \
  --output outputs/traindev_p2_rerank_20.jsonl \
  --retrieval hybrid --rerank \
  --limit 20 --eval --gold ../data/traindev-track-1.jsonl

# 3. P2 + Routing（保守策略）
python run.py \
  --input ../data/traindev-track-1.jsonl \
  --output outputs/traindev_p2_routed.jsonl \
  --retrieval hybrid --rerank --routing \
  --limit 20

# 4. testp1 提交（最终一次全量）
python run.py \
  --input ../data/testp1-track-1.jsonl \
  --output outputs/testp1_p2.jsonl \
  --retrieval hybrid --rerank --resume
```

---

## 12. 参考文献与相关技术

| 技术 | 年代 | 说明 |
|------|------|------|
| BM25 | 经典 IR | 稀疏检索 |
| RRF | 2010–2018 | 多路检索融合 |
| SPECTER | ACL 2020 | 科学文献 embedding |
| BGE | 2023–2024 | 稠密检索 |
| Cross-Encoder Rerank | 2019–2024 | ms-marco 训练 |
| Confidence Routing | 2025 | 高置信短路，降 API |

---

*文档维护：`baseline/docs/P2_CROSS_ENCODER_RERANK.md`*
