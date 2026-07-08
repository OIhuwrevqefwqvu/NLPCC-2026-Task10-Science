# Track 1 数据处理说明

> NLPCC 2026 Task 10 Track 1 — 数据格式、加载、证据展平与评估流程  
> 更新时间：2026-07-04

---

## 1. 概述

本 baseline **没有独立的 ETL / 清洗 pipeline**。数据处理指：

1. 读取官方 JSONL
2. 解析 claim、句子、证据 bundle
3. 将证据展平为可检索文档
4. （可选）划分本地 dev 集
5. 推理后写出预测 JSONL
6. 离线评估

**当前未使用**：图片像素、`img_path` OCR、VLM、文本归一化、模型训练。

---

## 2. 数据文件

| 文件 | 路径 | 说明 |
|------|------|------|
| Train+Dev 全量 | `data/traindev-track-1.jsonl` | 3333 条，含 gold；E0 与划分来源 |
| Test P1 | `data/testp1-track-1.jsonl` | 提交用，无 gold |
| Test P2 | `data/testp2-track-1.jsonl` | 第二阶段测试 |
| **本地 Dev** | `outputs/dev_split_300/dev.jsonl` | **300 条**：调参、ablation、评估 |
| **本地 Train** | `outputs/dev_split_300/train.jsonl` | **3033 条**：预留训练池，当前未用 |
| 划分元信息 | `outputs/dev_split_300/split_meta.jsonl` | seed=42, dev=300, train=3033 |

官方格式详见仓库根目录 `GUIDELINES.md`。

---

## 3. 单条记录结构

### 3.1 字段说明

```json
{
  "id": "track1-000001",
  "claim_text": "整段 scientific claim 段落...",
  "evidence_bundle": [
    {
      "type": "image",
      "image_caption": ["Figure 11: ..."],
      "img_path": "images/xxx.jpg"
    },
    {
      "type": "text",
      "text": ["段落原文..."]
    },
    {
      "type": "table",
      "table_caption": ["Table 2: ..."]
    }
  ],
  "sentence_label": [
    {
      "sentence": "第一句...",
      "types": ["Supported"]
    },
    {
      "sentence": "第二句...",
      "types": ["Contradiction"]
    }
  ]
}
```

| 字段 | 类型 | 用途 |
|------|------|------|
| `claim_text` | string | 整段 claim，作为 LLM 上下文 |
| `evidence_bundle` | list | 证据列表，含 text / image / table |
| `sentence_label` | list | 句子切分 + gold 标签（traindev） |
| `sentence_label[].types` | list[str] | **可多标签**；评估时预测命中任一即算对 |
| `img_path` | string | 图片路径；**baseline 未读取** |

### 3.2 官方 5 类标签

定义于 `src/labels.py`：

- Supported
- Unsupported Causal Mechanistic
- Unsupported Entity
- Scope Overgeneralization
- Contradiction

### 3.3 数据规模（traindev 全量）

| 统计项 | 数值 |
|--------|------|
| Claim 数 | 3333 |
| 句子数 | 17547 |
| 平均每 claim 句子数 | 5.26 |
| 含任意负类 gold 的句子 | 6.3% |
| 平均每 claim evidence 条数 | 1.20 |
| bundle ≤ 2 条占比 | 97.6% |

---

## 4. 加载：`src/data_loader.py`

### 4.1 数据结构

```python
@dataclass
class SentenceItem:
    sentence: str
    gold_types: list[str]

@dataclass
class Track1Record:
    id: str
    claim_text: str
    evidence_bundle: list[dict]
    sentences: list[SentenceItem]
```

### 4.2 解析规则

- 逐行读 JSONL，UTF-8
- `id`：有官方 `id` 则用，否则生成 `track1-{line_no:06d}`
- `sentence_label` 支持两种格式：
  - 纯字符串 → 仅句子，无 gold
  - `{sentence, types}` → 句子 + 标签列表
- **不做**分词、截断、LaTeX 清洗

### 4.3 用法

```python
from src.data_loader import load_jsonl

records = load_jsonl("../data/traindev-track-1.jsonl")
# records[0].claim_text, .evidence_bundle, .sentences
```

---

## 5. 证据展平：`src/evidence_builder.py`

将 `evidence_bundle` 转为检索用的 `EvidenceDoc` 列表。

### 5.1 映射规则

| bundle.type | 读取字段 | source_type | doc_id 格式 |
|-------------|----------|-------------|-------------|
| `text` | `text`（str 或 list） | text | `txt-{bundle_idx}-{cap_idx}` |
| `image` | `image_caption` | image | `img-{bundle_idx}-{cap_idx}` |
| `table` | `table_caption` | table | `tbl-{bundle_idx}-{cap_idx}` |

每个非空 caption/文本片段 → 一条 `EvidenceDoc`。

### 5.2 未使用的字段

- `img_path`：不加载图片文件
- 表格结构化内容：仅用 `table_caption` 文本
- PDF / 全文：Track 1 不在 bundle 中

### 5.3 示例

```
evidence_bundle (1 item, type=image)
    ↓ flatten_evidence()
EvidenceDoc(doc_id="img-0-0", text="Figure 11: ...", source_type="image")
```

---

## 6. Traindev 划分：3333 / 300 / 3033 各自作用

### 6.1 三层数据关系

```
data/traindev-track-1.jsonl          ← 官方 train+dev 合集（3333 条，含 gold）
        │
        │  scripts/split_dev.py  (seed=42, dev_size=300)
        ▼
┌───────────────────────┬────────────────────────────┐
│  dev.jsonl            │  train.jsonl               │
│  300 条 / 1538 句     │  3033 条 / 16009 句        │
│  本地开发 / 评估      │  本地「训练池」（未使用）   │
└───────────────────────┴────────────────────────────┘
        │                           │
        ▼                           ▼
  E5/E6/P3 所有 dev300 实验    未来 fine-tune / 全量对照
  offline_eval 算 Score        目前 baseline 未跑推理
```

| 数据集 | 条数 | 句子数 | 在本项目中的角色 |
|--------|------|--------|------------------|
| **traindev 全量** | 3333 | 17547 | 官方合集；E0 全量 baseline（record 模式）；划分来源 |
| **dev 300** | 300 | 1538 | **本地开发集**：调参、ablation、省 API；所有 E5/E6/P3 对比均在此评估 |
| **train 3033** | 3033 | 16009 | **本地保留池**：与 dev 互斥；预留给未来训练/fine-tune；**当前实验未使用** |

> **重要**：dev300 / train3033 均为**自行随机划分**，非 NLPCC 官方 dev/test。官方 test 为 `testp1-track-1.jsonl`（无 gold）。

---

### 6.2 为什么拆成 300 + 3033

| 动机 | 说明 |
|------|------|
| **省 API** | sentence 模式全量 ≈ 17547 次 LLM；dev300 仅 1538 次（约 **8.8%** 句子量） |
| **快速迭代** | 单次 dev300 跑通约 30–50 分钟；可 `--resume` 断点续跑 |
| **公平对比** | E5 vs E6 vs P3 固定同一 dev，控制变量 |
| **保留训练池** | 3033 条与 dev 不重叠，未来做 prompt 优化 / 微调时不污染 dev |
| **可复现** | seed=42 固定，任何人可复现相同划分 |

---

### 6.3 划分方法

```bash
cd baseline
python scripts/split_dev.py \
  --source ../data/traindev-track-1.jsonl \
  --output-dir outputs/dev_split_300 \
  --dev-size 300 \
  --seed 42
```

步骤：

1. 读入 3333 条 traindev
2. `random.Random(42).shuffle(indices)`
3. 前 300 条 → `outputs/dev_split_300/dev.jsonl`
4. 剩余 3033 条 → `outputs/dev_split_300/train.jsonl`
5. 元信息 → `outputs/dev_split_300/split_meta.jsonl`

**特点**：纯随机 shuffle，**未按标签分层**；固定 seed 可复现。

---

### 6.4 代表性分析（2026-07-04 统计）

> **复现命令**（在 `baseline/` 目录下）：
> ```bash
> python scripts/analyze_dev_split.py
> ```

#### 6.4.0 执行摘要

| 问题 | 结论 |
|------|------|
| dev300 标签比例是否接近全量？ | ✅ 是，5 类偏差均在 ±21% 以内 |
| 证据/段落结构是否接近？ | ✅ 是，句子数、evidence 条数几乎相同 |
| 能否做 E5/E6/P3 公平对比？ | ✅ 能，固定同一 dev |
| 能否把 dev Score 外推到全量？ | ❌ 不能（子集+模式不同） |
| 稀有类 F1 是否稳定？ | ⚠️ 不稳定（Causal/Contra 仅 ~22 句） |

#### 6.4.1 规模占比

| 集合 | Claims | 句子 | 占全量比例 |
|------|--------|------|------------|
| 全量 traindev | 3333 | 17547 | 100% |
| **dev 300** | 300 | 1538 | **9.0% / 8.8%** |
| **train 3033** | 3033 | 16009 | **91.0% / 91.2%** |

dev + train = 全量（无遗漏、无重叠）。

#### 6.4.2 结构与标签比例对比

| 维度 | 全量 3333 | dev 300 | train 3033 | dev vs 全量 |
|------|-----------|---------|------------|-------------|
| 平均每 claim 句子数 | 5.26 | 5.13 | 5.28 | ≈ 一致 |
| 含负类 gold 的句子占比 | 6.3% | 6.2% | 6.3% | ≈ 一致 |
| 多标签句子数 | 527 | 45 | 482 | 比例 ≈ 一致 |
| 平均每 claim evidence 条数 | 1.20 | 1.19 | 1.20 | ≈ 一致 |
| 展平后 caption 数/claim | 1.44 | 1.45 | 1.44 | ≈ 一致 |
| bundle ≤ 2 条占比 | 97.6% | 97.3% | 97.6% | ≈ 一致 |

**标签占比（sentence-label 赋值级别，一句可多标签故总和 > 句子数）**：

| 标签 | 全量 3333 | dev 300 | train 3033 | dev/全量 比例 |
|------|-----------|---------|------------|---------------|
| Supported | 90.45% | 90.53% | 90.44% | **1.00×** |
| Scope Overgeneralization | 3.33% | 3.45% | 3.32% | 1.04× |
| Unsupported Entity | 3.52% | 3.20% | 3.55% | 0.91× |
| Unsupported Causal | 1.52% | 1.38% | 1.53% | 0.91× |
| Contradiction | 1.19% | 1.44% | 1.16% | 1.21× |

train3033 与全量的比例偏差与 dev300 同量级，说明**随机划分未系统性偏斜**。

#### 6.4.3 各类绝对数量（dev300）

| 标签 | 全量 gold 句* | dev300 | train3033 | dev 占全量 |
|------|---------------|--------|-----------|------------|
| 含任意负类 | 1109 | **95** | 1014 | 8.6% |
| Scope | 605 | **55** | 550 | 9.1% |
| Entity | 639 | **51** | 588 | 8.0% |
| Causal | 276 | **22** | 254 | 8.0% |
| Contradiction | 216 | **23** | 193 | 10.6% |

\*「gold 句」= `types` 中含该标签的句子数（多标签可重复计数）。

---

### 6.5 代表性结论

#### ✅ 有代表性的方面

1. **标签比例**：dev300 与全量各 5 类占比偏差均在 ±10% 以内（Supported 几乎相同）
2. **证据结构**：bundle 大小、caption 数量分布与全量一致（97%+ 仅 1–2 条 evidence）
3. **段落长度**：每 claim 句子数 5.1 vs 5.3，接近
4. **负类句子比例**：6.2% vs 6.3%，接近
5. **train3033 镜像**：train 侧统计与全量一致，说明 dev 未「抽走」特殊子集

→ **用于 E5 vs E6 vs P3 等相对比较、观察 Supported/PEM 大趋势：合适。**

#### ⚠️ 局限性

| 局限 | 影响 | 建议 |
|------|------|------|
| **稀有类绝对量少** | Causal 22 句、Contradiction 23 句 → 单类 F1 波动大 | 看 Score/PEM，小类 F1 打折解读 |
| **Score 不可外推** | dev300 sentence Score 0.493 ≠ 全量 record Score 0.376 | 勿跨模式/跨子集比绝对分 |
| **未分层采样** | 随机 300 可能偶然偏离（当前统计未出现） | 重大结论可换 seed 复验 |
| **train3033 未使用** | 无训练信号，3033 条仅为预留 | 未来 fine-tune 再用 |
| **非官方 dev** | 与 testp1 分布未知 | 最终以 test 提交为准 |

#### 适用场景速查

| 用途 | dev 300 | train 3033 | 全量 3333 |
|------|---------|------------|-----------|
| 快速调参 / ablation | ✅ 首选 | ❌ 未用 | ⚠️ API 贵 |
| 控制变量对比（E5/E6/P3） | ✅ | — | — |
| Per-class 稀有标签 F1 | ⚠️ 波动大 | ✅ 更稳（但未跑） | ✅ 最稳 |
| 比赛提交 | ❌ | ❌ | ⚠️ 或 testp1 |
| 未来模型训练 | ❌ 禁止泄漏 | ✅ 预留 | — |

---

### 6.6 各集合在本项目中的实际用法

| 实验 | 使用数据 | 说明 |
|------|----------|------|
| E0 Baseline | traindev 全量 3333 | record 模式，Score 0.376 |
| E5 Hybrid | dev 300 | sentence，Score 0.493 |
| E6 + Rerank | dev 300 | 同上 |
| P3 Cascade v1/v2 | dev 300 | 同上 |
| Test 提交 | testp1-track-1.jsonl | 待跑，无本地 gold |
| train 3033 | — | **尚未用于任何实验** |

---

## 7. 推理时数据流：`src/infer.py`

### 7.1 整体流程

```
JSONL 输入
    │
    ▼
load_jsonl()                    Track1Record 列表
    │
    ▼
flatten_evidence()              EvidenceDoc 列表（每条 claim 一次）
    │
    ▼
构建 Retriever                  BM25 或 Hybrid（BGE + SPECTER + RRF）
    │
    ▼
逐 claim / 逐句检索              query = claim_text 或 sentence
    │
    ▼
[可选] Cross-Encoder Rerank     candidate_k=30 → top_k=5
    │
    ▼
合并证据                        text 全保留 + 检索到的 caption
    │
    ▼
LLM 分类                        flat / cascade
    │
    ▼
write predictions.jsonl         {"id", "labels"}
```

### 7.2 Record vs Sentence 模式

| 模式 | 检索 query | LLM 调用 | 触发条件 |
|------|------------|----------|----------|
| **record** | 整段 `claim_text` | 1 次/claim | 默认 BM25、无 rerank |
| **sentence** | 每个 `sentence` | 1 次/句 | Hybrid / Rerank / Cascade 强制 |

Hybrid、Rerank、Cascade 任一开启时，`effective_mode` 自动切为 sentence。

### 7.3 证据合并：`src/prompt.py`

`select_evidence_for_record(all_docs, retrieved_docs)`：

1. **所有 `source_type=text` 的 EvidenceDoc 始终保留**
2. 叠加 BM25/Hybrid 检索到的 image/table caption
3. 去重（按 `doc_id`）

送入 LLM 的 evidence block 格式：

```
[Evidence 1 | image]
Figure 11: Left: an example input...

[Evidence 2 | text]
...
```

### 7.4 输出格式

每行一条预测：

```json
{"id": "track1-000001", "labels": ["Supported", "Contradiction", "Supported"]}
```

- `labels` 长度 = 该 claim 的句子数
- 顺序与输入 `sentence_label` 中句子顺序一致
- `--resume`：跳过 output 中已有 `id` 的记录

---

## 8. 运行命令

### 8.1 Traindev / Dev 推理

```bash
cd baseline
export HF_ENDPOINT=https://hf-mirror.com

# Dev 300（E5 配置）
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_hybrid.jsonl \
  --retrieval hybrid \
  --mode sentence \
  --resume

# 全量 traindev
python run.py \
  --input ../data/traindev-track-1.jsonl \
  --output outputs/traindev_predictions.jsonl \
  --retrieval bm25 \
  --mode record \
  --resume
```

### 8.2 Test 提交

```bash
python run.py \
  --input ../data/testp1-track-1.jsonl \
  --output outputs/testp1_hybrid.jsonl \
  --retrieval hybrid \
  --mode sentence \
  --resume
```

Test 集同样有 `sentence_label`（仅句子，无 `types`），loader 行为与 traindev 一致。

---

## 9. 离线评估：`offline_eval/evaluate.py`

### 9.1 命令

```bash
python ../offline_eval/evaluate.py --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_hybrid.jsonl \
  --match line
```

### 9.2 匹配方式

| `--match` | 说明 |
|-----------|------|
| `line` | 按行号一一对应（dev 实验常用） |
| `id` | 按 `id` 字段匹配 |
| `auto` | 有唯一 id 则 id，否则 line |

### 9.3 指标

| 指标 | 计算 |
|------|------|
| 句子准确率 | 预测标签 ∈ gold.types 的比例 |
| Macro-F1 | 5 类 F1 宏平均 |
| PEM | 段落内**全部句子**正确才算 1 |
| Score | `(Macro-F1 + PEM) / 2` |

Gold 从 `sentence_label[].types` 读取（多标签）；预测从 `labels` 读取（单标签）。

---

## 10. 代码文件索引

| 模块 | 文件 | 职责 |
|------|------|------|
| 加载 | `src/data_loader.py` | JSONL → Track1Record |
| 证据 | `src/evidence_builder.py` | bundle → EvidenceDoc |
| 划分 | `scripts/split_dev.py` | traindev → dev + train |
| 代表性统计 | `scripts/analyze_dev_split.py` | 复现 §6.4 全部数字 |
| 推理 | `src/infer.py` | 检索 + LLM + 写预测 |
| Prompt | `src/prompt.py` | 证据格式化、record/sentence prompt |
| 标签 | `src/labels.py` | 官方 5 类定义 |
| 入口 | `run.py` | CLI |
| 评估 | `offline_eval/evaluate.py` | Macro-F1 / PEM / Score |

---

## 11. 当前数据处理局限

| 序号 | 项目 | 状态 | 后续 |
|------|------|------|------|
| 1 | 读取 `img_path` / OCR | ✅ dev300 350/350 已缓存 | 全量 traindev 待建 |
| 2 | VLM Image Verifier | ⏳ 未做 | P4.2 |
| 3 | 文本清洗（LaTeX） | ❌ 原样进模型 | 可选 normalize |
| 4 | 训练 / 微调 | ❌ 纯 prompt | — |
| 5 | train 3033 利用 | ❌ 已划分未训练 | 未来 fine-tune |

详见 `docs/P4_OCR_IMPLEMENTATION.md`、`docs/IMPLEMENTATION_ROADMAP.md`。

---

## 12. 相关文档

| 文档 | 内容 |
|------|------|
| `GUIDELINES.md` | 官方任务与数据格式 |
| `docs/RESULTS_ANALYSIS.md` | 实验结果与 dev300 使用说明 |
| `docs/P2_CROSS_ENCODER_RERANK.md` | 检索与精排 |
| `docs/P3_CASCADE.md` | Cascade 分类 |
| P4 OCR 实现 | `docs/P4_OCR_IMPLEMENTATION.md` |
| 实现过程总表 | `docs/IMPLEMENTATION_ROADMAP.md` |
| **本文档** | `docs/DATA_PIPELINE.md` |

---

*维护：`baseline/docs/DATA_PIPELINE.md`*
