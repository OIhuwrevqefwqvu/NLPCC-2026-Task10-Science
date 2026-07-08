# E7: Agentic Verification（论文主实验）

> 实验编号 **E7** · 详见 `docs/PAPER_EXPERIMENTS.md`

## 目标

在 **E5 基线**（Hybrid Retrieval + Flat 5-class）之上，通过按需 **Claim 分解 + 定向 YES/NO 验证** 提升 Macro-F1，同时尽量保持 PEM。

对标 P3.5 Conditional：Branch A **不依赖 rerank 置信度门控**，改用关键词触发分解 + 负类复核。

## 架构

```
Hybrid Retrieval (BM25+BGE+SPECTER, candidate_k=30, top_k=5)
        ↓
E5 Flat 5-class（始终第一步）
        ↓
┌───────────────────────────────────────────────────────┐
│ flat_direct          flat=Supported, 无 suspicion 词   │ → 直接返回（= E5）
│ suspected_negative   flat≠Supported                    │ → 对该标签做 YES/NO；NO → Supported
│ decompose_verify     flat=Supported + suspicion 词     │ → 分解 → 逐原子 claim 定向验证
└───────────────────────────────────────────────────────┘
```

### Suspicion 关键词（触发分解）

`figure`, `table`, `accuracy`, `compared`, `outperform`, `percent`, `%`, `ROC`, `AUC` 等（见 `agentic.py` 中 `_SUSPICION_RE`）。

### 定向验证顺序（分解路径）

Contradiction → Unsupported Entity → Scope Overgeneralization → Unsupported Causal Mechanistic；多标签命中取 **最严重** 标签。

## 用法

```bash
# dry-run 冒烟
python scripts/test_agentic.py

# dev300 全量（需 API key）
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_agentic.jsonl \
  --classifier agentic \
  --retrieval hybrid \
  --eval --gold outputs/dev_split_300/dev.jsonl
```

决策日志：`outputs/dev300_agentic_decisions.jsonl`

## 与 E5 / P3.5 对比（dev300 全量 ✅ 2026-07-04）

| 系统 | 门控信号 | Score | Macro-F1 | PEM | 句准确率 |
|------|----------|-------|----------|-----|----------|
| **E5 flat** | 无 | **0.493** | 0.285 | **0.700** | **0.937** |
| P3.5 hybrid | rerank sigmoid | 0.421 | 0.289 | 0.553 | — |
| P3 v2 cascade | Stage1+cascade | 0.416 | **0.310** | 0.523 | 0.839 |
| **E7 agentic** | 关键词 + flat | **0.129** | 0.206 | **0.053** | 0.609 |

**Δ（E7 − E5）**：Score **−0.364**，PEM **−0.647**，句准确率 **−32.8 pp**。

### 结论：E7 当前不可用于提交

| 现象 | 数据 |
|------|------|
| flat 句准确率 | 93.63%（与 E5 一致） |
| agentic 最终句准确率 | 60.92% |
| verify 改对 | 31 句 |
| verify 改错 | **534 句** |
| 净效用 | **−503 句** |
| 主要误 override | Supported→Entity 301、Supported→Contradiction 272 |
| LLM 调用 | 6350 次 / 1538 句 ≈ **4.1× E5** |

decompose 路径触发 642 句（41.7%），关键词过宽导致大量 Supported 被分解后误判为负类。

**论文定位**：E7 作为 **negative result** — 说明「flat 之上再加分解 verify」在无训练设定下比 P3.5 更差；提交仍用 **E5**。

详细分析：`docs/E7_AGENTIC_ANALYSIS.md`

## 模块

| 文件 | 职责 |
|------|------|
| `src/prompt_agentic.py` | 分解 / 定向 prompt |
| `src/agents/decompose.py` | 解析原子 claim |
| `src/agents/agentic.py` | `AgenticVerifier` 主逻辑 |
| `src/infer.py` | `--classifier agentic` 接入 |

## 后续

1. ~~dev300 实验 vs E5~~ ✅ 已完成，**E7 显著低于 E5，停止调优**
2. 选择性 OCR（`--ocr --ocr-min-caption-len N`）
3. P4.2 Image Verifier（多模态 LLM 看图）
4. （可选）收紧 suspicion 关键词 / 仅 suspected_negative 路径 — 需新实验验证

## Branch B（E8，同论文实验体系）

LoRA Instruction Tuning on train3033，见 `docs/PAPER_EXPERIMENTS.md` §4、`docs/BRANCH_B_LORA.md`。
