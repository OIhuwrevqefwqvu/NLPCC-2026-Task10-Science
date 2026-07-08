# 检索升级与 2026 系统叙事

> 回应「BM25 是否过时 / 如何面向 ACL·EMNLP 2026」  
> 更新时间：2026-07-05

---

## 1. 结论（可直接写进 Rebuttal / Discussion）

| 说法 | 是否成立 |
|------|----------|
| BM25 过时 | ❌ 科学 claim 含 dataset、Figure、数字、模型名，sparse 仍强 |
| BM25 + Dense + RRF 过时 | ❌ SIGIR/ACL/NAACL 2024–2025 仍常见 |
| **BGE-small + SPECTER v1 偏旧** | ✅ 可升级，但 **E5 上 Δ 可能很小**（见 E6 rerank≈0） |
| 真正该卷的方向 | ✅ **Agentic verify + Adaptive retrieval**，不是单纯换 embedding |

**本项目当前 E5/E7 使用**：

```
BM25 + BGE-small-en-v1.5 + allenai-specter + RRF
```

这是合理的 **sparse+dense hybrid 强基线**；论文中写清楚即可，不必因 BM25 自卑。

---

## 2. 与现有实验的对应关系

你分享的「2025–2026 Agentic RAG 流水线」，**大部分已在项目里**：

```
Claim
  ↓
Claim Decomposition          ← E7 decompose_verify 已实现
  ↓
Hybrid Retrieval             ← E5/E7 已实现（encoder 可升级）
  ↓
Cross Encoder Rerank         ← E6 已证 Δ≈0
  ↓
Targeted Verification        ← E7 suspected_negative + 定向 YES/NO 已实现
  ↓
Reflection（低置信）         ← P3.5 已证 rerank 门控失败；E7 不用 rerank 门控
  ↓
Final Label
```

**论文创新点应落在**：Decomposition + Targeted Verification（E7），而非「我们用了 BM25」。

---

## 3. 检索升级方案（论文 ablation，非推倒重来）

### 推荐方案（与顾问一致）

**E9 — Hybrid-2026**（仅换 embedding，RRF 不变）：

```
BM25 + BGE-M3 + SPECTER2 + RRF
```

| 组件 | E5（已跑） | E9（计划） |
|------|-----------|-----------|
| Sparse | BM25 | BM25 |
| Dense-1 | BGE-small-en-v1.5 (2023) | BAAI/bge-m3 (2024) |
| Dense-2 | allenai-specter (2020) | allenai/specter2 (2024) |
| Fusion | RRF k=60 | 同左 |

**实现成本**：改环境变量即可，无需改架构：

```bash
export BGE_MODEL=BAAI/bge-m3
export SPECTER_MODEL=allenai/specter2  # 或官方 HF id
HF_HUB_OFFLINE=0 HF_ENDPOINT=https://hf-mirror.com  # 首次下载
python run.py ... --retrieval hybrid --output outputs/dev300_hybrid_e9.jsonl
```

**论文写法**：

- E5 = reproducible baseline（已完整 ablation）
- E9 = **retrieval modernization ablation**（1 张表一行）
- 若 E9−E5 ≈ 0：支撑论点 **「瓶颈在 evidence 内容，不在 retriever 代际」**
- 若 E9 有增益：报告并可选将 E7 接到 E9 检索上

### 备选（显存够再试）

| 方案 | 组合 | 备注 |
|------|------|------|
| A | BM25 + BGE-M3 + SFR-Embedding-Mistral | 通用英文强 |
| B | BM25 + NV-Embed-v2 + BGE-M3 | 模型大 |
| C | Dense-only BGE-M3 + SFR | **不建议**作主系统，可作 ablation 证明 BM25 必要 |

---

## 4. Adaptive Retrieval（E10，方法创新档）

比换 embedding 更适合写 **Method 贡献**：

```
Sentence
  ↓
轻量路由（规则 / 小 classifier / LLM 1-token）
  ↓
├─ 实体/数字多 → RRF 提高 BM25 权重
├─ 概念/语义多 → 提高 dense 权重
└─ 证据 bundle 已够小 → skip retrieval，用全 bundle
  ↓
top-k evidence → Verifier (E5/E7)
```

与 E7 关系：E7 在 **verify 阶段** 自适应；E10 在 **retrieve 阶段** 自适应。可组合为 **E7+E10**。

**论文 Table 建议**：

| ID | 检索 | 验证 | 角色 |
|----|------|------|------|
| E5 | Hybrid (legacy encoders) | Flat | 基线 |
| E9 | Hybrid-2026 encoders | Flat | 检索现代化 |
| E7 | Hybrid | Agentic | 验证创新 |
| E10 | Adaptive Hybrid | Flat | 检索创新 |
| **E11** | **Adaptive + E9** | **Agentic** | **完整系统** |

---

## 5. 论文里怎么写 Related Work / Method

### Related Work 三段

1. **Scientific claim verification**（NLPCC Track 1, SciFact 等）
2. **Hybrid sparse-dense retrieval for RAG**（BM25+Dense+RRF 仍为主流）
3. **Agentic / corrective RAG**（Self-RAG, CRAG, decomposition-based verify）→ **引 E7**

### Method 叙事（推荐）

> We adopt a **standard sparse–dense hybrid retriever** (BM25 + dual encoders + RRF), which remains competitive on scientific claims with exact entity mentions. Rather than pursuing retriever-only gains—shown saturated by reranking ablations—we focus on **claim decomposition and targeted verification** (E7) and **parameter-efficient adaptation** (E8). We additionally report a **retriever modernization ablation** (E9: BGE-M3 + SPECTER2).

这样审稿人问「为什么还用 BM25」时，你有 E6/E9 两张牌。

---

## 6. 优先级（与顾问表对齐 + 本项目状态）

| 优先级 | 动作 | 状态 | 论文位置 |
|--------|------|------|----------|
| ⭐⭐⭐⭐⭐ | Claim Decomposition + Targeted Verify | **E7 跑实验中** | Method §4.5, Table 1 |
| ⭐⭐⭐⭐⭐ | LoRA SFT | **E8 训练中** | Method §4.6, Table 1 |
| ⭐⭐⭐⭐ | E9 换 BGE-M3 + SPECTER2 | 待跑（~1 天） | Table 2 ablation |
| ⭐⭐⭐⭐ | Adaptive Retrieval (E10) | 未实现 | Method §4.3 或 Future |
| ⭐⭐⭐ | 选择性 OCR / Image Verifier | 规划中 | §5.4 案例 |
| ⭐ | 全量 OCR | **已否定** | Negative result |
| ⭐ | 仅换 rerank / P3.5 门控 | **已否定** | Negative result |

**不建议**：在 E7/E8 跑完前全盘重跑所有实验；**建议**：E7/E8 完成后，补 **E9 一行 ablation**，有时间再做 E10/E11。

---

## 7. 完整系统图（论文 Figure 1 推荐）

```
                    ┌─────────────────────┐
                    │   Claim Paragraph   │
                    └──────────┬──────────┘
                               │ per sentence
                               ▼
              ┌────────────────────────────────┐
              │   [E10] Adaptive Router (opt.) │
              └────────────────┬───────────────┘
                               ▼
              ┌────────────────────────────────┐
              │  BM25 + BGE-M3 + SPECTER2      │
              │           RRF → top-k          │  ← E5/E9
              └────────────────┬───────────────┘
                               ▼
              ┌────────────────────────────────┐
              │     LLM Flat 5-class (E5)      │
              └────────────────┬───────────────┘
                               ▼
              ┌────────────────────────────────┐
              │  [E7] Decompose + Targeted     │
              │        YES/NO Verify           │
              └────────────────┬───────────────┘
                               ▼
                         Final Label

        Parallel track: [E8] LoRA classifier (same prompt, local deploy)
        Optional: selective OCR / image verifier on suspicion triggers
```

---

## 8. 环境变量参考（E9 切换）

```bash
# 当前 E5（默认）
BGE_MODEL=BAAI/bge-small-en-v1.5
SPECTER_MODEL=sentence-transformers/allenai-specter

# E9 升级
BGE_MODEL=BAAI/bge-m3
SPECTER_MODEL=allenai/specter2_base  # 以 HF 实际 id 为准
```

代码位置：`src/retrieval/dense.py` → `DEFAULT_BGE_MODEL` / `DEFAULT_SPECTER_MODEL`。
