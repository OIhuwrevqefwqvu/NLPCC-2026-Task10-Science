# 10 — 整体流程图绘制指南

> **用途**：根据本文档在 draw.io / Visio / PPT / ProcessOn / Mermaid Live 中绘制实训报告配图  
> **配套**：`03_code_architecture.md`（模块）、`09_report_narrative.md`（科研叙事）、`06_results_comparison.md`（数字）  
> **建议**：报告正文至少放 **图 A（系统总框架）** + **图 B（五阶段科研路线）**；方法章可加 **图 C（GRACE）**

---

## 0. 配图清单（建议优先级）

| 图号 | 名称 | 放哪一章 | 优先级 |
|------|------|----------|--------|
| **图 A** | 系统总体框架（端到端） | §3.2 / 方法实现开头 | ⭐⭐⭐ 必画 |
| **图 B** | 五阶段科研路线（假设验证） | §1.3 / §4 实验分析开头 | ⭐⭐⭐ 必画 |
| **图 C** | Hybrid 检索 + RRF 融合 | §3.3 检索模块 | ⭐⭐ 推荐 |
| **图 D** | E5 基线推理流程（sentence 模式） | §3.4 Baseline | ⭐⭐ 推荐 |
| **图 E** | GRACE 四阶段非对称验证 | §3.6 GRACE | ⭐⭐ 推荐 |
| **图 F** | E7 → E10 方法演进对照 | §4.3 Stage 3 | ⭐ 可选 |
| **图 G** | 本地模型三条路线（E8/E9/E11） | §3.7–3.9 | ⭐ 可选 |
| **图 H** | 数据处理与评估闭环 | §2 / 附录 | ⭐ 可选 |
| **图 I** | PEM–Macro-F1 Trade-off 概念图 | §4.5 分析 | ⭐ 可选 |

---

## 1. 图 A — 系统总体框架（端到端）

### 1.1 节点清单

| 节点 ID | 显示文字 | 形状建议 | 颜色建议 |
|---------|----------|----------|----------|
| IN | 输入 JSONL<br/>claim + evidence_bundle + sentences | 圆角矩形 | 浅蓝 |
| DL | 数据加载<br/>`data_loader.py` | 矩形 | 白 |
| EB | 证据展平<br/>`evidence_builder.py` | 矩形 | 白 |
| OCR | [可选] OCR 缓存<br/>`vision/ocr_cache.py` | 菱形 | 浅黄 |
| RET | 检索模块<br/>BM25 / Hybrid / Rerank | 矩形 | 浅绿 |
| MERGE | 证据合并<br/>text 全保留 + top-k caption | 矩形 | 白 |
| CLS | 分类器路由 | 大矩形 | 浅橙 |
| FLAT | Flat 5-class | 子框 | 白 |
| CASCADE | Cascade / Conditional | 子框 | 白 |
| AGENT | Agentic | 子框 | 白 |
| GRACE | GRACE | 子框 | 白 |
| LOCAL | LoRA / DeBERTa / Probe | 子框 | 白 |
| OUT | 预测 JSONL | 圆角矩形 | 浅蓝 |
| EVAL | 离线评估<br/>`offline_eval/evaluate.py` | 矩形 | 浅紫 |
| MET | Score / Macro-F1 / PEM | 圆角矩形 | 浅紫 |

### 1.2 Mermaid（可直接渲染或导入）

```mermaid
flowchart TB
    IN["输入 JSONL<br/>claim_text + evidence_bundle + sentences"]
    DL["数据加载<br/>data_loader.py"]
    EB["证据展平<br/>evidence_builder.py<br/>text / image_caption / table_caption"]
    OCR{"启用 OCR?"}
    RET["检索模块<br/>BM25-only 或 Hybrid(BM25+BGE+SPECTER)<br/>[可选] CrossEncoder Rerank"]
    MERGE["证据合并<br/>select_evidence_for_record<br/>text 全保留 + 检索 top-5"]
    CLS["分类器路由<br/>infer.py"]
    FLAT["Flat 5-class LLM<br/>E5 / E6"]
    CASCADE["Cascade / Conditional<br/>P3 / P3.5"]
    AGENT["Agentic 分解验证<br/>E7 / E7′"]
    GRACE["GRACE 非对称验证<br/>E10"]
    LOCAL["本地模型<br/>E8 LoRA / E9 DeBERTa / E11 Probe"]
    OUT["输出 predictions.jsonl"]
    EVAL["离线评估<br/>offline_eval/evaluate.py"]
    MET["Score = (Macro-F1 + PEM) / 2"]

    IN --> DL --> EB --> OCR
    OCR -->|是| RET
    OCR -->|否| RET
    RET --> MERGE --> CLS
    CLS --> FLAT
    CLS --> CASCADE
    CLS --> AGENT
    CLS --> GRACE
    CLS --> LOCAL
    FLAT --> OUT
    CASCADE --> OUT
    AGENT --> OUT
    GRACE --> OUT
    LOCAL --> OUT
    OUT --> EVAL --> MET
```

### 1.3 ASCII 简版（快速草图）

```
┌─────────────┐
│  JSONL 输入  │
└──────┬──────┘
       ▼
┌─────────────┐     ┌─────────────┐
│ 数据加载     │ ──► │ 证据展平     │
└──────┬──────┘     └──────┬──────┘
       │                   ▼
       │            [可选 OCR 拼接]
       │                   ▼
       │            ┌─────────────┐
       │            │ Hybrid 检索  │◄── BM25 + BGE + SPECTER → RRF
       │            │ [可选 Rerank]│
       │            └──────┬──────┘
       │                   ▼
       │            ┌─────────────┐
       │            │ 证据合并     │ text 全保留 + top-5 caption
       │            └──────┬──────┘
       │                   ▼
       │     ┌──────────────────────────────────┐
       │     │           分类器路由              │
       │     │ Flat │ Cascade │ Agentic │ GRACE │
       │     │      │ LoRA    │ DeBERTa │ Probe │
       │     └──────────────────┬───────────────┘
       │                        ▼
       │                 predictions.jsonl
       │                        ▼
       └────────────────► offline_eval → Score / F1 / PEM
```

---

## 2. 图 B — 五阶段科研路线（全文主线，最重要）

### 2.1 节点清单

| 阶段 | 假设 | 实验 | 结论关键词 | 颜色 |
|------|------|------|------------|------|
| 任务 | — | NLPCC Track1 | 5 类标签，90% Supported | 灰 |
| Stage 1 | 建立基线 | E0 → **E5** | Score **0.493**，统一对照 | 绿 |
| Stage 2 | H1 检索瓶颈？ | E6, E5+OCR | H1 **部分否定**，检索饱和 | 黄 |
| Stage 3 | H2 多阶段验证？ | P3, E7, **E10** | Macro-F1↑，PEM↓↓ | 橙 |
| Stage 4 | H3 本地模型？ | E8, E9, E11 | H3 **否定**，塌缩 Supported | 红 |
| Stage 5 | 瓶颈定位 | 综合分析 | 细粒度事实验证 | 紫 |

### 2.2 Mermaid

```mermaid
flowchart TB
    TASK["NLPCC 2026 Track 1<br/>Scientific Claim Verification<br/>5 类标签 · 极度不平衡"]
    S1["Stage 1：建立基线<br/>E0(BM25+Record) → E5(Hybrid+Flat)<br/>✅ Score 0.493 · 统一对照"]
    S2["Stage 2：验证 H1（检索）<br/>E6 +Rerank · E5+OCR<br/>⚠️ H1 部分否定：E6 Δ≈0 · OCR ↓0.028"]
    S3["Stage 3：验证 H2（推理）<br/>P3 · P3.5 · E7 · E7′ · E10 GRACE<br/>⚠️ Macro-F1↑(0.353) 但 PEM↓↓(0.100)"]
    S4["Stage 4：验证 H3（模型）<br/>E8 QLoRA · E9 DeBERTa · E11 Probe<br/>❌ H3 否定：最高 0.451 < E5"]
    S5["Stage 5：瓶颈定位与展望<br/>瓶颈 = 细粒度 Evidence Verification<br/>提交 E5 · 方法 GRACE/E11 融合"]
    BOTTLENECK["核心发现<br/>瓶颈不在 Retrieval<br/>而在 Faithfulness / 负类细粒度验证"]

    TASK --> S1 --> S2 --> S3 --> S4 --> S5 --> BOTTLENECK
```

### 2.3 带分支的详版（适合 PPT 一页）

```mermaid
flowchart LR
    subgraph S1["Stage 1 基线"]
        E0["E0 弱基线<br/>0.376"]
        E5["E5 强基线<br/>0.493 ★"]
        E0 --> E5
    end

    subgraph S2["Stage 2 H1"]
        E6["E6 +Rerank<br/>0.492"]
        OCR["E5+OCR<br/>0.465"]
        E5 --> E6
        E5 --> OCR
    end

    subgraph S3["Stage 3 H2"]
        P3["P3 Cascade<br/>F1 0.310"]
        E7["E7 Agentic<br/>0.129 ✗"]
        E10["E10 GRACE<br/>F1 0.353"]
        E5 --> P3
        E5 --> E7
        E7 -.教训.-> E10
    end

    subgraph S4["Stage 4 H3"]
        E8["E8 LoRA<br/>0.451"]
        E9["E9 DeBERTa<br/>0.438"]
        E11["E11 Probe<br/>0.237"]
        E5 --> E8
        E5 --> E9
        E8 --> E11
    end

    S1 --> S2 --> S3 --> S4
```

---

## 3. 图 C — Hybrid 检索 + RRF 融合

### 3.1 Mermaid

```mermaid
flowchart TB
    Q["Query = 当前待分类句子"]
    DOCS["EvidenceDoc 列表<br/>（该 claim 展平后的全部证据）"]

    subgraph SPARSE["稀疏召回"]
        BM25["BM25Retriever<br/>rank_bm25"]
    end

    subgraph DENSE["稠密召回（在线 encode）"]
        BGE["DenseRetriever<br/>BGE-small-en-v1.5"]
        SPE["DenseRetriever<br/>allenai-specter"]
    end

    CAND["各取 candidate_k=30"]
    RRF["RRF 融合<br/>score = Σ w/(k+rank)<br/>k=60"]
    TOP["取 top_k=5"]
    MERGE["与 text 证据合并去重"]

    Q --> BM25 & BGE & SPE
    DOCS --> BM25 & BGE & SPE
    BM25 --> CAND
    BGE --> CAND
    SPE --> CAND
    CAND --> RRF --> TOP --> MERGE
```

### 3.2 画图要点

- **三路并行** → **汇聚到 RRF** → **top-5**，强调「多路召回」而非单路
- 标注：**embedding 按 claim 在线计算，无离线向量库**
- E6 在 RRF 之后加一支：**CrossEncoder Rerank**（虚线框，标注 Δ≈0）

---

## 4. 图 D — E5 基线推理流程（sentence 模式）

### 4.1 Mermaid

```mermaid
flowchart TB
    REC["Track1Record<br/>1 claim · N sentences · M evidence"]
    LOOP{"对每个 sentence<br/>sent_idx = 0..N-1"}

    subgraph PER_SENT["逐句处理（独立检索+分类）"]
        Q["query = sentence 文本"]
        HYB["Hybrid retrieve top-5"]
        SEL["select_evidence_for_record<br/>text 全保留 + 检索 caption"]
        PROMPT["build_sentence_prompt<br/>claim + sentence + evidence block"]
        LLM["DeepSeek API<br/>temperature=0 · 输出 1 标签"]
        LABEL["labels[sent_idx]"]
    end

    WRITE["写 predictions.jsonl<br/>{id, labels}"]
    EVAL["offline_eval<br/>--match line"]

    REC --> LOOP
    LOOP --> Q --> HYB --> SEL --> PROMPT --> LLM --> LABEL
    LABEL --> LOOP
    LOOP -->|全部句子完成| WRITE --> EVAL
```

### 4.2 关键标注（写在图旁）

- **sentence 模式**：每句 1 次检索 + 1 次 LLM（E5 默认）
- **record 模式**（E0）：整段 1 次检索 + 1 次 LLM（弱基线，不用于 ablation 对比）

---

## 5. 图 E — GRACE 四阶段非对称验证（E10）

### 5.1 Mermaid

```mermaid
flowchart TB
    IN["输入：claim + sentence + evidence"]
    A["Stage A：Flat Prior<br/>与 E5 相同 flat 分类<br/>1× LLM"]
    CHECK{"flat_label<br/>== Supported?"}

    B["Stage B：Guideline Router<br/>激活 ≤2 个 probe<br/>1× LLM"]
    EMPTY{"router<br/>为空?"}
    C["Stage C：Witnessed Probe Bank<br/>0–2× 二元 probe<br/>violated / not_violated + quote"]
    W{"witness<br/>校验通过?"}
    D["Stage D：Asymmetric Fusion<br/>确定性规则 · 无 LLM<br/>仅 violated+witness 才 override"]
    OUT["最终标签<br/>Supported 或 4 类负标签"]

    IN --> A --> CHECK
    CHECK -->|是| B --> EMPTY
    EMPTY -->|是| OUT
    EMPTY -->|否| C --> W
    W -->|否| OUT
    W -->|是| D --> OUT
    CHECK -->|否| B
```

### 5.2 与 E7 对照简图（图 F 素材）

```mermaid
flowchart LR
    subgraph E7["E7 Agentic（失败）"]
        E7A["Flat Supported"] --> E7B["关键词触发 decompose"]
        E7B --> E7C["开放式 YES/NO<br/>无 witness"]
        E7C --> E7D["override → Score 0.129"]
    end

    subgraph E10["E10 GRACE（方向正确）"]
        E10A["Flat Prior"] --> E10B["Router 选 probe"]
        E10B --> E10C["二元 probe + quote"]
        E10C --> E10D["witness 校验"]
        E10D --> E10E["仅通过才 override<br/>Macro-F1 0.353"]
    end

    E7D -.教训.-> E10
```

---

## 6. 图 G — 本地模型三条路线（E8 / E9 / E11）

### 6.1 Mermaid

```mermaid
flowchart TB
    TRAIN["train3033（3033 claims）<br/>seed=42 划分，与 dev300 互斥"]
    DEV["dev300 评估（300 claims / 1538 sentences）"]

    subgraph E8["E8 QLoRA 生成式"]
        E8D["SFT 5-class<br/>full_bundle 证据"]
        E8B["负类过采样 v2a"]
        E8M["Qwen2.5-3B 4-bit LoRA"]
        E8D --> E8B --> E8M
    end

    subgraph E9["E9 DeBERTa 判别式"]
        E9D["句级分类<br/>Hybrid top-5 证据"]
        E9M["DeBERTa-v3-base<br/>sqrt class_weight"]
        E9D --> E9M
    end

    subgraph E11["E11 Probe LoRA"]
        E11D["4× 二元 probe SFT<br/>violated / not_violated"]
        E11M["Qwen2.5-3B 4-bit LoRA"]
        E11F["fuse_probe_verdicts<br/>默认 Supported"]
        E11D --> E11M --> E11F
    end

    TRAIN --> E8 & E9 & E11
    E8 --> DEV
    E9 --> DEV
    E11 --> DEV

    COLLAPSE["共同现象：塌缩为全猜 Supported<br/>根因 = 90% 不平衡 + 5-way 任务形式"]
    E8 & E9 & E11 --> COLLAPSE
```

---

## 7. 图 H — 数据处理与评估闭环

### 7.1 Mermaid

```mermaid
flowchart TB
    RAW["官方 traindev-track-1.jsonl<br/>3333 claims"]
    SPLIT["split_dev.py<br/>seed=42"]
    DEV300["dev300 · 300 claims<br/>1538 sentences · 评估用"]
    TRAIN3033["train3033 · 3033 claims<br/>16009 sentences · 微调用"]

    subgraph BUILD["可选数据构建"]
        LORA["build_lora_dataset_v2a.py"]
        ENC["encoder/dataset_builder.py"]
        PROBE["probe_dataset_builder.py"]
    end

    PRED["各实验 predictions.jsonl"]
    GOLD["dev300 gold labels"]
    EVAL["offline_eval/evaluate.py"]
    METRICS["Macro-F1 · PEM · Score · 句准确率"]

    RAW --> SPLIT
    SPLIT --> DEV300
    SPLIT --> TRAIN3033
    TRAIN3033 --> BUILD
    DEV300 --> PRED
    GOLD --> EVAL
    PRED --> EVAL --> METRICS
```

---

## 8. 图 I — PEM vs Macro-F1 Trade-off（概念图）

### 8.1 Mermaid

```mermaid
flowchart TB
    DATA["数据分布：90% Supported"]
    STRAT_A["策略 A：高 Supported recall<br/>几乎不预测负类"]
    STRAT_B["策略 B：积极预测负类<br/>多阶段 / GRACE override"]
    PEM_A["PEM 高 ↑<br/>段落大多全对"]
    F1_A["Macro-F1 低 ↓<br/>负类 F1≈0"]
    PEM_B["PEM 低 ↓<br/>误杀 Supported 整段归零"]
    F1_B["Macro-F1 高 ↑<br/>负类 recall 提升"]
    SCORE["Score = (Macro-F1 + PEM) / 2<br/>→ PEM 权重实际更大"]
    E5["E5：策略 A 代表 · Score 0.493 ★"]
    E10["E10：策略 B 代表 · F1 0.353 但 Score 0.227"]

    DATA --> STRAT_A --> PEM_A & F1_A
    DATA --> STRAT_B --> PEM_B & F1_B
    PEM_A & F1_A --> SCORE --> E5
    PEM_B & F1_B --> SCORE --> E10
```

---

## 9. 画图工具速查

### 9.1 Mermaid Live Editor

1. 打开 https://mermaid.live
2. 复制上文任意 ` ```mermaid ` 代码块
3. 导出 PNG / SVG 插入 Word

### 9.2 draw.io / diagrams.net

| 元素 | 建议 |
|------|------|
| 处理步骤 | 矩形 |
| 判断分支 | 菱形 |
| 开始/结束 | 圆角矩形或椭圆 |
| 数据/文件 | 平行四边形或文档形状 |
| 子系统 | 泳道（swimlane）或虚线分组框 |
| 实验编号 | 角标小标签（E5、E10 等） |
| 关键数字 | 红色或加粗（0.493、0.353） |

### 9.3 推荐配色（统一报告风格）

| 语义 | 色值参考 | 用于 |
|------|----------|------|
| 输入/输出 | `#D6EAF8` 浅蓝 | JSONL、预测文件 |
| 检索/RAG | `#D5F5E3` 浅绿 | Hybrid、BM25 |
| 分类/推理 | `#FDEBD0` 浅橙 | LLM、GRACE |
| 评估 | `#E8DAEF` 浅紫 | eval、指标 |
| 成功/基线 | `#ABEBC6` 绿 | E5、Stage 1 |
| 警告/部分否定 | `#F9E79F` 黄 | Stage 2、H1 |
| 失败/否定 | `#F5B7B1` 浅红 | E7、H3 falsify |

---

## 10. 实验编号 → 流程图位置对照

| 实验 | 在图 A 的位置 | 在图 B 的阶段 | 核心数字（dev300） |
|------|---------------|---------------|-------------------|
| E0 | Flat + BM25 + record | Stage 1 弱基线 | Score 0.376 |
| **E5** | Flat + Hybrid + sentence | Stage 1 强基线 ★ | **0.493** |
| E6 | + Rerank 分支 | Stage 2 | 0.492 |
| E5+OCR | + OCR 分支 | Stage 2 | 0.465 |
| P3 v2 | Cascade 分类器 | Stage 3 | F1 0.310 |
| P3.5 | Conditional | Stage 3 | 0.421 |
| E7 | Agentic full | Stage 3 负结果 | 0.129 |
| E7′ | Agentic conservative | Stage 3 对照 | 0.472 |
| **E10** | GRACE 分类器 | Stage 3 方法核心 | F1 **0.353** |
| E8 v2a | LoRA 本地 | Stage 4 | 0.451 |
| E9 | DeBERTa 本地 | Stage 4 | 0.438 |
| E11 | Probe LoRA | Stage 4 延伸 | 0.237 |

---

## 11. 一页纸总图（可复制到 PPT 中心页）

若只能画 **一张总图**，建议合并 **图 A + 图 B**：

```
                    ┌──────────────────────────────────────┐
                    │     NLPCC Track1 · 假设驱动实验       │
                    └───────────────────┬──────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────┐
│                        系统管线（图 A 横条）                        │
│  JSONL → 展平 → [OCR] → Hybrid检索 → 证据合并 → 分类器 → eval     │
└──────────────────────────────────────────────────────────────────┘
                                        │
        ┌───────────────┬───────────────┼───────────────┬───────────────┐
        ▼               ▼               ▼               ▼               ▼
   Stage1 基线     Stage2 H1       Stage3 H2       Stage4 H3      Stage5 结论
   E0→E5★0.493    E6/OCR饱和      P3/E7/E10       E8/E9/E11       瓶颈=细粒度
                                   F1↑ PEM↓        塌缩<API         验证非检索
```

---

*文档路径：`experiment_report/10_flowchart_guide.md` · 与 `实训报告_万字版.docx` 配套使用*
