# Track 1 整体实现思路

> 文档生成时间：2026-07-03 20:13 (UTC+8)

---

## 1. 任务本质

Track 1 是**陈述级科学声明验证**：

```
输入：证据 bundle（文本 + 图表 caption）+ claim 段落（已切句）
输出：每个句子一个标签（5 类）
```

核心问题：**这句话是否忠实反映了证据？如果不忠实，错在哪一类？**

```mermaid
flowchart TB
    subgraph Input
        E[evidence_bundle<br/>text / table / image caption]
        C[claim_text<br/>2-4 句段落]
    end

    subgraph System
        R[证据处理 + 检索]
        M[分类模型]
    end

    subgraph Output
        L["labels: [Supported, Contradiction, ...]"]
    end

    E --> R
    C --> R
    R --> M
    M --> L
```

### 官方 5 类标签

| 标签 | 描述 |
|------|------|
| `Supported` | 句子被证据充分支持 |
| `Unsupported Causal Mechanistic` | 引入了证据不支持的因果/机制解释 |
| `Unsupported Entity` | 提及了证据不支持的数据集、指标、模型等实体 |
| `Scope Overgeneralization` | 结论推广超出证据支持范围 |
| `Contradiction` | 与证据直接矛盾 |

---

## 2. 仓库里的两条技术路线

项目里并行存在两种实现，目标相同、路径不同：

| 维度 | **Route A：LLM Baseline**（`baseline/`） | **Route B：微调模型**（`track1/`） |
|------|------------------------------------------|-----------------------------------|
| 范式 | 检索 + 零样本/少样本 Prompt | 端到端监督学习 |
| 模型 | DeepSeek 等大模型 | DeBERTa-v3-base + EvidenceFusion |
| 证据利用 | BM25 检索 caption 文本 | 编码器融合 text/table/figure |
| 优点 | 快速上线、无需训练 | 可学细粒度标签、推理成本低 |
| 缺点 | API 贵、慢；细粒度标签弱 | 需 GPU、数据预处理复杂 |

**推荐迭代路径**：先用 Route A 跑通全流程 → 在 traindev 上评估 → 再用 Route B 提分。

---

## 3. Route A：LLM Baseline 流水线

目前已跑通的主线，分四步。

### Step 1 — 数据加载

从 JSONL 解析：

- `claim_text`：整段 claim
- `evidence_bundle`：多模态证据
- `sentence_label`：待标注句子列表（测试集无 `types`）

相关模块：`baseline/src/data_loader.py`

### Step 2 — 证据展平 + 检索

```
evidence_bundle
  ├── type=text   → 直接保留
  ├── type=image  → 提取 image_caption
  └── type=table  → 提取 table_caption
         ↓
    BM25 索引（每条 caption 一个文档）
         ↓
    按 claim / 句子 query，检索 top-k 最相关证据
```

设计要点：

- caption 可能很长，不能全部塞进 prompt → **检索压缩上下文**
- text 类型证据通常直接保留（不依赖 BM25 命中）

相关模块：`baseline/src/evidence_builder.py`、`baseline/src/retriever.py`

### Step 3 — LLM 分类

两种模式（`baseline/src/infer.py`）：

| 模式 | 做法 | 适用 |
|------|------|------|
| `record` | 整段 claim + 所有句子一次输出 JSON | 省 API 调用（当前默认） |
| `sentence` | 每句单独检索 + 分类 | 更精细，但更慢 |

Prompt 要求输出官方 5 类标签。

相关模块：`baseline/src/prompt.py`、`baseline/src/llm.py`

### Step 4 — 写出提交格式

```json
{"id": "track1-p1-test-000008", "labels": ["Supported", "Contradiction", "..."]}
```

`labels` 长度 = 句子数，顺序与 `sentence_label` 一致。

### 运行命令

```bash
cd baseline
python run.py \
  --input ../data/testp1-track-1.jsonl \
  --output outputs/testp1_predictions.jsonl \
  --mode record \
  --top-k 5
```

---

## 4. Route B：DeBERTa 微调流水线

面向更高精度，结构如下（`track1/`）：

```mermaid
flowchart LR
    Claim[Claim 句子] --> Enc[DeBERTa Encoder]
    EvText[Text 证据] --> EEnc[Evidence Encoder]
    EvTable[Table caption] --> EEnc
    EvFigure[Figure caption] --> EEnc
    Enc --> Fusion[Fusion Layer<br/>Mean / Attention / HMEF]
    EEnc --> Fusion
    Fusion --> Cls[5-class Classifier]
    Cls --> Label[句子标签]
```

### 关键模块

| 模块 | 路径 | 作用 |
|------|------|------|
| 数据准备 | `track1/build_dataset.py` | 每条句子 → `(claim, evidence_text, label)` |
| 融合层 | `track1/fusion.py` | Mean / Attention / HMEF 三种融合策略 |
| 训练 | `track1/train.py` | Focal Loss + class weight |
| 实验管理 | `experiments/run_experiment.py` | 消融实验编排 |

### 运行命令（示例）

```bash
python -m experiments.run_experiment \
  --config experiments/configs/deberta_ablation.yaml \
  --train-data outputs/track1/train.jsonl \
  --val-data outputs/track1/val.jsonl \
  --output-dir experiments/output/deberta_ablation \
  --device cuda
```

---

## 5. 评测闭环

```
traindev-track-1.jsonl  ← 有 gold 标签，本地可评
         ↓ 推理
   predictions.jsonl
         ↓
offline_eval/evaluate.py
         ↓
  Macro-F1 + PEM → Score = (F1 + PEM) / 2
```

### 指标说明

| 指标 | 含义 |
|------|------|
| **Macro-F1** | 5 类均衡 F1（负类很重要） |
| **PEM** | 段落内所有句子全对才算对（很严格） |
| **Score** | 官方排名分 = (Macro-F1 + PEM) / 2 |

### 数据集与评分方式

| 数据集 | 是否有标签 | 用途 |
|--------|------------|------|
| `traindev-track-1.jsonl` | ✅ 有 | 本地训练、验证、离线评测 |
| `testp1-track-1.jsonl` | ❌ 隐去 | 推理 → 提交 Codabench 获 Phase 1 分数 |
| `testp2-track-1.jsonl` | ❌ 隐去 | 推理 → 提交 Codabench 获 Phase 2 最终分数 |

### 离线评估命令

```bash
python offline_eval/evaluate.py \
  --track 1 \
  --gold data/traindev-track-1.jsonl \
  --pred baseline/outputs/traindev_predictions.jsonl
```

---

## 6. 端到端工作流（从开发到提交）

```
① 本地开发
   traindev 划分 train/val
   ↓
② 调参迭代
   改 prompt / 检索策略 / 或微调 DeBERTa
   ↓
③ 离线评估
   offline_eval/evaluate.py
   ↓
④ 测试集推理
   baseline/run.py 或 track1/predict.py
   ↓
⑤ 平台提交
   上传 predictions.jsonl → Codabench 评分
```

提交平台：[Codabench competition 16666](https://www.codabench.org/competitions/16666/)

---

## 7. 当前进展（截至 2026-07-03）

| 阶段 | 状态 |
|------|------|
| Baseline 搭建 | ✅ 完成 |
| DeepSeek API 接入 | ✅ 完成 |
| testp1 全量推理 | ✅ 586 条 |
| 5 类标签 Prompt | ✅ 已升级 |
| traindev 小样评估 | ✅ Score ≈ 20.7%（20 条） |
| traindev 全量评估 | 🔄 推理进行中 |
| DeBERTa 微调消融 | ✅ 完成，best Score ≈ 12.2%（mean fusion） |

### 主要产出文件

```
baseline/outputs/
├── testp1_predictions.jsonl          # 586 条，可提交 Codabench
├── traindev_predictions.jsonl        # traindev 推理结果
├── traindev_pred_20_eval_result.json # 20 条小样评分
└── run.log / traindev_run.log        # 运行日志
```

---

## 8. 主要瓶颈

1. **负类难区分**：Contradiction、Scope Overgeneralization 等细粒度标签 F1 低
2. **PEM 极严格**：一句错整段作废，拉低综合 Score
3. **仅用 caption 文本**：未利用图像/表格视觉内容
4. **类别不平衡**：Supported 占多数，负类样本少

---

## 9. 后续改进方向（按优先级）

1. **Prompt 优化**：加入 few-shot 示例，强调 5 类边界定义
2. **检索增强**：BM25 → cross-encoder rerank
3. **混合方案**：LLM 粗判 + 微调模型精判负类
4. **多模态**：OCR / 视觉模型读图表
5. **类别平衡**：训练时对少数类加权（Route B 已在用 Focal Loss）

---

## 10. 一句话总结

Track 1 的实现思路是 **「证据检索 → 逐句分类 → 5 类标签输出」**；仓库里 LLM baseline 负责快速跑通，DeBERTa 微调负责冲分，两者共用同一套数据格式和 `offline_eval` 评测脚本。
