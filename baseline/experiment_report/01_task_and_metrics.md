# 01 — 任务与评估指标

## 1. 任务定义

**NLPCC 2026 Shared Task 10 — Track 1：Scientific Claim Verification**

- **输入**：scientific claim 段落 + evidence bundle（text / image_caption / table_caption）
- **输出**：claim 内每个句子一个标签（5 类之一）
- **Gold**：允许多标签；预测命中 gold 中任一标签即算该句正确

## 2. 五类标签

| 标签 | 含义 |
|------|------|
| Supported | 句子被证据支持 |
| Unsupported Entity | 实体/方法/数据集等 unsupported |
| Scope Overgeneralization | 范围过度泛化 |
| Unsupported Causal Mechanistic | 因果/机制 unsupported |
| Contradiction | 与证据矛盾 |

定义代码：`baseline/src/labels.py`

## 3. 官方评估指标

| 指标 | 含义 |
|------|------|
| **Macro-F1** | 5 类 F1 宏平均 |
| **PEM** | Paragraph Exact Match：段落内**全部句子**正确才算 1 |
| **Score** | `(Macro-F1 + PEM) / 2` — 官方综合排名分 |
| 句准确率 | 单句正确比例（辅助调试，非官方主指标） |

评估脚本：`offline_eval/evaluate.py`

## 4. 数据难点

| 特点 | 数值（traindev 全量） |
|------|----------------------|
| Supported 占比 | ~90% |
| 含负类 gold 的句子 | ~6.3% |
| 平均每 claim evidence 条数 | 1.20 |
| bundle ≤ 2 条占比 | 97.6% |

→ 极度类别不平衡，**PEM 对 Supported recall 敏感**。

## 5. 本地评估集 dev300

| 集合 | Claims | 句子 | 作用 |
|------|--------|------|------|
| dev300 | 300 | 1538 | 所有 ablation 对比（seed=42） |
| train3033 | 3033 | 16009 | E8/E9/E11 微调训练 |
| traindev 全量 | 3333 | 17547 | E0 全量 baseline |

> dev300 为**自行随机划分**，非 NLPCC 官方 dev/test。
