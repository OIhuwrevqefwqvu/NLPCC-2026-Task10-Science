# NLPCC 2026 Task 10 — 实验分析报告（自动生成）

> Gold: `/root/autodl-tmp/my_projects/NLPCC-2026-Task10-Science/baseline/outputs/dev_split_300/dev.jsonl`

## 1. 全实验总表（dev300）

| ID | 方法 | Score | Macro-F1 | PEM | 句准确率 |
|----|------|------:|---------:|----:|---------:|
| E5 | Hybrid + Flat LLM | 0.493 | 0.285 | 0.700 | 0.937 |
| E6 | + CrossEncoder Rerank | 0.492 | 0.283 | 0.700 | 0.936 |
| P3 v2 | Cascade | 0.416 | 0.310 | 0.523 | 0.839 |
| P3.5 | Conditional verify | 0.421 | 0.289 | 0.553 | 0.854 |
| E5+OCR | Flat + full OCR | — | — | — | — |
| E7 | Agentic (full) | 0.129 | 0.206 | 0.053 | 0.609 |
| E7′ | Agentic (conservative) | 0.472 | 0.254 | 0.690 | 0.938 |
| E8 v1 | LoRA (no balance) | 0.438 | 0.194 | 0.683 | 0.938 |
| E8 v2a | LoRA + balance | 0.451 | 0.215 | 0.687 | 0.938 |
| E9 | DeBERTa-v3 + RAG | 0.438 | 0.194 | 0.683 | 0.938 |
| E10 | GRACE | 0.227 | 0.353 | 0.100 | 0.575 |
| E11 | Guideline Probe LoRA | 0.237 | 0.218 | 0.257 | 0.637 |

## 图表

### 全实验指标对比

![全实验指标对比](../outputs/report/figures/fig1_all_experiments_metrics.png)

### 重点系统指标对比

![重点系统指标对比](../outputs/report/figures/fig2_focus_metrics.png)

### 混淆矩阵热力图

![混淆矩阵热力图](../outputs/report/figures/fig3_confusion_heatmaps.png)

### 各类别 F1 对比

![各类别 F1 对比](../outputs/report/figures/fig4_per_class_f1.png)

### Evidence 分层句准确率

![Evidence 分层句准确率](../outputs/report/figures/fig5_evidence_strata.png)

### E10 Override 转移

![E10 Override 转移](../outputs/report/figures/fig6_e10_override.png)

## 2. 重点系统对比（E5 / E8 / E10）

| 系统 | Score | Macro-F1 | PEM | 句准确率 |
|------|------:|---------:|----:|---------:|
| E5 | 0.493 | 0.285 | 0.700 | 0.937 |
| E8 | 0.451 | 0.215 | 0.687 | 0.938 |
| E10 | 0.227 | 0.353 | 0.100 | 0.575 |

## 3. 混淆矩阵 & 各类指标

### E5 混淆矩阵

| gold \ pred | Sup         | Cau         | Ent         | Sco         | Con         |
| ----------- | ----------- | ----------- | ----------- | ----------- | ----------- |
| Sup         | 1430        | 0           | 0           | 0           | 13          |
| Cau         | 11          | 0           | 0           | 0           | 0           |
| Ent         | 16          | 0           | 0           | 0           | 0           |
| Sco         | 44          | 0           | 0           | 0           | 1           |
| Con         | 12          | 0           | 0           | 0           | 11          |

### E5 Per-class

| Label | P | R | F1 | Support | Predicted |
|-------|---:|---:|---:|---:|---:|
| Supported | 0.945 | 0.991 | 0.968 | 1443 | 1513 |
| Unsupported Causal Mechanistic | 0.000 | 0.000 | 0.000 | 11 | 0 |
| Unsupported Entity | 0.000 | 0.000 | 0.000 | 16 | 0 |
| Scope Overgeneralization | 0.000 | 0.000 | 0.000 | 45 | 0 |
| Contradiction | 0.440 | 0.478 | 0.458 | 23 | 25 |

### E8 混淆矩阵

| gold \ pred | Sup         | Cau         | Ent         | Sco         | Con         |
| ----------- | ----------- | ----------- | ----------- | ----------- | ----------- |
| Sup         | 1439        | 0           | 0           | 3           | 1           |
| Cau         | 11          | 0           | 0           | 0           | 0           |
| Ent         | 13          | 0           | 0           | 3           | 0           |
| Sco         | 42          | 0           | 0           | 3           | 1           |
| Con         | 21          | 0           | 0           | 1           | 0           |

### E8 Per-class

| Label | P | R | F1 | Support | Predicted |
|-------|---:|---:|---:|---:|---:|
| Supported | 0.943 | 0.997 | 0.969 | 1443 | 1526 |
| Unsupported Causal Mechanistic | 0.000 | 0.000 | 0.000 | 11 | 0 |
| Unsupported Entity | 0.000 | 0.000 | 0.000 | 16 | 0 |
| Scope Overgeneralization | 0.300 | 0.065 | 0.107 | 46 | 10 |
| Contradiction | 0.000 | 0.000 | 0.000 | 22 | 2 |

### E10 混淆矩阵

| gold \ pred | Sup         | Cau         | Ent         | Sco         | Con         |
| ----------- | ----------- | ----------- | ----------- | ----------- | ----------- |
| Sup         | 810         | 108         | 413         | 99          | 13          |
| Cau         | 2           | 8           | 0           | 0           | 0           |
| Ent         | 1           | 1           | 38          | 0           | 0           |
| Sco         | 3           | 0           | 8           | 17          | 0           |
| Con         | 2           | 1           | 3           | 0           | 11          |

### E10 Per-class

| Label | P | R | F1 | Support | Predicted |
|-------|---:|---:|---:|---:|---:|
| Supported | 0.990 | 0.561 | 0.716 | 1443 | 818 |
| Unsupported Causal Mechanistic | 0.068 | 0.800 | 0.125 | 10 | 118 |
| Unsupported Entity | 0.082 | 0.950 | 0.151 | 40 | 462 |
| Scope Overgeneralization | 0.147 | 0.607 | 0.236 | 28 | 116 |
| Contradiction | 0.458 | 0.647 | 0.537 | 17 | 24 |

## 负类 Recall 对比（重点系统）

| 方法 | Scope R | Entity R | Causal R | Contradiction R | Macro-F1 | PEM |
|------|--------:|---------:|---------:|----------------:|---------:|----:|
| E5 | 0.000 | 0.000 | 0.000 | 0.478 | 0.285 | 0.700 |
| E8 | 0.065 | 0.000 | 0.000 | 0.000 | 0.215 | 0.687 |
| E10 | 0.607 | 0.950 | 0.800 | 0.647 | 0.353 | 0.100 |

_解读：E5 高 PEM 来自 Supported 保守策略；E10 Macro-F1 高来自负类 Recall 上升；E8/E9 负类 Recall≈0 即类别塌缩。_

### 含 E9 塌缩对照

| 方法 | Scope R | Entity R | Causal R | Contradiction R | Macro-F1 | PEM |
|------|--------:|---------:|---------:|----------------:|---------:|----:|
| E5 | 0.000 | 0.000 | 0.000 | 0.478 | 0.285 | 0.700 |
| E8 | 0.065 | 0.000 | 0.000 | 0.000 | 0.215 | 0.687 |
| E10 | 0.607 | 0.950 | 0.800 | 0.647 | 0.353 | 0.100 |
| E9 | 0.000 | 0.000 | 0.000 | 0.000 | 0.194 | 0.683 |

_解读：E5 高 PEM 来自 Supported 保守策略；E10 Macro-F1 高来自负类 Recall 上升；E8/E9 负类 Recall≈0 即类别塌缩。_

## 6. Evidence 数量分层（句准确率）

| Evidence 条数 | E5 | E8 | E10 |
|-------------|------:|------:|------:|
| 1 | 0.936 (n=1269) | 0.937 (n=1269) | 0.583 (n=1269) |
| 2 | 0.941 (n=222) | 0.941 (n=222) | 0.550 (n=222) |
| 3+ | 0.936 (n=47) | 0.936 (n=47) | 0.468 (n=47) |

## 5. E10 Override 分析

- 决策总数: 1548
- Override 总数: 717
- Witness 拦截 (violated→insufficient): 72

**主要 flat→final 转移（override）:**

| Flat | Final | Count |
|------|-------|------:|
| Supported | Unsupported Entity | 467 |
| Supported | Unsupported Causal Mechanistic | 118 |
| Supported | Scope Overgeneralization | 114 |
| Supported | Contradiction | 9 |
| Contradiction | Supported | 6 |
| Contradiction | Scope Overgeneralization | 2 |
| Contradiction | Unsupported Entity | 1 |

## 6. 典型案例候选（供报告挑选）

### E5 正确 / E10 错误

- `track1-000001:1` gold=['Supported'] E5=Supported E10=Unsupported Entity
  > A2C We plot the learning curves of three reinforcement learning algorithms on th...
- `track1-000001:2` gold=['Supported'] E5=Supported E10=Scope Overgeneralization
  > The average reward of SAC is significantly higher than A2C with entropy regulari...
- `track1-000001:5` gold=['Supported'] E5=Supported E10=Scope Overgeneralization
  > In short, SAC is the most effective algorithm among the three, and A2C can reduc...
- `track1-000001:6` gold=['Supported'] E5=Supported E10=Unsupported Entity
  > Particularly, with a limited training time budget (e.g. training with 5000 times...
- `track1-000002:1` gold=['Supported'] E5=Supported E10=Unsupported Entity
  > Both MLE and HC achieve above $9 7.5 \%$ classification accuracy....

### E10 正确 / E5 错误

- `track1-000002:0` gold=['Scope Overgeneralization', 'Unsupported Causal Mechanistic'] E5=Supported E10=Unsupported Causal Mechanistic
  > We present the test-time classification and triplet accuracy of our models acros...
- `track1-000006:2` gold=['Contradiction', 'Unsupported Entity'] E5=Supported E10=Unsupported Entity
  > We adopt the $\mathrm { C r A M ^ { + } }$ -Multi model from Table 3 and prune i...
- `track1-000010:0` gold=['Unsupported Entity'] E5=Supported E10=Unsupported Entity
  > In Table 18, we confirm the effectiveness of our SFAT using a real-world large-s...
- `track1-000011:1` gold=['Scope Overgeneralization'] E5=Supported E10=Scope Overgeneralization
  > All tables in this paper show that the proposed loss is not largely sensitive to...
- `track1-000011:3` gold=['Supported'] E5=Contradiction E10=Supported
  > We chose 10 for $\lambda _ { \mathrm { D - C T N } }$ and 0....

_共 E5-only-right=626, E10-only-right=69_

## 7. 分析要点（模板）

1. **检索**：E6≈E5，Hybrid 检索已饱和。
2. **多阶段**：P3/P3.5 Macro-F1↑ 但 PEM↓，误伤 Supported。
3. **微调**：E8/E9 类别塌缩；E8 v2a 平衡采样略有改善。
4. **GRACE**：Macro-F1 最高，但 override 激进导致 PEM 崩溃。
5. **提交建议**：官方 Score 最优仍为 **E5（Hybrid + Flat LLM）**。
