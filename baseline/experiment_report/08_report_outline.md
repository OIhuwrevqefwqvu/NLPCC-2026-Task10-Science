# 08 — 实验报告章节大纲（扩写模板）

> 将下列大纲扩写为正式报告，数字与图表从 [06_results_comparison.md](06_results_comparison.md) 和 [figures/](figures/) 引用。

---

## 摘要（200–300 字）

- 任务：NLPCC 2026 Task 10 Track 1 科学声明验证
- 方法：Hybrid RAG + 多种分类策略；提出 GRACE 非对称 falsification 框架
- 结果：E5 Score 0.493（dev300 最优）；揭示 PEM–Macro-F1 trade-off 与 ungrounded override 失败机理
- 结论：提交 E5；GRACE 方向正确待迭代

---

## 第 1 章 引言

### 1.1 研究背景
- 科学声明需 evidence-grounded 验证
- Track 1 五类标签 + 极度不平衡

### 1.2 研究问题
- 如何在高 PEM 要求下识别稀有负类？
- 对称五分类 vs 非对称 falsification 哪个更合适？

### 1.3 贡献
1. 可复现 Hybrid RAG 强基线（E5）
2. 系统 ablation 定位瓶颈（检索饱和、verify 风险）
3. GRACE：guideline-routed checklist + witness gate

---

## 第 2 章 相关工作（可选）

- 科学声明验证
- RAG for fact-checking
- 多阶段 / Agentic 验证

---

## 第 3 章 任务与数据

> 素材：[01_task_and_metrics.md](01_task_and_metrics.md)、[02_data_processing.md](02_data_processing.md)

### 3.1 任务定义与标签
### 3.2 数据格式与规模
### 3.3 dev300 划分与代表性
### 3.4 评估指标

---

## 第 4 章 方法

> 素材：[04_models_and_methods.md](04_models_and_methods.md)

### 4.1 总体架构（流程图）
### 4.2 Hybrid 检索（RAG Retrieve）
### 4.3 Flat LLM 基线（E5）
### 4.4 GRACE 非对称验证（E10）
### 4.5 本地微调路线（E8/E9/E11）

---

## 第 5 章 实验设置

> 素材：[05_experiment_procedures.md](05_experiment_procedures.md)

### 5.1 模型与超参数表
### 5.2 实验编号与变量控制
### 5.3 实现环境与复现

---

## 第 6 章 实验结果

> 素材：[06_results_comparison.md](06_results_comparison.md)

### 6.1 主结果表（Table 1）
- 插入 fig1

### 6.2 与 E5 差值分析（Table 2）

### 6.3 重点系统对比（E5 / E8 / E10）
- 插入 fig2、fig3、fig4

---

## 第 7 章 Ablation 研究

### 7.1 检索与重排（E5 vs E6）
### 7.2 多阶段推理（P3 / P3.5）
### 7.3 多模态 OCR（E5+OCR）
### 7.4 Agentic（E7 vs E7′）
### 7.5 微调范式（E8 / E9 / E11）

---

## 第 8 章 机理分析

> 素材：[07_analysis_summary.md](07_analysis_summary.md)

### 8.1 E7 override 失败分析
### 8.2 E10 GRACE 决策日志
- 插入 fig6

### 8.3 Evidence 分层（fig5）
### 8.4 Case Study（2–3 例，可选）

---

## 第 9 章 讨论

### 9.1 PEM–Macro-F1 Trade-off
### 9.2 为何检索升级收益有限
### 9.3 GRACE 改进方向
### 9.4 局限与威胁有效性

---

## 第 10 章 结论

### 10.1 主要结论
### 10.2 提交方案（E5）
### 10.3 未来工作

---

## 附录

### A. 代码模块索引 → [03_code_architecture.md](03_code_architecture.md)
### B. 复现命令 → [05_experiment_procedures.md](05_experiment_procedures.md)
### C. 完整结果 CSV → [assets/results_dev300.csv](assets/results_dev300.csv)

---

## 图表清单

| 编号 | 内容 | 文件 |
|------|------|------|
| 图 1 | 全实验指标 | fig1_all_experiments_metrics.png |
| 图 2 | 重点系统 | fig2_focus_metrics.png |
| 图 3 | 混淆矩阵 | fig3_confusion_heatmaps.png |
| 图 4 | Per-class F1 | fig4_per_class_f1.png |
| 图 5 | Evidence 分层 | fig5_evidence_strata.png |
| 图 6 | E10 override | fig6_e10_override.png |
| 表 1 | 主结果 | 06_results_comparison.md §1 |
| 表 2 | Δ vs E5 | 06_results_comparison.md §2 |
