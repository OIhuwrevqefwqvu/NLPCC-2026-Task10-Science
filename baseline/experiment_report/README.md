# NLPCC 2026 Task 10 Track 1 — 实验报告资料包

> **用途**：撰写实验报告的一站式参考目录  
> **项目路径**：`baseline/`  
> **评估集**：dev300（seed=42，300 claims / 1538 sentences）  
> **更新**：运行 `python scripts/build_experiment_report_pack.py` 可刷新结果表与图表副本

---

## 文档索引

| 文件 | 内容 |
|------|------|
| [01_task_and_metrics.md](01_task_and_metrics.md) | 任务定义、5 类标签、评估指标 |
| [02_data_processing.md](02_data_processing.md) | 数据格式、划分、证据展平、RAG 数据流 |
| [03_code_architecture.md](03_code_architecture.md) | 主要代码模块与目录结构 |
| [04_models_and_methods.md](04_models_and_methods.md) | 模型清单、E5/GRACE/LoRA/Encoder 方法 |
| [05_experiment_procedures.md](05_experiment_procedures.md) | 各实验运行命令与流水线 |
| [06_results_comparison.md](06_results_comparison.md) | **实验结果总表与对比**（自动生成） |
| [07_analysis_summary.md](07_analysis_summary.md) | 机理分析、结论、报告写作要点 |
| [08_report_outline.md](08_report_outline.md) | 实验报告章节大纲（可直接扩写） |
| [09_report_narrative.md](09_report_narrative.md) | **改进版叙事框架 + 每节开头模板（推荐主稿）** |
| [10_flowchart_guide.md](10_flowchart_guide.md) | **整体流程图绘制指南（Mermaid + ASCII + 配色）** |

## 主要代码

核心源码已导出至同级目录 **[../main_code/](../main_code/README.md)**（`run.py`、`src/`、`finetune/`、`encoder/`、`scripts/`）。

```bash
python scripts/build_main_code_pack.py   # 从 baseline 重新同步代码快照
```

## 图表与数据

| 资源 | 路径 |
|------|------|
| 对比图 fig1–fig6 | [figures/](figures/) |
| CSV 结果表 | [assets/results_dev300.csv](assets/results_dev300.csv) |
| 分析 JSON | [assets/analysis_summary.json](assets/analysis_summary.json) |

## 当前结论（一句话）

**E5（Hybrid RAG + Flat LLM）** 为 dev300 最优配置（Score **0.493**），拟作为比赛提交基线；E10 GRACE Macro-F1 最高但 PEM 极低；E7/E11 等为机制 ablation。

## 复现主基线 E5

```bash
cd baseline
export HF_ENDPOINT=https://hf-mirror.com

python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_hybrid.jsonl \
  --retrieval hybrid \
  --mode sentence \
  --resume

python ../offline_eval/evaluate.py \
  --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_hybrid.jsonl \
  --match line
```

## 刷新本资料包

```bash
cd baseline
python scripts/analyze_report.py          # 重算分析 + 更新 outputs/report/figures
python scripts/build_experiment_report_pack.py   # 同步到 experiment_report/
```

---

*维护：`baseline/scripts/build_experiment_report_pack.py`*
