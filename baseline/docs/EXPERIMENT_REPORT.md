# NLPCC 2026 Task 10 Track 1 — 科学声明验证实验报告

> **任务**：Scientific Claim Verification  
> **评估集**：dev300（seed=42，300 claims / 1538 句）  
> **报告日期**：2026-07-06  
> **图表目录**：`outputs/report/figures/`（由 `scripts/analyze_report.py` 生成）

---

## 1. 实验背景与目标

### 1.1 任务定义

给定 scientific claim 段落及其 **evidence bundle**（text / image_caption / table_caption），对 claim 内每个句子输出 5 类标签之一：

| 标签 | 含义 |
|------|------|
| Supported | 句子被证据支持 |
| Unsupported Entity | 实体/方法/数据集等 unsupported |
| Scope Overgeneralization | 范围过度泛化 |
| Unsupported Causal Mechanistic | 因果/机制 unsupported |
| Contradiction | 与证据矛盾 |

Gold 允许多标签；预测命中任一 gold 标签即算该句正确。

### 1.2 评估指标

| 指标 | 公式/含义 |
|------|-----------|
| **Macro-F1** | 5 类 F1 宏平均 |
| **PEM** | Paragraph Exact Match：段落内全部句子正确才算 1 |
| **Score** | `(Macro-F1 + PEM) / 2`（官方排名综合分） |
| 句准确率 | 单句正确比例（调试辅助，非官方主指标） |

### 1.3 实验目标

1. 建立可复现的 **Hybrid RAG + LLM** 强基线（E5）  
2. 通过漏斗式 ablation 定位瓶颈（检索 / 重排 / 多阶段推理 / 多模态 / 本地微调）  
3. 探索三类验证路线：**API 按需验证、QLoRA 微调、判别式 Encoder**  
4. 基于 E7 失败机理提出 **GRACE** 可审计验证框架  
5. 确定 test 提交配置

---

## 2. 实验设计思路

采用 **「强基线 → 逐层 ablation → 机制对照」** 策略，避免一次性堆叠不可解释的方法：

```
E0（BM25 + record）
  → P1 Hybrid Retrieval
  → P2 Cross-Encoder Rerank
  → P3 Cascade / P3.5 Conditional
  → P4 多模态（OCR）
  → E7/E8/E9 三范式对照
  → E10 GRACE（核心 Method）
```

**设计原则**：

- 所有 dev300 实验统一 seed=42 划分，保证可比性  
- 复杂 verify 必须记录决策日志（`*_decisions.jsonl`）  
- Score 低但 Macro-F1 高的系统需单独分析 PEM 失败模式  
- 负类样本稀少（Causal/Contradiction 各 ~20 句），Macro-F1 方差大

---

## 3. 系统架构与模块

### 3.1 总体流程

```
官方 JSONL
  → 证据展平（+ 可选 OCR 融合）
  → Hybrid 检索（BM25 + BGE + SPECTER → RRF，top-5）
  → [可选] Cross-Encoder Rerank
  → 分类器（Flat / Cascade / Conditional / Agentic / GRACE / LoRA / Encoder）
  → predictions.jsonl
  → offline_eval（Macro-F1 + PEM + Score）
```

### 3.2 核心模块

| 层次 | 模块 | 路径 |
|------|------|------|
| 数据 | 加载、展平、dev 划分 | `data_loader.py`, `evidence_builder.py`, `split_dev.py` |
| 多模态 | OCR 离线缓存、Caption 融合 | `src/vision/`, `--ocr` |
| 检索 | BM25 / Hybrid / Dense | `src/retrieval/` |
| 重排 | Cross-Encoder | `src/rerank/` |
| 分类 | Flat / Cascade / Conditional / Agentic / GRACE | `src/prompt.py`, `src/agents/`, `src/grace/` |
| 本地模型 | QLoRA / DeBERTa | `finetune/`, `encoder/` |
| 评测 | 官方指标 + 报告分析 | `offline_eval/`, `analyze_report.py` |

### 3.3 实验编号对照

| ID | 方法简述 | 论文角色 |
|----|----------|----------|
| E5 | Hybrid + Flat LLM | **主基线 / 拟提交** |
| E6 | E5 + Rerank | Ablation |
| P3 v2 | Cascade 多阶段 | Ablation |
| P3.5 | Conditional verify | Ablation |
| E5+OCR | Flat + 全量 OCR | 多模态 Ablation |
| E7 / E7′ | Agentic Full / Conservative | 主实验（negative / 保守对照） |
| E8 v1 / v2a | LoRA SFT / + balance | 本地生成式对照 |
| E9 | DeBERTa-v3 + Hybrid 证据 | 本地判别式对照 |
| E10 | GRACE | **核心 Method** |

---

## 4. 实验环境与数据

| 项目 | 配置 |
|------|------|
| 全量数据 | `traindev-track-1.jsonl`，3333 claims |
| 本地 Dev | `dev_split_300/dev.jsonl`，300 claims，1538 句 |
| 本地 Train | `train_split_300/train.jsonl`，3033 claims（E8/E9 训练） |
| LLM | DeepSeek API（`.env` 配置） |
| LoRA | Qwen2.5-3B-Instruct，4-bit QLoRA |
| Encoder | DeBERTa-v3-base，fp32 + sqrt 类权重 |
| OCR | Tesseract 4.1.1，dev300 350 图全缓存 |

**Dev300 代表性**：标签比例、证据结构与全量 traindev 偏差 ±21% 以内，适合相对比较；不宜外推绝对 Score 至 test。

---

## 5. 主实验结果

### 5.1 全实验总表（dev300）

| ID | 方法 | Score | Macro-F1 | PEM | 句准确率 |
|----|------|------:|---------:|----:|---------:|
| **E5** | **Hybrid + Flat LLM** | **0.493** | 0.285 | **0.700** | **0.937** |
| E6 | + CrossEncoder Rerank | 0.492 | 0.283 | 0.700 | 0.936 |
| P3 v2 | Cascade | 0.416 | 0.310 | 0.523 | 0.839 |
| P3.5 | Conditional verify | 0.421 | 0.289 | 0.553 | 0.854 |
| E5+OCR | Flat + full OCR | 0.465 | 0.263 | 0.667 | 0.930 |
| E7 | Agentic (full) | 0.129 | 0.206 | 0.053 | 0.609 |
| E7′ | Agentic (conservative) | 0.472 | 0.254 | 0.690 | 0.938 |
| E8 v1 | LoRA (no balance) | 0.438 | 0.194 | 0.683 | 0.938 |
| E8 v2a | LoRA + balance | 0.451 | 0.215 | 0.687 | 0.938 |
| E9 | DeBERTa-v3 + RAG | 0.438 | 0.194 | 0.683 | 0.938 |
| E10 | GRACE | 0.227 | **0.353** | 0.100 | 0.575 |

![全实验指标对比](../outputs/report/figures/fig1_all_experiments_metrics.png)

### 5.2 重点系统对比（E5 / E8 / E10）

| 系统 | Score | Macro-F1 | PEM | 句准确率 |
|------|------:|---------:|----:|---------:|
| E5 | **0.493** | 0.285 | **0.700** | 0.937 |
| E8 v2a | 0.451 | 0.215 | 0.687 | 0.938 |
| E10 | 0.227 | **0.353** | 0.100 | 0.575 |

![重点系统指标对比](../outputs/report/figures/fig2_focus_metrics.png)

---

## 6. 分实验分析与讨论

### 6.1 检索与重排（E5 vs E6）

- E6 在 E5 基础上增加 Cross-Encoder Rerank  
- Score：0.492 vs 0.493，Δ ≈ 0  
- **结论**：Hybrid 检索已饱和，重排不是主瓶颈  

### 6.2 多阶段推理（P3 / P3.5）

| 系统 | Macro-F1 | PEM | 现象 |
|------|----------|-----|------|
| E5 | 0.285 | 0.700 | 基线 |
| P3 v2 | **0.310** | 0.523 | 负类 recall↑，Supported 误杀↑ |
| P3.5 | 0.289 | 0.553 | rerank 置信度 ≠ 证据充分性 |

- **结论**：复杂多阶段推理可提升 Macro-F1，但 PEM 显著下降；不适合作为提交配置  

### 6.3 多模态 OCR（E5+OCR）

- 方法：Tesseract 离线 OCR + caption 全量拼接  
- Score **0.465**（↓0.028 vs E5）  
- **结论**：legacy OCR 引入噪声；caption 仍是主信息源，需转向选择性 OCR 或 VLM  

### 6.4 Agentic 按需验证（E7）

| 模式 | Score | flat 句准确率 | override 净效用 |
|------|-------|---------------|-----------------|
| E7 Full | 0.129 | 93.6% | **−503** |
| E7′ Conservative | 0.472 | ≈ E5 | 接近基线 |

**E7 Full 失败机理**：

- 605 次 override：534 改错 / 31 改对  
- 主误触发：Supported→Entity（301）、Supported→Contradiction（272）  
- decompose 路径触发 642 句（41.7%），关键词过宽  

**结论**：开放式 decompose verify 在无 ground 约束下不可信；Conservative 模式可保留为安全对照  

### 6.5 本地微调（E8 / E9）

| 系统 | Score | Macro-F1 | 负类表现 |
|------|-------|----------|----------|
| E8 v1 | 0.438 | 0.194 | 几乎全 Supported |
| E8 v2a | 0.451 | 0.215 | Scope F1 略升（0.107） |
| E9 | 0.438 | 0.194 | 同 E8 v1 塌缩 |

- 句准确率 ~93.8% 高，因 gold 中 90%+ 为 Supported  
- E8 v2a 类别平衡略改善 Macro-F1，Score 仍低于 E5  
- **结论**：极度不平衡 + 单标签训练导致塌缩；生成式与判别式均存在共性问题  

### 6.6 GRACE 核心 Method（E10）

**方法**：H₀(Supported) 默认假设 + Guideline Router（≤2 probes）+ Witnessed Checklist + 非对称融合（无 witness 不覆盖 flat prior）

**结果**：

- Macro-F1 **0.353**（全实验最高）  
- PEM **0.100**（全实验最低）  
- Score **0.227**

**决策分析**（1548 句决策日志）：

| 指标 | 数值 |
|------|------|
| probe_override 占比 | 45.7% |
| override 总数 | 717 |
| witness 拦截（violated→insufficient） | 72 |
| flat 正确 → final 错误 | 631 |
| flat 错误 → final 正确 | 71 |
| net vs E5 | **−561** |

**主要 flat→final 转移**：Supported→Entity（467）、Supported→Causal（118）、Supported→Scope（114）

![E10 Override 转移](../outputs/report/figures/fig6_e10_override.png)

**机理解读**：

- GRACE 成功激活负类 probe，Macro-F1 显著提升  
- 但 probe 触发过宽 + witness 校验仍放行过多 FP override  
- 大量 Supported 被误杀 → PEM 崩溃（段落内一句错则整段 0）  
- Witness gate 拦截 72 次，尚不足以抑制 E7 式误 override  

**结论**：GRACE 机制方向正确（可审计 falsification），但 Router 阈值与 fusion 规则需迭代；当前 **不宜替代 E5 提交**  

---

## 7. 混淆矩阵与类别分析

### 7.1 E5 Per-class F1

| Label | P | R | F1 |
|-------|---:|---:|---:|
| Supported | 0.945 | 0.991 | **0.968** |
| Contradiction | 0.440 | 0.478 | 0.458 |
| Entity / Scope / Causal | 0 | 0 | 0 |

- E5 **几乎不预测负类**（除 Contradiction 少量），靠高 Supported recall 获得高 PEM  

### 7.2 E10 Per-class F1

| Label | P | R | F1 |
|-------|---:|---:|---:|
| Supported | 0.990 | 0.561 | 0.716 |
| Contradiction | 0.458 | 0.647 | 0.537 |
| Entity | 0.082 | 0.950 | 0.151 |
| Scope | 0.147 | 0.607 | 0.236 |
| Causal | 0.068 | 0.800 | 0.125 |

- 负类 recall 高但 precision 极低 → FP override 主导  

![混淆矩阵热力图](../outputs/report/figures/fig3_confusion_heatmaps.png)

![各类别 F1 对比](../outputs/report/figures/fig4_per_class_f1.png)

### 7.3 Evidence 数量分层

| Evidence 条数 | E5 句准确率 | E10 句准确率 |
|-------------|------------|-------------|
| 1（n=1269） | 0.936 | 0.583 |
| 2（n=222） | 0.941 | 0.550 |
| 3+（n=47） | 0.936 | 0.468 |

![Evidence 分层句准确率](../outputs/report/figures/fig5_evidence_strata.png)

- E5 在不同 evidence 规模下稳定；E10 全面下降，与 override 策略相关  

---

## 8. 实验结论

### 8.1 主要发现

1. **E5（Hybrid + Flat LLM）为当前最优提交配置**（Score 0.493，PEM 0.700）  
2. **检索/重排已饱和**（E6 ≈ E5）  
3. **复杂 verify 需可审计约束**（E7 无 witness 失败；GRACE 有 witness 但 PEM 仍崩）  
4. **Macro-F1 与 PEM 存在显著 trade-off**（P3/E10 Macro-F1↑ PEM↓↓）  
5. **本地微调可部署但负类弱**（E8/E9 Macro-F1 ~0.19–0.22）  
6. **全量 OCR 无效**（E5+OCR 0.465）；多模态需 VLM 或选择性策略  

### 8.2 提交建议

| 优先级 | 配置 | 理由 |
|--------|------|------|
| **首选** | E5 Hybrid + Flat | Score / PEM 双优 |
| 备选 | E7′ Conservative | Score 0.472，接近 E5 |
| 不推荐 | E7 Full / E10 当前版 | PEM 极低 |

### 8.3 后续工作

1. GRACE：收紧 Router 触发 + 提高 witness 门槛 + E10−W ablation  
2. 多模态：P4.2 VLM Image Verifier 替代 Tesseract  
3. E8 v3：Hybrid top-5 对齐训练  
4. testp1 提交与 dev 结论交叉验证  

---

## 9. 分工说明

| 成员 | 负责模块 |
|------|----------|
| **王紫烜** | 数据解析、dev 划分、离线评测、OCR 多模态证据、LoRA 数据导出、决策分析、实验归档 |
| **高雨平** | Hybrid RAG、Cascade/Conditional/Agentic/GRACE 方法实现、LoRA/Encoder 训练、实验设计与论文 Method |

---

## 10. 附录

| 资源 | 路径 |
|------|------|
| 实验总表 | `docs/PAPER_EXPERIMENTS.md` |
| 自动分析报告 | `docs/REPORT_ANALYSIS.md` |
| E7 分析 | `docs/E7_AGENTIC_ANALYSIS.md` |
| E10 分析 | `docs/E10_GRACE_ANALYSIS.md` |
| 汇总 JSON | `outputs/report/analysis_summary.json` |
| 复现命令 | `run.py`, `scripts/run_e10.sh`, `scripts/run_e8_lora_eval.sh` |

---

*报告生成依据：`scripts/analyze_report.py` + `offline_eval/evaluate.py` · dev300 seed=42*
