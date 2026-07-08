# 07 — 分析总结与报告要点

## 1. 核心发现（可直接写入报告结论）

### 发现 1：Hybrid RAG 是最大有效增益

- E0（BM25+record，全量）Score 0.376 → E5（Hybrid+sentence，dev300）Score **0.493**
- E6 加 Rerank：ΔScore ≈ **0** → **瓶颈不在 retriever 代际，而在证据内容与分类机制**

### 发现 2：PEM 与 Macro-F1 存在显著 Trade-off

| 系统 | Score | Macro-F1 | PEM | 策略 |
|------|------:|---------:|----:|------|
| E5 | **0.493** | 0.285 | **0.700** | 高 Supported recall |
| P3 v2 | 0.416 | **0.310** | 0.523 | 多阶段负类识别 |
| E10 | 0.227 | **0.353** | 0.100 | GRACE 大量 override |
| E7 | 0.129 | 0.206 | 0.053 | 无约束 verify |

官方 Score = (Macro-F1 + PEM)/2；数据 90% Supported → **PEM 权重实际更大**。

### 发现 3：无 Witness 的 Verify 不可靠

| 系统 | override | 改错 | 改对 | net |
|------|---------|------|------|-----|
| E7 full | 605 | 534 | 31 | **−503** |
| E10 GRACE | 717 | 631 | 71 | **−561** |

E10 虽有 witness gate（拦截 72 次），仍不足以抑制 FP override。

### 发现 4：本地微调易塌缩为 Supported

- E8 v1/v2a、E9：Macro-F1 0.19–0.22，几乎只预测 Supported
- E11 probe LoRA：Score 0.237，尚未解决 PEM 问题
- 原因：5-way 单标签 + 极度不平衡

### 发现 5：全量 OCR 无效

- E5+OCR：0.465（↓0.028）→ caption 为主信息源，盲目拼接 OCR 引入噪声

---

## 2. E5 Per-class 表现（dev300）

| 标签 | P | R | F1 |
|------|--:|--:|--:|
| Supported | 0.945 | 0.991 | **0.968** |
| Contradiction | 0.440 | 0.478 | 0.458 |
| Entity / Scope / Causal | ≈0 | ≈0 | ≈0 |

→ E5 靠 **Supported 高 recall** 获得高 PEM，牺牲稀有负类。

---

## 3. E10 GRACE 决策统计

| 指标 | 数值 |
|------|------|
| probe_override 占比 | 45.7% |
| flat 正确 → final 错误 | 631 |
| flat 错误 → final 正确 | 71 |
| 主要转移 | Supported→Entity (467) |

→ GRACE **方向正确**（Macro-F1 最高），但 Router/融合规则需收紧。

---

## 4. 提交建议

| 优先级 | 配置 | Score | 理由 |
|--------|------|------:|------|
| **首选** | E5 Hybrid + Flat | 0.493 | Score/PEM 双优 |
| 备选 | E7′ conservative | 0.472 | 接近 E5 |
| 不推荐 | E7 full / E10 当前版 | 0.13 / 0.23 | PEM 极低 |

---

## 5. 局限（报告 Discussion 必写）

1. dev300 为本地随机划分，非官方 test
2. Causal/Contradiction 各 ~20 句，单类 F1 波动大
3. E0 与 dev300 模式不同，不可比绝对 Score
4. E10′ / E10−W ablation 未完成（API 中断）
5. testp1 尚未提交验证

---

## 6. 后续工作（Future Work）

1. **testp1**：E5 配置正式提交
2. **E5 + E11 ensemble**：probe 仅 override E5=Supported 且 violated
3. **E10 conservative** / **E10−W** 续跑完 ablation
4. **选择性 OCR**（caption 过短才拼接）
5. **E8 v3**：LoRA + Hybrid top-5 对齐训练

---

## 7. 报告写作 Checklist

- [ ] 明确写「使用了 RAG」（Retrieve→Augment→Generate）
- [ ] 主表含 E0–E11，标注 E0 不可与 dev300 比绝对分
- [ ] 放 fig1 全实验对比 + fig3/4 混淆矩阵
- [ ] E7/E10 写 override 机理数字
- [ ] Discussion 写 PEM–Macro-F1 trade-off
- [ ] 结论：提交 E5；GRACE/E11 为方法探索

---

## 8. 延伸阅读（详细设计文档）

| 文档 | 路径 |
|------|------|
| 完整实验报告草稿 | `docs/EXPERIMENT_REPORT.md` |
| 论文实验总表 | `docs/PAPER_EXPERIMENTS.md` |
| 数据处理 | `docs/DATA_PIPELINE.md` |
| E7 分析 | `docs/E7_AGENTIC_ANALYSIS.md` |
| E10 分析 | `docs/E10_GRACE_ANALYSIS.md` |
| 自动分析报告 | `docs/REPORT_ANALYSIS.md` |
