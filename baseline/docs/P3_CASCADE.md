# P3：Cascade 两阶段判定 + Reflection

> NLPCC 2026 Task 10 Track 1 — 阶段 3 完整实现说明  
> 更新时间：2026-07-04

---

## 0. P3 做了什么（一句话）

在 P1（Hybrid 检索）+ P2（Cross-Encoder 精排）之后，**把 LLM 从「一次输出 5 类标签」改成「先判 Supported，再顺序判定负类」的 Cascade 流程**，并可选 Reflection 二次校准。

---

## 1. 为什么要做 P3

| 问题（P0–P2） | P3 的应对 |
|---------------|-----------|
| 一次 5 分类严重偏向 `Supported` | Stage 1 单独做 Supported 二分类 |
| Scope / Causal / Entity F1 ≈ 0 | 负类拆成 3 步顺序 YES/NO 判定 |
| P2 Rerank 对 Score 几乎无提升（Δ=−0.001） | 确认瓶颈在**分类器**，转向改推理架构 |
| PEM 低（段落一句错即全错） | Reflection 可选复核（待验证） |

---

## 2. P3 相对 P2 改了什么、没改什么

### 2.1 保留（不变）

- P1 Hybrid 检索：BM25 + BGE-small + SPECTER → RRF → top-30
- P2 Cross-Encoder 精排：ms-marco-MiniLM → top-5 证据
- 逐句（sentence）处理模式
- 输出格式：`{id, labels}` 官方 5 类
- DeepSeek `deepseek-v4-pro` API

### 2.2 新增 / 替换

| 模块 | P2 及之前 | P3 |
|------|-----------|-----|
| 分类方式 | `--classifier flat`，一次 5 类 prompt | `--classifier cascade`，多步 YES/NO |
| Prompt | `prompt.py` 5 类 JSON/单标签 | `prompt_cascade.py` Stage1 + 负类 + Reflection |
| 核心类 | `LLMClassifier.classify_sentence()` | `CascadeVerifier.classify()` |
| LLM 接口 | 仅 classify | 新增 `LLMClassifier.chat()` 通用短回复 |
| 统计 | RoutingStats（P2 可选） | `CascadeStats`（stage1/negative/reflect 计数） |

---

## 3. 完整流水线

```
输入 JSONL（claim + evidence_bundle + sentence_label）
        │
        ▼
┌─────────────────────────────────────────┐
│ 数据加载 data_loader.py                  │
│ 证据展平 evidence_builder.py             │
└─────────────────────────────────────────┘
        │
        ▼  对每个 claim 的每个句子 ─────────────
┌─────────────────────────────────────────┐
│ P1 Hybrid Retrieval                      │
│   BM25 + BGE + SPECTER → RRF → top-30   │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ P2 Cross-Encoder Rerank                  │
│   (sentence, caption) 打分 → top-5       │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ P3 Stage 1：Supported?                   │
│   LLM 输出 YES / NO                      │
│   YES → 标签 = Supported，结束           │
└─────────────────────────────────────────┘
        │ NO
        ▼
┌─────────────────────────────────────────┐
│ P3 负类 Cascade（顺序判定，遇 YES 即停） │
│   ① Scope Overgeneralization?           │
│   ② Unsupported Entity?                 │
│   ③ Unsupported Causal Mechanistic?     │
│   ④ 全部为 NO → Contradiction           │
└─────────────────────────────────────────┘
        │
        ▼  [可选 --reflection]
┌─────────────────────────────────────────┐
│ P3 Reflection                            │
│   给定初判标签 + 证据，输出最终 5 类之一  │
└─────────────────────────────────────────┘
        │
        ▼
写入 predictions.jsonl
```

---

## 4. Cascade 判定逻辑（核心设计）

### 4.1 Stage 1：Supported 二分类（v2）

**System Prompt**（`SYSTEM_STAGE1`）：

```
Answer YES if the sentence is largely supported by the evidence, even if minor details differ.
Answer NO only when the sentence clearly adds unsupported claims or conflicts with the evidence.
```

**User Prompt**（`stage1_supported_prompt`）：

```
Question: Is the sentence largely supported by the evidence above (no clear unsupported or conflicting claims)?
```

- `YES` → 直接输出 `Supported`（歧义响应默认 YES）
- `NO` → 进入负类 cascade；若全部 NO → flat 5-class fallback

### 4.2 负类 Cascade（顺序 Judge，v2 调整）

按以下**固定顺序**逐步提问，第一个 `YES` 即为最终标签；**全部为 NO 时回退 flat 5-class**（不再默认 Contradiction）：

| 顺序 | 标签 | 判定问题（摘要） |
|------|------|------------------|
| ① | **Contradiction** | 是否与证据直接矛盾？（v2 提前） |
| ② | Scope Overgeneralization | 是否明显超出证据范围？ |
| ③ | Unsupported Entity | 是否提及证据中不存在的实体？ |
| ④ | Unsupported Causal Mechanistic | 是否引入证据未建立的因果/机制？ |
| ⑤ | flat 5-class fallback | 以上皆非 → E5 同款一次 5 分类 |

**v2 修复（2026-07-04）**：

- Stage1：`fully` → `largely supported`；歧义默认 **YES**
- 负类问题加 `clearly`；歧义默认 **NO**
- Contradiction 判定提前；去掉「兜底 Contradiction」

### 4.3 Reflection（可选，`--reflection`）

在 Cascade 初判后追加一轮：

```
Initial label: {label}
Carefully re-check. Does the evidence truly justify this label?
Output ONLY the final label name.
```

- 每句额外 **1 次** LLM 调用
- 默认**关闭**（经费考虑）
- 适用于纠正 Stage1 误判或负类混淆

### 4.4 YES/NO 解析

`agents/parse_yesno.py`：

- 识别 `YES` / `NO` 前缀
- 含 `NOT SUPPORT` → NO
- **歧义时默认 NO** → 进入负类 cascade（保守策略）

---

## 5. 代码实现清单

### 5.1 新增文件

| 文件 | 职责 |
|------|------|
| `src/prompt_cascade.py` | Stage1 / 负类 / Reflection 全部 prompt 模板 |
| `src/agents/cascade.py` | `CascadeVerifier` 主逻辑 + `CascadeStats` |
| `src/agents/parse_yesno.py` | YES/NO 响应解析 |
| `src/agents/__init__.py` | 导出 CascadeVerifier |
| `scripts/run_dev300_p3.sh` | dev300 上跑 Cascade + Reflection 对比 |

### 5.2 修改文件

| 文件 | 改动 |
|------|------|
| `src/llm.py` | 新增 `chat(system, user, max_tokens)`；YES/NO 用 max_tokens=8 |
| `src/infer.py` | `InferConfig.classifier` / `use_reflection`；集成 CascadeVerifier |
| `run.py` | CLI：`--classifier cascade`、`--reflection` |

### 5.3 关键类接口

```python
# src/agents/cascade.py
class CascadeVerifier:
    def classify(claim_text, sentence, evidence) -> str  # 返回官方 5 类之一

@dataclass
class CascadeStats:
    stage1_calls: int      # Stage1 调用次数
    negative_calls: int    # 负类 cascade 调用次数
    reflection_calls: int  # Reflection 调用次数
    supported_early: int   # Stage1 直接 Supported 的句子数
```

---

## 6. 使用方法

### 6.1 推荐命令（P1+P2+P3）

```bash
cd ~/autodl-tmp/my_projects/NLPCC-2026-Task10-Science/baseline
export HF_ENDPOINT=https://hf-mirror.com

python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_cascade.jsonl \
  --retrieval hybrid \
  --rerank \
  --classifier cascade \
  --mode sentence \
  --resume
```

### 6.2 带 Reflection

```bash
python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_cascade_reflect.jsonl \
  --retrieval hybrid --rerank \
  --classifier cascade --reflection
```

### 6.3 评估

```bash
python ../offline_eval/evaluate.py --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_cascade.jsonl \
  --match line
```

### 6.4 CLI 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--classifier flat` | ✓（默认） | P2 及之前的一次 5 分类 |
| `--classifier cascade` | | **启用 P3** |
| `--reflection` | off | P3 反思复核 |
| `--rerank` | off | 建议与 cascade 同开（P2） |
| `--retrieval hybrid` | hybrid | P1 |
| `--resume` | off | 断点续跑（推荐长任务） |

### 6.5 查看运行日志

```bash
# 必须在 baseline 目录下，或使用绝对路径
cd ~/autodl-tmp/my_projects/NLPCC-2026-Task10-Science/baseline
tail -f outputs/dev300_cascade_run.log
```

---

## 7. API 成本与调用统计

### 7.1 每句 LLM 调用次数

| 路径 | 调用次数 |
|------|----------|
| Flat 5-class | **1 次/句** |
| Cascade，Stage1=YES | **1 次/句** |
| Cascade，Stage1=NO，第 1 负类命中 | **2 次/句** |
| Cascade，Stage1=NO，走满 3 负类步 | **4 次/句**（1+3） |
| + Reflection | 上述 + **1 次** |

### 7.2 Smoke Test 实测（10 条 dev，43 句）

```
stage1_calls=43, negative_calls=28, reflect=0
supported_early=29  （67% 句子 Stage1 直接 Supported）
total_llm=71
平均 ≈ 1.65 次/句
```

相对 flat（43 次），Cascade 约 **1.65× API**，低于最坏情况（4×/句）。

---

## 8. 实验结果

### 8.1 Smoke Test：10 条 dev

| 配置 | Score | Macro-F1 | PEM | 句子准确率 |
|------|-------|----------|-----|------------|
| E5 Hybrid flat（300 dev 参考） | 0.493 | 0.285 | 0.700 | 0.937 |
| **P3 Cascade（10 条）** | 0.272 | 0.245 | 0.300 | 0.698 |

**10 条各类 F1（Cascade）**：

| 标签 | F1 | 说明 |
|------|-----|------|
| Supported | 0.824 | Recall 0.72（比 flat 更少 FP 全猜 Supported） |
| Unsupported Entity | **0.400** | flat 在 dev 上为 0，Cascade 开始检出 |
| Scope Overgeneralization | 0.000 | 有预测（3 条）但未命中 gold |
| Contradiction | 0.000 | 有预测（2 条） |
| Unsupported Causal | 0.000 | — |

**解读**：10 条样本过小，句子准确率低于 flat，但 **负类开始有预测**，符合 P3 设计目标。

### 8.2 Dev 300 全量（✅ 2026-07-04 完成）

| 系统 | Score | Macro-F1 | PEM | 句子准确率 |
|------|-------|----------|-----|------------|
| E5 Hybrid flat | **0.493** | 0.285 | **0.700** | **0.937** |
| E6 Hybrid + Rerank | 0.492 | 0.283 | 0.700 | 0.936 |
| P3 v1 Cascade | 0.289 | 0.255 | 0.323 | 0.711 |
| **P3 v2 Cascade** | **0.416** | **0.310** | 0.523 | 0.839 |
| P3 v2 + Reflection | — | — | — | ⏸ 未跑 |

**Δ（v2 − v1）**：Score **+0.127**，Macro-F1 **+0.054**，PEM **+0.200**。  
**Δ（v2 − E5）**：Score −0.077，Macro-F1 **+0.024**，PEM −0.177。

**结论**：v2 四项改动有效，负类全面激活；Macro-F1 已超 E5，但 PEM 不足，**Score 仍低于 E5**。详见 `docs/P3_CASCADE_V2_RESULTS.md`。

**Cascade v2 调用统计（1538 句）**：

```
stage1=1538, negative=994, flat_fallback=105, reflect=0
supported_early=1208  （78.5%）
total_llm=2637        （平均 1.71 次/句）
```

**输出文件**：

| 文件 | 说明 |
|------|------|
| `outputs/dev300_cascade_v2.jsonl` | v2 预测（300 条） |
| `outputs/dev300_cascade_v2_eval.txt` | 评估摘要 |
| `outputs/dev300_cascade_v2_eval_result.json` | 完整 per-label 报告 |
| `outputs/dev300_cascade.jsonl` | v1 对照 |

### 8.2.1 各类 F1 对比（Dev 300）

| 标签 | Support | E5 F1 | P3 v1 F1 | **P3 v2 F1** |
|------|---------|-------|----------|--------------|
| Supported | 1443 | 0.968 | 0.834 | **0.917** |
| Contradiction | 19 | 0.458 | 0.036 | **0.239** |
| Scope Overgeneralization | 40 | 0.000 | 0.171 | **0.127** |
| Unsupported Entity | 25 | 0.000 | 0.207 | **0.208** |
| Unsupported Causal | 11 | 0.000 | 0.027 | **0.057** |

**解读**：

- **负类 Macro-F1 从 ≈0 变为有值**：Scope / Entity / Causal 三类终于有预测，验证 Cascade 设计方向正确。
- **Contradiction 从 F1=0.46 跌至 0.04**：负类 cascade 兜底过多（94 条预测 Contradiction，仅 2 TP），且 flat 模式原本能识别的 Contradiction 被拆散到其他负类。
- **Supported FN=387**（E5 仅 13）：Stage1 NO 后进入负类路径的句子中，大量实为 Supported → PEM 从 0.70 跌至 0.32。

### 8.3 日志示例

```
[llm] raw='NO'...
[cascade] negative -> Scope Overgeneralization
[infer] id=track1-000010 CASCADE -> Scope Overgeneralization sent='Except Scaffold...'

[llm] raw='YES'...
[cascade] stage1 -> Supported
[infer] id=track1-000008 CASCADE -> Supported sent='Figure 5 shows...'

[cascade] negative -> Contradiction (default)
[infer] id=track1-000030 CASCADE -> Contradiction sent='Both techniques are...'
```

---

## 9. 与 P0/P1/P2 的技术代际定位

| 层次 | 技术 | 阶段 |
|------|------|------|
| 检索 | BM25 + RRF + BGE + SPECTER | P1（2020–2024） |
| 精排 | Cross-Encoder ms-marco | P2（2023–2024） |
| **推理** | **Cascade YES/NO + 可选 Reflection** | **P3（2024–2025 Agentic-lite）** |
| 分类 | 仍为 LLM prompt，未微调 | — |

P3 解决的是 **「2022 flat RAG 一次分类」→「2025 多步验证」** 的架构升级，而非换更大的 LLM。

---

## 10. 已知限制与后续

| 限制 | 说明 | 后续 |
|------|------|------|
| v2 Score 仍低于 E5 | 0.416 vs 0.493，PEM 差距大 | 混合策略 / P4 段内 Verifier |
| Entity/Scope Precision 低 | Entity P=0.13，大量 FP | 负类 double-check |
| Supported FN 仍多 | Recall 0.874 vs E5 0.991 | 段内混合 / Reflection |
| API 约为 flat 1.7× | dev300 实测 2637/1538 次 | 可接受，优先提 PEM |
| record 模式不支持 | cascade 强制 sentence | 可扩展 record 级 cascade |

---

## 11. 复现脚本

```bash
# dev300：Cascade + Reflection 批量对比
bash scripts/run_dev300_p3.sh

# 单独 dev 划分（seed=42, 300 条）
python scripts/split_dev.py \
  --source ../data/traindev-track-1.jsonl \
  --output-dir outputs/dev_split_300 \
  --dev-size 300 --seed 42
```

---

## 12. 相关文档

| 文档 | 内容 |
|------|------|
| `docs/P3_CASCADE_V2_RESULTS.md` | **v2 结果、方法说明、后续计划** |
| `docs/P2_CROSS_ENCODER_RERANK.md` | P2 精排实现 |
| `docs/P3_CASCADE.md` | 本文档 |
| `docs/DATA_PIPELINE.md` | 数据格式、加载、证据展平、dev 划分 |

---

*Dev 300 评估完成于 2026-07-04；下一步见 `RESULTS_ANALYSIS.md` §14。*
