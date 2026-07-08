# 04 — 模型与方法说明

## 1. 模型总表

| 用途 | 模型 | 部署方式 |
|------|------|----------|
| 主分类 LLM | DeepSeek (`deepseek-v4-pro`) | API |
| Dense 检索 | BAAI/bge-small-en-v1.5 | 本地 sentence-transformers |
| Dense 检索 | sentence-transformers/allenai-specter | 本地 |
| Cross-Encoder | cross-encoder/ms-marco-MiniLM-L-6-v2 | 本地 |
| LoRA 基座 | Qwen2.5-3B-Instruct | 本地 4-bit QLoRA |
| Encoder | DeBERTa-v3-base | 本地全参数微调 |
| OCR | Tesseract 4.1.1 | 本地 |

---

## 2. E5 — Hybrid RAG + Flat LLM（主基线）

**流程**：

```
句子 s + claim
  → Hybrid 检索 (BM25+BGE+SPECTER, RRF, top-5)
  → 合并 text 证据 + 检索 caption
  → DeepSeek Flat 5-class 分类
```

**特点**：
- 高 Supported recall → 高 PEM（0.700）
- 几乎不预测 Entity/Scope/Causal（F1≈0）
- dev300 Score **0.493**（当前最优）

---

## 3. E6 — + Cross-Encoder Rerank

E5 + candidate_k=30 → CE rerank → top-5。  
**结果**：Score 0.492，Δ≈0 → 检索/重排已饱和。

---

## 4. P3 / P3.5 — 多阶段推理

| 方法 | 思路 | Score |
|------|------|------:|
| P3 v2 Cascade | 4 步 YES/NO + flat 回退 | 0.416 |
| P3.5 Conditional | flat 高置信直通，否则 verify | 0.421 |

Macro-F1 高于 E5，但 PEM 显著下降（Supported 误杀）。

---

## 5. E7 / E7′ — Agentic 按需验证

| 模式 | 机制 | Score |
|------|------|------:|
| E7 full | flat + suspected_negative + decompose_verify | 0.129 |
| E7′ conservative | 关闭 decompose，保守 override | 0.472 |

**失败机理（E7 full）**：605 次 override，534 改错 / 31 改对 → 无 witness 的 verify 不可靠。

---

## 6. E8 — QLoRA 5-class SFT

| 版本 | 证据 | 平衡 | Score | Macro-F1 |
|------|------|------|------:|---------:|
| v1 | full bundle | ✗ | 0.438 | 0.194 |
| v2a | full bundle | ✓ 过采样 | 0.451 | 0.215 |

**问题**：极度不平衡 → 塌缩为 Supported；句准确率 ~94% 但负类 F1≈0。

配置：`finetune/configs/qwen25_3b_lora_v2a.yaml`

---

## 7. E9 — DeBERTa-v3 + Hybrid RAG

- 输入：`Claim + Sentence + Hybrid top-5 Evidence`（单序列）
- 训练：train3033，3 epoch，class_weight
- Score **0.438** — 与 E8 v1 同量级塌缩

配置：`encoder/configs/deberta_v3_e9.yaml`

---

## 8. E10 — GRACE（核心 Method 设计）

**问题重形式化**：
- H₀：Supported（默认假设）
- 备择：4 类 guideline violation（ENT/SCO/CAU/CON）
- 仅 witness 校验通过才拒绝 H₀

**四阶段**：
1. Flat Prior（E5 同款）
2. Guideline Router（激活 ≤2 probes）
3. Witnessed Probe Bank（二元 checklist）
4. Asymmetric Fusion（确定性规则）

| 指标 | E5 | E10 |
|------|----|-----|
| Score | 0.493 | 0.227 |
| Macro-F1 | 0.285 | **0.353** |
| PEM | **0.700** | 0.100 |

→ 负类 recall↑ 但 FP override 多，Supported 误杀 → PEM 崩溃。

详见：`docs/E10_GRACE.md`

---

## 9. E11 — Guideline Probe LoRA

- 4 类负标签 → 4× binary probe（violated / not_violated）
- 训练：Qwen2.5-3B QLoRA，Hybrid top-5 证据
- 推理：4 probe → 非对称融合 → 最终标签
- Score **0.237** — 未超 E8 v2a，待与 E5 ensemble

详见：`docs/E11_PROBE_LORA.md`

---

## 10. 方法对比（论文 Table 用）

| 范式 | 代表 | 训练 | RAG | Score |
|------|------|------|-----|------:|
| API + RAG | **E5** | — | ✓ | **0.493** |
| API + 多阶段 | P3.5 | — | ✓ | 0.421 |
| API + Agentic | E7′ | — | ✓ | 0.472 |
| API + GRACE | E10 | — | ✓ | 0.227 |
| 本地生成式 | E8 v2a | QLoRA | ✗ | 0.451 |
| 本地判别式 | E9 | FT | ✓ | 0.438 |
| 本地 Probe | E11 | QLoRA | ✓ | 0.237 |
