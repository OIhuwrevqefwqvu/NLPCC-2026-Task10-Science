# Track 1 实现过程总表（序号）

> NLPCC 2026 Task 10 Track 1 Baseline  
> 更新时间：2026-07-04  
> 用途：论文 ablation / 进度跟踪 / 复现实验顺序

---

## 1. 全阶段实现过程表

| 序号 | 阶段 | 模块 | 核心做法 | 关键产出 | 状态 |
|------|------|------|----------|----------|------|
| 1 | P0 | BM25 + Flat | record 模式一次性 5-class | E0 traindev Score 0.376 | ✅ |
| 2 | P1 | Hybrid Retrieval | BM25 + BGE + SPECTER → RRF | 检索质量提升 | ✅ |
| 3 | P2 | Cross-Encoder Rerank | ms-marco-MiniLM top-5 | dev300 Δ≈0 vs Hybrid | ✅ |
| 4 | P2 | Confidence Routing | rerank 分数短路 LLM | 可选，默认关闭 | ✅ |
| 5 | E5 | Hybrid + Sentence Flat | 逐句 flat 5-class | **dev300 Score 0.493** | ✅ 强基线 |
| 6 | P3 v1 | Cascade Stage1-first | Supported? → 负类 cascade | Score 0.289 | ✅ 对照 |
| 7 | P3 v2 | Cascade 调优 | Stage1 放宽 + Contradiction 优先 + flat 回退 | Score 0.416 | ✅ 对照 |
| 8 | P3.5 | Conditional Verification | E5 flat + 按需 text verify | Score 0.421 | ✅ 停止调优 |
| 9 | **P4.1** | **OCR + Caption 融合** | Tesseract 离线 OCR → 证据增强 | `ocr_cache_dev300.jsonl` | ✅ 缓存完成 |
| 10 | P4.1 | E5 + OCR dev300 | Flat 不变，`--ocr` | Score **0.465** | ✅ 未超 E5 |
| 11 | P4.1b | 选择性 OCR / Image Verifier | caption 短或 verify 时 | — | ⏳ 下一步 |
| 12 | P4.3 | Conditional (neg only) | 仅 suspected_negative 触发 verify | 论文 ablation | ⏳ 可选 |
| 13 | P4 | 全量 OCR 缓存 | traindev 3300 图 | `ocr_cache.jsonl` | ⏳ 待做 |
| 14 | — | testp1 提交 | **E5** 最优配置 | 提交文件 | ⏳ 待定 |
| 15 | **E7** | **Agentic Verification** | E5 flat + 分解/定向 verify | `dev300_agentic.jsonl` | ✅ Score **0.129**（negative） |
| 16 | **E8** | **LoRA SFT (Qwen2.5-3B)** | train3033 QLoRA，E5 prompt | `dev300_lora_qwen3b.jsonl` | ⏳ 训练 ~21% |

---

## 2. 实验结果对照表（dev300）

| 序号 | 系统 | Score | Macro-F1 | PEM | 说明 |
|------|------|-------|----------|-----|------|
| 1 | E0‡ | 0.376‡ | 0.268‡ | 0.485‡ | 全量 traindev BM25+record |
| 2 | **E5** | **0.493** | 0.285 | **0.700** | **当前最优 Score** |
| 3 | E6 | 0.492 | 0.283 | 0.700 | E5 + Rerank |
| 4 | P3 v1 | 0.289 | 0.255 | 0.323 | Cascade |
| 5 | P3 v2 | 0.416 | 0.310 | 0.523 | Cascade 调优 |
| 6 | P3.5 | 0.421 | 0.289 | 0.553 | Conditional verify |
| 7 | E5+OCR | 0.465 | 0.263 | 0.667 | P4.1 全量 OCR（未超 E5） |
| 8 | **E7 Agentic** | **0.129** | 0.206 | **0.053** | 分解误触发，534 改错 vs 31 改对 |
| 9 | **E8 LoRA-3B** | TBD | TBD | TBD | train3033 QLoRA SFT |

‡ E0 为全量 3333 record，不与 dev300 直接比绝对值。

---

## 3. P4 子步骤过程表

| 序号 | 步骤 | 命令/文件 | 状态 |
|------|------|-----------|------|
| 1 | 安装 Tesseract | `apt install tesseract-ocr` | ✅ |
| 2 | 实现 vision 模块 | `src/vision/` | ✅ |
| 3 | 扩展 evidence_builder | caption + OCR 合并 | ✅ |
| 4 | 建 dev300 OCR 缓存 | `scripts/build_ocr_cache.py` | ✅ 350/350 |
| 5 | 跑 E5+OCR dev300 | `run.py --ocr` | ⏳ |
| 6 | 评估 vs E5 | `evaluate.py` | ⏳ |
| 7 | 全量 OCR 缓存 | traindev 3300 图 | ⏳ |
| 8 | Image Verifier 原型 | `src/vision/image_verifier.py` | ⏳ |

---

## 4. 决策记录

| 序号 | 决策 | 理由 |
|------|------|------|
| 1 | E5 为强基线，不改 Flat prompt | dev300 Score 最高 0.493 |
| 2 | 停止 P3.5 调阈值 | verify 改错 150 > 改对 15 |
| 3 | 进入 P4 多模态 | 瓶颈是 caption 信息不足 |
| 4 | OCR 优先于 VLM 微调 | ROI 高、零训练、离线免费 |
| 5 | VLM 仅作 Image Verifier | 按需调用，控制 API |

---

## 5. 文档索引

| 序号 | 文档 | 内容 |
|------|------|------|
| 1 | `docs/IMPLEMENTATION_ROADMAP.md` | **本文档** — 全项目序号总表 |
| 2 | `docs/P4_OCR_IMPLEMENTATION.md` | P4.1 OCR 完成记录 |
| 3 | `docs/P4_MULTIMODAL_EVIDENCE.md` | P4 技术路线 |
| 4 | `docs/P3.5_CONVERGENCE_REPORT.md` | P3.5 停止依据 |
| 5 | `docs/RESULTS_ANALYSIS.md` | 全阶段结果汇总 |
| 6 | `docs/PAPER_EXPERIMENTS.md` | **论文实验总表（E7/E8）** |
| 7 | `docs/BRANCH_A_AGENTIC.md` | E7 Agentic 实现 |
| 8 | `docs/BRANCH_B_LORA.md` | E8 LoRA 实现 |

---

*维护：`baseline/docs/IMPLEMENTATION_ROADMAP.md`*
