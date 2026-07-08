# P4 Multimodal Evidence — 技术路线

> NLPCC 2026 Task 10 Track 1  
> 更新时间：2026-07-04  
> **阶段决策：P3.5 停止调优，正式进入 P4**

---

## 1. 为什么从 P3 转向 P4

实验链已闭合：

| 实验 | 结果 | 结论 |
|------|------|------|
| BM25 → Hybrid | 检索提升 | 检索非主瓶颈 |
| Hybrid → Rerank | Δ≈0 | 排序非主瓶颈 |
| Cascade v2 | Macro-F1↑ PEM↓↓ | 复杂推理误杀 Supported |
| **P3.5 Conditional** | **Score 0.421 < E5 0.493** | CE relevance ≠ truth confidence |

**结论**：文本推理流程接近天花板；**瓶颈是证据信息不足**（caption 缺数字/趋势/排名）。

官方 `data/images/`（3300 张）**从未进入模型**，只用了 caption 文本。

---

## 2. 系统定位

```
Evidence = Caption + OCR (+ 按需 VLM Summary)

Inference 不变：
  Hybrid Retrieval → E5 Flat → [可选] Conditional Verify
```

- **E5 Flat prompt 不改**（Score 0.493 强基线）
- **不做 VLM LoRA 微调**
- **P3.5 仅作论文 ablation**，不再投入调参

---

## 3. P4 优先级（ROI 排序）

| 序号 | 优先级 | 模块 | 做法 | 状态 |
|------|--------|------|------|------|
| 1 | **P4.1** | **OCR + Caption 融合** | Tesseract 离线 OCR → 缓存 → `caption + OCR` | ✅ 缓存完成（dev300 350/350） |
| 2 | **P4.2** | **Image Verifier** | 按需 VLM → YES/NO/UNCERTAIN | ⏳ 待做 |
| 3 | P4.3 | suspected_negative only verify | 论文 ablation | ⏳ 可选 |
| — | ~~P3.6~~ | 调 P3.5 阈值 | ROI 低 | ❌ 停止 |
| — | ~~P2+~~ | 继续调 Rerank | Δ≈0 | ❌ 停止 |

---

## 4. P4.1 已实现内容

### 4.1 代码

| 文件 | 职责 |
|------|------|
| `src/vision/image_loader.py` | 解析 `img_path` → `data/images/` |
| `src/vision/ocr_extract.py` | Tesseract OCR + 清洗 |
| `src/vision/ocr_cache.py` | JSONL 缓存读写 |
| `src/evidence_builder.py` | `caption + [OCR extracted text]` 合并 |
| `scripts/build_ocr_cache.py` | 离线建缓存 |
| `run.py --ocr` | 推理时启用 OCR 证据 |

### 4.2 证据格式（合并后）

```
Figure 3: Accuracy comparison on six datasets.

[OCR extracted text]
Method A  93.2
Method B  90.5
...
```

### 4.3 构建 OCR 缓存

**dev300 已完成**（2026-07-04）：350/350 图，319 张非空 OCR，详见 `docs/P4_OCR_IMPLEMENTATION.md`。

```bash
cd baseline

# 全量 traindev + dev300（约 3300 图，需 30–60 min）
python scripts/build_ocr_cache.py --resume

# 仅 dev300 图像（已完成 ✅）
python scripts/build_ocr_cache.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/ocr_cache_dev300.jsonl --resume
```

### 4.4 Dev300 验证（E5 + OCR，Flat 不变）

```bash
export HF_ENDPOINT=https://hf-mirror.com

python run.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/dev300_e5_ocr.jsonl \
  --retrieval hybrid --rerank \
  --classifier flat --mode sentence \
  --ocr --ocr-cache outputs/ocr_cache_dev300.jsonl \
  --resume

python ../offline_eval/evaluate.py --track 1 \
  --gold outputs/dev_split_300/dev.jsonl \
  --pred outputs/dev300_e5_ocr.jsonl --match line
```

**成功标准**：Score > 0.493 或 Contradiction/Entity F1 明显提升且 PEM 不降。

---

## 5. P4.2 Image Verifier（下一步）

仅在满足 gate 时调用 VLM（推理，不训练）：

```
触发条件（任一）：
  · 句子含 figure/table/accuracy/compared 等关键词
  · flat ≠ Supported 且 evidence 含 img_path
  · caption 过短且 OCR 仍不足

VLM 输出：Image supports? YES / NO / UNCERTAIN
```

不接在每条样本上，API 增量可控。

---

## 6. 论文 Ablation 表（目标）

| 序号 | System | Score | 说明 |
|------|--------|-------|------|
| 1 | E5 | 0.493 | Hybrid + Flat（caption only） |
| 2 | E5 + OCR | ? | P4.1 待跑 |
| 3 | E5 + OCR + Image Verifier | ? | P4.2 |
| 4 | E5 + Conditional (neg only) | ? | P3.5 消融 |
| 5 | E5 + OCR + Cond + Image | ? | 完整系统 |

论文叙事：**Adaptive Multimodal Evidence Verification**

---

## 7. 相关文档

| 序号 | 文档 | 内容 |
|------|------|------|
| 1 | `docs/IMPLEMENTATION_ROADMAP.md` | 全项目实现过程序号总表 |
| 2 | `docs/P4_OCR_IMPLEMENTATION.md` | P4.1 OCR 完成记录 |
| 3 | `docs/P3.5_CONVERGENCE_REPORT.md` | P3.5 停止依据 |
| 4 | `docs/P3.5_HYBRID_DECISION.md` | P3.5 设计（历史） |
| 5 | `docs/DATA_PIPELINE.md` | 数据流 |
| 6 | **本文档** | P4 路线 |

---

*维护：`baseline/docs/P4_MULTIMODAL_EVIDENCE.md`*
