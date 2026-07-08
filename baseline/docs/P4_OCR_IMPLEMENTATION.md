# P4.1 OCR 缓存 — 实现记录

> NLPCC 2026 Task 10 Track 1  
> 完成时间：2026-07-04  
> 状态：**dev300 OCR 缓存已完成** → 待跑 E5+OCR 实验

---

## 1. 完成摘要

| 项目 | 结果 |
|------|------|
| 缓存文件 | `outputs/ocr_cache_dev300.jsonl` |
| dev300 唯一图像 | **350** |
| 去重后已缓存 | **350**（覆盖率 100%） |
| 非空 OCR 文本 | **319** 张（91.1%） |
| 空 OCR（图无文字/识别失败） | **31** 张（8.9%） |
| OCR 字符数 | min=0, max=2003, **avg≈274** |
| 引擎 | Tesseract 4.1.1（`pytesseract` + Pillow） |
| 构建日志 | `outputs/build_ocr_dev300.log` |

日志结束行：

```
[build_ocr_cache] done new=270 total=350 -> outputs/ocr_cache_dev300.jsonl
```

> 文件总行数 414 行，因早期并行任务产生重复条目；按 `key` 去重后 **350 张图均已覆盖**。

---

## 2. 实现过程表（序号）

| 序号 | 步骤 | 操作 | 产出 | 状态 |
|------|------|------|------|------|
| 1 | 安装 OCR 依赖 | `apt install tesseract-ocr` + `pip install pytesseract pillow` | 本机 Tesseract 4.1.1 | ✅ |
| 2 | 实现读图模块 | `src/vision/image_loader.py` | `resolve_image_path()` | ✅ |
| 3 | 实现 OCR 提取 | `src/vision/ocr_extract.py` | `extract_ocr_text()`，max 2000 字符 | ✅ |
| 4 | 实现缓存读写 | `src/vision/ocr_cache.py` | JSONL `{key, img_path, ocr_text}` | ✅ |
| 5 | 扩展证据展平 | `src/evidence_builder.py` | `caption + [OCR extracted text]` | ✅ |
| 6 | 离线建缓存脚本 | `scripts/build_ocr_cache.py` | 支持 `--resume` 断点续建 | ✅ |
| 7 | CLI 接入 | `run.py --ocr --ocr-cache` | 推理时加载缓存 | ✅ |
| 8 | dev300 建缓存 | 见 §3 命令 | `ocr_cache_dev300.jsonl` | ✅ |
| 9 | dev300 E5+OCR 实验 | 见 §4 命令 | `dev300_e5_ocr.jsonl` | ✅ 完成 |
| 10 | 官方评估 + 对比 E5 | `evaluate.py` | Score vs 0.493 | ✅ 完成 |

---

## 1.1 实验结果（dev300，2026-07-04）

| 序号 | 系统 | Score | Macro-F1 | PEM | 句准确率 |
|------|------|-------|----------|-----|----------|
| 1 | **E5**（caption only） | **0.493** | **0.285** | **0.700** | **0.937** |
| 2 | E5 + OCR | 0.465 | 0.263 | 0.667 | 0.930 |

**Δ Score = −0.028**。OCR 全量拼接 **未达成功标准**，反而引入噪声：

| 标签 | E5 F1 | E5+OCR F1 | 变化 |
|------|-------|-----------|------|
| Supported | 0.968 | 0.964 | ↓ |
| Contradiction | 0.458 | 0.351 | ↓ |
| 其他负类 | 0 | 0 | — |

**结论**：盲目 `caption + OCR` 过长/噪声干扰 Flat；**提交仍用 E5**。下一步改为 **选择性 OCR**（caption 过短才拼接）或 **P4.2 Image Verifier**。

---

## 3. 构建命令（已完成）

```bash
cd baseline

python scripts/build_ocr_cache.py \
  --input outputs/dev_split_300/dev.jsonl \
  --output outputs/ocr_cache_dev300.jsonl \
  --image-root ../data/images \
  --resume
```

---

## 4. 下一步实验命令（E5 + OCR）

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
  --pred outputs/dev300_e5_ocr.jsonl \
  --match line
```

**成功标准**：Score > **0.493**（E5），或 Contradiction/Entity F1 明显提升且 PEM 不明显下降。

---

## 5. 证据合并格式

展平后每条 image/table 证据文档：

```text
{caption 原文}

[OCR extracted text]
{OCR 提取文本，最多 2000 字符}
```

示例（单张 figure）：

```text
Figure 11: Performance comparison on benchmark datasets.

[OCR extracted text]
Method A  93.2
Method B  90.5
Ours      95.1
...
```

---

## 6. 代码文件索引

| 序号 | 文件 | 职责 |
|------|------|------|
| 1 | `src/vision/__init__.py` | 模块导出 |
| 2 | `src/vision/image_loader.py` | `img_path` → 本地文件 |
| 3 | `src/vision/ocr_extract.py` | Tesseract 提取 + 清洗 |
| 4 | `src/vision/ocr_cache.py` | JSONL 缓存 load/save |
| 5 | `src/evidence_builder.py` | caption+OCR 合并进 `EvidenceDoc` |
| 6 | `scripts/build_ocr_cache.py` | 离线批量 OCR |
| 7 | `src/infer.py` | `use_ocr` / `ocr_cache_path` |
| 8 | `run.py` | `--ocr` / `--ocr-cache` CLI |

---

## 7. 已知局限

| 序号 | 局限 | 影响 | 后续 |
|------|------|------|------|
| 1 | OCR 对曲线/heatmap 效果差 | 趋势类 Scope 仍可能判错 | P4.2 Image Verifier |
| 2 | 31 张空 OCR | 该图仍等同 caption-only | 可接 VLM summary |
| 3 | 缓存仅 dev300 | 全量 test 需另建 `ocr_cache.jsonl` | traindev 全量 build |
| 4 | 重复 JSONL 行 | 不影响推理（按 key 去重加载） | 可选 dedupe 脚本 |

---

## 8. 相关文档

| 文档 | 内容 |
|------|------|
| `docs/P4_MULTIMODAL_EVIDENCE.md` | P4 总路线 |
| `docs/IMPLEMENTATION_ROADMAP.md` | 全项目实现过程序号表 |
| `docs/DATA_PIPELINE.md` | 数据流 |
| **本文档** | P4.1 OCR 实现与缓存记录 |

---

*维护：`baseline/docs/P4_OCR_IMPLEMENTATION.md`*
