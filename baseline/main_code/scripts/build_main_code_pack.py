#!/usr/bin/env python3
"""Copy main Track 1 baseline source into main_code/ for report submission."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
REPO = BASELINE.parent
PACK = BASELINE / "main_code"

# (source relative to baseline, dest relative to PACK)
COPY_DIRS = [
    "src",
    "finetune",
    "encoder",
]

COPY_FILES = [
    "run.py",
]

COPY_SCRIPT_PATTERNS = [
    "scripts/build_*.py",
    "scripts/analyze_*.py",
    "scripts/split_dev.py",
    "scripts/run_*.sh",
]

COPY_OFFLINE = [
    (REPO / "offline_eval" / "evaluate.py", "offline_eval/evaluate.py"),
]

SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", "checkpoints", "outputs", ".git"}
SKIP_FILE_SUFFIXES = {".pyc", ".pyo", ".pt", ".bin", ".safetensors"}


def _should_skip(path: Path) -> bool:
    if path.name in SKIP_DIR_NAMES:
        return True
    if path.suffix in SKIP_FILE_SUFFIXES:
        return True
    return False


def _copy_tree(src: Path, dst: Path) -> int:
    count = 0
    if not src.exists():
        print(f"[code-pack] warn: missing {src}")
        return 0
    for item in sorted(src.rglob("*")):
        if any(p.name in SKIP_DIR_NAMES for p in item.parents):
            continue
        if _should_skip(item):
            continue
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            count += 1
    return count


def _write_readme(file_count: int) -> None:
    text = f"""# Track 1 主要代码包

> 从 `baseline/` 自动导出，供实验报告引用与代码审阅  
> 生成时间：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  
> 复现：`python scripts/build_main_code_pack.py`

## 目录结构

```
main_code/
├── run.py                 # 主入口 CLI（推理 + 评估）
├── src/                   # 核心推理管线
│   ├── data_loader.py     # JSONL 加载
│   ├── evidence_builder.py# 证据展平
│   ├── infer.py           # 检索 + 分类 + 写预测
│   ├── llm.py             # DeepSeek API
│   ├── prompt.py          # Flat prompt
│   ├── retrieval/         # BM25 / Dense / Hybrid RRF
│   ├── rerank/            # Cross-Encoder
│   ├── agents/            # Cascade / Conditional / Agentic
│   ├── grace/             # E10 GRACE
│   └── vision/            # OCR 缓存
├── finetune/              # E8 / E11 QLoRA
│   ├── train_lora.py
│   ├── infer_lora.py
│   ├── infer_probe_lora.py
│   └── configs/
├── encoder/               # E9 DeBERTa
│   ├── train.py
│   ├── infer.py
│   └── configs/
├── scripts/               # 数据构建、实验脚本、分析
└── offline_eval/
    └── evaluate.py        # 官方评估脚本（副本）
```

共导出 **{file_count}** 个源文件。

## 快速运行（需在 baseline 根目录配置环境与数据）

本目录为**代码快照**；完整运行仍建议使用 `baseline/` 原目录（含 `outputs/`、`data/`、`.env`）。

```bash
# 在 baseline/ 下
python run.py \\
  --input outputs/dev_split_300/dev.jsonl \\
  --output outputs/dev300_hybrid.jsonl \\
  --retrieval hybrid --mode sentence --resume
```

## 模块说明

| 模块 | 职责 | 相关实验 |
|------|------|----------|
| `src/infer.py` | 统一推理入口 | E5/E6/P3/E7/E10 |
| `src/retrieval/hybrid.py` | Hybrid RAG | E5 |
| `src/agents/` | 多阶段验证 | P3/E7 |
| `src/grace/` | GRACE 方法 | E10 |
| `finetune/` | QLoRA 微调 | E8/E11 |
| `encoder/` | DeBERTa 分类 | E9 |
| `scripts/split_dev.py` | dev300 划分 | 全部 |
| `scripts/run_e*.sh` | 一键实验 | E8–E11 |

## 关联文档

- 实验报告资料包：`../experiment_report/README.md`
- 代码架构说明：`../experiment_report/03_code_architecture.md`

---

*维护：`baseline/scripts/build_main_code_pack.py`*
"""
    (PACK / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    if PACK.exists():
        shutil.rmtree(PACK)
    PACK.mkdir(parents=True)

    total = 0
    for name in COPY_DIRS:
        n = _copy_tree(BASELINE / name, PACK / name)
        print(f"[code-pack] {name}/ -> {n} files")
        total += n

    for name in COPY_FILES:
        src = BASELINE / name
        if src.exists():
            shutil.copy2(src, PACK / name)
            total += 1
            print(f"[code-pack] copied {name}")

    scripts_dst = PACK / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for pattern in COPY_SCRIPT_PATTERNS:
        for src in sorted(BASELINE.glob(pattern)):
            if _should_skip(src):
                continue
            dst = scripts_dst / src.name
            shutil.copy2(src, dst)
            total += 1
    print(f"[code-pack] scripts/ -> copied experiment & analysis scripts")

    # build script itself
    build_self = BASELINE / "scripts" / "build_main_code_pack.py"
    if build_self.exists():
        shutil.copy2(build_self, scripts_dst / build_self.name)
        total += 1

    for src, rel in COPY_OFFLINE:
        dst = PACK / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.copy2(src, dst)
            total += 1
            print(f"[code-pack] copied {rel}")
        else:
            print(f"[code-pack] warn: missing {src}")

    _write_readme(total)
    print(f"[code-pack] done -> {PACK} ({total} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
