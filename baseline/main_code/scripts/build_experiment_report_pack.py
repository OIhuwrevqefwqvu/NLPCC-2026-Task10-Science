#!/usr/bin/env python3
"""Build experiment_report/ markdown pack from eval outputs and analysis JSON."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
PACK = BASELINE / "experiment_report"
FIG_SRC = BASELINE / "outputs" / "report" / "figures"
FIG_DST = PACK / "figures"
ANALYSIS_JSON = BASELINE / "outputs" / "report" / "analysis_summary.json"


@dataclass
class ExperimentRow:
    id: str
    method: str
    retrieval: str
    classifier: str
    train: str
    pred_file: str
    eval_file: str
    score: float | None = None
    macro_f1: float | None = None
    pem: float | None = None
    sentence_acc: float | None = None
    status: str = "complete"
    notes: str = ""


EXPERIMENTS: list[ExperimentRow] = [
    ExperimentRow("E0", "BM25 + Flat LLM (record)", "BM25", "flat record", "—",
                  "outputs/traindev_predictions.jsonl", "—",
                  notes="全量 3333 claims；Score≈0.376，不可与 dev300 比绝对分"),
    ExperimentRow("E5", "Hybrid + Flat LLM", "Hybrid top-5", "flat sentence", "—",
                  "outputs/dev300_hybrid.jsonl", "outputs/dev300_hybrid_eval.txt"),
    ExperimentRow("E6", "+ CrossEncoder Rerank", "Hybrid+CE", "flat sentence", "—",
                  "outputs/dev300_hybrid_rerank.jsonl", "outputs/dev300_hybrid_rerank_eval.txt"),
    ExperimentRow("P3 v1", "Cascade (early)", "Hybrid+CE", "cascade", "—",
                  "outputs/dev300_cascade.jsonl", "outputs/dev300_cascade_eval.txt"),
    ExperimentRow("P3 v2", "Cascade + flat fallback", "Hybrid+CE", "cascade", "—",
                  "outputs/dev300_cascade_v2.jsonl", "outputs/dev300_cascade_v2_eval.txt"),
    ExperimentRow("P3.5", "Conditional verify", "Hybrid+CE", "hybrid", "—",
                  "outputs/dev300_conditional.jsonl", "outputs/dev300_conditional_eval.txt"),
    ExperimentRow("E5+OCR", "Flat + full OCR", "Hybrid top-5", "flat + OCR", "—",
                  "outputs/dev300_hybrid_ocr.jsonl", "outputs/dev300_e5_ocr_eval.txt"),
    ExperimentRow("E7", "Agentic (full)", "Hybrid top-5", "agentic full", "—",
                  "outputs/dev300_agentic.jsonl", "outputs/dev300_agentic_eval.txt"),
    ExperimentRow("E7′", "Agentic (conservative)", "Hybrid top-5", "agentic conservative", "—",
                  "outputs/dev300_e7p_conservative.jsonl",
                  "outputs/dev300_e7p_conservative_eval_result.json"),
    ExperimentRow("E8 v1", "LoRA 5-class (no balance)", "—", "QLoRA Qwen2.5-3B", "train3033",
                  "outputs/dev300_lora_qwen3b.jsonl", "outputs/e8_lora_eval.txt"),
    ExperimentRow("E8 v2a", "LoRA + class balance", "—", "QLoRA Qwen2.5-3B", "train3033",
                  "outputs/dev300_lora_v2a_qwen3b.jsonl", "outputs/e8_v2a_lora_eval.txt"),
    ExperimentRow("E9", "DeBERTa-v3 + Hybrid RAG", "Hybrid top-5", "DeBERTa-v3-base", "train3033",
                  "outputs/dev300_encoder_deberta.jsonl", "outputs/e9_encoder_eval.txt"),
    ExperimentRow("E10", "GRACE", "Hybrid top-5", "grace full", "—",
                  "outputs/dev300_grace.jsonl", "outputs/e10_grace_eval.txt"),
    ExperimentRow("E10′", "GRACE conservative", "Hybrid top-5", "grace conservative", "—",
                  "outputs/dev300_grace_conservative.jsonl", "—",
                  status="partial", notes="63/300（API 中断）"),
    ExperimentRow("E10−W", "GRACE w/o witness", "Hybrid top-5", "grace no-witness", "—",
                  "outputs/dev300_grace_nowitness.jsonl", "—",
                  status="partial", notes="13/300（API 中断）"),
    ExperimentRow("E11", "Guideline Probe LoRA", "Hybrid top-5", "4× probe QLoRA", "train3033",
                  "outputs/dev300_lora_e11_probe.jsonl", "outputs/e11_probe_lora_eval.txt"),
]


def _parse_eval(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "score": float(data.get("score", 0)),
            "macro_f1": float(data.get("macro_f1", 0)),
            "pem": float(data.get("pem", 0)),
            "sentence_accuracy": float(data.get("sentence_accuracy", 0)),
        }
    out: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("score:"):
            out["score"] = float(line.split(":", 1)[1])
        elif line.startswith("macro_f1:"):
            out["macro_f1"] = float(line.split(":", 1)[1])
        elif line.startswith("pem:"):
            out["pem"] = float(line.split(":", 1)[1])
        elif line.startswith("sentence_accuracy:"):
            out["sentence_accuracy"] = float(line.split(":", 1)[1])
    return out


def _fill_metrics(rows: list[ExperimentRow]) -> None:
    for row in rows:
        if row.eval_file == "—":
            continue
        ev = _parse_eval(BASELINE / row.eval_file)
        row.score = ev.get("score")
        row.macro_f1 = ev.get("macro_f1")
        row.pem = ev.get("pem")
        row.sentence_acc = ev.get("sentence_accuracy")


def _fmt(x: float | None, nd: int = 3) -> str:
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def _write_results_md(rows: list[ExperimentRow]) -> None:
    lines = [
        "# 06 — 实验结果对比",
        "",
        f"> 自动生成时间：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "> 复现：`python scripts/build_experiment_report_pack.py`",
        "",
        "## 1. dev300 主结果总表（seed=42, n=300 claims, 1538 sentences）",
        "",
        "| ID | 方法 | 检索 | 分类器 | 训练 | Score | Macro-F1 | PEM | 句准确率 | 状态 |",
        "|----|------|------|--------|------|------:|---------:|----:|---------:|------|",
    ]
    dev_rows = [r for r in rows if r.id != "E0"]
    for r in sorted(dev_rows, key=lambda x: -(x.score or -1)):
        lines.append(
            f"| {r.id} | {r.method} | {r.retrieval} | {r.classifier} | {r.train} "
            f"| {_fmt(r.score)} | {_fmt(r.macro_f1)} | {_fmt(r.pem)} | {_fmt(r.sentence_acc)} "
            f"| {r.status} |"
        )

    best = max((r for r in dev_rows if r.score is not None), key=lambda x: x.score or 0)
    lines.extend([
        "",
        f"**当前最优（dev300）**：{best.id} — Score **{_fmt(best.score)}**",
        "",
        "## 2. 与 E5 基线差值（ΔScore）",
        "",
        "| ID | ΔScore | ΔMacro-F1 | ΔPEM | 解读 |",
        "|----|-------:|----------:|-----:|------|",
    ])
    e5 = next(r for r in rows if r.id == "E5")
    for r in dev_rows:
        if r.id == "E5" or r.score is None or e5.score is None:
            continue
        ds = r.score - e5.score
        dm = (r.macro_f1 or 0) - (e5.macro_f1 or 0)
        dp = (r.pem or 0) - (e5.pem or 0)
        note = r.notes or ("↑" if ds > 0 else "↓" if ds < 0 else "≈")
        lines.append(
            f"| {r.id} | {ds:+.3f} | {dm:+.3f} | {dp:+.3f} | {note} |"
        )

    lines.extend([
        "",
        "## 3. E0 全量基线（不可与 dev300 直接比绝对分）",
        "",
        "| ID | 数据 | 模式 | Score（参考） |",
        "|----|------|------|-------------:|",
        "| E0 | traindev 3333 | BM25 + record flat | 0.376 |",
        "",
        "## 4. 输出文件索引",
        "",
        "| ID | 预测文件 | 评估日志 |",
        "|----|----------|----------|",
    ])
    for r in dev_rows:
        lines.append(f"| {r.id} | `{r.pred_file}` | `{r.eval_file}` |")

    lines.extend([
        "",
        "## 5. 图表",
        "",
        "| 图 | 说明 |",
        "|----|------|",
        "| [fig1](figures/fig1_all_experiments_metrics.png) | 全实验 Score/Macro-F1/PEM |",
        "| [fig2](figures/fig2_focus_metrics.png) | E5/E8/E10 重点对比 |",
        "| [fig3](figures/fig3_confusion_heatmaps.png) | 混淆矩阵 |",
        "| [fig4](figures/fig4_per_class_f1.png) | 各类 F1 |",
        "| [fig5](figures/fig5_evidence_strata.png) | Evidence 分层 |",
        "| [fig6](figures/fig6_e10_override.png) | E10 override 转移 |",
        "",
    ])
    (PACK / "06_results_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[pack] wrote {PACK / '06_results_comparison.md'}")


def _copy_figures() -> None:
    FIG_DST.mkdir(parents=True, exist_ok=True)
    if not FIG_SRC.exists():
        print(f"[pack] warn: figures source missing {FIG_SRC}")
        return
    for src in sorted(FIG_SRC.glob("*.png")):
        dst = FIG_DST / src.name
        shutil.copy2(src, dst)
        print(f"[pack] copied {dst.name}")


def _write_csv(rows: list[ExperimentRow]) -> None:
    assets = PACK / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    path = assets / "results_dev300.csv"
    header = "id,method,score,macro_f1,pem,sentence_accuracy,status\n"
    body = ""
    for r in rows:
        if r.id == "E0" or r.score is None:
            continue
        body += (
            f"{r.id},{r.method!r},{r.score},{r.macro_f1},{r.pem},"
            f"{r.sentence_acc},{r.status}\n"
        )
    path.write_text(header + body, encoding="utf-8")
    print(f"[pack] wrote {path}")


def main() -> int:
    PACK.mkdir(parents=True, exist_ok=True)
    _fill_metrics(EXPERIMENTS)
    _write_results_md(EXPERIMENTS)
    _write_csv(EXPERIMENTS)
    _copy_figures()

    if ANALYSIS_JSON.exists():
        dst = PACK / "assets" / "analysis_summary.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ANALYSIS_JSON, dst)
        print(f"[pack] copied analysis_summary.json")

    print(f"[pack] done -> {PACK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
