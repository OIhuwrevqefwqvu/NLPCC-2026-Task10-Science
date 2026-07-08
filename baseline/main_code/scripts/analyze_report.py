#!/usr/bin/env python3
"""Experiment report analysis: confusion matrix, per-class metrics, evidence strata, E10 override.

Usage:
  python scripts/analyze_report.py
  python scripts/analyze_report.py --out docs/REPORT_ANALYSIS.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
REPO = BASELINE.parent
sys.path.insert(0, str(BASELINE))
sys.path.insert(0, str(REPO / "offline_eval"))

from evaluate import TRACK1_LABELS, evaluate_track1, load_jsonl  # noqa: E402
from src.data_loader import load_jsonl as load_track1_records  # noqa: E402

SHORT = {
    "Supported": "Sup",
    "Unsupported Causal Mechanistic": "Cau",
    "Unsupported Entity": "Ent",
    "Scope Overgeneralization": "Sco",
    "Contradiction": "Con",
}

DEFAULT_GOLD = BASELINE / "outputs/dev_split_300/dev.jsonl"
DEFAULT_OUT = BASELINE / "docs/REPORT_ANALYSIS.md"
DEFAULT_JSON = BASELINE / "outputs/report/analysis_summary.json"
DEFAULT_FIG_DIR = BASELINE / "outputs/report/figures"

# Main systems for deep analysis
FOCUS_SYSTEMS = {
    "E5": BASELINE / "outputs/dev300_hybrid.jsonl",
    "E8": BASELINE / "outputs/dev300_lora_v2a_qwen3b.jsonl",
    "E10": BASELINE / "outputs/dev300_grace.jsonl",
}

# All experiments for summary table (pred path)
ALL_EXPERIMENTS: list[tuple[str, str, Path]] = [
    ("E5", "Hybrid + Flat LLM", BASELINE / "outputs/dev300_hybrid.jsonl"),
    ("E6", "+ CrossEncoder Rerank", BASELINE / "outputs/dev300_hybrid_rerank.jsonl"),
    ("P3 v2", "Cascade", BASELINE / "outputs/dev300_cascade_v2.jsonl"),
    ("P3.5", "Conditional verify", BASELINE / "outputs/dev300_conditional.jsonl"),
    ("E5+OCR", "Flat + full OCR", BASELINE / "outputs/dev300_hybrid_ocr.jsonl"),
    ("E7", "Agentic (full)", BASELINE / "outputs/dev300_agentic.jsonl"),
    ("E7′", "Agentic (conservative)", BASELINE / "outputs/dev300_e7p_conservative.jsonl"),
    ("E8 v1", "LoRA (no balance)", BASELINE / "outputs/dev300_lora_qwen3b.jsonl"),
    ("E8 v2a", "LoRA + balance", BASELINE / "outputs/dev300_lora_v2a_qwen3b.jsonl"),
    ("E9", "DeBERTa-v3 + RAG", BASELINE / "outputs/dev300_encoder_deberta.jsonl"),
    ("E10", "GRACE", BASELINE / "outputs/dev300_grace.jsonl"),
    ("E11", "Guideline Probe LoRA", BASELINE / "outputs/dev300_lora_e11_probe.jsonl"),
]


@dataclass
class SentenceRow:
    record_id: str
    sent_idx: int
    gold: str
    pred: str
    correct: bool
    evidence_count: int


def _load_preds(path: Path) -> dict[str, list[str]]:
    preds: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            preds[obj["id"]] = obj["labels"]
    return preds


def _build_sentence_rows(
    gold_path: Path,
    pred_path: Path,
) -> tuple[list[SentenceRow], dict]:
    gold_records = {r.id: r for r in load_track1_records(gold_path)}
    preds = _load_preds(pred_path)
    gold_json = load_jsonl(gold_path)
    pred_json = load_jsonl(pred_path)
    metrics = evaluate_track1(gold_json, pred_json, match="line")

    rows: list[SentenceRow] = []
    for sample in metrics["samples"]:
        rid = sample["id"]
        rec = gold_records[rid]
        ev_count = len(rec.evidence_bundle)
        gold_norm = sample["gold_normalized"]
        pred_labels = sample["predicted"]
        for si, (g, p) in enumerate(zip(gold_norm, pred_labels)):
            gold_types = rec.sentences[si].gold_types if si < len(rec.sentences) else [g]
            rows.append(
                SentenceRow(
                    record_id=rid,
                    sent_idx=si,
                    gold=g,
                    pred=p,
                    correct=p in gold_types,
                    evidence_count=ev_count,
                )
            )
    return rows, metrics


def confusion_matrix(rows: list[SentenceRow]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {
        g: {p: 0 for p in TRACK1_LABELS} for g in TRACK1_LABELS
    }
    for row in rows:
        matrix[row.gold][row.pred] += 1
    return matrix


def format_confusion_matrix(matrix: dict[str, dict[str, int]], title: str) -> list[str]:
    header = ["gold \\ pred"] + [SHORT[l] for l in TRACK1_LABELS]
    col_width = max(5, max(len(h) for h in header))
    lines = [f"### {title}", ""]
    lines.append("| " + " | ".join(h.ljust(col_width) for h in header) + " |")
    lines.append("| " + " | ".join("-" * col_width for _ in header) + " |")
    for gold in TRACK1_LABELS:
        cells = [SHORT[gold].ljust(col_width)]
        for pred in TRACK1_LABELS:
            cells.append(str(matrix[gold][pred]).ljust(col_width))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def format_per_label_table(metrics: dict, title: str) -> list[str]:
    lines = [f"### {title}", ""]
    lines.append("| Label | P | R | F1 | Support | Predicted |")
    lines.append("|-------|---:|---:|---:|---:|---:|")
    for label in TRACK1_LABELS:
        pl = metrics["per_label"][label]
        lines.append(
            f"| {label} | {pl['precision']:.3f} | {pl['recall']:.3f} | "
            f"{pl['f1']:.3f} | {pl['support']} | {pl['predicted']} |"
        )
    lines.append("")
    return lines


def evidence_strata(rows: list[SentenceRow]) -> dict[str, dict[str, float | int]]:
    buckets = {"1": [], "2": [], "3+": []}
    for row in rows:
        if row.evidence_count <= 1:
            buckets["1"].append(row)
        elif row.evidence_count == 2:
            buckets["2"].append(row)
        else:
            buckets["3+"].append(row)

    out: dict[str, dict[str, float | int]] = {}
    for name, subset in buckets.items():
        n = len(subset)
        acc = sum(r.correct for r in subset) / n if n else 0.0
        out[name] = {"n": n, "accuracy": acc}
    return out


def format_evidence_strata(
    evidence_all: dict[str, dict[str, dict[str, float | int]]],
) -> list[str]:
    """Markdown section for evidence-count strata accuracy."""
    lines = [
        "## 6. Evidence 数量分层（句准确率）",
        "",
        "| Evidence 条数 | " + " | ".join(evidence_all.keys()) + " |",
        "|-------------|" + "|".join(["------:"] * len(evidence_all)) + "|",
    ]
    for bucket in ("1", "2", "3+"):
        cells = [bucket]
        for name in evidence_all:
            stats = evidence_all[name].get(bucket, {})
            n = stats.get("n", 0)
            acc = stats.get("accuracy", 0.0)
            cells.append(f"{acc:.3f} (n={n})")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def format_negative_recall_table(
    systems: dict[str, dict],
) -> list[str]:
    """Per negative-class recall for key systems."""
    neg_labels = [
        ("Scope Overgeneralization", "Scope"),
        ("Unsupported Entity", "Entity"),
        ("Unsupported Causal Mechanistic", "Causal"),
        ("Contradiction", "Contradiction"),
    ]
    lines = [
        "## 负类 Recall 对比（重点系统）",
        "",
        "| 方法 | Scope R | Entity R | Causal R | Contradiction R | Macro-F1 | PEM |",
        "|------|--------:|---------:|---------:|----------------:|---------:|----:|",
    ]
    for name, metrics in systems.items():
        pl = metrics["per_label"]
        cells = [name]
        for full, _short in neg_labels:
            cells.append(f"{pl[full]['recall']:.3f}")
        cells.append(f"{metrics['macro_f1']:.3f}")
        cells.append(f"{metrics['pem']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "_解读：E5 高 PEM 来自 Supported 保守策略；E10 Macro-F1 高来自负类 Recall 上升；"
        "E8/E9 负类 Recall≈0 即类别塌缩。_"
    )
    lines.append("")
    return lines
    lines = ["## 4. Evidence 数量分层（句准确率）", ""]
    lines.append("| Evidence 条数 | " + " | ".join(all_strata.keys()) + " |")
    lines.append("|-------------|" + "|".join("---:" for _ in all_strata) + "|")
    for bucket in ("1", "2", "3+"):
        cells = [bucket]
        for sys_name, strata in all_strata.items():
            item = strata.get(bucket, {"n": 0, "accuracy": 0.0})
            cells.append(f"{item['accuracy']:.3f} (n={item['n']})")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def load_e10_override_transitions(decisions_path: Path) -> Counter:
    if not decisions_path.exists():
        return Counter()
    rows: list[dict] = []
    with decisions_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    overrides = [r for r in rows if r.get("overridden")]
    return Counter(
        (r.get("flat_label"), r.get("final_label")) for r in overrides if r.get("flat_label") != r.get("final_label")
    )


def _matrix_to_array(matrix: dict[str, dict[str, int]]) -> list[list[int]]:
    return [[matrix[g][p] for p in TRACK1_LABELS] for g in TRACK1_LABELS]


def generate_figures(
    *,
    summary_rows: list[dict],
    focus_metrics: dict[str, dict],
    focus_rows: dict[str, list[SentenceRow]],
    evidence_all: dict[str, dict[str, dict]],
    override_transitions: Counter,
    fig_dir: Path,
) -> list[tuple[str, str, Path]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    short_labels = [SHORT[l] for l in TRACK1_LABELS]
    generated: list[tuple[str, str, Path]] = []

    def savefig(name: str, title: str, fig) -> None:
        path = fig_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        generated.append((title, name, path))
        print(f"[analyze_report] figure -> {path}")

    # 1. Overall metrics for all experiments
    ids = [r["id"] for r in summary_rows]
    x = np.arange(len(ids))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width, [r["score"] for r in summary_rows], width, label="Score")
    ax.bar(x, [r["macro_f1"] for r in summary_rows], width, label="Macro-F1")
    ax.bar(x + width, [r["pem"] for r in summary_rows], width, label="PEM")
    ax.set_xticks(x)
    ax.set_xticklabels(ids, rotation=35, ha="right")
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Metric value")
    ax.set_title("All experiments on dev300")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    savefig("fig1_all_experiments_metrics.png", "全实验指标对比", fig)

    # 2. Focus systems metrics
    focus_names = [n for n in ("E5", "E8", "E10") if n in focus_metrics]
    if focus_names:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(focus_names))
        width = 0.25
        ax.bar(
            x - width,
            [focus_metrics[n]["score"] for n in focus_names],
            width,
            label="Score",
        )
        ax.bar(
            x,
            [focus_metrics[n]["macro_f1"] for n in focus_names],
            width,
            label="Macro-F1",
        )
        ax.bar(
            x + width,
            [focus_metrics[n]["pem"] for n in focus_names],
            width,
            label="PEM",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(focus_names)
        ax.set_ylim(0, 0.85)
        ax.set_title("E5 / E8 / E10 comparison")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        savefig("fig2_focus_metrics.png", "重点系统指标对比", fig)

    # 3. Confusion heatmaps (1x3)
    present = [n for n in ("E5", "E8", "E10") if n in focus_rows]
    if present:
        fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4.5))
        if len(present) == 1:
            axes = [axes]
        for ax, name in zip(axes, present):
            mat = _matrix_to_array(confusion_matrix(focus_rows[name]))
            arr = np.array(mat, dtype=float)
            im = ax.imshow(arr, cmap="Blues")
            ax.set_xticks(range(len(short_labels)))
            ax.set_yticks(range(len(short_labels)))
            ax.set_xticklabels(short_labels)
            ax.set_yticklabels(short_labels)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Gold")
            ax.set_title(f"{name} confusion")
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    val = int(arr[i, j])
                    if val > 0:
                        ax.text(j, i, str(val), ha="center", va="center", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        savefig("fig3_confusion_heatmaps.png", "混淆矩阵热力图", fig)

    # 4. Per-class F1 comparison
    if focus_names:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(TRACK1_LABELS))
        width = 0.25
        for idx, name in enumerate(focus_names):
            offset = (idx - 1) * width
            f1s = [focus_metrics[name]["per_label"][lb]["f1"] for lb in TRACK1_LABELS]
            ax.bar(x + offset, f1s, width, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("F1")
        ax.set_title("Per-class F1 (E5 / E8 / E10)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        savefig("fig4_per_class_f1.png", "各类别 F1 对比", fig)

    # 5. Evidence strata line chart
    if evidence_all:
        buckets = ["1", "2", "3+"]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, strata in evidence_all.items():
            ys = [strata[b]["accuracy"] for b in buckets]
            ax.plot(buckets, ys, marker="o", label=name)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Evidence items in bundle")
        ax.set_ylabel("Sentence accuracy")
        ax.set_title("Accuracy by evidence count")
        ax.legend()
        ax.grid(alpha=0.25)
        savefig("fig5_evidence_strata.png", "Evidence 分层句准确率", fig)

    # 6. E10 override transitions
    if override_transitions:
        top = override_transitions.most_common(8)
        labels = [f"{SHORT.get(a, a[:3])}->{SHORT.get(b, b[:3])}" for (a, b), _ in top]
        counts = [c for _, c in top]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(labels[::-1], counts[::-1], color="#c44e52")
        ax.set_xlabel("Override count")
        ax.set_title("E10 top flat->final overrides")
        ax.grid(axis="x", alpha=0.25)
        savefig("fig6_e10_override.png", "E10 Override 转移", fig)

    return generated


def format_figures_section(
    generated: list[tuple[str, str, Path]],
    md_out: Path,
) -> list[str]:
    if not generated:
        return []
    _ = md_out
    fig_rel = "../outputs/report/figures"
    lines = ["## 图表", ""]
    for title, fname, _path in generated:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"![{title}]({fig_rel}/{fname})")
        lines.append("")
    return lines


def analyze_e10_overrides(decisions_path: Path) -> tuple[list[str], Counter]:
    if not decisions_path.exists():
        empty = ["## 5. E10 Override 分析", "", "_(decisions 文件不存在)_", ""]
        return empty, Counter()

    rows: list[dict] = []
    with decisions_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    overrides = [r for r in rows if r.get("overridden")]
    transitions = Counter(
        (r.get("flat_label"), r.get("final_label")) for r in overrides
    )
    witness_rejected = sum(
        1
        for r in rows
        for pr in r.get("probe_results") or []
        if pr.get("verdict") == "violated" and not pr.get("witness_valid")
    )

    lines = [
        "## 5. E10 Override 分析",
        "",
        f"- 决策总数: {len(rows)}",
        f"- Override 总数: {len(overrides)}",
        f"- Witness 拦截 (violated→insufficient): {witness_rejected}",
        "",
        "**主要 flat→final 转移（override）:**",
        "",
        "| Flat | Final | Count |",
        "|------|-------|------:|",
    ]
    for (flat, final), cnt in transitions.most_common(10):
        if flat != final:
            lines.append(f"| {flat} | {final} | {cnt} |")
    lines.append("")
    return lines, transitions


def summarize_all_experiments(gold_path: Path) -> tuple[list[str], list[dict]]:
    gold_json = load_jsonl(gold_path)
    lines = [
        "## 1. 全实验总表（dev300）",
        "",
        "| ID | 方法 | Score | Macro-F1 | PEM | 句准确率 |",
        "|----|------|------:|---------:|----:|---------:|",
    ]
    summary_rows = []
    for exp_id, desc, pred_path in ALL_EXPERIMENTS:
        if not pred_path.exists():
            lines.append(f"| {exp_id} | {desc} | — | — | — | — |")
            continue
        pred_json = load_jsonl(pred_path)
        m = evaluate_track1(gold_json, pred_json, match="line")
        lines.append(
            f"| {exp_id} | {desc} | {m['score']:.3f} | {m['macro_f1']:.3f} | "
            f"{m['pem']:.3f} | {m['sentence_accuracy']:.3f} |"
        )
        summary_rows.append(
            {
                "id": exp_id,
                "desc": desc,
                "score": m["score"],
                "macro_f1": m["macro_f1"],
                "pem": m["pem"],
                "sentence_accuracy": m["sentence_accuracy"],
            }
        )
    lines.append("")
    return lines, summary_rows


def case_study_candidates(
    gold_path: Path,
    systems: dict[str, Path],
    limit: int = 5,
) -> list[str]:
    gold_records = {r.id: r for r in load_track1_records(gold_path)}
    all_preds = {name: _load_preds(path) for name, path in systems.items() if path.exists()}
    if "E5" not in all_preds or "E10" not in all_preds:
        return []

    e5_only_right: list[tuple] = []
    e10_only_right: list[tuple] = []

    for rid, rec in gold_records.items():
        if rid not in all_preds.get("E5", {}) or rid not in all_preds.get("E10", {}):
            continue
        for si, sent in enumerate(rec.sentences):
            gold_types = sent.gold_types or ["Supported"]
            primary = gold_types[0]
            e5 = all_preds["E5"][rid][si]
            e10 = all_preds["E10"][rid][si]
            e5_ok = e5 in gold_types
            e10_ok = e10 in gold_types
            if e5_ok and not e10_ok:
                e5_only_right.append((rid, si, sent.sentence[:80], gold_types, e5, e10))
            elif e10_ok and not e5_ok:
                e10_only_right.append((rid, si, sent.sentence[:80], gold_types, e5, e10))

    lines = ["## 6. 典型案例候选（供报告挑选）", ""]
    lines.append("### E5 正确 / E10 错误")
    lines.append("")
    for rid, si, sent, gold, e5, e10 in e5_only_right[:limit]:
        lines.append(f"- `{rid}:{si}` gold={gold} E5={e5} E10={e10}")
        lines.append(f"  > {sent}...")
    lines.append("")
    lines.append("### E10 正确 / E5 错误")
    lines.append("")
    for rid, si, sent, gold, e5, e10 in e10_only_right[:limit]:
        lines.append(f"- `{rid}:{si}` gold={gold} E5={e5} E10={e10}")
        lines.append(f"  > {sent}...")
    lines.append("")
    lines.append(
        f"_共 E5-only-right={len(e5_only_right)}, E10-only-right={len(e10_only_right)}_"
    )
    lines.append("")
    return lines


def run_analysis(
    gold: Path,
    out_md: Path,
    out_json: Path,
    fig_dir: Path,
    *,
    with_figures: bool = True,
) -> None:
    sections: list[str] = [
        "# NLPCC 2026 Task 10 — 实验分析报告（自动生成）",
        "",
        f"> Gold: `{gold}`",
        "",
    ]

    summary_lines, summary_rows = summarize_all_experiments(gold)
    sections.extend(summary_lines)

    focus_metrics: dict[str, dict] = {}
    focus_rows: dict[str, list[SentenceRow]] = {}
    for name, pred_path in FOCUS_SYSTEMS.items():
        if not pred_path.exists():
            continue
        rows, metrics = _build_sentence_rows(gold, pred_path)
        focus_rows[name] = rows
        focus_metrics[name] = metrics

    evidence_all = {
        name: evidence_strata(rows) for name, rows in focus_rows.items()
    }

    generated: list[tuple[str, str, Path]] = []
    if with_figures:
        decisions = BASELINE / "outputs/dev300_grace_decisions.jsonl"
        override_transitions = load_e10_override_transitions(decisions)
        generated = generate_figures(
            summary_rows=summary_rows,
            focus_metrics=focus_metrics,
            focus_rows=focus_rows,
            evidence_all=evidence_all,
            override_transitions=override_transitions,
            fig_dir=fig_dir,
        )
        sections.extend(format_figures_section(generated, out_md))

    sections.extend(
        [
            "## 2. 重点系统对比（E5 / E8 / E10）",
            "",
            "| 系统 | Score | Macro-F1 | PEM | 句准确率 |",
            "|------|------:|---------:|----:|---------:|",
        ]
    )
    for name in ("E5", "E8", "E10"):
        if name not in focus_metrics:
            sections.append(f"| {name} | — | — | — | — |")
            continue
        m = focus_metrics[name]
        sections.append(
            f"| {name} | {m['score']:.3f} | {m['macro_f1']:.3f} | "
            f"{m['pem']:.3f} | {m['sentence_accuracy']:.3f} |"
        )
    sections.append("")

    sections.extend(["## 3. 混淆矩阵 & 各类指标", ""])
    for name in ("E5", "E8", "E10"):
        if name not in focus_rows:
            continue
        matrix = confusion_matrix(focus_rows[name])
        sections.extend(format_confusion_matrix(matrix, f"{name} 混淆矩阵"))
        sections.extend(format_per_label_table(focus_metrics[name], f"{name} Per-class"))

    sections.extend(format_negative_recall_table(focus_metrics))

    # E9 for collapse comparison in negative recall
    extra_recall: dict[str, dict] = dict(focus_metrics)
    e9_pred = BASELINE / "outputs/dev300_encoder_deberta.jsonl"
    if e9_pred.exists() and "E9" not in extra_recall:
        _rows, e9_m = _build_sentence_rows(gold, e9_pred)
        extra_recall["E9"] = e9_m
    if len(extra_recall) > len(focus_metrics):
        sections.extend(
            ["### 含 E9 塌缩对照", ""]
            + format_negative_recall_table(extra_recall)[2:]
        )

    sections.extend(format_evidence_strata(evidence_all))

    decisions = BASELINE / "outputs/dev300_grace_decisions.jsonl"
    override_lines, _transitions = analyze_e10_overrides(decisions)
    sections.extend(override_lines)
    sections.extend(case_study_candidates(gold, FOCUS_SYSTEMS))

    sections.extend(
        [
            "## 7. 分析要点（模板）",
            "",
            "1. **检索**：E6≈E5，Hybrid 检索已饱和。",
            "2. **多阶段**：P3/P3.5 Macro-F1↑ 但 PEM↓，误伤 Supported。",
            "3. **微调**：E8/E9 类别塌缩；E8 v2a 平衡采样略有改善。",
            "4. **GRACE**：Macro-F1 最高，但 override 激进导致 PEM 崩溃。",
            "5. **提交建议**：官方 Score 最优仍为 **E5（Hybrid + Flat LLM）**。",
            "",
        ]
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(sections), encoding="utf-8")
    print(f"[analyze_report] wrote {out_md}")

    payload = {
        "summary": summary_rows,
        "focus": {
            name: {
                "score": m["score"],
                "macro_f1": m["macro_f1"],
                "pem": m["pem"],
                "sentence_accuracy": m["sentence_accuracy"],
                "per_label": m["per_label"],
                "confusion": confusion_matrix(focus_rows[name]),
            }
            for name, m in focus_metrics.items()
            if name in focus_rows
        },
        "evidence_strata": evidence_all,
        "figures": [str(p) for _, _, p in generated],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[analyze_report] wrote {out_json}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate experiment report analysis")
    p.add_argument("--gold", default=str(DEFAULT_GOLD))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--json", default=str(DEFAULT_JSON))
    p.add_argument("--fig-dir", default=str(DEFAULT_FIG_DIR))
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()
    run_analysis(
        Path(args.gold),
        Path(args.out),
        Path(args.json),
        Path(args.fig_dir),
        with_figures=not args.no_figures,
    )


if __name__ == "__main__":
    main()
