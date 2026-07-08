#!/usr/bin/env python3
"""E7 Agentic experiment analysis for paper (trigger, override utility, vs E5)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from src.data_loader import load_jsonl  # noqa: E402


def _gold_hit(record, sent_idx: int, pred: str) -> bool:
    if sent_idx >= len(record.sentences):
        return False
    types = record.sentences[sent_idx].gold_types
    return pred in types if types else False


def _load_preds(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            out[obj["id"]] = obj["labels"]
    return out


def _load_decisions(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def analyze(
    gold_path: Path,
    pred_path: Path,
    decisions_path: Path,
    e5_pred_path: Path | None = None,
) -> str:
    gold_records = {r.id: r for r in load_jsonl(gold_path)}
    preds = _load_preds(pred_path)
    e5_preds = _load_preds(e5_pred_path) if e5_pred_path else {}
    decisions = _load_decisions(decisions_path)

    n_total = len(decisions)
    n_direct = sum(1 for d in decisions if d.get("trigger") == "flat_direct")
    n_verified = n_total - n_direct
    n_override = sum(1 for d in decisions if d.get("overridden"))

    trigger_reason = Counter(d.get("trigger", "?") for d in decisions)
    decompose_count = sum(len(d.get("atomic_claims") or []) for d in decisions)

    flat_correct = final_correct = verify_help = verify_hurt = verify_neutral = 0
    flat_vs_final: Counter[tuple[str, str]] = Counter()

    for d in decisions:
        rid = d["record_id"]
        si = d["sent_idx"]
        rec = gold_records.get(rid)
        if rec is None:
            continue

        flat = d["flat_label"]
        final = d["final_label"]
        flat_ok = _gold_hit(rec, si, flat)
        final_ok = _gold_hit(rec, si, final)

        if flat_ok:
            flat_correct += 1
        if final_ok:
            final_correct += 1
        flat_vs_final[(flat, final)] += 1

        if d.get("trigger") == "flat_direct":
            continue

        if not flat_ok and final_ok:
            verify_help += 1
        elif flat_ok and not final_ok:
            verify_hurt += 1
        else:
            verify_neutral += 1

    trigger_rate = 100.0 * n_verified / n_total if n_total else 0.0
    flat_acc = 100.0 * flat_correct / n_total if n_total else 0.0
    final_acc = 100.0 * final_correct / n_total if n_total else 0.0
    verify_total = verify_help + verify_hurt + verify_neutral

    lines = [
        "# E7 Agentic Experiment Analysis",
        "",
        "## 1. Trigger & throughput",
        f"- total sentences: {n_total}",
        f"- flat_direct (= E5 path): {n_direct} ({100*n_direct/n_total:.1f}%)" if n_total else "",
        f"- verify triggered: {n_verified} ({trigger_rate:.1f}%)",
        f"  - suspected_negative: {trigger_reason.get('suspected_negative', 0)}",
        f"  - decompose_verify: {trigger_reason.get('decompose_verify', 0)}",
        f"- overrides (flat→final): {n_override}",
        f"- atomic claims parsed (sum): {decompose_count}",
        "",
        "## 2. Sentence-level accuracy (multi-label gold)",
        f"- flat accuracy: {flat_acc:.2f}% ({flat_correct}/{n_total})",
        f"- agentic final accuracy: {final_acc:.2f}% ({final_correct}/{n_total})",
        f"- delta final−flat: {final_acc - flat_acc:+.2f} pp",
        "",
        "## 3. Verify utility (non-flat_direct only)",
        f"- corrected (flat wrong → final right): {verify_help}",
        f"- worsened (flat right → final wrong): {verify_hurt}",
        f"- unchanged: {verify_neutral}",
        f"- net utility: {verify_help - verify_hurt:+d}",
        "",
        "## 4. Flat→Final transitions (top overrides)",
    ]
    for (flat, final), cnt in sorted(
        ((k, v) for k, v in flat_vs_final.items() if k[0] != k[1]),
        key=lambda x: -x[1],
    )[:15]:
        lines.append(f"- {flat} → {final}: {cnt}")

    if e5_preds:
        e5_correct = 0
        agentic_better = agentic_worse = 0
        for d in decisions:
            rid, si = d["record_id"], d["sent_idx"]
            rec = gold_records.get(rid)
            if rec is None or rid not in e5_preds or si >= len(e5_preds[rid]):
                continue
            e5 = e5_preds[rid][si]
            final = d["final_label"]
            e5_ok = _gold_hit(rec, si, e5)
            final_ok = _gold_hit(rec, si, final)
            if e5_ok:
                e5_correct += 1
            if final_ok and not e5_ok:
                agentic_better += 1
            elif e5_ok and not final_ok:
                agentic_worse += 1
        lines += [
            "",
            "## 5. vs E5 predictions",
            f"- E5 sentence accuracy: {100*e5_correct/n_total:.2f}%" if n_total else "",
            f"- agentic fixes E5 errors: {agentic_better}",
            f"- agentic breaks E5 hits: {agentic_worse}",
            f"- net vs E5: {agentic_better - agentic_worse:+d}",
        ]

    lines += [
        "",
        "## 6. Paper note",
        "- Report official Score/Macro-F1/PEM via `offline_eval/evaluate.py`.",
        "- This report is for ablation / error analysis subsection.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="E7 Agentic paper analysis")
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--decisions", required=True)
    p.add_argument("--e5-pred", default="outputs/dev300_hybrid.jsonl")
    p.add_argument("--output", default="docs/E7_AGENTIC_ANALYSIS.md")
    args = p.parse_args()

    report = analyze(
        Path(args.gold),
        Path(args.pred),
        Path(args.decisions),
        Path(args.e5_pred) if args.e5_pred else None,
    )
    print(report)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"[analyze_agentic] wrote {out}")


if __name__ == "__main__":
    main()
