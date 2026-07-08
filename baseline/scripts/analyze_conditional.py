#!/usr/bin/env python3
"""P3.5 convergence analysis: trigger rate, verify utility, error taxonomy."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from src.data_loader import load_jsonl  # noqa: E402


def _gold_label(record, sent_idx: int) -> str | None:
    if sent_idx >= len(record.sentences):
        return None
    types = record.sentences[sent_idx].gold_types
    return types[0] if types else None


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
    n_verified = sum(1 for d in decisions if d.get("verified"))
    n_direct = n_total - n_verified
    n_override = sum(1 for d in decisions if d.get("overridden"))

    trigger_by_flat = Counter(
        d["flat_label"] for d in decisions if d.get("verified")
    )
    trigger_reason = Counter(
        d["trigger"] for d in decisions if d.get("verified")
    )

    flat_correct = final_correct = verify_help = verify_hurt = verify_neutral = 0
    flat_vs_final = Counter()
    gold_flat_confusion: dict[str, Counter] = defaultdict(Counter)
    gold_final_confusion: dict[str, Counter] = defaultdict(Counter)
    verified_outcomes: Counter[str] = Counter()

    for d in decisions:
        rid = d["record_id"]
        si = d["sent_idx"]
        rec = gold_records.get(rid)
        if rec is None:
            continue
        gold = _gold_label(rec, si)
        if gold is None:
            continue

        flat = d["flat_label"]
        final = d["final_label"]
        e5 = None
        if rid in e5_preds and si < len(e5_preds[rid]):
            e5 = e5_preds[rid][si]

        flat_ok = flat == gold
        final_ok = final == gold
        if flat_ok:
            flat_correct += 1
        if final_ok:
            final_correct += 1

        gold_flat_confusion[gold][flat] += 1
        gold_final_confusion[gold][final] += 1
        flat_vs_final[(flat, final)] += 1

        if not d.get("verified"):
            continue

        if not flat_ok and final_ok:
            verify_help += 1
            verified_outcomes["corrected"] += 1
        elif flat_ok and not final_ok:
            verify_hurt += 1
            verified_outcomes["worsened"] += 1
        else:
            verify_neutral += 1
            verified_outcomes["unchanged"] += 1

    trigger_rate = 100.0 * n_verified / n_total if n_total else 0.0
    flat_acc = 100.0 * flat_correct / n_total if n_total else 0.0
    final_acc = 100.0 * final_correct / n_total if n_total else 0.0
    verify_total = verify_help + verify_hurt + verify_neutral
    help_rate = 100.0 * verify_help / verify_total if verify_total else 0.0
    hurt_rate = 100.0 * verify_hurt / verify_total if verify_total else 0.0

    lines = [
        "# P3.5 Convergence Analysis",
        "",
        "## 1. Trigger & throughput",
        f"- total sentences: {n_total}",
        f"- flat_direct: {n_direct} ({100*n_direct/n_total:.1f}%)" if n_total else "",
        f"- verified: {n_verified} ({trigger_rate:.1f}%)",
        f"  - suspected_negative: {trigger_reason.get('suspected_negative', 0)}",
        f"  - low_confidence: {trigger_reason.get('low_confidence', 0)}",
        f"- overrides (flat→final): {n_override}",
        "",
        "## 2. Accuracy (sentence-level)",
        f"- flat accuracy: {flat_acc:.2f}% ({flat_correct}/{n_total})",
        f"- final accuracy: {final_acc:.2f}% ({final_correct}/{n_total})",
        f"- delta final−flat: {final_acc - flat_acc:+.2f} pp",
        "",
        "## 3. Verify utility (verified subset only)",
        f"- corrected (flat wrong → final right): {verify_help}",
        f"- worsened (flat right → final wrong): {verify_hurt}",
        f"- unchanged: {verify_neutral}",
        f"- help rate: {help_rate:.1f}%",
        f"- hurt rate: {hurt_rate:.1f}%",
        f"- net utility: {verify_help - verify_hurt:+d}",
        "",
        "## 4. Who gets verified? (by flat label)",
    ]
    for label, cnt in trigger_by_flat.most_common():
        lines.append(f"- {label}: {cnt}")

    lines += ["", "## 5. Flat→Final transitions (verified only)"]
    for (flat, final), cnt in sorted(
        ((k, v) for k, v in flat_vs_final.items() if k[0] != k[1]),
        key=lambda x: -x[1],
    )[:15]:
        lines.append(f"- {flat} → {final}: {cnt}")

    lines += ["", "## 6. Convergence verdict"]
    if verify_help > verify_hurt and final_acc >= flat_acc:
        lines.append("✅ VERIFY NET POSITIVE — gating may be useful; check Score/PEM on dev300 eval.")
    elif verify_hurt > verify_help:
        lines.append("❌ VERIFY NET NEGATIVE — CE/routing signal likely miscalibrated.")
    else:
        lines.append("⚠️ MIXED — verify neutral dominates; threshold tuning or signal change needed.")

    if e5_preds:
        lines += ["", "## 7. Note", "- E5 pred file provided for reference; flat in P3.5 should match E5 if same retrieval stack."]

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="P3.5 conditional convergence analysis")
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--decisions", required=True)
    p.add_argument("--e5-pred", default=None, help="Optional E5 flat baseline preds")
    p.add_argument("--output", default=None, help="Write report markdown")
    args = p.parse_args()

    report = analyze(
        Path(args.gold),
        Path(args.pred),
        Path(args.decisions),
        Path(args.e5_pred) if args.e5_pred else None,
    )
    print(report)
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"[analyze] wrote {args.output}")


if __name__ == "__main__":
    main()
