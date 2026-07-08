#!/usr/bin/env python3
"""E10 GRACE experiment analysis (trigger, witness, override utility, vs E5)."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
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
            obj = __import__("json").loads(line)
            out[obj["id"]] = obj["labels"]
    return out


def _load_decisions(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(__import__("json").loads(line))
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
    triggers = Counter(d.get("trigger", "?") for d in decisions)
    n_override = sum(1 for d in decisions if d.get("overridden"))
    n_witness_rejected = sum(
        1
        for d in decisions
        for pr in d.get("probe_results") or []
        if pr.get("verdict") == "violated" and not pr.get("witness_valid")
    )

    flat_correct = final_correct = verify_help = verify_hurt = 0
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

        if flat != final:
            if not flat_ok and final_ok:
                verify_help += 1
            elif flat_ok and not final_ok:
                verify_hurt += 1

    probe_counts = Counter()
    for d in decisions:
        for p in d.get("probes_requested") or []:
            probe_counts[p] += 1

    e5_fix = e5_break = 0
    if e5_preds:
        for d in decisions:
            rid = d["record_id"]
            si = d["sent_idx"]
            rec = gold_records.get(rid)
            if rec is None or rid not in e5_preds:
                continue
            e5 = e5_preds[rid][si] if si < len(e5_preds[rid]) else "Supported"
            final = d["final_label"]
            e5_ok = _gold_hit(rec, si, e5)
            final_ok = _gold_hit(rec, si, final)
            if not e5_ok and final_ok:
                e5_fix += 1
            elif e5_ok and not final_ok:
                e5_break += 1

    lines = [
        "# E10 GRACE Experiment Analysis",
        "",
        f"> decisions={n_total} pred={pred_path.name}",
        "",
        "## 1. Trigger distribution",
        "",
    ]
    for k, v in triggers.most_common():
        pct = 100.0 * v / n_total if n_total else 0
        lines.append(f"- `{k}`: {v} ({pct:.1f}%)")

    lines.extend(
        [
            "",
            "## 2. Probe activation",
            "",
        ]
    )
    for k, v in probe_counts.most_common():
        lines.append(f"- `{k}`: {v}")

    lines.extend(
        [
            "",
            "## 3. Override & witness",
            "",
            f"- overrides: {n_override}",
            f"- witness rejected (violated→insufficient): {n_witness_rejected}",
            "",
            "## 4. Sentence-level accuracy (multi-label gold)",
            "",
            f"- flat correct: {flat_correct}/{n_total}",
            f"- final correct: {final_correct}/{n_total}",
            f"- verify help (flat wrong→final right): {verify_help}",
            f"- verify hurt (flat right→final wrong): {verify_hurt}",
            f"- net utility: {verify_help - verify_hurt}",
            "",
            "## 5. Top flat→final transitions",
            "",
        ]
    )
    for (flat, final), cnt in flat_vs_final.most_common(8):
        if flat != final:
            lines.append(f"- {flat} → {final}: {cnt}")

    if e5_preds:
        lines.extend(
            [
                "",
                "## 6. vs E5",
                "",
                f"- grace fixes E5 errors: {e5_fix}",
                f"- grace breaks E5 hits: {e5_break}",
                f"- net vs E5: {e5_fix - e5_break}",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze E10 GRACE decisions")
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--decisions", required=True)
    p.add_argument("--e5", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    report = analyze(
        Path(args.gold),
        Path(args.pred),
        Path(args.decisions),
        Path(args.e5) if args.e5 else None,
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"[analyze_grace] wrote {out}")
    else:
        print(report)


if __name__ == "__main__":
    main()
