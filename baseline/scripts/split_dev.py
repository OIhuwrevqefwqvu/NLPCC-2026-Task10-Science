#!/usr/bin/env python3
"""Create a fixed train/dev split from traindev JSONL."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dev-size", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    records = load_jsonl(Path(args.source))
    rng = random.Random(args.seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)

    dev_idx = set(indices[: args.dev_size])
    dev = [records[i] for i in sorted(dev_idx, key=lambda x: indices.index(x))]
    # preserve shuffled dev order
    dev = [records[i] for i in indices[: args.dev_size]]
    train = [records[i] for i in indices[args.dev_size :]]

    out = Path(args.output_dir)
    write_jsonl(out / "dev.jsonl", dev)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(
        out / "split_meta.jsonl",
        [{"seed": args.seed, "dev_size": len(dev), "train_size": len(train)}],
    )

    print(f"[split] seed={args.seed} dev={len(dev)} train={len(train)}")
    print(f"[split] dev -> {out / 'dev.jsonl'}")
    print(f"[split] train -> {out / 'train.jsonl'}")


if __name__ == "__main__":
    main()
