"""Class-balanced resampling for LoRA SFT (E8 v2)."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from src.labels import TRACK1_LABELS

NEGATIVE_LABELS = [lb for lb in TRACK1_LABELS if lb != "Supported"]


def label_distribution(samples: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {lb: 0 for lb in TRACK1_LABELS}
    for row in samples:
        lb = row["meta"]["training_label"]
        counts[lb] = counts.get(lb, 0) + 1
    return counts


def balance_oversample_negatives(
    samples: list[dict[str, Any]],
    *,
    target_per_negative: int = 150,
    max_supported_ratio: float = 4.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Upsample each negative class to ``target_per_negative`` (with replacement).
    Subsample Supported to at most ``max_supported_ratio * total_negatives``.
    """
    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in samples:
        by_label[row["meta"]["training_label"]].append(row)

    balanced: list[dict[str, Any]] = []
    for label in NEGATIVE_LABELS:
        pool = by_label.get(label, [])
        if not pool:
            print(f"[lora-balance] warning: no samples for {label}")
            continue
        for _ in range(target_per_negative):
            balanced.append(rng.choice(pool))

    neg_total = len(balanced)
    supported_pool = by_label.get("Supported", [])
    cap = max(1, int(neg_total * max_supported_ratio))
    if len(supported_pool) > cap:
        supported_pick = rng.sample(supported_pool, cap)
        print(
            f"[lora-balance] subsample Supported {len(supported_pool)} -> {cap} "
            f"(ratio={max_supported_ratio})"
        )
    else:
        supported_pick = list(supported_pool)
    balanced.extend(supported_pick)
    rng.shuffle(balanced)

    dist = label_distribution(balanced)
    print(
        f"[lora-balance] {len(samples)} -> {len(balanced)} "
        f"neg_target={target_per_negative} dist={dist}"
    )
    return balanced
