"""Balance E11 probe SFT samples (violated vs not_violated per probe)."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from src.grace.probes import PROBE_IDS, ProbeId


def probe_distribution(samples: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in samples:
        pid = row["meta"]["probe_id"]
        verdict = row["meta"]["verdict"]
        key = f"{pid}:{verdict}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def balance_probe_samples(
    samples: list[dict[str, Any]],
    *,
    target_violated_per_probe: int = 120,
    max_not_violated_ratio: float = 2.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Upsample ``violated`` rows per probe; cap ``not_violated`` per probe."""
    rng = random.Random(seed)
    by_key: dict[tuple[ProbeId, str], list[dict[str, Any]]] = defaultdict(list)
    for row in samples:
        pid = row["meta"]["probe_id"]
        verdict = row["meta"]["verdict"]
        by_key[(pid, verdict)].append(row)

    balanced: list[dict[str, Any]] = []
    for probe_id in PROBE_IDS:
        viol_pool = by_key.get((probe_id, "violated"), [])
        clear_pool = by_key.get((probe_id, "not_violated"), [])

        if not viol_pool:
            print(f"[probe-balance] warning: no violated samples for {probe_id}")
        else:
            for _ in range(target_violated_per_probe):
                balanced.append(dict(rng.choice(viol_pool)))

        viol_n = target_violated_per_probe if viol_pool else 0
        cap = max(1, int(viol_n * max_not_violated_ratio)) if viol_n else len(clear_pool)
        if len(clear_pool) > cap:
            pick = rng.sample(clear_pool, cap)
            print(f"[probe-balance] {probe_id} not_violated {len(clear_pool)} -> {cap}")
        else:
            pick = list(clear_pool)
        balanced.extend(dict(r) for r in pick)

    rng.shuffle(balanced)
    print(
        f"[probe-balance] {len(samples)} -> {len(balanced)} "
        f"dist={probe_distribution(balanced)}"
    )
    return balanced
