"""Fuse E11 probe verdicts into a single Track 1 label."""

from __future__ import annotations

from src.grace.probes import PROBE_PRIORITY, PROBE_TO_LABEL, ProbeId

from .probe_prompts import VERDICTS


def fuse_probe_verdicts(
    verdicts: dict[ProbeId, str],
    *,
    require_single: bool = True,
) -> str:
    """
    Default Supported; if probes say violated, pick highest-priority label.

    ``require_single``: if multiple probes violated, only use priority order
    (conservative — avoids stacking false negatives).
    """
    violated: list[ProbeId] = []
    for probe_id in PROBE_PRIORITY:
        v = verdicts.get(probe_id, "not_violated")
        if v == "violated":
            violated.append(probe_id)

    if not violated:
        return "Supported"

    if require_single:
        return PROBE_TO_LABEL[violated[0]]

    # Future: multi-label decode if eval allows multi pred (Track 1 needs one)
    return PROBE_TO_LABEL[violated[0]]


def validate_verdicts(verdicts: dict[ProbeId, str]) -> dict[ProbeId, str]:
    out: dict[ProbeId, str] = {}
    for pid, v in verdicts.items():
        out[pid] = v if v in VERDICTS else "not_violated"
    return out
