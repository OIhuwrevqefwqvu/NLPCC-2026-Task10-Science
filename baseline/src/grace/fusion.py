"""Asymmetric fusion for GRACE."""

from __future__ import annotations

from .probes import PROBE_PRIORITY, PROBE_TO_LABEL
from .witness import ProbeResult


def fuse_probe_results(
    probe_results: list[ProbeResult],
    *,
    require_witness: bool = True,
) -> str:
    """Return final Track 1 label; default Supported when no valid violation."""
    violated: list[ProbeResult] = []
    for result in probe_results:
        eff = result.effective_verdict if require_witness else result.verdict
        if eff == "violated":
            if require_witness and not result.witness_valid:
                continue
            violated.append(result)

    if not violated:
        return "Supported"

    def _priority(p: ProbeResult) -> int:
        key = p.probe.upper()
        try:
            return PROBE_PRIORITY.index(key)
        except ValueError:
            return len(PROBE_PRIORITY)

    winner = min(violated, key=_priority)
    return PROBE_TO_LABEL.get(winner.probe.upper(), "Supported")
