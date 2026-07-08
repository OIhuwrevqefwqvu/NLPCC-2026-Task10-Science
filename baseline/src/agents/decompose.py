"""Parse atomic claims from decomposition LLM output."""

from __future__ import annotations

import re


def parse_atomic_claims(text: str, fallback: str) -> list[str]:
    """Extract numbered lines; return at least [fallback] if parsing fails."""
    claims: list[str] = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^\d+[\.\)]\s*(.+)", line)
        if m:
            claims.append(m.group(1).strip())
        elif line.startswith("- "):
            claims.append(line[2:].strip())
    if not claims:
        cleaned = text.strip()
        if cleaned:
            claims = [cleaned]
        else:
            claims = [fallback]
    return claims
