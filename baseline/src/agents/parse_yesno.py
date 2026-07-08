"""Parse YES/NO LLM responses."""

from __future__ import annotations


def parse_yes_no(text: str, *, default: bool = False) -> bool:
    t = text.strip().upper()
    if t.startswith("NO") or t == "N":
        return False
    if t.startswith("YES") or t == "Y":
        return True
    if "NOT " in t and "SUPPORT" in t:
        return False
    if "NOT_SUPPORTED" in t.replace(" ", "_"):
        return False
    label = "YES" if default else "NO"
    print(f"[cascade] ambiguous yes/no={text!r}; default {label}")
    return default
