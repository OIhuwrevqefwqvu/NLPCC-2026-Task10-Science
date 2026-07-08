"""Backward-compatible alias for P3.5 Conditional Verification."""

from .conditional import ConditionalStats, ConditionalVerifier

HybridStats = ConditionalStats
HybridVerifier = ConditionalVerifier

__all__ = ["HybridStats", "HybridVerifier", "ConditionalStats", "ConditionalVerifier"]
