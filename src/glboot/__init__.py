"""glboot -- GL-scheme bootstrapping research prototype (Python/numpy, CPU, RNS).

Reference implementation of paper 2026-956 "Efficient Bootstrapping in FHE for
Matrix Arithmetic", as the baseline for continuous-value functional
bootstrapping. Design docs: docs/PLAN.md, docs/DESIGN.md, docs/REFERENCE_NOTES.md,
docs/B1_trace_normalization.md, docs/B3_level_budget.md.

This package does NOT import desilofhe (core is dependency-isolated; desilofhe is
an optional EvalMod oracle only).
"""
from __future__ import annotations

__all__ = ["params", "rns", "oracle", "backend", "ring"]
