"""Shared numeric input validation helpers for the overtake package."""

from __future__ import annotations

import numpy as np


def require_positive(value: float, name: str) -> float:
    """Validate that a numeric input is finite and strictly positive."""
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {value!r}")
    return val


def require_non_negative(value: float, name: str) -> float:
    """Validate that a numeric input is finite and non-negative."""
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return val
