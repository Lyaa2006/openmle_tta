"""Shared numerical helpers for local templates."""
from __future__ import annotations

import warnings
import numpy as np


def positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def masked_mean(values: np.ndarray, min_support: int) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    total = np.where(finite, values, 0.0).sum(axis=0)
    result = np.divide(total, count, out=np.zeros_like(total, dtype=float), where=count >= min_support)
    return result, count


def masked_median(values: np.ndarray, min_support: int) -> tuple[np.ndarray, np.ndarray]:
    count = np.isfinite(values).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(values, axis=0)
    return np.where((count >= min_support) & np.isfinite(median), median, 0.0), count
