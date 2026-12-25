"""Intervals, resampling and the distance-from-the-floor measure."""
from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean(values, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and a 95% percentile interval, resampling whole units (one value per unit)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(reps, arr.size))
    means = arr[idx].mean(axis=1)
    return (float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def closed_fraction(regret_B1: float, regret_F: float, floor: float) -> float:
    """Fraction of the gap between feasibility-only regret and the floor that a method
    closes; 1 means it sits on the floor, 0 means no better than feasibility only."""
    gap = regret_B1 - floor
    if gap <= 1e-12:
        return float("nan")
    return (regret_B1 - regret_F) / gap
