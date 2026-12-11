"""Bootstrap confidence intervals and paired significance tests for offline evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    x: np.ndarray | Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute sample mean and two-sided percentile bootstrap CI `(mean, lo, hi)`."""
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}.")
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if arr.size == 1 or np.allclose(arr, arr[0]):
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, lo, hi


def paired_bootstrap_diff(
    a: np.ndarray | Sequence[float],
    b: np.ndarray | Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float, bool]:
    """Compute paired bootstrap CI for `mean(a - b)`, returning `(diff, lo, hi, contains_zero)`."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired arrays must have equal shape, got {arr_a.shape} vs {arr_b.shape}.")
    diff = arr_a - arr_b
    mean_diff, lo, hi = bootstrap_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)
    contains_zero = lo <= 0.0 <= hi
    return mean_diff, lo, hi, contains_zero


def format_ci(mean: float, lo: float, hi: float, decimals: int = 4) -> str:
    """Format `(mean, lo, hi)` as `mean [lo, hi]`."""
    return f"{mean:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"
