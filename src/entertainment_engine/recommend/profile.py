"""User taste profile construction with mean-centered ratings, negative feedback, and batch sparse matmul."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


def _compute_weights(liked_count: int, liked_scores: list[float] | None) -> np.ndarray:
    if liked_scores is None:
        return np.ones(liked_count, dtype=np.float64)
    if len(liked_scores) != liked_count:
        raise ValueError(
            f"scores length ({len(liked_scores)}) must match liked movies length ({liked_count})."
        )
    raw_s = np.asarray(liked_scores, dtype=np.float64)
    if raw_s.size > 0 and not np.all(np.isfinite(raw_s)):
        raise ValueError("scores must contain only finite numbers.")
    if len(raw_s) > 1 and np.std(raw_s) > 1e-6:
        return raw_s - np.mean(raw_s)
    return raw_s - 5.0


def build_user_profile(
    matrix: np.ndarray,
    liked_rows: list[int],
    liked_scores: list[float] | None = None,
    disliked_rows: list[int] | None = None,
) -> np.ndarray:
    """Build an L2-normalized float32 taste vector from liked and disliked movies."""
    if liked_scores is not None and len(liked_scores) != len(liked_rows):
        raise ValueError(
            f"scores length ({len(liked_scores)}) must match liked movies length ({len(liked_rows)})."
        )

    dim = int(matrix.shape[1])
    if not liked_rows and not disliked_rows:
        return np.zeros(dim, dtype=np.float32)

    acc = np.zeros(dim, dtype=np.float64)
    if liked_rows:
        weights = _compute_weights(len(liked_rows), liked_scores)
        acc += weights @ matrix[liked_rows].astype(np.float64)

    if disliked_rows:
        acc -= matrix[disliked_rows].astype(np.float64).sum(axis=0)

    norm = float(np.linalg.norm(acc))
    if norm < 1e-8:
        return np.zeros(dim, dtype=np.float32)
    return (acc / norm).astype(np.float32)


def build_user_profiles_batch(
    matrix: np.ndarray,
    liked_rows_list: list[list[int]],
    liked_scores_list: list[list[float] | None] | None = None,
) -> np.ndarray:
    """Build L2-normalized user profiles for all users via sparse `W @ matrix`."""
    n_users = len(liked_rows_list)
    n_items = int(matrix.shape[0])
    if liked_scores_list is not None and len(liked_scores_list) != n_users:
        raise ValueError(
            f"liked_scores_list length ({len(liked_scores_list)}) must match liked_rows_list ({n_users})."
        )
    if n_users == 0:
        return np.empty((0, int(matrix.shape[1])), dtype=np.float32)

    row_idx: list[int] = []
    col_idx: list[int] = []
    data: list[float] = []
    for u_i, rows in enumerate(liked_rows_list):
        scores = liked_scores_list[u_i] if liked_scores_list is not None else None
        if not rows:
            if scores is not None and len(scores) != 0:
                raise ValueError("scores length must match liked movies length (0).")
            continue
        weights = _compute_weights(len(rows), scores)
        for r, w in zip(rows, weights, strict=True):
            row_idx.append(u_i)
            col_idx.append(int(r))
            data.append(float(w))

    w_mat = csr_matrix((data, (row_idx, col_idx)), shape=(n_users, n_items), dtype=np.float32)
    raw_profiles = np.asarray(w_mat @ matrix, dtype=np.float32)
    return np.asarray(normalize(raw_profiles, norm="l2", copy=False), dtype=np.float32)


def zscore_masked(scores: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Z-score standardize scores over eligible entries (returns 0s if std < 1e-6)."""
    arr = np.asarray(scores, dtype=np.float32)
    sub = arr[mask] if mask is not None else arr
    if sub.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    mean = float(np.mean(sub))
    std = float(np.std(sub))
    if std < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mean) / std).astype(np.float32)
