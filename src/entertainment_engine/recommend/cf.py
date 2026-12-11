"""Sparse Item-Item collaborative filtering and hybrid content/CF score blending."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.preprocessing import normalize

from entertainment_engine.recommend.profile import zscore_masked

logger = logging.getLogger(__name__)


def build_item_user_cf_matrix(
    train_interactions: pd.DataFrame,
    n_items: int,
) -> csr_matrix:
    """Build an L2-normalized sparse `(n_items, n_users)` CF matrix from train interactions."""
    if train_interactions.empty or n_items <= 0:
        return csr_matrix((max(0, n_items), 1), dtype=np.float32)

    items = train_interactions["catalog_row"].to_numpy(dtype=np.int64)
    valid = (items >= 0) & (items < n_items)
    if not valid.any():
        return csr_matrix((n_items, 1), dtype=np.float32)

    if not valid.all():
        filtered = train_interactions.loc[valid]
        items = items[valid]
    else:
        filtered = train_interactions

    users = filtered["user_id"].astype("category").cat.codes.to_numpy()
    vals = np.clip(filtered["rating"].to_numpy(dtype=np.float32) - 2.5, 0.1, 2.5)
    n_users = int(users.max()) + 1
    item_user = csr_matrix((vals, (items, users)), shape=(n_items, n_users), dtype=np.float32)
    return normalize(item_user, norm="l2", axis=1)


def compute_cf_scores(
    item_user: csr_matrix,
    liked_rows: list[int],
    disliked_rows: list[int] | None = None,
    user_item: csr_matrix | None = None,
) -> np.ndarray:
    """Compute per-item CF similarity scores for a user history."""
    n_items, n_users = item_user.shape
    if not liked_rows or n_items == 0 or n_users == 0:
        return np.zeros(n_items, dtype=np.float32)

    valid_liked = [r for r in liked_rows if 0 <= r < n_items]
    if not valid_liked:
        return np.zeros(n_items, dtype=np.float32)

    user_vec = np.asarray(item_user[valid_liked].sum(axis=0)).ravel().astype(np.float32)
    if disliked_rows:
        valid_dis = [r for r in disliked_rows if 0 <= r < n_items]
        if valid_dis:
            user_vec -= 0.5 * np.asarray(item_user[valid_dis].sum(axis=0)).ravel().astype(np.float32)

    if float(np.linalg.norm(user_vec)) < 1e-8:
        return np.zeros(n_items, dtype=np.float32)

    if user_item is not None:
        # Sparse row x user_item only scans rows of active users in user_vec
        nz = np.flatnonzero(user_vec)
        if nz.size == 0:
            return np.zeros(n_items, dtype=np.float32)
        u_sparse = csr_matrix(
            (
                user_vec[nz],
                nz.astype(np.int32),
                np.array([0, nz.size], dtype=np.int32),
            ),
            shape=(1, n_users),
            dtype=np.float32,
        )
        return np.asarray((u_sparse @ user_item).toarray(), dtype=np.float32).ravel()

    return np.asarray(item_user @ user_vec, dtype=np.float32).ravel()


def compute_cf_scores_chunk(
    item_user: csr_matrix,
    user_item: csr_matrix,
    liked_rows_chunk: list[list[int]],
) -> np.ndarray:
    """Compute dense `(chunk_users, n_items)` CF scores via sparse matrix multiply."""
    n_chunk = len(liked_rows_chunk)
    n_items = item_user.shape[0]
    if n_chunk == 0 or n_items == 0 or item_user.shape[1] == 0:
        return np.zeros((n_chunk, n_items), dtype=np.float32)

    r_idx: list[int] = []
    c_idx: list[int] = []
    for u_i, rows in enumerate(liked_rows_chunk):
        for r in rows:
            if 0 <= r < n_items:
                r_idx.append(u_i)
                c_idx.append(int(r))

    if not r_idx:
        return np.zeros((n_chunk, n_items), dtype=np.float32)

    ones = np.ones(len(r_idx), dtype=np.float32)
    p_mat = csr_matrix((ones, (r_idx, c_idx)), shape=(n_chunk, n_items), dtype=np.float32)
    u_mat = p_mat @ item_user
    return np.asarray((u_mat @ user_item).toarray(), dtype=np.float32)


def dynamic_hybrid_alpha(n_positive: int) -> float:
    """Compute adaptive content weight: higher content for short histories, more CF for long ones."""
    return float(np.clip(1.0 - n_positive / 50.0, 0.2, 0.9))


def blend_content_and_cf(
    content_scores: np.ndarray,
    cf_scores: np.ndarray,
    mask: np.ndarray | None = None,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend z-scored content similarity and z-scored CF scores: `alpha * z(content) + (1-alpha) * z(cf)`."""
    z_content = zscore_masked(content_scores, mask=mask)
    z_cf = zscore_masked(cf_scores, mask=mask)
    return (np.float32(alpha) * z_content + np.float32(1.0 - alpha) * z_cf).astype(np.float32)


def hybrid_top_k(
    matrix: np.ndarray,
    profile: np.ndarray,
    item_user: csr_matrix,
    liked_rows: list[int],
    mask: np.ndarray,
    top_k: int = 400,
    alpha: float = 0.5,
    disliked_rows: list[int] | None = None,
    user_item: csr_matrix | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Retrieve top-k candidates using masked hybrid score `alpha*z(content) + (1-alpha)*z(cf)`.

    Returns `(cand_rows, cand_scores, used_cf)`.
    """
    eligible_mask = np.asarray(mask, dtype=bool)
    eligible_count = int(eligible_mask.sum())
    if eligible_count == 0 or top_k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), False

    has_profile = float(np.linalg.norm(profile)) >= 1e-8
    content_scores = (
        (matrix @ np.asarray(profile, dtype=np.float32)).astype(np.float32)
        if has_profile
        else np.zeros(matrix.shape[0], dtype=np.float32)
    )
    cf_scores = compute_cf_scores(
        item_user,
        liked_rows,
        disliked_rows=disliked_rows,
        user_item=user_item,
    )
    used_cf = float(np.max(np.abs(cf_scores))) > 1e-8

    if used_cf and has_profile:
        raw_scores = blend_content_and_cf(content_scores, cf_scores, mask=eligible_mask, alpha=alpha)
    elif used_cf:
        raw_scores = zscore_masked(cf_scores, mask=eligible_mask)
    elif has_profile:
        raw_scores = content_scores
    else:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), False

    masked_scores = np.where(eligible_mask, raw_scores, np.float32(-np.inf))
    k = min(top_k, eligible_count)
    if k < len(masked_scores):
        part_idx = np.argpartition(masked_scores, -k)[-k:]
        order = np.argsort(masked_scores[part_idx])[::-1]
        top_idx = part_idx[order]
    else:
        top_idx = np.argsort(masked_scores)[::-1][:k]

    top_scores = masked_scores[top_idx].astype(np.float32)
    valid = np.isfinite(top_scores)
    return top_idx[valid].astype(np.int64), top_scores[valid], used_cf


def save_cf_matrix(item_user: csr_matrix, artifacts_dir: Path) -> Path:
    """Persist sparse item-user CF matrix as `.npz` inside artifacts_dir."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifacts_dir / "item_user_cf.npz"
    save_npz(out_path, item_user, compressed=True)
    logger.info("Saved sparse CF matrix %s -> %s", item_user.shape, out_path)
    return out_path


def load_cf_matrix(artifacts_dir: Path) -> csr_matrix | None:
    """Load sparse item-user CF matrix if present, else return None."""
    cf_path = artifacts_dir / "item_user_cf.npz"
    if not cf_path.exists():
        return None
    mat: csr_matrix = load_npz(cf_path).tocsr()
    return mat
