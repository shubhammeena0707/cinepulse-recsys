"""Ranking and beyond-accuracy evaluation metrics @K."""

from __future__ import annotations

import math

import numpy as np

_MAX_DISCOUNT_TABLE = 256
_LOG2_DISCOUNTS: tuple[float, ...] = tuple(1.0 / math.log2(r + 2) for r in range(_MAX_DISCOUNT_TABLE))


def _discount(rank: int) -> float:
    return _LOG2_DISCOUNTS[rank] if rank < _MAX_DISCOUNT_TABLE else 1.0 / math.log2(rank + 2)


def recall_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    """Fraction of relevant items retrieved in the top-k recommendations."""
    if not relevant or k <= 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def precision_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    """Fraction of top-k recommendations that are relevant."""
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(top_k)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain @k with binary relevance."""
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    dcg = sum(_discount(rank) for rank, item in enumerate(top_k) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(_discount(rank) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    """Average Precision @k for one user."""
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = 0
    sum_prec = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in relevant:
            hits += 1
            sum_prec += hits / rank
    denom = min(len(relevant), k)
    return sum_prec / denom if denom > 0 else 0.0


def hit_rate_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    """1.0 if at least one relevant item appears in top-k, else 0.0."""
    if k <= 0:
        return 0.0
    return 1.0 if any(item in relevant for item in recommended[:k]) else 0.0


def catalog_coverage(all_recommended: list[list[int]], catalog_size: int) -> float:
    """Share of unique catalog items recommended across all evaluated users."""
    if catalog_size <= 0:
        return 0.0
    unique_items = {item for recs in all_recommended for item in recs}
    return len(unique_items) / catalog_size


def intra_list_diversity(recommended: list[int], matrix: np.ndarray) -> float:
    """Average pairwise cosine distance (1 - similarity) among recommended items."""
    n = len(recommended)
    if n < 2:
        return 0.0
    vecs = matrix[recommended]
    # Sum of all pairwise dot products minus diagonal = ||sum(vecs)||^2 - sum(||v_i||^2)
    vec_sum = vecs.sum(axis=0, dtype=np.float64)
    total_dot = float(np.dot(vec_sum, vec_sum))
    diag_dot = float(np.sum(vecs.astype(np.float64) ** 2))
    mean_sim = (total_dot - diag_dot) / (n * (n - 1))
    return float(max(0.0, 1.0 - mean_sim))


def novelty_at_k(recommended: list[int], item_pop_prob: np.ndarray) -> float:
    """Mean self-information (-log2(p)) of recommended items (higher = less popularity bias)."""
    if not recommended:
        return 0.0
    probs = np.clip(item_pop_prob[recommended], 1e-12, 1.0)
    return float(np.mean(-np.log2(probs)))
