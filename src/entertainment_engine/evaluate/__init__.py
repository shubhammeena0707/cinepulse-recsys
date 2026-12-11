"""Temporal MovieLens evaluation, baselines, ablations, and scalability benchmarks."""

from entertainment_engine.evaluate.metrics import (
    average_precision_at_k,
    catalog_coverage,
    hit_rate_at_k,
    intra_list_diversity,
    ndcg_at_k,
    novelty_at_k,
    precision_at_k,
    recall_at_k,
)
from entertainment_engine.evaluate.run import run_evaluation, run_scalability_benchmarks
from entertainment_engine.evaluate.splits import (
    UserSplit,
    load_movielens_joined,
    temporal_user_split,
)

__all__ = [
    "UserSplit",
    "average_precision_at_k",
    "catalog_coverage",
    "hit_rate_at_k",
    "intra_list_diversity",
    "load_movielens_joined",
    "ndcg_at_k",
    "novelty_at_k",
    "precision_at_k",
    "recall_at_k",
    "run_evaluation",
    "run_scalability_benchmarks",
    "temporal_user_split",
]
