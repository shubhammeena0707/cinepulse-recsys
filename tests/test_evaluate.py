"""Offline tests for Phase 5 temporal splits, ranking metrics, and evaluation runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from entertainment_engine.config import EvaluationConfig, FeaturesConfig, RetrievalConfig, Settings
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
from entertainment_engine.evaluate.ranker import run_lgbm_ranker_experiment
from entertainment_engine.evaluate.run import run_evaluation, run_scalability_benchmarks
from entertainment_engine.evaluate.splits import (
    load_movielens_joined,
    make_eval_splits,
    temporal_user_split,
)
from entertainment_engine.evaluate.stats import bootstrap_ci, paired_bootstrap_diff
from entertainment_engine.features.build import FeaturePipeline


def test_ranking_and_diversity_metrics() -> None:
    recs = [10, 20, 30, 40]
    rel = {20, 40, 99}
    assert recall_at_k(recs, rel, k=4) == pytest.approx(2 / 3)
    assert precision_at_k(recs, rel, k=4) == pytest.approx(0.5)
    assert hit_rate_at_k(recs, rel, k=4) == 1.0
    assert hit_rate_at_k([1, 2], rel, k=2) == 0.0
    assert 0.0 < ndcg_at_k(recs, rel, k=4) <= 1.0
    assert 0.0 < average_precision_at_k(recs, rel, k=4) <= 1.0
    assert catalog_coverage([[0, 1], [1, 2]], 10) == pytest.approx(0.3)

    ortho = np.eye(4, dtype=np.float32)
    assert intra_list_diversity([0, 1, 2], ortho) == pytest.approx(1.0)
    pop_prob = np.array([0.5, 0.25, 0.125, 0.125])
    assert novelty_at_k([0, 1], pop_prob) == pytest.approx(1.5)


def test_temporal_split_and_offline_evaluation_pipeline(tmp_path: Path) -> None:
    catalog = pd.read_parquet("tests/fixtures/movies_sample.parquet")
    ml_dir = Path("tests/fixtures/movielens_sample")
    joined = load_movielens_joined(ml_dir, catalog)
    assert len(joined) > 0

    val_u, test_u, train_inter = temporal_user_split(
        joined,
        positive_threshold=4.0,
        min_user_ratings=10,
        test_ratio=0.2,
        max_users=30,
        seed=42,
    )
    assert len(val_u) >= 1 and len(test_u) >= 1
    assert not train_inter.empty

    # Global time split prevents future-rating leakage
    val_g, test_g, train_g, meta_g = make_eval_splits(
        joined,
        split_mode="global_time",
        positive_threshold=4.0,
        min_user_ratings=5,
        test_ratio=0.2,
        max_users=30,
        seed=42,
    )
    assert meta_g["split"] in {"global_time", "per_user"}
    assert not train_g.empty

    settings = Settings(
        features=FeaturesConfig(
            tfidf_max_features=1500,
            tfidf_min_df=2,
            text_svd_dims=32,
            people_max_features=500,
            people_min_df=1,
            people_svd_dims=16,
        ),
        retrieval=RetrievalConfig(candidate_pool_size=100),
        evaluation=EvaluationConfig(max_eval_users=20, k=10, random_search_trials=3, split="global_time"),
    )
    report_out = tmp_path / "benchmarks.md"
    res = run_evaluation(
        settings=settings,
        catalog_path=Path("tests/fixtures/movies_sample.parquet"),
        movielens_dir=ml_dir,
        report_path=report_out,
        run_scale_bench=False,
    )
    assert report_out.exists()
    assert (tmp_path / "eval_summary.json").exists()
    text = report_out.read_text(encoding="utf-8")
    assert "Ablation Study" in text
    assert "Paired Test" in text
    assert "User History Length" in text
    assert "What This Evaluation Can and Cannot Prove" in text
    assert len(res["baselines"]) == 4
    assert len(res["ablations"]) == 7


def test_bootstrap_ci_and_paired_diff() -> None:
    mean_c, lo_c, hi_c = bootstrap_ci([5.0, 5.0, 5.0, 5.0], n_boot=200, seed=42)
    assert mean_c == lo_c == hi_c == 5.0

    a = np.array([1.0, 1.2, 0.9, 1.1, 1.3, 1.0])
    b = np.array([0.2, 0.3, 0.1, 0.2, 0.2, 0.1])
    diff, lo, hi, contains_zero = paired_bootstrap_diff(a, b, n_boot=500, seed=42)
    assert diff > 0.7
    assert lo > 0.0 and hi > lo
    assert not contains_zero

    same_diff, s_lo, s_hi, s_zero = paired_bootstrap_diff([1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], n_boot=500, seed=42)
    assert s_lo <= 0.0 <= s_hi
    assert s_zero


def test_lgbm_ranker_optional(tmp_path: Path) -> None:
    catalog = pd.read_parquet("tests/fixtures/movies_sample.parquet")
    joined = load_movielens_joined(Path("tests/fixtures/movielens_sample"), catalog)
    pipe = FeaturePipeline(
        config=FeaturesConfig(tfidf_max_features=1000, tfidf_min_df=2, text_svd_dims=16, people_min_df=1, people_svd_dims=8)
    ).fit(catalog)
    out = run_lgbm_ranker_experiment(
        catalog,
        joined,
        pipe,
        max_users=25,
        pool_size=40,
        chart_path=tmp_path / "imp.png",
    )
    assert out["status"] in {"ok", "skipped"}


def test_scalability_benchmarks_small_sizes() -> None:
    rows = run_scalability_benchmarks(dims=64, sizes=(500, 1000), n_queries=10, seed=42)
    assert len(rows) == 2
    assert rows[0]["catalog_size"] == 500
    assert rows[1]["p95_ms"] >= 0.0


def test_metrics_splits_and_ranker_edge_cases(tmp_path: Path) -> None:
    from entertainment_engine.evaluate.splits import global_time_split

    # k <= 0 should return 0.0 cleanly instead of negative slicing
    assert recall_at_k([1, 2], {1}, k=0) == 0.0
    assert precision_at_k([1, 2], {1}, k=-1) == 0.0
    assert ndcg_at_k([1, 2], {1}, k=-2) == 0.0
    assert average_precision_at_k([1, 2], {1}, k=0) == 0.0
    assert hit_rate_at_k([1, 2], {1}, k=-1) == 0.0

    # Empty ratings handled cleanly across splits and ranker
    empty_ratings = pd.DataFrame(columns=["userId", "movieId", "rating", "timestamp", "catalog_row"])
    v_u, t_u, tr_u = temporal_user_split(empty_ratings)
    assert v_u == [] and t_u == [] and tr_u.empty
    v_g, t_g, tr_g, meta_g = global_time_split(empty_ratings)
    assert v_g == [] and t_g == [] and tr_g.empty and meta_g["cf_train_users"] == 0

    catalog = pd.read_parquet("tests/fixtures/movies_sample.parquet").head(30)
    with pytest.raises(FileNotFoundError, match="links.csv"):
        load_movielens_joined(tmp_path / "missing_ml", catalog)

    pipe = FeaturePipeline(
        config=FeaturesConfig(tfidf_max_features=500, tfidf_min_df=1, text_svd_dims=8, people_min_df=1, people_svd_dims=4)
    ).fit(catalog)
    res_skip = run_lgbm_ranker_experiment(catalog, empty_ratings, pipe, chart_path=None)
    assert res_skip["status"] == "skipped"

    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_ci([1.0, 2.0], n_boot=0)
