"""Unit and integration tests for Phase 3 retrieval, ranking, fallback, and title resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from entertainment_engine.config import FeaturesConfig, RetrievalConfig, Settings
from entertainment_engine.exceptions import AmbiguousTitle, InsufficientCandidates, TitleNotFound
from entertainment_engine.index.exact import ExactCosineIndex
from entertainment_engine.recommend.cf import (
    blend_content_and_cf,
    build_item_user_cf_matrix,
    compute_cf_scores,
    dynamic_hybrid_alpha,
    load_cf_matrix,
    save_cf_matrix,
)
from entertainment_engine.recommend.fallback import recommend_with_fallback
from entertainment_engine.recommend.profile import build_user_profile, build_user_profiles_batch
from entertainment_engine.recommend.rerank import franchise_key
from entertainment_engine.recommend.service import RecommenderService, build_and_save_index


@pytest.fixture(scope="module")
def fixture_service(tmp_path_factory: pytest.TempPathFactory) -> RecommenderService:
    tmp_dir = tmp_path_factory.mktemp("artifacts")
    settings = Settings(
        features=FeaturesConfig(
            tfidf_max_features=3000,
            tfidf_min_df=2,
            text_svd_dims=48,
            people_max_features=1000,
            people_min_df=1,
            people_svd_dims=16,
        ),
        retrieval=RetrievalConfig(artifacts_dir=tmp_dir),
    )
    build_and_save_index(
        settings,
        catalog_path=Path("tests/fixtures/movies_sample.parquet"),
        artifacts_dir=tmp_dir,
    )
    return RecommenderService.from_artifacts(tmp_dir, settings=settings)


def test_exact_index_masks_before_argpartition() -> None:
    matrix = np.eye(5, dtype=np.float32)
    index = ExactCosineIndex(matrix, ["m0", "m1", "m2", "m3", "m4"])
    query = np.array([1.0, 0.8, 0.6, 0.4, 0.2], dtype=np.float32)
    # Mask out top 3 movies (m0, m1, m2) BEFORE cut
    mask = np.array([False, False, False, True, True], dtype=bool)
    rows, scores = index.search(query, mask=mask, top_k=2)
    assert rows.tolist() == [3, 4]
    assert np.allclose(scores, [0.4, 0.2], atol=1e-5)


def test_title_resolution_ambiguity_and_typo_suggestions(fixture_service: RecommenderService) -> None:
    # Exact with year resolves cleanly
    row_1994 = fixture_service.resolver.resolve_one("The Lion King (1994)")
    row_2019 = fixture_service.resolver.resolve_one("The Lion King (2019)")
    assert row_1994 != row_2019

    # Ambiguous title without year asks user to pick
    with pytest.raises(AmbiguousTitle) as exc_amb:
        fixture_service.resolver.resolve_one("The Lion King")
    assert any("1994" in c for c in exc_amb.value.candidates)
    assert any("2019" in c for c in exc_amb.value.candidates)

    # Typo raises TitleNotFound with <= 3 rapidfuzz suggestions
    with pytest.raises(TitleNotFound) as exc_typo:
        fixture_service.resolver.resolve_one("The Matrx")
    assert 1 <= len(exc_typo.value.suggestions) <= 3
    assert any("Matrix" in s for s in exc_typo.value.suggestions)

    # Search returns hits
    hits = fixture_service.resolver.search("Matrix", limit=5)
    assert any(h["display_title"] == "The Matrix (1999)" for h in hits)


def test_guaranteed_ten_recommendations_across_all_scenarios(
    fixture_service: RecommenderService,
) -> None:
    # 1. Standard query: The Matrix (1999)
    res_matrix = fixture_service.recommend(["The Matrix (1999)"], n=10)
    assert len(res_matrix) >= 10
    assert "The Matrix (1999)" not in set(res_matrix["display_title"])
    assert all(isinstance(r, list) and len(r) >= 1 for r in res_matrix["reasons"])
    assert all(res_matrix["closest_liked"] == "The Matrix (1999)")

    # 2. Single liked movie
    res_single = fixture_service.recommend(["Toy Story (1995)"], n=10)
    assert len(res_single) >= 10

    # 3. Obscure low-vote title
    res_obscure = fixture_service.recommend(["Obscure Signal (2018)"], n=10)
    assert len(res_obscure) >= 10

    # 4. Unrated title
    res_unrated = fixture_service.recommend(["Midnight Echoes (2022)"], n=10)
    assert len(res_unrated) >= 10

    # 5. Strict --audience family filter
    res_family = fixture_service.recommend(["Toy Story (1995)"], n=10, audience="family")
    assert len(res_family) >= 10

    # 6. Cold start (empty liked list -> popular_backfill)
    res_cold = fixture_service.recommend([], n=10)
    assert len(res_cold) == 10
    assert set(res_cold["source"]) == {"popular_backfill"}


def test_forced_fallback_chain_returns_at_least_10(fixture_service: RecommenderService) -> None:
    # Force Stage 1 strict year filter to yield < 10 movies (only 2-3 movies in fixture >= 2021)
    # Stage 2/3/4 fallback must top it up to >= 10 and label relaxed / popular_backfill
    res = fixture_service.recommend(
        ["The Matrix (1999)"],
        n=10,
        audience="family",
        year_min=2021,
    )
    assert len(res) == 10
    assert any(src in {"relaxed", "popular_backfill"} for src in res["source"])


def test_rejects_n_less_than_10_and_insufficient_catalog() -> None:
    tiny = pd.read_parquet("tests/fixtures/movies_sample.parquet").head(15).copy()
    svc = RecommenderService.from_catalog(tiny)

    with pytest.raises(ValueError, match="between 10 and 100"):
        svc.recommend(["The Matrix (1999)"], n=5)

    # If fewer than 10 candidates exist after exclusions, raise InsufficientCandidates
    tiny_8 = tiny.head(8).copy()
    svc_8 = RecommenderService.from_catalog(tiny_8)
    with pytest.raises(InsufficientCandidates):
        recommend_with_fallback(
            catalog=svc_8.catalog,
            index=svc_8.index,
            matrix=svc_8.matrix,
            bayesian_ratings=svc_8.bayesian_ratings,
            profile=np.zeros(svc_8.matrix.shape[1], dtype=np.float32),
            seed_rows=[],
            exclude_rows=set(),
            n=10,
        )


def test_mean_centered_profile_dislikes_and_franchise_dedup(
    fixture_service: RecommenderService,
) -> None:
    r_matrix = fixture_service.resolver.resolve_one("The Matrix (1999)")
    r_toy = fixture_service.resolver.resolve_one("Toy Story (1995)")

    # Rating Toy Story 3/10 and Matrix 9/10 -> centered weights [-3, +3]
    prof = build_user_profile(
        fixture_service.matrix,
        liked_rows=[r_matrix, r_toy],
        liked_scores=[9.0, 3.0],
    )
    assert float(np.dot(prof, fixture_service.matrix[r_matrix])) > 0.0
    assert float(np.dot(prof, fixture_service.matrix[r_toy])) < 0.0

    # Single 3/10 rating uses 3 - 5 = -2 -> pulls away from that film
    prof_low = build_user_profile(
        fixture_service.matrix,
        liked_rows=[r_toy],
        liked_scores=[3.0],
    )
    assert float(np.dot(prof_low, fixture_service.matrix[r_toy])) < 0.0

    # Franchise dedup key
    assert franchise_key("Toy Story 2") == "toy story"
    assert franchise_key("The Godfather: Part II") == "the godfather"
    assert franchise_key("Dune: Part Two") == "dune"

    # Explicit disliked movie pushes away
    res_dislike = fixture_service.recommend(
        ["The Matrix (1999)"],
        disliked_movies=["Toy Story (1995)"],
        n=10,
    )
    assert len(res_dislike) == 10
    assert "Toy Story (1995)" not in set(res_dislike["display_title"])


def test_batch_search_and_batch_profiles_equivalence() -> None:
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((50, 16)).astype(np.float32)
    mat = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    index = ExactCosineIndex(mat, [f"m{i}" for i in range(50)])

    queries = rng.standard_normal((5, 16)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    masks = rng.random((5, 50)) > 0.2

    b_rows, b_scores = index.search_batch(queries, masks=masks, top_k=10, chunk=2)
    for i in range(5):
        s_rows, s_scores = index.search(queries[i], mask=masks[i], top_k=10)
        assert b_rows[i].tolist() == s_rows.tolist()
        assert np.allclose(b_scores[i], s_scores, atol=1e-6)

    liked_lists = [[0, 3, 7], [2, 5], [10]]
    scores_lists: list[list[float] | None] = [[10.0, 4.0, 8.0], None, [3.0]]
    batch_profs = build_user_profiles_batch(mat, liked_lists, scores_lists)
    for i, (rows, sc) in enumerate(zip(liked_lists, scores_lists, strict=True)):
        single_prof = build_user_profile(mat, rows, sc)
        assert np.allclose(batch_profs[i], single_prof, atol=1e-5)


def test_cf_score_and_hybrid_service_mode(
    fixture_service: RecommenderService,
    tmp_path: Path,
) -> None:
    interactions = pd.DataFrame(
        [
            {"user_id": 1, "catalog_row": 0, "rating": 5.0},
            {"user_id": 1, "catalog_row": 1, "rating": 4.5},
            {"user_id": 2, "catalog_row": 0, "rating": 4.0},
            {"user_id": 2, "catalog_row": 2, "rating": 5.0},
            {"user_id": 3, "catalog_row": 1, "rating": 4.5},
            {"user_id": 3, "catalog_row": 3, "rating": 5.0},
        ]
    )
    cf_mat = build_item_user_cf_matrix(interactions, n_items=len(fixture_service.catalog))
    cf_scores = compute_cf_scores(cf_mat, liked_rows=[0, 1])
    assert cf_scores.shape == (len(fixture_service.catalog),)
    assert float(cf_scores[2]) > 0.0

    blended = blend_content_and_cf(
        np.arange(len(cf_scores), dtype=np.float32),
        cf_scores,
        alpha=0.5,
    )
    assert blended.dtype == np.float32
    assert dynamic_hybrid_alpha(1) == pytest.approx(0.9)
    assert dynamic_hybrid_alpha(50) == pytest.approx(0.2)

    save_cf_matrix(cf_mat, tmp_path)
    loaded_cf = load_cf_matrix(tmp_path)
    assert loaded_cf is not None

    hybrid_svc = RecommenderService(
        catalog=fixture_service.catalog,
        pipeline=fixture_service.pipeline,
        index=fixture_service.index,
        matrix=fixture_service.matrix,
        bayesian_ratings=fixture_service.bayesian_ratings,
        resolver=fixture_service.resolver,
        settings=fixture_service.settings,
        item_user_cf=loaded_cf,
    )
    r_m = hybrid_svc.resolver.resolve_one("The Matrix (1999)")
    # Build CF linking Matrix + Inception so CF is active for >=2 seeds
    r_i = hybrid_svc.resolver.resolve_one("Inception (2010)")
    inter2 = pd.DataFrame(
        [
            {"user_id": 10, "catalog_row": r_m, "rating": 5.0},
            {"user_id": 10, "catalog_row": r_i, "rating": 5.0},
            {"user_id": 10, "catalog_row": 5, "rating": 5.0},
        ]
    )
    hybrid_svc.item_user_cf = build_item_user_cf_matrix(inter2, n_items=len(hybrid_svc.catalog))
    res_hyb = hybrid_svc.recommend(["The Matrix (1999)", "Inception (2010)"], n=10)
    assert len(res_hyb) == 10
    assert "hybrid" in set(res_hyb["source"])

    # Single seed (<2 liked movies) gracefully falls back to content-only ("similar")
    res_single = hybrid_svc.recommend(["The Matrix (1999)"], n=10)
    assert "similar" in set(res_single["source"])


def test_resolver_edge_cases_accents_and_scored_duplicates() -> None:
    from entertainment_engine.recommend.resolve import TitleResolver, normalize_title

    df = pd.DataFrame(
        {
            "movie_id": ["tt0211915", "tt0133093"],
            "title": ["Amélie", "The Matrix"],
            "display_title": ["Amélie (2001)", "The Matrix (1999)"],
            "year": [2001, 1999],
            "genres": [float("nan"), ["Action", "Sci-Fi"]],
            "n_ratings": [float("nan"), 1000],
        }
    )
    resolver = TitleResolver.from_catalog(df)
    assert normalize_title("Amélie") == "amelie"
    assert resolver.resolve_one("Amelie") == 0
    assert resolver.get_entry(0).n_ratings == 0
    assert resolver.get_entry(0).genres == []
    assert resolver.search("Matrix", limit=0) == []

    rows, merged_scores = resolver.resolve_scored(
        ["The Matrix (1999)", "tt0133093"], scores=[8.0, 10.0]
    )
    assert rows == [1]
    assert merged_scores == [9.0]

    with pytest.raises(ValueError, match="scores length"):
        resolver.resolve_scored(["Amelie"], scores=[8.0, 9.0])


def test_service_missing_artifacts_validation_and_clean_nulls(
    fixture_service: RecommenderService,
    tmp_path: Path,
) -> None:
    empty_dir = tmp_path / "no_artifacts"
    assert not RecommenderService.has_artifacts(empty_dir)
    with pytest.raises(FileNotFoundError, match="build-index"):
        RecommenderService.from_artifacts(empty_dir)

    with pytest.raises(ValueError, match="Unsupported audience"):
        fixture_service.recommend(["The Matrix (1999)"], audience="invalid_audience")

    with pytest.raises(ValueError, match="year_min"):
        fixture_service.recommend(["The Matrix (1999)"], year_min=2020, year_max=2010)

    with pytest.raises(ValueError, match="scores length"):
        fixture_service.recommend([], scores=[9.0])

    with pytest.raises(ValueError, match="finite"):
        fixture_service.recommend(["The Matrix (1999)"], scores=[float("nan")])

    # Search convenience and clean Python None (never NaN) in records
    hits = fixture_service.search("Matrix", limit=3)
    assert len(hits) >= 1

    tiny = pd.read_parquet("tests/fixtures/movies_sample.parquet").head(15).copy()
    tiny.loc[tiny.index[1], "year"] = np.nan
    tiny.loc[tiny.index[1], "avg_rating"] = np.nan
    svc_null = RecommenderService.from_catalog(tiny)
    recs = svc_null.recommend_records(["The Matrix (1999)"], n=10)
    assert len(recs) == 10
    for rec in recs:
        if rec["year"] is not None:
            assert isinstance(rec["year"], int)
        if rec["avg_rating"] is not None:
            assert isinstance(rec["avg_rating"], float) and not np.isnan(rec["avg_rating"])


def test_rerank_non_default_index_hybrid_scores_and_cf_chunk() -> None:
    from entertainment_engine.recommend.cf import compute_cf_scores_chunk
    from entertainment_engine.recommend.rerank import explain_candidate, rerank_candidates

    df = pd.read_parquet("tests/fixtures/movies_sample.parquet").head(20).copy()
    # Non-default index (100..119) to verify positional indexing in explain_candidate & rerank
    df.index = pd.Index(range(100, 120))
    svc = RecommenderService.from_catalog(df)

    closest, reasons = explain_candidate(2, [0], df, svc.matrix)
    assert closest == df.iloc[0]["display_title"]
    assert len(reasons) >= 1

    # Unbounded hybrid z-scores (> 1.0) must preserve candidate ordering instead of clipping flat to 1.0
    cand_rows = np.array([1, 2, 3, 4], dtype=np.int64)
    cand_z = np.array([1.2, 4.5, 2.5, 3.5], dtype=np.float32)
    flat_bayes = np.full(len(df), 5.0, dtype=np.float32)
    ranked = rerank_candidates(
        cand_rows,
        cand_z,
        df,
        svc.matrix,
        flat_bayes,
        seed_rows=[0],
        top_n=4,
        similarity_weight=1.0,
        rating_weight=0.0,
        popularity_weight=0.0,
        mmr_lambda=1.0,
        dedup_franchise=False,
    )
    assert [r.row for r in ranked] == [2, 4, 3, 1]

    # Out-of-bounds catalog_row ignored; user_item & chunk CF match dense CF exactly
    interactions = pd.DataFrame(
        [
            {"user_id": 1, "catalog_row": 0, "rating": 5.0},
            {"user_id": 1, "catalog_row": 2, "rating": 4.5},
            {"user_id": 2, "catalog_row": 0, "rating": 4.0},
            {"user_id": 2, "catalog_row": 5, "rating": 5.0},
            {"user_id": 3, "catalog_row": 999, "rating": 5.0},
        ]
    )
    item_user = build_item_user_cf_matrix(interactions, n_items=len(df))
    user_item = item_user.T.tocsr()
    s_dense = compute_cf_scores(item_user, [0, 2])
    s_sparse = compute_cf_scores(item_user, [0, 2], user_item=user_item)
    assert np.allclose(s_dense, s_sparse, atol=1e-6)

    chunk_scores = compute_cf_scores_chunk(item_user, user_item, [[0, 2], [5]])
    assert chunk_scores.shape == (2, len(df))
    assert np.allclose(chunk_scores[0], s_dense, atol=1e-6)
    assert np.allclose(chunk_scores[1], compute_cf_scores(item_user, [5]), atol=1e-6)


def test_fallback_audience_relaxation_and_genre_backfill() -> None:
    tiny = pd.read_parquet("tests/fixtures/movies_sample.parquet").head(15).copy()
    tiny["audience_bucket"] = "general"
    tiny.loc[tiny.index[:3], "audience_bucket"] = "family"
    svc = RecommenderService.from_catalog(tiny)

    # Strict audience='family' + zero profile skips Stage 1 & 2, triggering Stage 3 genre backfill
    res_genre_bf = recommend_with_fallback(
        catalog=svc.catalog,
        index=svc.index,
        matrix=svc.matrix,
        bayesian_ratings=svc.bayesian_ratings,
        profile=np.zeros(svc.matrix.shape[1], dtype=np.float32),
        seed_rows=[0],
        exclude_rows={0},
        n=10,
        audience="family",
    )
    assert len(res_genre_bf) == 10
    assert "popular_backfill" in set(res_genre_bf["source"])

    # Strict audience='family' with valid profile relaxes from family -> all in Stage 2
    res_aud_relax = svc.recommend([tiny.iloc[0]["display_title"]], n=10, audience="family")
    assert len(res_aud_relax) == 10
    assert "relaxed" in set(res_aud_relax["source"])

    # audience='15-25' exercises teen_adult/general + >=1995 rule
    res_15_25 = svc.recommend([tiny.iloc[0]["display_title"]], n=10, audience="15-25")
    assert len(res_15_25) == 10


def test_cold_start_respects_audience_and_year_filters(fixture_service: RecommenderService) -> None:
    res = fixture_service.recommend([], n=10, audience="family", year_min=2000)
    assert len(res) == 10
    assert set(res["source"]) == {"popular_backfill"}
    assert all(b == "family" for b in res["audience_bucket"])
    assert all(y is not None and y >= 2000 for y in res["year"])

    # When strict year has fewer than 10 family movies, relax year while keeping audience='family'
    res_rel = fixture_service.recommend([], n=10, audience="family", year_min=2024)
    assert len(res_rel) == 10
    assert set(res_rel["source"]) == {"popular_backfill"}
    assert all(b == "family" for b in res_rel["audience_bucket"])
