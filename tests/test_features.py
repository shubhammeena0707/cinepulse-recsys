"""Unit tests for Phase 2 feature engineering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from entertainment_engine.config import FeaturesConfig, FeatureWeightsConfig
from entertainment_engine.features.build import FeaturePipeline, PeopleEncoder
from entertainment_engine.features.scalers import NumericFeatureEncoder, compute_bayesian_rating
from entertainment_engine.features.text import TextEncoder, compose_text_corpus
from entertainment_engine.index.ann import ANNIndex
from entertainment_engine.index.exact import ExactCosineIndex


def test_bayesian_rating_prevents_low_vote_flukes_and_handles_unrated() -> None:
    ratings = pd.Series([10.0, 8.7, None])
    votes = pd.Series([5, 2_000_000, 0])
    wr = compute_bayesian_rating(ratings, votes, prior_mean=6.5, m=1000.0)
    # 5 votes with 10.0 must be pulled close to prior_mean (~6.517), far below 8.7 with 2M votes
    assert wr[0] < 6.6
    assert wr[1] > 8.69
    # Unrated film receives exactly prior_mean C
    assert pytest.approx(float(wr[2]), rel=1e-5) == 6.5


def test_numeric_encoder_fits_strictly_on_train() -> None:
    train_df = pd.DataFrame(
        [
            {"year": 1990, "runtime_minutes": 100, "avg_rating": 7.0, "n_ratings": 1000},
            {"year": 2010, "runtime_minutes": 120, "avg_rating": 9.0, "n_ratings": 50000},
        ]
    )
    test_df = pd.DataFrame(
        [
            {"year": None, "runtime_minutes": None, "avg_rating": None, "n_ratings": 0},
        ]
    )
    enc = NumericFeatureEncoder(bayesian_m=1000.0, bayesian_m_percentile=None).fit(train_df)
    assert enc.prior_mean_ == pytest.approx(8.0)
    assert enc.year_median_ == pytest.approx(2000.0)
    assert enc.runtime_median_ == pytest.approx(110.0)

    out = enc.transform(test_df)
    assert out.dtype == np.float32
    assert np.isclose(np.linalg.norm(out[0]), 1.0, atol=1e-5)

    # Data-driven bayesian_m adapts to small rating counts instead of collapsing to C
    small_train = pd.DataFrame(
        [
            {"year": 2000, "runtime_minutes": 100, "avg_rating": 9.0, "n_ratings": 50},
            {"year": 2001, "runtime_minutes": 100, "avg_rating": 6.0, "n_ratings": 4},
            {"year": 2002, "runtime_minutes": 100, "avg_rating": 7.0, "n_ratings": 10},
        ]
    )
    enc_auto = NumericFeatureEncoder(bayesian_m=1000.0, bayesian_m_percentile=0.5).fit(small_train)
    assert enc_auto.bayesian_m_ == pytest.approx(10.0)
    wr = enc_auto.score_bayesian_rating(small_train)
    assert wr[0] > 8.5  # high-vote film stays close to 9.0 instead of collapsing to mean ~7.33


def test_text_encoder_tfidf_svd_and_sentence_embedding_flag() -> None:
    df = pd.DataFrame(
        [
            {"overview": "A hacker fights machines in virtual reality.", "keywords": ["hacker", "matrix", "sci-fi"], "tagline": "Free your mind"},
            {"overview": "Toys come to life in a virtual adventure.", "keywords": ["toys", "friendship", "adventure"], "tagline": "Adventure"},
            {"overview": "A thief plants ideas inside dreams in reality.", "keywords": ["dream", "heist", "sci-fi"], "tagline": "Wake up"},
            {"overview": "Dinosaurs escape an island adventure park.", "keywords": ["dinosaur", "island", "adventure"], "tagline": "Prehistoric"},
        ]
    )
    docs = compose_text_corpus(df)
    enc = TextEncoder(min_df=1, max_df=1.0, svd_dims=2, seed=42)
    vecs = enc.fit_transform(docs)
    assert vecs.dtype == np.float32
    assert vecs.shape == (4, 2)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)

    class MockEmbedder:
        def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
            return np.array([[float(i + 1), 1.0, 0.5] for i in range(len(sentences))], dtype=np.float32)

    emb_enc = TextEncoder(use_sentence_embeddings=True, embedder=MockEmbedder())
    emb_vecs = emb_enc.fit_transform(docs)
    assert emb_vecs.shape == (4, 3)
    assert emb_vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(emb_vecs, axis=1), 1.0, atol=1e-5)


def test_feature_pipeline_on_fixture_and_persistence(tmp_path: Path) -> None:
    fixture_df = pd.read_parquet("tests/fixtures/movies_sample.parquet").head(250).copy()
    cfg = FeaturesConfig(
        tfidf_max_features=2000,
        tfidf_min_df=2,
        text_svd_dims=32,
        people_max_features=500,
        people_min_df=1,
        people_svd_dims=16,
        weights=FeatureWeightsConfig(genre=1.0, text=1.5, people=0.5, numeric=0.3),
    )
    pipe = FeaturePipeline(config=cfg, seed=42)
    mat = pipe.fit_transform(fixture_df)

    assert mat.dtype == np.float32
    assert mat.shape[0] == len(fixture_df)
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-4)
    assert set(pipe.block_slices) == {"genre", "text", "people", "numeric"}

    # Verify multi-hot genres: movies with multiple genres have > 1 active genre column
    blocks = pipe.transform_blocks(fixture_df.head(5))
    assert (blocks["genre"] > 0).sum(axis=1).max() > 1

    # Save & reload via joblib and verify identical output
    saved_path = pipe.save(tmp_path / "feature_pipeline.joblib")
    loaded = FeaturePipeline.load(saved_path)
    mat2 = loaded.transform(fixture_df)
    assert np.allclose(mat, mat2, atol=1e-6)


def test_encoders_empty_and_edge_cases(tmp_path: Path) -> None:
    # compute_bayesian_rating handles m=0 and votes=0 without NaN
    wr_zero = compute_bayesian_rating(
        np.array([np.nan, 8.0]), np.array([0.0, 10.0]), prior_mean=6.5, m=0.0
    )
    assert np.all(np.isfinite(wr_zero))
    assert wr_zero[0] == pytest.approx(6.5)
    assert wr_zero[1] == pytest.approx(8.0)

    # NumericFeatureEncoder empty transform & missing columns
    num_enc = NumericFeatureEncoder(bayesian_m=10.0, bayesian_m_percentile=None)
    num_fit = num_enc.fit_transform(
        pd.DataFrame([{"tmdb_rating": 7.0, "tmdb_votes": 50}, {"tmdb_rating": 9.0, "tmdb_votes": 200}])
    )
    assert num_fit.shape == (2, 4)
    assert num_enc.transform(pd.DataFrame(columns=["year", "runtime_minutes"])).shape == (0, 4)

    # compose_text_corpus handles empty df, pd.NA, float nan, and comma-delimited keywords
    assert compose_text_corpus(pd.DataFrame()) == []
    corpus_df = pd.DataFrame(
        {
            "overview": ["Hero saves town", ""],
            "keywords": [pd.NA, np.array(["magic", None, "quest"], dtype=object)],
            "tagline": ["", "Epic"],
        }
    )
    assert compose_text_corpus(corpus_df) == ["Hero saves town", "magic quest Epic"]

    # TextEncoder edge cases: empty corpus, empty transform, no-SVD branch, missing embedder pkg
    empty_text = TextEncoder().fit(["", "   "])
    assert empty_text.transform(["hello"]).shape == (1, 1)
    assert empty_text.transform([]).shape == (0, 1)

    no_svd_text = TextEncoder(min_df=1, max_df=1.0, svd_dims=100)
    v_fit = no_svd_text.fit_transform(["alpha beta", "beta gamma"])
    v_tr = no_svd_text.transform(["alpha beta", "beta gamma"])
    assert np.allclose(v_fit, v_tr, atol=1e-6)
    no_svd_text2 = TextEncoder(min_df=1, max_df=1.0, svd_dims=1).fit(
        ["alpha beta gamma", "beta gamma delta", "gamma delta epsilon"]
    )
    assert no_svd_text2.transform(["alpha beta"]).shape == (1, 1)

    class _DummyEmbedder:
        def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
            return np.ones((len(sentences), 2), dtype=np.float32)

    emb_sep = TextEncoder(use_sentence_embeddings=True, embedder=_DummyEmbedder()).fit(["a", "b"])
    assert emb_sep.transform(["a", "b"]).shape == (2, 2)
    assert emb_sep.transform([]).shape == (0, 2)

    # PeopleEncoder edge cases: null items inside lists, empty df, <2 non-empty docs
    p_enc = PeopleEncoder(min_df=1, svd_dims=4)
    p_df = pd.DataFrame(
        {
            "directors": [["Dir A", None], ["Dir B", np.nan]],
            "cast": [["Actor X"], ["Actor Y"]],
        }
    )
    p_fit = p_enc.fit_transform(p_df)
    p_tr = p_enc.transform(p_df)
    assert np.allclose(p_fit, p_tr, atol=1e-6)
    assert p_enc.transform(p_df.iloc[0:0]).shape[0] == 0

    p_empty = PeopleEncoder().fit(pd.DataFrame({"directors": [[]], "cast": [[]]}))
    assert p_empty.transform(p_df).shape == (2, 1)

    # FeaturePipeline zero-weight / all-zero weight override & empty transform
    pipe = FeaturePipeline(
        FeaturesConfig(
            tfidf_min_df=1,
            tfidf_max_df=1.0,
            text_svd_dims=2,
            people_min_df=1,
            people_svd_dims=2,
        )
    )
    small = pd.DataFrame(
        {
            "genres": [["Action", "Sci-Fi"], ["Drama"], ["Comedy", "Drama"]],
            "overview": ["Space battle", "Quiet life", "Funny road trip"],
            "tagline": ["", "", ""],
            "keywords": [[], [], []],
            "directors": [["Dir A"], ["Dir B"], ["Dir A"]],
            "cast": [["Actor 1"], ["Actor 2"], ["Actor 3"]],
            "year": [2000, 2010, 2020],
            "runtime_minutes": [100, 110, 95],
            "avg_rating": [7.5, 8.0, 6.8],
            "n_ratings": [100, 200, 50],
        }
    )
    m_fit = pipe.fit_transform(small)
    m_tr = pipe.transform(small)
    assert np.allclose(m_fit, m_tr, atol=1e-6)
    assert pipe.transform(small.iloc[0:0]).shape[0] == 0

    all_zero = pipe.transform(
        small, weights_override={"genre": 0.0, "text": 0.0, "people": 0.0, "numeric": 0.0}
    )
    assert np.all(all_zero == 0.0)

    # Invalid joblib object type raises TypeError
    import joblib

    bad_path = tmp_path / "not_pipeline.joblib"
    joblib.dump({"not": "a pipeline"}, bad_path)
    with pytest.raises(TypeError, match="Expected FeaturePipeline"):
        FeaturePipeline.load(bad_path)


def test_exact_and_ann_index_search_and_validation(tmp_path: Path) -> None:
    mat = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.2, 0.98, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    ids = ["m0", "m1", "m2", "m3"]
    exact = ExactCosineIndex(mat, ids)
    assert exact.size == 4 and exact.dim == 3

    # top_k=1 fast-path and all-False mask
    r1, s1 = exact.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=1)
    assert r1.tolist() == [0] and s1[0] == pytest.approx(1.0)
    r_none, s_none = exact.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        mask=np.zeros(4, dtype=bool),
        top_k=2,
    )
    assert len(r_none) == 0 and len(s_none) == 0

    # search_batch with mixed masks (including all-False row) & chunking & unmasked
    queries = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    masks = np.array(
        [
            [False, True, True, True],
            [False, False, False, False],
            [True, True, True, True],
        ],
        dtype=bool,
    )
    b_idx, b_scores = exact.search_batch(queries, masks=masks, top_k=2, chunk=2)
    assert b_idx[0].tolist() == [1, 2]
    assert len(b_idx[1]) == 0 and len(b_scores[1]) == 0
    assert b_idx[2][0] == 3
    u_idx, _ = exact.search_batch(queries, masks=None, top_k=2, chunk=2)
    assert u_idx[0].tolist() == [0, 1]
    assert exact.search_batch(np.empty((0, 3), dtype=np.float32))[0] == []

    # Save & load roundtrip
    exact.save(tmp_path / "idx")
    loaded = ExactCosineIndex.load(tmp_path / "idx")
    assert loaded.movie_ids == ids
    assert np.allclose(loaded.matrix, mat)

    with pytest.raises(ValueError, match="Query dim"):
        exact.search(np.array([1.0, 0.0], dtype=np.float32))

    # ANNIndex search, mask filtering, adaptive retry, and save
    ann = ANNIndex(mat, ids, ef_construction=50, m_links=8, ef_search=20, seed=42)
    assert ann.size == 4 and ann.dim == 3
    ar, ascores = ann.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert ar[0] == 0 and ascores[0] == pytest.approx(1.0, abs=1e-4)

    ar_masked, _ = ann.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        mask=np.array([False, False, False, True], dtype=bool),
        top_k=1,
    )
    assert ar_masked.tolist() == [3]

    ar_empty, _ = ann.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        mask=np.zeros(4, dtype=bool),
        top_k=2,
    )
    assert len(ar_empty) == 0

    ann.save(tmp_path / "ann_idx")
    assert (tmp_path / "ann_idx" / "hnsw_index.bin").exists()

    with pytest.raises(ValueError, match="2D"):
        ANNIndex(np.ones(4, dtype=np.float32), ids)
    with pytest.raises(ValueError, match="Query dim"):
        ann.search(np.array([1.0, 0.0], dtype=np.float32))
