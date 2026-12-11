"""Tests for FastAPI endpoints, CLI subcommands, charts, config, and recommend.py."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest
import recommend as legacy_recommend
from fastapi import HTTPException
from fastapi.testclient import TestClient

from entertainment_engine.api import _execute_recommend, create_app
from entertainment_engine.cli import clear_service_cache
from entertainment_engine.cli import main as cli_main
from entertainment_engine.config import (
    DataConfig,
    FeaturesConfig,
    RetrievalConfig,
    Settings,
    load_config,
)
from entertainment_engine.recommend.service import RecommenderService, build_and_save_index


@pytest.fixture(scope="module")
def built_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    art_dir = tmp_path_factory.mktemp("cli_artifacts")
    no_ml_dir = art_dir / "no_ml"
    cfg_path = art_dir / "config.yaml"
    cfg_path.write_text(
        f"""
seed: 42
data:
  movielens_dir: {no_ml_dir.as_posix()}
features:
  tfidf_max_features: 2000
  tfidf_min_df: 2
  text_svd_dims: 32
  people_max_features: 500
  people_min_df: 1
  people_svd_dims: 16
retrieval:
  candidate_pool_size: 100
evaluation:
  max_eval_users: 16
  random_search_trials: 3
""",
        encoding="utf-8",
    )
    settings = Settings(
        data=DataConfig(movielens_dir=no_ml_dir),
        features=FeaturesConfig(
            tfidf_max_features=2000,
            tfidf_min_df=2,
            text_svd_dims=32,
            people_max_features=500,
            people_min_df=1,
            people_svd_dims=16,
        ),
        retrieval=RetrievalConfig(artifacts_dir=art_dir, candidate_pool_size=100),
    )
    build_and_save_index(
        settings,
        catalog_path=Path("tests/fixtures/movies_sample.parquet"),
        artifacts_dir=art_dir,
    )
    return art_dir, cfg_path


def test_fastapi_endpoints(built_artifacts: tuple[Path, Path], tmp_path: Path) -> None:
    art_dir, _ = built_artifacts
    svc = RecommenderService.from_artifacts(art_dir)
    app = create_app(service=svc)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Entertainment Engine" in r_home.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["catalog_size"] == 2000

    r_search = client.get("/search", params={"q": "Matrix", "limit": 5})
    assert r_search.status_code == 200
    assert r_search.json()["count"] >= 1

    r_rec_get = client.get("/recommend", params={"movies": ["The Matrix (1999)"], "n": 10})
    assert r_rec_get.status_code == 200
    assert r_rec_get.json()["count"] == 10

    r_rec = client.post(
        "/recommend",
        json={"liked_movies": ["The Matrix (1999)"], "n": 10, "audience": "all"},
    )
    assert r_rec.status_code == 200
    payload = r_rec.json()
    assert payload["count"] == 10
    assert len(payload["recommendations"]) == 10
    assert "reasons" in payload["recommendations"][0]

    # Typo -> 404 with suggestions
    r_typo = client.post("/recommend", json={"liked_movies": ["The Matrx"], "n": 10})
    assert r_typo.status_code == 404
    assert r_typo.json()["detail"]["error"] == "title_not_found"

    # Ambiguous -> 409 with candidates
    r_amb = client.post("/recommend", json={"liked_movies": ["The Lion King"], "n": 10})
    assert r_amb.status_code == 409
    assert r_amb.json()["detail"]["error"] == "ambiguous_title"

    # n < 10 -> 422
    r_bad_n = client.post("/recommend", json={"liked_movies": ["The Matrix (1999)"], "n": 5})
    assert r_bad_n.status_code == 422

    # Missing artifacts -> graceful 503 instead of crash
    uninit_app = create_app(artifacts_dir=tmp_path / "no_artifacts")
    with TestClient(uninit_app) as uninit_client:
        r_uninit = uninit_client.get("/health")
        assert r_uninit.status_code == 503
        assert r_uninit.json()["status"] == "not_ready"
        r_uninit_rec = uninit_client.post("/recommend", json={"liked_movies": ["The Matrix (1999)"], "n": 10})
        assert r_uninit_rec.status_code == 503


def test_api_recommend_helper_mappings(built_artifacts: tuple[Path, Path]) -> None:
    art_dir, _ = built_artifacts
    svc = RecommenderService.from_artifacts(art_dir)

    resp = _execute_recommend(
        svc,
        liked_movies=["The Matrix (1999)"],
        scores=None,
        disliked_movies=[],
        n=10,
        audience="all",
        year_min=None,
        year_max=None,
    )
    assert resp.count == 10

    with pytest.raises(HTTPException) as exc_404:
        _execute_recommend(
            svc,
            liked_movies=["The Matrx"],
            scores=None,
            disliked_movies=[],
            n=10,
            audience="all",
            year_min=None,
            year_max=None,
        )
    assert exc_404.value.status_code == 404

    with pytest.raises(HTTPException) as exc_409:
        _execute_recommend(
            svc,
            liked_movies=["The Lion King"],
            scores=None,
            disliked_movies=[],
            n=10,
            audience="all",
            year_min=None,
            year_max=None,
        )
    assert exc_409.value.status_code == 409

    with pytest.raises(HTTPException) as exc_422:
        _execute_recommend(
            svc,
            liked_movies=["The Matrix (1999)"],
            scores=None,
            disliked_movies=[],
            n=10,
            audience="all",
            year_min=2020,
            year_max=2000,
        )
    assert exc_422.value.status_code == 422


def test_cli_build_index_recommend_and_evaluate(
    built_artifacts: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_service_cache()
    art_dir, cfg_path = built_artifacts

    # Bare invocation prints help and quickstart
    assert cli_main([]) == 0
    assert "Quickstart" in capsys.readouterr().out

    rc_idx = cli_main(
        [
            "build-index",
            "--config",
            str(cfg_path),
            "--catalog",
            "tests/fixtures/movies_sample.parquet",
            "--artifacts-dir",
            str(tmp_path / "idx2"),
        ]
    )
    assert rc_idx == 0
    capsys.readouterr()

    # Quickstart skips rebuilding when catalog + artifacts already exist
    rc_qs = cli_main(
        [
            "quickstart",
            "--config",
            str(cfg_path),
            "--catalog",
            "tests/fixtures/movies_sample.parquet",
            "--artifacts-dir",
            str(tmp_path / "idx2"),
        ]
    )
    assert rc_qs == 0
    assert "Using existing" in capsys.readouterr().out

    # Status command (human + JSON)
    assert cli_main(["status", "--config", str(cfg_path), "--artifacts-dir", str(art_dir), "--json"]) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["artifacts_ready"] is True

    # Search command
    assert cli_main(["search", "Matrix", "--config", str(cfg_path), "--artifacts-dir", str(art_dir), "--json"]) == 0
    search_payload = json.loads(capsys.readouterr().out)
    assert search_payload["count"] >= 1

    # Recommend JSON and table
    rc_rec = cli_main(
        [
            "recommend",
            "--config",
            str(cfg_path),
            "--artifacts-dir",
            str(art_dir),
            "--movies",
            "The Matrix (1999)",
            "-n",
            "10",
            "--json",
        ]
    )
    assert rc_rec == 0
    parsed = json.loads(capsys.readouterr().out)
    assert len(parsed) >= 10

    rc_table = cli_main(
        [
            "recommend",
            "--config",
            str(cfg_path),
            "--artifacts-dir",
            str(art_dir),
            "--movies",
            "The Matrix (1999)",
            "-n",
            "10",
        ]
    )
    assert rc_table == 0
    assert "Title" in capsys.readouterr().out

    # Missing artifacts fails cleanly in CLI recommend and serve
    missing_art = tmp_path / "missing_art"
    assert cli_main(["recommend", "--config", str(cfg_path), "--artifacts-dir", str(missing_art), "--movies", "Matrix"]) == 1
    assert "quickstart" in capsys.readouterr().err
    assert cli_main(["serve", "--config", str(cfg_path), "--artifacts-dir", str(missing_art)]) == 1
    assert "quickstart" in capsys.readouterr().err

    # Typo exits non-zero cleanly
    rc_err = cli_main(
        [
            "recommend",
            "--config",
            str(cfg_path),
            "--artifacts-dir",
            str(art_dir),
            "--movies",
            "The Matrx",
        ]
    )
    assert rc_err == 1
    capsys.readouterr()

    # Interactive mode loop
    inputs = iter(["search Matrix", "audience family", "n 10", "Toy Story (1995)", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    rc_int = cli_main(["interactive", "--config", str(cfg_path), "--artifacts-dir", str(art_dir)])
    assert rc_int == 0
    int_out = capsys.readouterr().out
    assert "Interactive mode ready" in int_out

    # Evaluate CLI on offline fixtures
    rc_eval = cli_main(
        [
            "evaluate",
            "--config",
            str(cfg_path),
            "--catalog",
            "tests/fixtures/movies_sample.parquet",
            "--movielens-dir",
            "tests/fixtures/movielens_sample",
            "--report",
            str(tmp_path / "eval_report.md"),
            "--skip-scale",
        ]
    )
    assert rc_eval == 0
    assert (tmp_path / "eval_report.md").exists()


def test_charts_cli_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary_path = tmp_path / "eval_summary.json"
    summary_payload = {
        "test_users": 100,
        "baselines": [
            {"model": "Popularity", "ndcg@10": 0.11, "ndcg@10_lo": 0.09, "ndcg@10_hi": 0.13},
        ],
        "ablations": [
            {"model": "Content + MMR", "ndcg@10": 0.10, "ndcg@10_lo": 0.08, "ndcg@10_hi": 0.12},
        ],
        "mmr_sweep": [
            {"mmr_lambda": 0.5, "coverage": 0.05, "ndcg@10": 0.09},
            {"mmr_lambda": 0.75, "coverage": 0.03, "ndcg@10": 0.10},
        ],
        "segments_models": [
            {
                "model": "Content + MMR",
                "rec_decile_share": [0.2, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05],
                "history_buckets": {"<=25": 0.08, "26-60": 0.10, "61-150": 0.11, "150+": 0.12},
            }
        ],
        "scalability": [
            {"kind": "synthetic", "catalog_size": 10000, "p50_ms": 2.0, "p95_ms": 5.0},
            {"kind": "real_catalog", "catalog_size": 2000, "p50_ms": 1.0, "p95_ms": 2.0},
        ],
    }
    summary_path.write_text(json.dumps(summary_payload), encoding="utf-8")
    charts_out = tmp_path / "charts"

    rc = cli_main(
        [
            "charts",
            "--summary",
            str(summary_path),
            "--catalog",
            "tests/fixtures/movies_sample.parquet",
            "--charts-dir",
            str(charts_out),
        ]
    )
    assert rc == 0
    assert "Generated 6 charts" in capsys.readouterr().out
    pngs = sorted(charts_out.glob("*.png"))
    assert len(pngs) == 6
    assert all(p.stat().st_size > 0 for p in pngs)

    # Missing summary file fails cleanly
    rc_missing = cli_main(
        [
            "charts",
            "--summary",
            str(tmp_path / "missing_summary.json"),
            "--catalog",
            "tests/fixtures/movies_sample.parquet",
            "--charts-dir",
            str(charts_out),
        ]
    )
    assert rc_missing == 1
    assert "not found" in capsys.readouterr().err


def test_config_validation_and_main_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(bad_yaml)

    monkeypatch.setattr(sys, "argv", ["entertainment_engine"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("entertainment_engine", run_name="__main__")
    assert exc.value.code == 0
    assert "entertainment-engine" in capsys.readouterr().out


def test_legacy_recommend_py_compatibility(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    df = legacy_recommend.load_and_clean_data("tests/fixtures/movies_sample.parquet")
    small_df = df.head(200).copy()
    _, mat = legacy_recommend.build_features(small_df)
    prof = legacy_recommend.build_profile(["The Matrix (1999)"], small_df, mat, scores=[9.0])
    recs = legacy_recommend.recommend_cosine(
        prof, small_df, mat, exclude_titles=["The Matrix (1999)"], n=10
    )
    assert len(recs) == 10

    knn_recs = legacy_recommend.recommend_knn(["The Matrix (1999)"], small_df, mat, k=10)
    assert len(knn_recs) == 10

    # Legacy CLI with --method knn and --json
    rc_knn = legacy_recommend.main(
        [
            "--data",
            "tests/fixtures/movies_sample.parquet",
            "--movies",
            "The Matrix (1999)",
            "--method",
            "knn",
            "-n",
            "10",
            "--json",
        ]
    )
    assert rc_knn == 0
    assert len(json.loads(capsys.readouterr().out)) == 10

    # --method knn with --year-min/--year-max must respect year bounds via service path
    rc_knn_year = legacy_recommend.main(
        [
            "--data",
            "tests/fixtures/movies_sample.parquet",
            "--movies",
            "The Matrix (1999)",
            "--method",
            "knn",
            "--year-min",
            "2005",
            "-n",
            "10",
            "--json",
        ]
    )
    assert rc_knn_year == 0
    knn_year_recs = json.loads(capsys.readouterr().out)
    assert len(knn_year_recs) == 10
    assert all((r.get("year") or 0) >= 2005 for r in knn_year_recs if r.get("source") == "similar")

    # Missing file error handling
    with pytest.raises(FileNotFoundError):
        legacy_recommend.load_and_clean_data(tmp_path / "missing.parquet")

    rc_missing = legacy_recommend.main(
        [
            "--data",
            str(tmp_path / "missing.parquet"),
            "--movies",
            "The Matrix (1999)",
        ]
    )
    assert rc_missing == 1
    assert "Error:" in capsys.readouterr().err

    # Also test legacy JSON ingestion path
    sample_json = pd.DataFrame(
        [
            {
                "Title": f"Movie {i}",
                "Release Date": "Jun 12 2005",
                "Major Genre": "Action",
                "IMDB Rating": 7.0 + (i % 3) * 0.5,
                "IMDB Votes": 1000 + i,
            }
            for i in range(15)
        ]
    )
    tmp_json = Path("tests/fixtures/_tmp_legacy_test.json")
    try:
        sample_json.to_json(tmp_json, orient="records")
        cleaned_legacy = legacy_recommend.load_and_clean_data(tmp_json)
        assert len(cleaned_legacy) == 15
    finally:
        tmp_json.unlink(missing_ok=True)
