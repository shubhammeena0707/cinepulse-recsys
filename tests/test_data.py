"""Unit and offline ingestion tests for Phase 1 data pipeline."""

from __future__ import annotations

import gzip
import hashlib
import http.server
import threading
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from entertainment_engine.config import DataConfig, Settings, load_config
from entertainment_engine.data.clean import (
    clean_catalog,
    derive_audience_bucket,
    format_display_title,
    ingest_imdb_people,
    ingest_movielens_small_catalog,
    ingest_tmdb_csv,
    parse_multi_value,
    sanitize_rating,
    sanitize_runtime,
    sanitize_votes,
    sanitize_year,
)
from entertainment_engine.data.download import (
    download_file,
    download_imdb,
    download_movielens,
    download_tmdb,
    fetch_tmdb_api_metadata,
)
from entertainment_engine.data.pipeline import run_ingestion
from entertainment_engine.data.schema import validate_catalog
from entertainment_engine.exceptions import DataValidationError, DownloadError


def test_parse_multi_value_and_normalization() -> None:
    assert parse_multi_value("Action, Sci-Fi, Action") == ["Action", "Sci-Fi"]
    assert parse_multi_value(r"\N", default=["Unknown"]) == ["Unknown"]
    assert parse_multi_value(None, default=["Unknown"]) == ["Unknown"]
    assert parse_multi_value(
        "Science Fiction, Drama",
        normalize_map={"Science Fiction": "Sci-Fi"},
    ) == ["Sci-Fi", "Drama"]


def test_sanitize_year_no_2015_wraparound() -> None:
    s = pd.Series(["1999", "2019", "2024", "1800", "2099", r"\N", "bad"])
    out = sanitize_year(s, max_year=2028)
    assert out.iloc[0] == 1999
    assert out.iloc[1] == 2019  # Must NOT wrap 2019 -> 1919
    assert out.iloc[2] == 2024
    assert pd.isna(out.iloc[3])
    assert pd.isna(out.iloc[4])
    assert pd.isna(out.iloc[5])
    assert pd.isna(out.iloc[6])


def test_sanitize_runtime_rating_votes() -> None:
    rt = sanitize_runtime(pd.Series(["136", "0", "-5", "2000", None]))
    assert list(rt.isna()) == [False, True, True, True, True]
    assert rt.iloc[0] == 136

    ratings = sanitize_rating(pd.Series(["8.7", "-0.5", "10.5", None]))
    assert pytest.approx(float(ratings.iloc[0]), rel=1e-5) == 8.7
    assert pd.isna(ratings.iloc[1])
    assert pd.isna(ratings.iloc[2])
    assert pd.isna(ratings.iloc[3])

    votes = sanitize_votes(pd.Series(["1500", "-10", None]))
    assert votes.tolist() == [1500, 0, 0]


def test_clean_catalog_preserves_remakes_and_unrated_and_numeric_titles() -> None:
    raw = pd.DataFrame(
        [
            {
                "tconst": "tt0110357",
                "primaryTitle": "The Lion King",
                "originalTitle": "The Lion King",
                "startYear": "1994",
                "runtimeMinutes": "88",
                "genres": "Animation,Adventure,Drama",
                "averageRating": 8.5,
                "numVotes": 1100000,
            },
            {
                "tconst": "tt6105098",
                "primaryTitle": "The Lion King",
                "originalTitle": "The Lion King",
                "startYear": "2019",
                "runtimeMinutes": "118",
                "genres": "Animation,Adventure,Drama",
                "averageRating": 6.8,
                "numVotes": 270000,
            },
            {
                "tconst": "tt0416449",
                "primaryTitle": 300,  # numeric title quirk
                "originalTitle": 300,
                "startYear": "2006",
                "runtimeMinutes": "117",
                "genres": "Action,Drama",
                "averageRating": 7.6,
                "numVotes": 860000,
            },
            {
                "tconst": "tt9999999",
                "primaryTitle": "Unrated Indie Film",
                "originalTitle": "Unrated Indie Film",
                "startYear": "2023",
                "runtimeMinutes": None,
                "genres": None,
                "averageRating": None,  # unrated MUST be kept!
                "numVotes": 0,
            },
            {
                # Duplicate movie_id should deduplicate keeping higher n_ratings
                "tconst": "tt0110357",
                "primaryTitle": "The Lion King",
                "originalTitle": "The Lion King",
                "startYear": "1994",
                "runtimeMinutes": "88",
                "genres": "Animation",
                "averageRating": 8.5,
                "numVotes": 500,
            },
        ]
    )

    cleaned, stats = clean_catalog(raw)
    validate_catalog(cleaned)

    assert len(cleaned) == 4
    assert stats["shared_title_movies"] == 1
    assert set(cleaned["display_title"]) == {
        "The Lion King (1994)",
        "The Lion King (2019)",
        "300 (2006)",
        "Unrated Indie Film (2023)",
    }
    unrated = cleaned[cleaned["movie_id"] == "tt9999999"].iloc[0]
    assert not bool(unrated["is_rated"])
    assert pd.isna(unrated["avg_rating"])
    assert unrated["genres"] == ["Unknown"]

    lk_1994 = cleaned[cleaned["movie_id"] == "tt0110357"].iloc[0]
    assert lk_1994["n_ratings"] == 1100000


def test_validate_catalog_rejects_bad_data() -> None:
    good = pd.DataFrame(
        [
            {
                "movie_id": "tt0133093",
                "title": "The Matrix",
                "original_title": "The Matrix",
                "display_title": "The Matrix (1999)",
                "year": pd.array([1999], dtype="Int32")[0],
                "runtime_minutes": pd.array([136], dtype="Int32")[0],
                "genres": ["Action", "Sci-Fi"],
                "avg_rating": 8.7,
                "n_ratings": 2000000,
                "is_rated": True,
                "directors": ["Lana Wachowski"],
                "cast": ["Keanu Reeves"],
                "overview": "A hacker learns reality is a simulation.",
                "tagline": "Free your mind.",
                "keywords": ["hacker"],
                "tmdb_id": pd.array([603], dtype="Int64")[0],
                "tmdb_rating": 8.2,
                "tmdb_votes": 25000,
                "tmdb_popularity": 80.0,
                "original_language": "en",
                "audience_bucket": "teen_adult",
            }
        ]
    )
    validate_catalog(good)

    dup = pd.concat([good, good], ignore_index=True)
    with pytest.raises(DataValidationError, match="duplicate movie_id"):
        validate_catalog(dup)

    bad_rating = good.copy()
    bad_rating["avg_rating"] = 12.5
    with pytest.raises(DataValidationError, match="outside"):
        validate_catalog(bad_rating)


def _write_gz_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(header)] + ["\t".join(r) for r in rows]
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def test_chunked_imdb_tmdb_ingestion_and_threshold_stepdown(tmp_path: Path) -> None:
    imdb_dir = tmp_path / "raw" / "imdb"
    _write_gz_tsv(
        imdb_dir / "title.basics.tsv.gz",
        ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "endYear", "runtimeMinutes", "genres"],
        [
            ["tt0001", "movie", "Movie One", "Movie One", "0", "2020", r"\N", "105", "Action,Sci-Fi"],
            ["tt0002", "movie", "Adult Film", "Adult Film", "1", "2020", r"\N", "90", "Drama"],
            ["tt0003", "tvSeries", "TV Show", "TV Show", "0", "2020", r"\N", "45", "Drama"],
            ["tt0004", "movie", 'Quoted "Title', 'Quoted "Title', "0", "2021", r"\N", "95", "Comedy"],
            ["tt0005", "movie", "Low Vote Film", "Low Vote Film", "0", "2022", r"\N", "85", "Drama"],
        ],
    )
    _write_gz_tsv(
        imdb_dir / "title.ratings.tsv.gz",
        ["tconst", "averageRating", "numVotes"],
        [
            ["tt0001", "7.8", "500"],
            ["tt0004", "6.5", "30"],
            ["tt0005", "7.0", "5"],
        ],
    )
    _write_gz_tsv(
        imdb_dir / "title.crew.tsv.gz",
        ["tconst", "directors", "writers"],
        [["tt0001", "nm0001", r"\N"], ["tt0004", "nm0002", r"\N"]],
    )
    _write_gz_tsv(
        imdb_dir / "title.principals.tsv.gz",
        ["tconst", "ordering", "nconst", "category", "job", "characters"],
        [
            ["tt0001", "1", "nm0003", "actor", r"\N", r"\N"],
            ["tt0001", "2", "nm0004", "actress", r"\N", r"\N"],
            ["tt0001", "3", "nm0005", "actor", r"\N", r"\N"],
            ["tt0001", "4", "nm0001", "director", r"\N", r"\N"],
        ],
    )
    _write_gz_tsv(
        imdb_dir / "name.basics.tsv.gz",
        ["nconst", "primaryName", "birthYear", "deathYear", "primaryProfession", "knownForTitles"],
        [
            ["nm0001", "Director A", "1970", r"\N", "director", "tt0001"],
            ["nm0002", "Director B", "1975", r"\N", "director", "tt0004"],
            ["nm0003", "Actor One", "1980", r"\N", "actor", "tt0001"],
            ["nm0004", "Actor Two", "1982", r"\N", "actress", "tt0001"],
            ["nm0005", "Actor Three", "1985", r"\N", "actor", "tt0001"],
        ],
    )

    tmdb_csv = tmp_path / "raw" / "tmdb" / "tmdb.csv"
    tmdb_csv.parent.mkdir(parents=True, exist_ok=True)
    tmdb_csv.write_text(
        "id,imdb_id,overview,tagline,keywords,genres,original_language,popularity,vote_average,vote_count,release_date,runtime\n"
        '101,tt0001,"Space battle","To infinity","space,robots","Science Fiction",en,42.5,7.9,400,2020-05-01,105\n',
        encoding="utf-8",
    )

    settings = Settings(
        data=DataConfig(
            raw_dir=tmp_path / "raw",
            processed_dir=tmp_path / "processed",
            catalog_path=tmp_path / "processed" / "movies.parquet",
            data_quality_report_path=tmp_path / "reports" / "data_quality.md",
            min_votes=100,
            min_catalog_size=2,
            fallback_vote_thresholds=[100, 25, 0],
            top_cast_limit=2,
            chunk_size=2,
            tmdb_local_path=tmdb_csv,
        )
    )

    df, parquet_path = run_ingestion(settings, download=False)
    assert parquet_path.exists()
    assert len(df) == 2  # stepped down from 100 -> 25 to meet min_catalog_size=2
    assert set(df["movie_id"]) == {"tt0001", "tt0004"}

    m1 = df[df["movie_id"] == "tt0001"].iloc[0]
    assert m1["directors"] == ["Director A"]
    assert list(m1["cast"]) == ["Actor One", "Actor Two"]  # capped at top_cast_limit=2
    assert m1["overview"] == "Space battle"

    report_text = (tmp_path / "reports" / "data_quality.md").read_text(encoding="utf-8")
    assert "Data Quality Report" in report_text
    assert "numVotes >= 25" in report_text


def test_download_file_resume_and_checksum(tmp_path: Path) -> None:
    payload = b"0123456789" * 100
    expected_sha = hashlib.sha256(payload).hexdigest()

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                start = int(range_hdr.split("=", 1)[1].split("-")[0])
                body = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dest = tmp_path / "sample.bin"
        part = tmp_path / "sample.bin.part"
        part.write_bytes(payload[:250])  # simulate partial download

        out = download_file(f"http://127.0.0.1:{port}/sample.bin", dest, expected_sha256=expected_sha)
        assert out.read_bytes() == payload
        assert not part.exists()

        # Bad checksum must raise DownloadError
        dest2 = tmp_path / "bad.bin"
        with pytest.raises(DownloadError, match="Checksum mismatch"):
            download_file(f"http://127.0.0.1:{port}/sample.bin", dest2, expected_sha256="0" * 64)
    finally:
        server.shutdown()
        server.server_close()


def test_format_and_audience_helpers_and_config_load() -> None:
    assert format_display_title("The Matrix", 1999) == "The Matrix (1999)"
    assert format_display_title("Mystery", None) == "Mystery (Unknown)"
    assert derive_audience_bucket(["Animation", "Family"]) == "family"
    assert derive_audience_bucket(["Horror", "Thriller"]) == "teen_adult"
    assert derive_audience_bucket(["Drama"]) == "general"

    cfg = load_config("configs/config.yaml")
    assert cfg.data.min_votes == 100
    assert cfg.data.min_catalog_size == 100_000


def test_offline_fixture_and_movielens_small_ingestion() -> None:
    fixture_path = Path("tests/fixtures/movies_sample.parquet")
    assert fixture_path.exists()
    fixture_df = pd.read_parquet(fixture_path)
    assert len(fixture_df) == 2000
    validate_catalog(fixture_df)

    # Confirm remakes and unrated edge cases are present in the offline fixture
    lion_kings = fixture_df[fixture_df["title"] == "The Lion King"]
    assert len(lion_kings) >= 2
    assert (~fixture_df["is_rated"]).any()

    ml_dir = Path("tests/fixtures/movielens_sample")
    ml_raw, steps = ingest_movielens_small_catalog(ml_dir)
    assert steps["movielens_movies_total"] > 0
    cleaned, _ = clean_catalog(ml_raw)
    validate_catalog(cleaned)

    # Phase 1 regression: source-agnostic avg_rating & n_ratings, no imdb_ columns, exact sum
    assert "avg_rating" in cleaned.columns
    assert "n_ratings" in cleaned.columns
    assert not any(col.startswith("imdb_") for col in cleaned.columns)
    ratings_csv = pd.read_csv(ml_dir / "ratings.csv")
    assert int(cleaned["n_ratings"].sum()) == len(ratings_csv)


def test_parse_multi_value_and_clean_edge_cases() -> None:
    assert parse_multi_value(pd.NA, default=["Unknown"]) == ["Unknown"]
    assert parse_multi_value(np.float32(np.nan), default=["Unknown"]) == ["Unknown"]
    assert parse_multi_value(np.array(["Drama", None, "Drama", r"\N"], dtype=object)) == ["Drama"]
    assert parse_multi_value("<NA>", default=["Unknown"]) == ["Unknown"]

    # pd.NA in string-dtype genres must become ["Unknown"], not ["<NA>"]
    raw = pd.DataFrame(
        {
            "tconst": ["tt0001", "tt0002"],
            "primaryTitle": ["Film A", "Film B"],
            "genres": pd.Series([pd.NA, "Action,Action"], dtype="string"),
            "averageRating": [7.5, 8.0],
            "imdb_rating": [7.5, 8.0],
            "numVotes": [100, 200],
            "imdb_votes": [100, 200],
            "release_date": ["2020-05-01", "2021-07-01"],
            "runtime": [95, 110],
            "is_adult": [1, 0],
            "mpaa_rating": [None, "PG"],
        }
    )
    cleaned, _ = clean_catalog(raw)
    validate_catalog(cleaned)
    assert cleaned.columns.is_unique  # no duplicate avg_rating/n_ratings from rename collisions
    row_a = cleaned[cleaned["movie_id"] == "tt0001"].iloc[0]
    row_b = cleaned[cleaned["movie_id"] == "tt0002"].iloc[0]
    assert row_a["genres"] == ["Unknown"]
    assert row_a["year"] == 2020
    assert row_a["runtime_minutes"] == 95
    assert row_a["audience_bucket"] == "adult"
    assert row_b["genres"] == ["Action"]
    assert row_b["audience_bucket"] == "family"

    with pytest.raises(ValueError, match="movie_id"):
        clean_catalog(pd.DataFrame({"title": ["Only Title"]}))


def test_validate_catalog_all_error_branches() -> None:
    base = pd.DataFrame(
        [
            {
                "movie_id": "tt0133093",
                "title": "The Matrix",
                "original_title": "The Matrix",
                "display_title": "The Matrix (1999)",
                "year": pd.array([1999], dtype="Int32")[0],
                "runtime_minutes": pd.array([136], dtype="Int32")[0],
                "genres": ["Action", "Sci-Fi"],
                "avg_rating": 8.7,
                "n_ratings": 2000000,
                "is_rated": True,
                "directors": ["Lana Wachowski"],
                "cast": ["Keanu Reeves"],
                "overview": "Simulation.",
                "tagline": "Free your mind.",
                "keywords": ["hacker"],
                "tmdb_id": pd.array([603], dtype="Int64")[0],
                "tmdb_rating": 8.2,
                "tmdb_votes": 25000,
                "tmdb_popularity": 80.0,
                "original_language": "en",
                "audience_bucket": "teen_adult",
            }
        ]
    )
    with pytest.raises(DataValidationError, match="missing required columns"):
        validate_catalog(base.drop(columns=["overview"]))
    with pytest.raises(DataValidationError, match="empty after cleaning"):
        validate_catalog(base.iloc[0:0])
    for col, val, msg in [
        ("movie_id", "   ", "movie_id"),
        ("title", "", "title"),
        ("n_ratings", -5, "negative"),
        ("year", 1800, "year"),
        ("runtime_minutes", 2000, "runtime_minutes"),
    ]:
        bad = base.copy()
        bad[col] = val
        with pytest.raises(DataValidationError, match=msg):
            validate_catalog(bad)

    bad_genres = base.copy()
    bad_genres["genres"] = ["Action"]  # str instead of list
    with pytest.raises(DataValidationError, match="genres"):
        validate_catalog(bad_genres)


def test_ingest_people_high_ordering_and_empty_targets(tmp_path: Path) -> None:
    assert ingest_imdb_people(tmp_path / "c.gz", tmp_path / "p.gz", tmp_path / "n.gz", set()) == ({}, {})
    assert ingest_tmdb_csv(tmp_path / "tmdb.csv", set()).empty

    imdb_dir = tmp_path / "imdb"
    _write_gz_tsv(imdb_dir / "crew.gz", ["tconst", "directors"], [["tt1", "nm1"]])
    # Actor has ordering=15 (> top_cast_limit * 2) after non-cast crew entries
    _write_gz_tsv(
        imdb_dir / "principals.gz",
        ["tconst", "ordering", "nconst", "category"],
        [
            ["tt1", "1", "nm1", "director"],
            ["tt1", "15", "nm2", "actor"],
            ["tt1", "16", "nm3", "actress"],
        ],
    )
    _write_gz_tsv(
        imdb_dir / "names.gz",
        ["nconst", "primaryName"],
        [["nm1", "Dir One"], ["nm2", "Late Actor"], ["nm3", "Late Actress"]],
    )
    dirs, cast = ingest_imdb_people(
        imdb_dir / "crew.gz",
        imdb_dir / "principals.gz",
        imdb_dir / "names.gz",
        target_tconsts={"tt1"},
        top_cast_limit=2,
    )
    assert dirs == {"tt1": ["Dir One"]}
    assert cast == {"tt1": ["Late Actor", "Late Actress"]}

    tmdb_csv = tmp_path / "tmdb.csv"
    tmdb_csv.write_text(
        "id,imdb_id,vote_count,overview\n1,tt1,10,Low\n2,tt1,500,High\n", encoding="utf-8"
    )
    matched = ingest_tmdb_csv(tmdb_csv, {"tt1"})
    assert len(matched) == 1
    assert matched.iloc[0]["overview"] == "High"

    bad_csv = tmp_path / "bad_tmdb.csv"
    bad_csv.write_text("id,overview\n1,hi\n", encoding="utf-8")
    with pytest.raises(ValueError, match="imdb_id"):
        ingest_tmdb_csv(bad_csv, {"tt1"})


def test_download_helpers_and_api_enrichment_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"hello-movie-data"
    sha = hashlib.sha256(payload).hexdigest()

    class _FakeResp:
        def __init__(self, status_code: int, body: bytes = b"", headers: dict[str, str] | None = None, json_data: Any = None) -> None:
            self.status_code = status_code
            self._body = body
            self.headers = headers or {}
            self._json = json_data

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def iter_bytes(self, chunk_size: int = 1024) -> list[bytes]:
            return [self._body] if self._body else []

        def json(self) -> Any:
            return self._json

    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str, headers: dict[str, str] | None = None) -> _FakeResp:
            calls.append((url, headers or {}))
            if headers and "Range" in headers and url.endswith("stale.bin"):
                return _FakeResp(416)
            if url.endswith("missing.bin"):
                return _FakeResp(404)
            return _FakeResp(200, body=payload, headers={"Content-Length": str(len(payload))})

        def get(self, url: str, params: dict[str, Any] | None = None) -> _FakeResp:
            if "/find/" in url:
                return _FakeResp(200, json_data={"movie_results": [{"id": 555}]})
            return _FakeResp(
                200,
                json_data={
                    "overview": "Plot summary",
                    "tagline": "Tag",
                    "keywords": {"keywords": [{"name": "hero"}]},
                },
            )

    monkeypatch.setattr("entertainment_engine.data.download.httpx.Client", _FakeClient)

    # Stale .part returning 416 must reset and succeed even with max_retries=1
    stale_dest = tmp_path / "stale.bin"
    stale_dest.with_name("stale.bin.part").write_bytes(b"stale-bytes")
    out = download_file("https://example.com/stale.bin", stale_dest, expected_sha256=sha, max_retries=1)
    assert out.read_bytes() == payload
    # Second call uses verified cache without HTTP calls
    prev_calls = len(calls)
    assert download_file("https://example.com/stale.bin", stale_dest, expected_sha256=sha) == stale_dest
    assert len(calls) == prev_calls

    # Corrupt cached file with wrong checksum triggers re-download
    stale_dest.write_bytes(b"corrupted")
    assert download_file("https://example.com/stale.bin", stale_dest, expected_sha256=sha) == stale_dest
    assert stale_dest.read_bytes() == payload

    # Unrecorded existing file gets recorded in manifest
    untracked = tmp_path / "untracked.bin"
    untracked.write_bytes(b"abc")
    assert download_file("https://example.com/untracked.bin", untracked) == untracked

    with pytest.raises(DownloadError, match="HTTP 404"):
        download_file("https://example.com/missing.bin", tmp_path / "missing.bin", max_retries=1)

    # download_imdb / download_tmdb / download_movielens
    cfg = DataConfig(
        raw_dir=tmp_path / "raw",
        movielens_dir=tmp_path / "ml",
        imdb_files=["title.basics.tsv.gz"],
        tmdb_dataset_sha256=sha,
    )
    assert "title.basics.tsv.gz" in download_imdb(cfg)
    assert download_tmdb(cfg).exists()

    cfg_missing_local = DataConfig(tmdb_local_path=tmp_path / "nonexistent.csv")
    with pytest.raises(DownloadError, match="tmdb_local_path"):
        download_tmdb(cfg_missing_local)

    with pytest.raises(DownloadError, match="Unknown MovieLens variant"):
        download_movielens(cfg, variant="unknown")

    # Existing MovieLens directory shortcut
    ml_small_dir = cfg.movielens_dir / "ml-latest-small"
    ml_small_dir.mkdir(parents=True, exist_ok=True)
    (ml_small_dir / "ratings.csv").write_text("userId,movieId,rating,timestamp\n", encoding="utf-8")
    (ml_small_dir / "links.csv").write_text("movieId,imdbId,tmdbId\n", encoding="utf-8")
    assert download_movielens(cfg, variant="small") == ml_small_dir

    # MovieLens zip extraction via mocked download_file
    ml_zip = cfg.movielens_dir / "ml-25m.zip"
    with zipfile.ZipFile(ml_zip, "w") as zf:
        zf.writestr("ml-25m/ratings.csv", "userId,movieId,rating,timestamp\n")
        zf.writestr("ml-25m/links.csv", "movieId,imdbId,tmdbId\n")
    monkeypatch.setattr("entertainment_engine.data.download.download_file", lambda url, dest, **kw: dest)
    assert download_movielens(cfg, variant="25m") == cfg.movielens_dir / "ml-25m"

    # fetch_tmdb_api_metadata
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    assert fetch_tmdb_api_metadata(["tt0001"]) == {}
    enriched = fetch_tmdb_api_metadata(["tt0001"], api_key="fake-key", max_requests=1)
    assert enriched["tt0001"]["overview"] == "Plot summary"
    assert enriched["tt0001"]["keywords"] == ["hero"]


def test_run_ingestion_movielens_and_api_enrich_without_tmdb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ml_fixture = Path("tests/fixtures/movielens_sample")
    ml_target = tmp_path / "ml" / "ml-latest-small"
    ml_target.mkdir(parents=True, exist_ok=True)
    for fname in ("movies.csv", "links.csv", "ratings.csv"):
        (ml_target / fname).write_text((ml_fixture / fname).read_text(encoding="utf-8"), encoding="utf-8")

    settings_ml = Settings(
        data=DataConfig(
            movielens_dir=tmp_path / "ml",
            catalog_path=tmp_path / "processed" / "ml.parquet",
            data_quality_report_path=tmp_path / "reports" / "ml_dq.md",
        )
    )
    df_ml, out_ml = run_ingestion(settings_ml, download=False, source="movielens-small")
    assert out_ml.exists() and len(df_ml) > 0

    with pytest.raises(ValueError, match="Unknown data source"):
        run_ingestion(settings_ml, download=False, source="invalid-source")

    # Test tmdb_api_enrich=True when TMDB CSV is missing (no 'overview' column initially)
    imdb_dir = tmp_path / "raw" / "imdb"
    _write_gz_tsv(
        imdb_dir / "title.basics.tsv.gz",
        ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "runtimeMinutes", "genres"],
        [["tt0001", "movie", "Solo Film", "Solo Film", "0", "2020", "100", "Drama"]],
    )
    _write_gz_tsv(imdb_dir / "title.ratings.tsv.gz", ["tconst", "averageRating", "numVotes"], [["tt0001", "7.5", "200"]])
    _write_gz_tsv(imdb_dir / "title.crew.tsv.gz", ["tconst", "directors"], [["tt0001", r"\N"]])
    _write_gz_tsv(imdb_dir / "title.principals.tsv.gz", ["tconst", "ordering", "nconst", "category"], [])
    _write_gz_tsv(imdb_dir / "name.basics.tsv.gz", ["nconst", "primaryName"], [])

    monkeypatch.setattr(
        "entertainment_engine.data.pipeline.fetch_tmdb_api_metadata",
        lambda ids, max_requests=500: {
            tc: {"tmdb_id": 999, "overview": "API plot", "tagline": "API tag", "keywords": ["indie"]}
            for tc in ids
        },
    )
    settings_imdb = Settings(
        data=DataConfig(
            raw_dir=tmp_path / "raw",
            catalog_path=tmp_path / "processed" / "imdb.parquet",
            data_quality_report_path=tmp_path / "reports" / "imdb_dq.md",
            min_votes=100,
            min_catalog_size=1,
        )
    )
    df_imdb, _ = run_ingestion(settings_imdb, download=False, tmdb_api_enrich=True)
    assert df_imdb.iloc[0]["overview"] == "API plot"
    assert list(df_imdb.iloc[0]["keywords"]) == ["indie"]
