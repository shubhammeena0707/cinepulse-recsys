"""Chunked ingestion, cleaning rules, and data-quality reporting."""

from __future__ import annotations

import gzip
import logging
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from entertainment_engine.data.schema import CATALOG_COLUMNS

logger = logging.getLogger(__name__)

TMDB_GENRE_NORMALIZE: dict[str, str] = {
    "Science Fiction": "Sci-Fi",
    "TV Movie": "TV Movie",
}

FAMILY_SAFE_GENRES = {"Family", "Animation"}
MATURE_GENRES = {"Horror", "Crime", "Thriller", "War", "Film-Noir"}


def _is_scalar_na(val: Any) -> bool:
    """Fast null/NaN check for scalar values (avoids pd.isna dispatch on common paths)."""
    if val is None or val is pd.NA:
        return True
    if isinstance(val, (float, np.floating)):
        return math.isnan(float(val))
    return False


def parse_multi_value(
    val: Any,
    sep: str = ",",
    default: list[str] | None = None,
    normalize_map: dict[str, str] | None = None,
) -> list[str]:
    """Parse a delimited string or sequence into a deduplicated list of clean strings."""
    items: list[str] = []
    if _is_scalar_na(val):
        items = []
    elif isinstance(val, (list, tuple, np.ndarray)):
        for elem in val:
            if _is_scalar_na(elem):
                continue
            text = str(elem).strip()
            if text and text != r"\N" and text.lower() not in {"nan", "<na>"}:
                items.append(text)
    elif pd.isna(val):
        items = []
    else:
        text = str(val).strip()
        if text and text != r"\N" and text.lower() not in {"nan", "<na>"}:
            items = [
                part.strip()
                for part in text.split(sep)
                if part.strip() and part.strip() != r"\N"
            ]

    if normalize_map and items:
        items = [normalize_map.get(item, item) for item in items]

    if len(items) <= 1:
        deduped = items
    else:
        # Deduplicate while preserving order
        seen: set[str] = set()
        deduped = []
        for item in items:
            if item not in seen:
                seen.add(item)
                deduped.append(item)

    if not deduped and default is not None:
        return list(default)
    return deduped


def sanitize_year(series: pd.Series, max_year: int | None = None) -> pd.Series:
    """Parse release years into nullable Int32 within [1888, current_year + 2].

    Unlike the legacy `year > 2015 -> year - 100` heuristic, no wrap-around
    mutation is applied so modern releases (2016+) remain accurate.
    """
    upper = max_year if max_year is not None else datetime.now(UTC).year + 2
    numeric = (
        series
        if pd.api.types.is_numeric_dtype(series.dtype)
        else pd.to_numeric(series, errors="coerce")
    )
    if not pd.api.types.is_numeric_dtype(series.dtype) and numeric.isna().all():
        non_null = series.dropna()
        if not non_null.empty and non_null.astype(str).str.len().gt(4).any():
            numeric = pd.to_datetime(series, errors="coerce").dt.year
    valid = numeric.where((numeric >= 1888) & (numeric <= upper))
    return valid.round().astype("Int32")


def sanitize_runtime(series: pd.Series) -> pd.Series:
    """Parse runtime in minutes into nullable Int32 within (0, 1440]."""
    numeric = (
        series
        if pd.api.types.is_numeric_dtype(series.dtype)
        else pd.to_numeric(series, errors="coerce")
    )
    valid = numeric.where((numeric > 0) & (numeric <= 1440))
    return valid.round().astype("Int32")


def sanitize_rating(series: pd.Series) -> pd.Series:
    """Parse ratings into float32 within [0.0, 10.0], preserving missing values."""
    numeric = (
        series
        if pd.api.types.is_numeric_dtype(series.dtype)
        else pd.to_numeric(series, errors="coerce")
    )
    valid = numeric.where((numeric >= 0.0) & (numeric <= 10.0))
    return valid.astype("float32")


def sanitize_votes(series: pd.Series) -> pd.Series:
    """Parse vote counts into non-negative int64 (missing -> 0)."""
    numeric = (
        series
        if pd.api.types.is_numeric_dtype(series.dtype)
        else pd.to_numeric(series, errors="coerce")
    )
    return numeric.fillna(0).clip(lower=0).round().astype("int64")


def format_display_title(title: str, year: Any) -> str:
    """Format a movie title with its release year as 'Title (Year)'."""
    if _is_scalar_na(year) or pd.isna(year):
        return f"{title} (Unknown)"
    return f"{title} ({int(year)})"


def derive_audience_bucket(
    genres: list[str],
    mpaa_rating: str | None = None,
    is_adult: bool = False,
) -> str:
    """Derive a coarse audience bucket from certificate/MPAA if available, else genres.

    Limitation: IMDb non-commercial datasets do not expose MPAA certificates, so
    for most catalog entries this falls back to a genre-based heuristic.
    """
    if is_adult:
        return "adult"
    if mpaa_rating:
        norm = mpaa_rating.strip().upper()
        if norm in {"G", "PG"}:
            return "family"
        if norm in {"PG-13", "R", "NC-17"}:
            return "teen_adult"
    genre_set = set(genres)
    if (genre_set & FAMILY_SAFE_GENRES) and not (genre_set & MATURE_GENRES):
        return "family"
    if genre_set & MATURE_GENRES:
        return "teen_adult"
    return "general"


def clean_catalog(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and normalize a merged IMDb/TMDB movie DataFrame.

    Cleaning rules:
    1. Key exclusively by `movie_id` (IMDb `tconst`); NEVER drop duplicates on `title`.
    2. Preserve unrated films (`imdb_rating` / `tmdb_rating` missing); mark `is_rated`.
    3. Parse multi-genre strings (`"Action,Sci-Fi"`) into deduplicated lists.
    4. Validate numeric bounds for year `[1888, current+2]`, runtime `(0, 1440]`,
       ratings `[0, 10]`, and votes `>= 0` without legacy `year > 2015` wrapping.
    5. Format `display_title` as `"Title (Year)"`.
    """
    df = raw_df.copy(deep=False)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    rename_map = {
        "tconst": "movie_id",
        "primarytitle": "title",
        "originaltitle": "original_title",
        "startyear": "year",
        "runtimeminutes": "runtime_minutes",
        # In imdb-tmdb mode avg_rating/n_ratings come from IMDb title.ratings;
        # in movielens-small/movielens mode they are aggregated from MovieLens ratings.csv.
        "averagerating": "avg_rating",
        "numvotes": "n_ratings",
        "imdb_rating": "avg_rating",
        "imdb_votes": "n_ratings",
        "vote_average": "tmdb_rating",
        "vote_count": "tmdb_votes",
        "popularity": "tmdb_popularity",
    }
    existing_cols = set(df.columns)
    rename_dict: dict[str, str] = {}
    for k, v in rename_map.items():
        if k in existing_cols and v not in existing_cols:
            rename_dict[k] = v
            existing_cols.add(v)
    if rename_dict:
        df = df.rename(columns=rename_dict)

    raw_rows = len(df)
    stats: dict[str, Any] = {"raw_rows": raw_rows}

    if "movie_id" not in df.columns or "title" not in df.columns:
        raise ValueError("Input DataFrame must contain 'movie_id' (or 'tconst') and 'title' columns.")

    # Drop only rows missing primary key or title
    mid_s = df["movie_id"].astype("string").str.strip()
    title_s = df["title"].astype("string").str.strip()
    valid_mask = (
        mid_s.notna()
        & (mid_s != "")
        & (mid_s != r"\N")
        & title_s.notna()
        & (title_s != "")
        & (title_s != r"\N")
    )
    df = df.loc[valid_mask].copy()
    df["movie_id"] = mid_s.loc[valid_mask].astype(str)
    df["title"] = title_s.loc[valid_mask].astype(str)
    stats["after_required_keys"] = len(df)

    # Coerce string columns cleanly
    if "original_title" in df.columns:
        orig = df["original_title"].astype("string").str.strip()
        orig = orig.where(orig.notna() & (orig != "") & (orig != r"\N"), df["title"])
        df["original_title"] = orig.astype(str)
    else:
        df["original_title"] = df["title"]

    # Votes and ratings (do NOT drop unrated films!)
    n_rows = len(df)
    df["n_ratings"] = (
        sanitize_votes(df["n_ratings"])
        if "n_ratings" in df.columns
        else pd.Series(0, index=df.index, dtype="int64")
    )
    df["avg_rating"] = (
        sanitize_rating(df["avg_rating"])
        if "avg_rating" in df.columns
        else pd.Series(np.nan, index=df.index, dtype="float32")
    )
    df["tmdb_votes"] = (
        sanitize_votes(df["tmdb_votes"])
        if "tmdb_votes" in df.columns
        else pd.Series(0, index=df.index, dtype="int64")
    )
    df["tmdb_rating"] = (
        sanitize_rating(df["tmdb_rating"])
        if "tmdb_rating" in df.columns
        else pd.Series(np.nan, index=df.index, dtype="float32")
    )
    df["tmdb_popularity"] = (
        pd.to_numeric(df["tmdb_popularity"], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .astype("float32")
        if "tmdb_popularity" in df.columns
        else pd.Series(0.0, index=df.index, dtype="float32")
    )

    if "tmdb_id" in df.columns:
        df["tmdb_id"] = pd.to_numeric(df["tmdb_id"], errors="coerce").round().astype("Int64")
    else:
        df["tmdb_id"] = pd.Series(pd.NA, index=df.index, dtype="Int64")

    # Sort descending by n_ratings and deduplicate ONLY by movie_id (never by title!)
    if df["movie_id"].is_unique:
        order = np.argsort(-df["n_ratings"].to_numpy(dtype=np.int64), kind="mergesort")
        df = df.iloc[order]
    else:
        df = df.sort_values("n_ratings", ascending=False, kind="mergesort").drop_duplicates(
            subset=["movie_id"], keep="first"
        )
    stats["after_movie_id_dedup"] = len(df)
    n_rows = len(df)

    # Year & runtime with TMDB fallbacks if IMDb field is missing
    year_series = (
        sanitize_year(df["year"])
        if "year" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="Int32")
    )
    if "release_date" in df.columns:
        year_series = year_series.fillna(sanitize_year(df["release_date"]))
    df["year"] = year_series

    runtime_series = (
        sanitize_runtime(df["runtime_minutes"])
        if "runtime_minutes" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="Int32")
    )
    if "runtime" in df.columns:
        runtime_series = runtime_series.fillna(sanitize_runtime(df["runtime"]))
    df["runtime_minutes"] = runtime_series

    df["is_rated"] = (df["avg_rating"].notna() | df["tmdb_rating"].notna()).to_numpy(dtype=bool)

    # Genres: IMDb primary, TMDB fallback (memoized for repeated genre strings)
    imdb_genres_list = df["genres"].tolist() if "genres" in df.columns else [None] * n_rows
    tmdb_genres_list = df["tmdb_genres"].tolist() if "tmdb_genres" in df.columns else [None] * n_rows
    genre_cache: dict[tuple[Any, Any], tuple[str, ...]] = {}
    parsed_genres: list[list[str]] = []
    for g_imdb, g_tmdb in zip(imdb_genres_list, tmdb_genres_list, strict=True):
        key_ok = isinstance(g_imdb, (str, type(None))) or g_imdb is pd.NA
        key_ok = key_ok and (isinstance(g_tmdb, (str, type(None))) or g_tmdb is pd.NA)
        if key_ok:
            key = (None if g_imdb is pd.NA else g_imdb, None if g_tmdb is pd.NA else g_tmdb)
            cached = genre_cache.get(key)
            if cached is None:
                parsed = parse_multi_value(g_imdb, normalize_map=TMDB_GENRE_NORMALIZE)
                if not parsed:
                    parsed = parse_multi_value(g_tmdb, normalize_map=TMDB_GENRE_NORMALIZE)
                cached = tuple(parsed) if parsed else ("Unknown",)
                genre_cache[key] = cached
            parsed_genres.append(list(cached))
        else:
            parsed = parse_multi_value(g_imdb, normalize_map=TMDB_GENRE_NORMALIZE)
            if not parsed:
                parsed = parse_multi_value(g_tmdb, normalize_map=TMDB_GENRE_NORMALIZE)
            parsed_genres.append(parsed if parsed else ["Unknown"])
    df["genres"] = parsed_genres

    # People & text fields
    for col in ("directors", "cast", "keywords"):
        if col in df.columns:
            df[col] = [
                [] if _is_scalar_na(v) else parse_multi_value(v) for v in df[col].tolist()
            ]
        else:
            df[col] = [[] for _ in range(n_rows)]

    for col in ("overview", "tagline", "original_language"):
        if col in df.columns:
            s = df[col].astype("string").str.strip()
            s = s.where(s.notna() & (s != r"\N") & (s.str.lower() != "nan"), "")
            df[col] = s.astype(str)
        else:
            df[col] = ""

    df["display_title"] = [
        f"{t} (Unknown)" if _is_scalar_na(y) else f"{t} ({int(y)})"
        for t, y in zip(df["title"].tolist(), df["year"].tolist(), strict=True)
    ]

    mpaa_col = df["mpaa_rating"].tolist() if "mpaa_rating" in df.columns else [None] * n_rows
    adult_col = (
        pd.to_numeric(df["is_adult"], errors="coerce").fillna(0).astype(int).astype(bool).tolist()
        if "is_adult" in df.columns
        else [False] * n_rows
    )
    bucket_cache: dict[tuple[tuple[str, ...], str | None, bool], str] = {}
    buckets: list[str] = []
    for g, m, a in zip(parsed_genres, mpaa_col, adult_col, strict=True):
        m_str = None if _is_scalar_na(m) else str(m)
        b_key = (tuple(g), m_str, a)
        b_val = bucket_cache.get(b_key)
        if b_val is None:
            b_val = derive_audience_bucket(g, mpaa_rating=m_str, is_adult=a)
            bucket_cache[b_key] = b_val
        buckets.append(b_val)
    df["audience_bucket"] = buckets

    df = df[CATALOG_COLUMNS].reset_index(drop=True)
    unique_titles = int(df["title"].nunique())
    stats["final_rows"] = len(df)
    stats["unrated_rows"] = int((~df["is_rated"]).sum())
    stats["unique_titles"] = unique_titles
    stats["shared_title_movies"] = int(len(df) - unique_titles)
    return df, stats


def ingest_imdb_basics_and_ratings(
    basics_path: Path,
    ratings_path: Path,
    min_votes: int = 100,
    min_catalog_size: int = 100_000,
    fallback_thresholds: list[int] | None = None,
    chunk_size: int = 250_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream IMDb title.basics and title.ratings, enforcing >= min_catalog_size movies."""
    _ = chunk_size  # kept for signature compatibility
    steps: dict[str, Any] = {
        "imdb_basics_total": 0,
        "imdb_movies_only": 0,
        "imdb_non_adult_movies": 0,
    }

    tconsts: list[str] = []
    primary_titles: list[str | None] = []
    original_titles: list[str | None] = []
    start_years: list[str | None] = []
    runtimes: list[str | None] = []
    genres_list: list[str | None] = []

    with gzip.open(basics_path, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        idx_t = header.index("tconst")
        idx_type = header.index("titleType")
        idx_prim = header.index("primaryTitle")
        idx_orig = header.index("originalTitle")
        idx_adult = header.index("isAdult")
        idx_year = header.index("startYear")
        idx_rt = header.index("runtimeMinutes")
        idx_gen = header.index("genres")
        min_len = max(idx_t, idx_type, idx_prim, idx_orig, idx_adult, idx_year, idx_rt, idx_gen) + 1

        total_rows = 0
        movie_rows = 0
        non_adult_rows = 0
        for line in f:
            total_rows += 1
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < min_len:
                continue
            if parts[idx_type] != "movie":
                continue
            movie_rows += 1
            if parts[idx_adult] != "0":
                continue
            tc = parts[idx_t]
            if not tc or tc == r"\N":
                continue
            non_adult_rows += 1
            tconsts.append(tc)
            pt = parts[idx_prim]
            ot = parts[idx_orig]
            sy = parts[idx_year]
            rm = parts[idx_rt]
            gn = parts[idx_gen]
            primary_titles.append(None if not pt or pt == r"\N" else pt)
            original_titles.append(None if not ot or ot == r"\N" else ot)
            start_years.append(None if not sy or sy == r"\N" else sy)
            runtimes.append(None if not rm or rm == r"\N" else rm)
            genres_list.append(None if not gn or gn == r"\N" else gn)

    steps["imdb_basics_total"] = total_rows
    steps["imdb_movies_only"] = movie_rows
    steps["imdb_non_adult_movies"] = non_adult_rows
    logger.info(
        "IMDb title.basics: total=%d -> movies=%d -> non-adult=%d",
        total_rows,
        movie_rows,
        non_adult_rows,
    )

    movie_tconst_set = set(tconsts)
    ratings_map: dict[str, tuple[float, int]] = {}
    ratings_total = 0
    with gzip.open(ratings_path, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        idx_t = header.index("tconst")
        idx_r = header.index("averageRating")
        idx_v = header.index("numVotes")
        min_len = max(idx_t, idx_r, idx_v) + 1
        for line in f:
            ratings_total += 1
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < min_len:
                continue
            tc = parts[idx_t]
            if tc not in movie_tconst_set:
                continue
            try:
                avg_r = float(parts[idx_r]) if parts[idx_r] != r"\N" else float("nan")
            except ValueError:
                avg_r = float("nan")
            try:
                nv = int(parts[idx_v]) if parts[idx_v] != r"\N" else 0
            except ValueError:
                nv = 0
            ratings_map[tc] = (avg_r, nv)

    steps["imdb_ratings_total"] = ratings_total

    n_movies = len(tconsts)
    avg_arr = np.full(n_movies, np.nan, dtype=np.float32)
    votes_arr = np.zeros(n_movies, dtype=np.int64)
    for i, tc in enumerate(tconsts):
        entry = ratings_map.get(tc)
        if entry is not None:
            avg_arr[i] = entry[0]
            votes_arr[i] = entry[1]

    thresholds = fallback_thresholds or [min_votes, 50, 25, 10, 5, 0]
    if min_votes not in thresholds:
        thresholds = [min_votes] + [t for t in thresholds if t < min_votes]
    candidate_thresholds = sorted({t for t in thresholds if t <= min_votes}, reverse=True)

    chosen_threshold = min_votes
    for thresh in candidate_thresholds:
        chosen_threshold = thresh
        count = int(np.count_nonzero(votes_arr >= thresh))
        if count >= min_catalog_size:
            break
        logger.warning(
            "numVotes >= %d yielded %d movies (< %d); lowering threshold.",
            thresh,
            count,
            min_catalog_size,
        )

    keep_indices = np.flatnonzero(votes_arr >= chosen_threshold)
    filtered = pd.DataFrame(
        {
            "tconst": pd.Series([tconsts[i] for i in keep_indices], dtype="string"),
            "primaryTitle": pd.Series([primary_titles[i] for i in keep_indices], dtype="string"),
            "originalTitle": pd.Series([original_titles[i] for i in keep_indices], dtype="string"),
            "startYear": pd.Series([start_years[i] for i in keep_indices], dtype="string"),
            "runtimeMinutes": pd.Series([runtimes[i] for i in keep_indices], dtype="string"),
            "genres": pd.Series([genres_list[i] for i in keep_indices], dtype="string"),
            "averageRating": avg_arr[keep_indices],
            "numVotes": votes_arr[keep_indices],
        }
    )

    steps["chosen_min_votes"] = chosen_threshold
    steps["after_min_votes_filter"] = len(filtered)
    logger.info(
        "Filtered catalog with numVotes >= %d -> %d movies",
        chosen_threshold,
        len(filtered),
    )
    return filtered, steps


def ingest_imdb_people(
    crew_path: Path,
    principals_path: Path,
    names_path: Path,
    target_tconsts: set[str],
    top_cast_limit: int = 5,
    chunk_size: int = 250_000,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Stream title.crew, title.principals, and name.basics to extract directors & top cast.

    Uses line-by-line gzip streaming on raw tab-delimited fields so multi-million-row
    files (like title.principals.tsv.gz) filter in minimal memory without constructing
    intermediate DataFrames for non-matching titles.
    """
    _ = chunk_size  # kept for signature compatibility
    if not target_tconsts:
        return {}, {}

    director_ids: dict[str, list[str]] = {}
    with gzip.open(crew_path, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        idx_t = header.index("tconst")
        idx_d = header.index("directors")
        min_len = max(idx_t, idx_d) + 1
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < min_len:
                continue
            tconst = parts[idx_t]
            if tconst not in target_tconsts:
                continue
            dirs = parts[idx_d]
            if dirs and dirs != r"\N":
                nconsts = [d.strip() for d in dirs.split(",") if d.strip()]
                if nconsts:
                    director_ids[tconst] = nconsts

    cast_ids_by_title: dict[str, list[str]] = {}
    if top_cast_limit > 0:
        cast_by_title_ord: dict[str, list[tuple[int, str]]] = {}
        cast_categories = {"actor", "actress", "self"}
        with gzip.open(principals_path, "rt", encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\r\n").split("\t")
            idx_t = header.index("tconst")
            idx_o = header.index("ordering")
            idx_n = header.index("nconst")
            idx_c = header.index("category")
            min_len = max(idx_t, idx_o, idx_n, idx_c) + 1
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < min_len:
                    continue
                tconst = parts[idx_t]
                if tconst not in target_tconsts:
                    continue
                if parts[idx_c] not in cast_categories:
                    continue
                nconst = parts[idx_n]
                if not nconst or nconst == r"\N":
                    continue
                try:
                    ord_val = int(parts[idx_o])
                except ValueError:
                    ord_val = 999
                cast_by_title_ord.setdefault(tconst, []).append((ord_val, nconst))

        for tconst, pairs in cast_by_title_ord.items():
            pairs.sort(key=lambda x: x[0])
            bucket: list[str] = []
            for _ord, nconst in pairs:
                if nconst not in bucket:
                    bucket.append(nconst)
                    if len(bucket) >= top_cast_limit:
                        break
            if bucket:
                cast_ids_by_title[tconst] = bucket

    # Keep only nconsts that survived the top_cast_limit cap or appear as directors
    active_nconsts: set[str] = set()
    for nlist in director_ids.values():
        active_nconsts.update(nlist)
    for nlist in cast_ids_by_title.values():
        active_nconsts.update(nlist)

    name_map: dict[str, str] = {}
    if active_nconsts:
        with gzip.open(names_path, "rt", encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\r\n").split("\t")
            idx_n = header.index("nconst")
            idx_p = header.index("primaryName")
            min_len = max(idx_n, idx_p) + 1
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < min_len:
                    continue
                nconst = parts[idx_n]
                if nconst not in active_nconsts:
                    continue
                name = parts[idx_p].strip()
                if name and name != r"\N":
                    name_map[nconst] = name

    directors_resolved = {
        t: [name_map[n] for n in nlist if n in name_map]
        for t, nlist in director_ids.items()
    }
    cast_resolved = {
        t: [name_map[n] for n in nlist if n in name_map]
        for t, nlist in cast_ids_by_title.items()
    }
    logger.info(
        "Resolved people names for %d directors-mapped and %d cast-mapped movies (%d names).",
        len(directors_resolved),
        len(cast_resolved),
        len(name_map),
    )
    return directors_resolved, cast_resolved


def ingest_tmdb_csv(
    tmdb_path: Path,
    target_tconsts: set[str],
    chunk_size: int = 100_000,
) -> pd.DataFrame:
    """Stream TMDB CSV in chunks, filtering to movies matching target IMDb IDs."""
    if not target_tconsts:
        return pd.DataFrame(columns=["tconst"])

    header = pd.read_csv(tmdb_path, nrows=0).columns.tolist()
    id_col = "imdb_id" if "imdb_id" in header else ("tconst" if "tconst" in header else None)
    if id_col is None:
        raise ValueError(f"TMDB CSV {tmdb_path} has neither 'imdb_id' nor 'tconst' column.")

    desired = [
        id_col,
        "id",
        "overview",
        "tagline",
        "keywords",
        "genres",
        "original_language",
        "popularity",
        "vote_average",
        "vote_count",
        "release_date",
        "runtime",
    ]
    usecols = [c for c in desired if c in header]

    chunks: list[pd.DataFrame] = []
    reader = pd.read_csv(
        tmdb_path,
        usecols=usecols,
        dtype={id_col: "string"},
        low_memory=False,
        chunksize=chunk_size,
    )
    for chunk in reader:
        chunk[id_col] = chunk[id_col].str.strip()
        sub = chunk[chunk[id_col].isin(target_tconsts)]
        if not sub.empty:
            chunks.append(sub)

    if not chunks:
        return pd.DataFrame(columns=["tconst"])

    tmdb_df = pd.concat(chunks, ignore_index=True)
    tmdb_df = tmdb_df.rename(
        columns={
            id_col: "tconst",
            "id": "tmdb_id",
            "genres": "tmdb_genres",
        }
    )
    if not tmdb_df["tconst"].is_unique:
        if "vote_count" in tmdb_df.columns:
            vc = pd.to_numeric(tmdb_df["vote_count"], errors="coerce").fillna(0).to_numpy()
            tmdb_df = tmdb_df.iloc[np.argsort(-vc, kind="mergesort")]
        tmdb_df = tmdb_df.drop_duplicates(subset=["tconst"], keep="first")
    tmdb_df = tmdb_df.reset_index(drop=True)
    logger.info("Matched %d IMDb movies with TMDB metadata.", len(tmdb_df))
    return tmdb_df


def _null_or_empty_rate(series: pd.Series) -> float:
    """Compute fraction of rows that are null, empty string, empty list, or ['Unknown']."""
    total = len(series)
    if total == 0:
        return 0.0

    dtype = series.dtype
    if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        return float(series.isna().sum()) / total
    if isinstance(dtype, pd.StringDtype):
        na_or_empty = series.isna() | (series.str.strip() == "")
        return float(na_or_empty.sum()) / total

    missing_count = 0
    for val in series.tolist():
        if _is_scalar_na(val):
            missing_count += 1
        elif isinstance(val, (list, tuple, np.ndarray)):
            if len(val) == 0 or (len(val) == 1 and val[0] == "Unknown"):
                missing_count += 1
        elif isinstance(val, str):
            if val.strip() == "":
                missing_count += 1
        elif pd.isna(val):
            missing_count += 1
    return missing_count / total


def generate_data_quality_report(
    step_counts: dict[str, Any],
    cleaned_df: pd.DataFrame,
    report_path: Path,
) -> Path:
    """Write a markdown data-quality summary report with step counts and null rates."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        "# Data Quality Report",
        "",
        f"Generated: {generated_at}",
        "",
        "## 1. Ingestion & Filtering Funnel",
        "",
        "| Stage | Row Count | Notes |",
        "| :--- | ---: | :--- |",
    ]
    stage_notes = {
        "imdb_basics_total": "All titles in IMDb `title.basics.tsv.gz`",
        "imdb_movies_only": "Filtered to `titleType == 'movie'`",
        "imdb_non_adult_movies": "Filtered to `isAdult == 0`",
        "imdb_ratings_total": "Rows in IMDb `title.ratings.tsv.gz`",
        "after_min_votes_filter": f"Filtered to `numVotes >= {step_counts.get('chosen_min_votes', 'N/A')}`",
        "tmdb_matched_rows": "Movies matched to TMDB metadata on `tconst == imdb_id`",
        "movielens_movies_total": "Movies in MovieLens `movies.csv` (lightweight source)",
        "movielens_ratings_total": "User ratings aggregated from MovieLens `ratings.csv`",
        "movielens_unique_users": "Distinct MovieLens users",
        "raw_rows": "Merged catalog before cleaning",
        "after_required_keys": "After dropping rows missing `movie_id` or `title`",
        "after_movie_id_dedup": "After deduplicating on `movie_id` (remakes preserved)",
        "final_rows": "Final cleaned Parquet catalog",
    }
    for key, note in stage_notes.items():
        if key in step_counts:
            lines.append(f"| `{key}` | {int(step_counts[key]):,} | {note} |")

    lines.extend(
        [
            "",
            "## 2. Catalog Summary",
            "",
            f"- **Total Movies:** {len(cleaned_df):,}",
            f"- **Unique `movie_id` (`tconst`):** {cleaned_df['movie_id'].nunique():,}",
            f"- **Unique Titles:** {cleaned_df['title'].nunique():,}",
            f"- **Movies Sharing a Title (remakes / same-name films preserved):** {len(cleaned_df) - cleaned_df['title'].nunique():,}",
            f"- **Rated Movies (`is_rated=True`):** {int(cleaned_df['is_rated'].sum()):,}",
            f"- **Unrated Movies (`is_rated=False`, retained with Bayesian fallback):** {int((~cleaned_df['is_rated']).sum()):,}",
        ]
    )
    if cleaned_df["year"].notna().any():
        lines.append(
            f"- **Year Range:** {int(cleaned_df['year'].min())} – {int(cleaned_df['year'].max())}"
        )

    lines.extend(
        [
            "",
            "## 3. Column Null / Empty Rates (Post-Cleaning)",
            "",
            "| Column | Dtype | Missing / Empty Count | Missing / Empty Rate |",
            "| :--- | :--- | ---: | ---: |",
        ]
    )
    total = len(cleaned_df)
    for col in cleaned_df.columns:
        rate = _null_or_empty_rate(cleaned_df[col])
        count = round(rate * total)
        lines.append(f"| `{col}` | `{cleaned_df[col].dtype}` | {count:,} | {rate:.2%} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote data quality report to %s", report_path)
    return report_path


_ML_TITLE_YEAR_RE = re.compile(r"^(?P<title>.+?)\s*\((?P<year>\d{4})\)\s*$")
_ML_TRAILING_ARTICLE_RE = re.compile(r"^(?P<body>.+?),\s*(?P<article>The|A|An)\s*$", re.IGNORECASE)


def ingest_movielens_small_catalog(ml_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a raw catalog DataFrame from MovieLens (`movies.csv`, `links.csv`, `ratings.csv`, `tags.csv`).

    Useful for lightweight local development and testing without downloading multi-GB IMDb/TMDB dumps.
    """
    movies = pd.read_csv(ml_dir / "movies.csv")
    links = pd.read_csv(ml_dir / "links.csv", dtype={"imdbId": "string"})
    ratings = pd.read_csv(
        ml_dir / "ratings.csv",
        usecols=["movieId", "rating"],
        dtype={"movieId": "int32", "rating": "float32"},
    )
    tags_path = ml_dir / "tags.csv"
    tags = (
        pd.read_csv(tags_path, usecols=["movieId", "tag"], dtype={"movieId": "int32", "tag": "string"})
        if tags_path.exists()
        else pd.DataFrame(columns=["movieId", "tag"])
    )

    # Aggregate ratings (0.5-5.0 -> scaled to 0-10 equivalent range).
    # In movielens-small/25m mode avg_rating/n_ratings are MovieLens user aggregates;
    # in imdb-tmdb mode they come from IMDb title.ratings.
    rat_agg = ratings.groupby("movieId", as_index=False, sort=False)["rating"].agg(
        avg_rating="mean", n_ratings="count"
    )
    rat_agg["avg_rating"] = (rat_agg["avg_rating"] * 2.0).astype("float32")

    # Aggregate user tags into deduplicated comma-separated keywords in O(N)
    tag_map: dict[int, str] = {}
    if not tags.empty:
        per_movie_tags: dict[int, dict[str, None]] = {}
        for mid, raw_tag in zip(tags["movieId"].tolist(), tags["tag"].tolist(), strict=True):
            if _is_scalar_na(raw_tag):
                continue
            tag_str = str(raw_tag).strip()
            if tag_str:
                bucket = per_movie_tags.get(mid)
                if bucket is None:
                    per_movie_tags[mid] = {tag_str: None}
                else:
                    bucket[tag_str] = None
        tag_map = {mid: ",".join(tdict) for mid, tdict in per_movie_tags.items()}

    merged = movies.merge(links, on="movieId", how="left").merge(rat_agg, on="movieId", how="left")
    merged["keywords"] = (
        merged["movieId"].map(tag_map).fillna("") if tag_map else ""
    )

    titles: list[str] = []
    years: list[int | None] = []
    for raw_t in merged["title"].fillna("").astype(str).tolist():
        stripped = raw_t.strip()
        m = _ML_TITLE_YEAR_RE.match(stripped)
        if m:
            raw_title = m.group("title").strip()
            years.append(int(m.group("year")))
        else:
            raw_title = stripped
            years.append(None)
        art_m = _ML_TRAILING_ARTICLE_RE.match(raw_title)
        if art_m:
            raw_title = f"{art_m.group('article')} {art_m.group('body').strip()}"
        titles.append(raw_title)

    tconsts: list[str] = []
    for mid, imdb_id in zip(merged["movieId"].tolist(), merged["imdbId"].tolist(), strict=True):
        if not _is_scalar_na(imdb_id):
            imdb_str = str(imdb_id).strip()
            if imdb_str:
                digits = imdb_str if imdb_str.isdigit() else re.sub(r"\D", "", imdb_str)
                tconsts.append(f"tt{digits.zfill(7)}" if digits else f"ml{int(mid):07d}")
                continue
        tconsts.append(f"ml{int(mid):07d}")

    genres_pipe = (
        merged["genres"]
        .astype("string")
        .replace("(no genres listed)", "")
        .str.replace("|", ",", regex=False)
    )

    raw_df = pd.DataFrame(
        {
            "tconst": tconsts,
            "primaryTitle": titles,
            "originalTitle": titles,
            "startYear": years,
            "genres": genres_pipe,
            "avg_rating": merged["avg_rating"],
            "n_ratings": merged["n_ratings"].fillna(0).astype("int64"),
            "tmdb_id": merged["tmdbId"] if "tmdbId" in merged.columns else pd.NA,
            "keywords": merged["keywords"] if "keywords" in merged.columns else "",
            "overview": "",
            "tagline": "",
        }
    )
    steps: dict[str, Any] = {
        "movielens_movies_total": len(movies),
        "movielens_ratings_total": len(ratings),
    }
    return raw_df, steps
