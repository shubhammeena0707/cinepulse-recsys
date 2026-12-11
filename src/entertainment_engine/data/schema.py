"""Canonical catalog schema and validation utilities."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from entertainment_engine.exceptions import DataValidationError

CATALOG_COLUMNS: list[str] = [
    "movie_id",
    "title",
    "original_title",
    "display_title",
    "year",
    "runtime_minutes",
    "genres",
    "avg_rating",
    "n_ratings",
    "is_rated",
    "directors",
    "cast",
    "overview",
    "tagline",
    "keywords",
    "tmdb_id",
    "tmdb_rating",
    "tmdb_votes",
    "tmdb_popularity",
    "original_language",
    "audience_bucket",
]


def validate_catalog(df: pd.DataFrame) -> None:
    """Validate that a cleaned movie catalog conforms to the canonical schema.

    Raises:
        DataValidationError: If required columns, uniqueness, or value bounds fail.
    """
    missing_cols = [c for c in CATALOG_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Catalog is missing required columns: {missing_cols}")

    if len(df) == 0:
        raise DataValidationError("Catalog is empty after cleaning.")

    if df["movie_id"].isna().any():
        raise DataValidationError("Catalog contains null or empty movie_id values.")
    movie_id_str = df["movie_id"] if pd.api.types.is_string_dtype(df["movie_id"].dtype) else df["movie_id"].astype("string")
    if (movie_id_str.str.strip() == "").any():
        raise DataValidationError("Catalog contains null or empty movie_id values.")

    if not df["movie_id"].is_unique:
        dups = int(df["movie_id"].duplicated().sum())
        raise DataValidationError(f"Catalog contains {dups} duplicate movie_id values.")

    if df["title"].isna().any():
        raise DataValidationError("Catalog contains null or empty title values.")
    title_str = df["title"] if pd.api.types.is_string_dtype(df["title"].dtype) else df["title"].astype("string")
    if (title_str.str.strip() == "").any():
        raise DataValidationError("Catalog contains null or empty title values.")

    valid_ratings = df["avg_rating"].dropna()
    if ((valid_ratings < 0.0) | (valid_ratings > 10.0)).any():
        raise DataValidationError("avg_rating contains values outside [0.0, 10.0].")

    if (df["n_ratings"].fillna(0) < 0).any():
        raise DataValidationError("n_ratings contains negative values.")

    max_year = datetime.now(UTC).year + 2
    valid_years = df["year"].dropna()
    if ((valid_years < 1888) | (valid_years > max_year)).any():
        raise DataValidationError(f"year contains values outside [1888, {max_year}].")

    valid_runtime = df["runtime_minutes"].dropna()
    if ((valid_runtime <= 0) | (valid_runtime > 1440)).any():
        raise DataValidationError("runtime_minutes contains values outside (0, 1440].")

    if hasattr(df["genres"].dtype, "pyarrow_dtype"):
        if df["genres"].isna().any():
            raise DataValidationError("genres column must contain lists of genre strings.")
    else:
        for g in df["genres"].tolist():
            if isinstance(g, (list, tuple, np.ndarray)):
                continue
            if not hasattr(g, "__iter__") or isinstance(g, (str, bytes, dict)):
                raise DataValidationError("genres column must contain lists of genre strings.")
