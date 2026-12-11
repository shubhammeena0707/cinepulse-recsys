"""Numeric feature scaling and Bayesian weighted rating computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def _l2_normalize_rows_inplace(arr: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array in-place, leaving zero rows as zero."""
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    arr /= norms
    return arr


def _series_to_float64(series: pd.Series) -> np.ndarray:
    """Convert a pandas Series to a float64 numpy array, coercing non-numeric to NaN."""
    if pd.api.types.is_numeric_dtype(series.dtype):
        return np.asarray(series.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
    return np.asarray(
        pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan),
        dtype=np.float64,
    )


def compute_bayesian_rating(
    ratings: pd.Series | np.ndarray,
    votes: pd.Series | np.ndarray,
    prior_mean: float,
    m: float = 1000.0,
) -> np.ndarray:
    """Compute IMDb-style Bayesian weighted rating WR = v/(v+m)*R + m/(v+m)*C.

    Unrated movies (`ratings` is NaN) receive `R = prior_mean`, resulting in `WR = C`
    so they stay recommendable without unfairly outranking proven classics.
    """
    v_raw = (
        np.asarray(votes, dtype=np.float64)
        if isinstance(votes, np.ndarray)
        else _series_to_float64(votes)
    )
    r_raw = (
        np.asarray(ratings, dtype=np.float64)
        if isinstance(ratings, np.ndarray)
        else _series_to_float64(ratings)
    )
    v = np.where(np.isnan(v_raw) | (v_raw < 0.0), 0.0, v_raw)
    r = np.where(np.isnan(r_raw), float(prior_mean), r_raw)
    denom = v + float(m)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    wr = np.where(
        denom > 0.0,
        (v / safe_denom) * r + (float(m) / safe_denom) * float(prior_mean),
        float(prior_mean),
    )
    return wr.astype(np.float32)


class NumericFeatureEncoder:
    """Fit-on-train numeric encoder for year, runtime, Bayesian rating, and log1p(n_ratings)."""

    def __init__(
        self,
        bayesian_m: float = 100.0,
        bayesian_m_percentile: float | None = 0.75,
    ) -> None:
        self.bayesian_m = bayesian_m
        self.bayesian_m_percentile = bayesian_m_percentile
        self.bayesian_m_: float = bayesian_m
        self.prior_mean_: float = 6.5
        self.year_median_: float = 2000.0
        self.runtime_median_: float = 100.0
        self.scaler = MinMaxScaler()
        self.feature_names: list[str] = [
            "year_scaled",
            "runtime_scaled",
            "bayesian_rating_scaled",
            "log_votes_scaled",
        ]

    @staticmethod
    def _best_raw_rating_arr(df: pd.DataFrame) -> np.ndarray:
        col = "avg_rating" if "avg_rating" in df.columns else "imdb_rating"
        primary = (
            _series_to_float64(df[col])
            if col in df.columns
            else np.full(len(df), np.nan, dtype=np.float64)
        )
        if "tmdb_rating" in df.columns:
            tmdb = _series_to_float64(df["tmdb_rating"])
            return np.where(np.isnan(primary), tmdb, primary)
        return primary

    @staticmethod
    def _best_raw_votes_arr(df: pd.DataFrame) -> np.ndarray:
        col = "n_ratings" if "n_ratings" in df.columns else "imdb_votes"
        if col in df.columns:
            primary_v = _series_to_float64(df[col])
            primary_v = np.where(np.isnan(primary_v) | (primary_v < 0.0), 0.0, primary_v)
        else:
            primary_v = np.zeros(len(df), dtype=np.float64)
        if "tmdb_votes" in df.columns:
            tmdb_v = _series_to_float64(df["tmdb_votes"])
            tmdb_v = np.where(np.isnan(tmdb_v) | (tmdb_v < 0.0), 0.0, tmdb_v)
            return np.asarray(np.maximum(primary_v, tmdb_v), dtype=np.float64)
        return primary_v

    def _build_raw_from_arrays(
        self,
        years_raw: np.ndarray,
        runtimes_raw: np.ndarray,
        ratings_raw: np.ndarray,
        votes_raw: np.ndarray,
    ) -> np.ndarray:
        n = len(years_raw)
        out = np.empty((n, 4), dtype=np.float32)
        out[:, 0] = np.where(np.isnan(years_raw), self.year_median_, years_raw).astype(np.float32)
        out[:, 1] = np.where(np.isnan(runtimes_raw), self.runtime_median_, runtimes_raw).astype(
            np.float32
        )
        out[:, 2] = compute_bayesian_rating(
            ratings_raw, votes_raw, prior_mean=self.prior_mean_, m=self.bayesian_m_
        )
        out[:, 3] = np.log1p(np.clip(votes_raw, 0.0, None)).astype(np.float32)
        return out

    def _extract_raw_arrays(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(df)
        years_raw = (
            _series_to_float64(df["year"])
            if "year" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        runtimes_raw = (
            _series_to_float64(df["runtime_minutes"])
            if "runtime_minutes" in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        ratings_raw = self._best_raw_rating_arr(df)
        votes_raw = self._best_raw_votes_arr(df)
        return years_raw, runtimes_raw, ratings_raw, votes_raw

    def _raw_numeric_matrix(self, df: pd.DataFrame) -> np.ndarray:
        years_raw, runtimes_raw, ratings_raw, votes_raw = self._extract_raw_arrays(df)
        return self._build_raw_from_arrays(years_raw, runtimes_raw, ratings_raw, votes_raw)

    def _fit_core(self, df_train: pd.DataFrame) -> np.ndarray:
        years_raw, runtimes_raw, ratings_raw, votes_raw = self._extract_raw_arrays(df_train)

        valid_r = ratings_raw[~np.isnan(ratings_raw)]
        self.prior_mean_ = float(np.mean(valid_r)) if valid_r.size > 0 else 6.5

        pos_votes = votes_raw[votes_raw > 0.0]
        if self.bayesian_m_percentile is not None and pos_votes.size > 0:
            self.bayesian_m_ = max(1.0, float(np.quantile(pos_votes, self.bayesian_m_percentile)))
        else:
            self.bayesian_m_ = float(self.bayesian_m)

        valid_y = years_raw[~np.isnan(years_raw)]
        self.year_median_ = float(np.median(valid_y)) if valid_y.size > 0 else 2000.0

        valid_rt = runtimes_raw[~np.isnan(runtimes_raw)]
        self.runtime_median_ = float(np.median(valid_rt)) if valid_rt.size > 0 else 100.0

        raw = self._build_raw_from_arrays(years_raw, runtimes_raw, ratings_raw, votes_raw)
        self.scaler.fit(raw)
        return raw

    def _transform_raw(self, raw: np.ndarray) -> np.ndarray:
        if raw.shape[0] == 0:
            return np.empty((0, 4), dtype=np.float32)
        scaled = np.asarray(self.scaler.transform(raw), dtype=np.float32)
        np.clip(scaled, 0.0, 1.0, out=scaled)
        return _l2_normalize_rows_inplace(scaled)

    def fit(self, df_train: pd.DataFrame) -> NumericFeatureEncoder:
        """Learn medians, rating prior C, data-driven m, and MinMaxScaler bounds on training data."""
        self._fit_core(df_train)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform catalog rows into L2-normalized float32 numeric block."""
        if len(df) == 0:
            return np.empty((0, 4), dtype=np.float32)
        raw = self._raw_numeric_matrix(df)
        return self._transform_raw(raw)

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        """Fit on training rows and return transformed L2-normalized float32 features."""
        raw = self._fit_core(df_train)
        return self._transform_raw(raw)

    def score_bayesian_rating(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw (unnormalized) Bayesian weighted ratings using training prior C and m."""
        return compute_bayesian_rating(
            self._best_raw_rating_arr(df),
            self._best_raw_votes_arr(df),
            prior_mean=self.prior_mean_,
            m=self.bayesian_m_,
        )
