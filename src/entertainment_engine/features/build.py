"""Unified multi-block feature pipeline with per-block L2 normalization and persistence."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

from entertainment_engine.config import FeaturesConfig
from entertainment_engine.features.scalers import NumericFeatureEncoder, _l2_normalize_rows_inplace
from entertainment_engine.features.text import EmbedderProtocol, TextEncoder, compose_text_corpus

logger = logging.getLogger(__name__)

_TOKEN_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def _slugify_person(prefix: str, name: str) -> str:
    slug = _TOKEN_CLEAN_RE.sub("_", name.strip().lower()).strip("_")
    return f"{prefix}_{slug}" if slug else ""


def _is_missing_item(val: Any) -> bool:
    if val is None or val is pd.NA:
        return True
    if isinstance(val, (float, np.floating)):
        return math.isnan(float(val))
    return False


def _people_docs(df: pd.DataFrame) -> list[str]:
    n = len(df)
    if n == 0:
        return []
    has_dir = "directors" in df.columns
    has_cast = "cast" in df.columns
    if not has_dir and not has_cast:
        return [""] * n

    dirs_col = df["directors"].tolist() if has_dir else [[] for _ in range(n)]
    cast_col = df["cast"].tolist() if has_cast else [[] for _ in range(n)]
    dir_cache: dict[str, str] = {}
    cast_cache: dict[str, str] = {}
    docs: list[str] = []
    for dirs, cast in zip(dirs_col, cast_col, strict=True):
        tokens: list[str] = []
        if isinstance(dirs, (list, tuple, np.ndarray)):
            for d in dirs:
                if _is_missing_item(d):
                    continue
                d_str = str(d)
                tok = dir_cache.get(d_str)
                if tok is None:
                    tok = _slugify_person("dir", d_str)
                    dir_cache[d_str] = tok
                if tok:
                    tokens.append(tok)
        if isinstance(cast, (list, tuple, np.ndarray)):
            for c in cast:
                if _is_missing_item(c):
                    continue
                c_str = str(c)
                tok = cast_cache.get(c_str)
                if tok is None:
                    tok = _slugify_person("cast", c_str)
                    cast_cache[c_str] = tok
                if tok:
                    tokens.append(tok)
        docs.append(" ".join(tokens))
    return docs


class PeopleEncoder:
    """Sparse token vectorizer (+ optional SVD) for directors and top-billed cast."""

    def __init__(
        self,
        max_features: int = 10_000,
        min_df: int = 5,
        svd_dims: int = 64,
        seed: int = 42,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.svd_dims = svd_dims
        self.seed = seed
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.output_dim: int = 1
        self._empty: bool = False

    def _fit_core(self, df_train: pd.DataFrame, return_transformed: bool = False) -> np.ndarray | None:
        docs = _people_docs(df_train)
        non_empty = sum(1 for d in docs if d and not d.isspace())
        if non_empty < 2:
            self._empty = True
            self.vectorizer = None
            self.svd = None
            self.output_dim = 1
            return np.zeros((len(df_train), 1), dtype=np.float32) if return_transformed else None

        eff_min_df = min(self.min_df, max(1, non_empty // 5))
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=eff_min_df,
            token_pattern=r"(?u)\b[a-z0-9_]+\b",
            dtype=np.float32,
        )
        try:
            mat: spmatrix = self.vectorizer.fit_transform(docs)
        except ValueError:
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                min_df=1,
                token_pattern=r"(?u)\b[a-z0-9_]+\b",
                dtype=np.float32,
            )
            mat = self.vectorizer.fit_transform(docs)

        n_samples, n_features = mat.shape
        if n_features == 0:
            self._empty = True
            self.svd = None
            self.output_dim = 1
            return np.zeros((len(df_train), 1), dtype=np.float32) if return_transformed else None

        self._empty = False
        n_comp = min(self.svd_dims, n_features - 1, n_samples - 1)
        if n_comp >= 1 and n_features > self.svd_dims:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            self.output_dim = n_comp
            if return_transformed:
                dense = np.asarray(self.svd.fit_transform(mat), dtype=np.float32)
                return _l2_normalize_rows_inplace(dense)
            self.svd.fit(mat)
            return None

        self.svd = None
        self.output_dim = n_features
        if return_transformed:
            dense = np.asarray(mat.toarray(), dtype=np.float32)
            return _l2_normalize_rows_inplace(dense)
        return None

    def fit(self, df_train: pd.DataFrame) -> PeopleEncoder:
        """Fit people token vocabulary on training catalog only."""
        self._fit_core(df_train, return_transformed=False)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform directors/cast into L2-normalized float32 embeddings."""
        if len(df) == 0:
            return np.empty((0, self.output_dim), dtype=np.float32)
        if self._empty or self.vectorizer is None:
            return np.zeros((len(df), self.output_dim), dtype=np.float32)
        mat = self.vectorizer.transform(_people_docs(df))
        if self.svd is not None:
            dense = np.asarray(self.svd.transform(mat), dtype=np.float32)
        else:
            dense = np.asarray(mat.toarray(), dtype=np.float32)
        return _l2_normalize_rows_inplace(dense)

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        """Fit on training rows and return L2-normalized float32 embeddings in one pass."""
        if len(df_train) == 0:
            self.fit(df_train)
            return np.empty((0, self.output_dim), dtype=np.float32)
        result = self._fit_core(df_train, return_transformed=True)
        assert result is not None
        return result


class FeaturePipeline:
    """Fits and combines multi-hot genre, text, people, and numeric feature blocks."""

    def __init__(
        self,
        config: FeaturesConfig | None = None,
        seed: int = 42,
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.config = config or FeaturesConfig()
        self.seed = seed
        self.genre_encoder = MultiLabelBinarizer()
        self.text_encoder = TextEncoder(
            max_features=self.config.tfidf_max_features,
            min_df=self.config.tfidf_min_df,
            max_df=self.config.tfidf_max_df,
            svd_dims=self.config.text_svd_dims,
            use_sentence_embeddings=self.config.use_sentence_embeddings,
            sentence_model_name=self.config.sentence_model_name,
            seed=seed,
            embedder=embedder,
        )
        self.people_encoder = PeopleEncoder(
            max_features=self.config.people_max_features,
            min_df=self.config.people_min_df,
            svd_dims=self.config.people_svd_dims,
            seed=seed,
        )
        self.numeric_encoder = NumericFeatureEncoder(
            bayesian_m=self.config.bayesian_m,
            bayesian_m_percentile=self.config.bayesian_m_percentile,
        )
        self.block_slices: dict[str, tuple[int, int]] = {}
        self.genre_classes_: list[str] = []

    @staticmethod
    def _extract_genres(df: pd.DataFrame) -> list[list[str]]:
        n = len(df)
        if n == 0:
            return []
        if "genres" not in df.columns:
            return [["Unknown"] for _ in range(n)]
        str_cache: dict[str, list[str]] = {}
        out: list[list[str]] = []
        for g in df["genres"].tolist():
            if isinstance(g, (list, tuple, np.ndarray)):
                if len(g) == 0:
                    out.append(["Unknown"])
                else:
                    cleaned = [
                        str(x).strip()
                        for x in g
                        if not _is_missing_item(x) and str(x).strip()
                    ]
                    out.append(cleaned if cleaned else ["Unknown"])
            elif _is_missing_item(g) or pd.isna(g):
                out.append(["Unknown"])
            else:
                g_str = str(g)
                cached = str_cache.get(g_str)
                if cached is None:
                    parts = [p.strip() for p in g_str.split(",") if p.strip()]
                    cached = parts if parts else ["Unknown"]
                    str_cache[g_str] = cached
                out.append(list(cached))
        return out

    def _encode_genres_normalized(self, genres: list[list[str]]) -> np.ndarray:
        n_rows = len(genres)
        n_classes = len(self.genre_classes_)
        if n_rows == 0:
            return np.empty((0, n_classes), dtype=np.float32)
        g_norm = np.zeros((n_rows, n_classes), dtype=np.float32)
        if n_classes == 0:
            return g_norm
        class_to_idx = {c: i for i, c in enumerate(self.genre_classes_)}
        for row_i, row_genres in enumerate(genres):
            active_cols = [class_to_idx[g] for g in row_genres if g in class_to_idx]
            if not active_cols:
                continue
            if len(active_cols) == 1:
                g_norm[row_i, active_cols[0]] = 1.0
            else:
                unique_cols = set(active_cols)
                inv_norm = np.float32(1.0 / math.sqrt(len(unique_cols)))
                for col_j in unique_cols:
                    g_norm[row_i, col_j] = inv_norm
        return g_norm

    def _resolve_weights(self, weights_override: dict[str, float] | None) -> dict[str, float]:
        w = self.config.weights
        weights = {
            "genre": float(w.genre),
            "text": float(w.text),
            "people": float(w.people),
            "numeric": float(w.numeric),
        }
        if weights_override:
            for k, v in weights_override.items():
                weights[k] = float(v)
        return weights

    def _combine_normalized_blocks(
        self,
        raw_blocks: dict[str, np.ndarray],
        weights: dict[str, float],
        n_rows: int,
    ) -> np.ndarray:
        ordered = ("genre", "text", "people", "numeric")
        active: list[tuple[str, np.ndarray, np.float32]] = []
        total_dim = 0
        for name in ordered:
            arr = raw_blocks.get(name)
            w_val = weights[name]
            if arr is not None and w_val != 0.0 and np.any(arr):
                active.append((name, arr, np.float32(w_val)))
                total_dim += arr.shape[1]

        if not active:
            genre_arr = raw_blocks["genre"]
            self.block_slices = {"genre": (0, genre_arr.shape[1])}
            return np.zeros((n_rows, genre_arr.shape[1]), dtype=np.float32)

        combined = np.empty((n_rows, total_dim), dtype=np.float32)
        slices: dict[str, tuple[int, int]] = {}
        cursor = 0
        for name, arr, w_f32 in active:
            end = cursor + arr.shape[1]
            combined[:, cursor:end] = arr
            if w_f32 != 1.0:
                combined[:, cursor:end] *= w_f32
            slices[name] = (cursor, end)
            cursor = end

        self.block_slices = slices
        return _l2_normalize_rows_inplace(combined)

    def fit(self, df_train: pd.DataFrame) -> FeaturePipeline:
        """Fit all feature encoders strictly on training data."""
        genres = self._extract_genres(df_train)
        self.genre_encoder.fit(genres)
        self.genre_classes_ = [str(c) for c in self.genre_encoder.classes_]

        docs = compose_text_corpus(df_train)
        self.text_encoder.fit(docs)
        self.people_encoder.fit(df_train)
        self.numeric_encoder.fit(df_train)
        return self

    def transform_blocks(
        self,
        df: pd.DataFrame,
        weights_override: dict[str, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Transform catalog into per-block L2-normalized float32 matrices."""
        genres = self._extract_genres(df)
        g_norm = self._encode_genres_normalized(genres)
        t_norm = self.text_encoder.transform(compose_text_corpus(df))
        p_norm = self.people_encoder.transform(df)
        n_norm = self.numeric_encoder.transform(df)

        weights = self._resolve_weights(weights_override)
        for arr, w_val in (
            (g_norm, weights["genre"]),
            (t_norm, weights["text"]),
            (p_norm, weights["people"]),
            (n_norm, weights["numeric"]),
        ):
            if w_val != 1.0:
                arr *= np.float32(w_val)

        return {
            "genre": g_norm,
            "text": t_norm,
            "people": p_norm,
            "numeric": n_norm,
        }

    def transform(
        self,
        df: pd.DataFrame,
        weights_override: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Combine weighted blocks and L2-normalize final movie vectors (float32)."""
        weights = self._resolve_weights(weights_override)
        n_rows = len(df)
        genres = self._extract_genres(df)
        g_norm = self._encode_genres_normalized(genres)
        raw_blocks: dict[str, np.ndarray] = {"genre": g_norm}
        if weights["text"] != 0.0:
            raw_blocks["text"] = self.text_encoder.transform(compose_text_corpus(df))
        if weights["people"] != 0.0:
            raw_blocks["people"] = self.people_encoder.transform(df)
        if weights["numeric"] != 0.0:
            raw_blocks["numeric"] = self.numeric_encoder.transform(df)
        return self._combine_normalized_blocks(raw_blocks, weights, n_rows)

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        """Fit on training rows and return final float32 L2-normalized feature matrix in one pass."""
        genres = self._extract_genres(df_train)
        self.genre_encoder.fit(genres)
        self.genre_classes_ = [str(c) for c in self.genre_encoder.classes_]
        g_norm = self._encode_genres_normalized(genres)

        weights = self._resolve_weights(None)
        docs = compose_text_corpus(df_train)
        if weights["text"] != 0.0:
            t_norm = self.text_encoder.fit_transform(docs)
        else:
            self.text_encoder.fit(docs)
            t_norm = np.empty((len(df_train), 0), dtype=np.float32)

        if weights["people"] != 0.0:
            p_norm = self.people_encoder.fit_transform(df_train)
        else:
            self.people_encoder.fit(df_train)
            p_norm = np.empty((len(df_train), 0), dtype=np.float32)

        if weights["numeric"] != 0.0:
            n_norm = self.numeric_encoder.fit_transform(df_train)
        else:
            self.numeric_encoder.fit(df_train)
            n_norm = np.empty((len(df_train), 0), dtype=np.float32)

        raw_blocks = {
            "genre": g_norm,
            "text": t_norm,
            "people": p_norm,
            "numeric": n_norm,
        }
        return self._combine_normalized_blocks(raw_blocks, weights, len(df_train))

    def save(self, path: Path) -> Path:
        """Persist fitted feature pipeline using joblib."""
        path.parent.mkdir(parents=True, exist_ok=True)
        # Drop any non-picklable custom embedder before serializing
        saved_embedder = self.text_encoder._embedder
        if self.text_encoder.use_sentence_embeddings:
            self.text_encoder._embedder = None
        try:
            joblib.dump(self, path, compress=3)
        finally:
            self.text_encoder._embedder = saved_embedder
        logger.info("Saved FeaturePipeline to %s", path)
        return path

    @classmethod
    def load(cls, path: Path) -> FeaturePipeline:
        """Load a persisted FeaturePipeline from disk."""
        obj: Any = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FeaturePipeline in {path}, got {type(obj).__name__}")
        return obj
