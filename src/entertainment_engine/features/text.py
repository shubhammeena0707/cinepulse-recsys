"""Text feature encoding via sparse TF-IDF + TruncatedSVD or optional sentence embeddings."""

from __future__ import annotations

import logging
import math
from typing import Any, Protocol

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from entertainment_engine.features.scalers import _l2_normalize_rows_inplace

logger = logging.getLogger(__name__)


class EmbedderProtocol(Protocol):
    """Minimal protocol for sentence-embedding models."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        """Encode sentences into a 2D dense embedding matrix."""


def compose_text_corpus(df: pd.DataFrame) -> list[str]:
    """Combine plot overview, keywords, and tagline into one document per movie."""
    n = len(df)
    if n == 0:
        return []
    overviews = (
        df["overview"].fillna("").astype(str).tolist() if "overview" in df.columns else [""] * n
    )
    taglines = (
        df["tagline"].fillna("").astype(str).tolist() if "tagline" in df.columns else [""] * n
    )
    keywords_col = df["keywords"].tolist() if "keywords" in df.columns else [[] for _ in range(n)]

    docs: list[str] = []
    for ov, tg, kws in zip(overviews, taglines, keywords_col, strict=True):
        ov_s = ov.strip()
        tg_s = tg.strip()
        if isinstance(kws, (list, tuple, np.ndarray)):
            if len(kws) == 0:
                kw_s = ""
            else:
                kw_parts = [
                    str(k).strip()
                    for k in kws
                    if k is not None
                    and k is not pd.NA
                    and not (isinstance(k, (float, np.floating)) and math.isnan(float(k)))
                ]
                kw_s = " ".join(p for p in kw_parts if p)
        elif (
            kws is None
            or kws is pd.NA
            or (isinstance(kws, (float, np.floating)) and math.isnan(float(kws)))
            or pd.isna(kws)
        ):
            kw_s = ""
        else:
            kw_s = str(kws).replace(",", " ").strip()

        if not kw_s and not tg_s:
            docs.append(ov_s)
        elif not ov_s and not tg_s:
            docs.append(kw_s)
        else:
            parts = [p for p in (ov_s, kw_s, tg_s) if p]
            docs.append(" ".join(parts))
    return docs


class TextEncoder:
    """Encode movie plot text into L2-normalized float32 dense vectors."""

    def __init__(
        self,
        max_features: int = 25_000,
        min_df: int = 5,
        max_df: float = 0.6,
        svd_dims: int = 192,
        use_sentence_embeddings: bool = False,
        sentence_model_name: str = "all-MiniLM-L6-v2",
        seed: int = 42,
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.svd_dims = svd_dims
        self.use_sentence_embeddings = use_sentence_embeddings
        self.sentence_model_name = sentence_model_name
        self.seed = seed
        self._embedder = embedder
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.output_dim: int = 0
        self._is_empty_corpus: bool = False

    def _get_embedder(self) -> EmbedderProtocol:
        if self._embedder is not None:
            return self._embedder
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required when use_sentence_embeddings=True. "
                "Install it with `pip install entertainment-engine[embeddings]`."
            ) from exc
        self._embedder = SentenceTransformer(self.sentence_model_name)
        return self._embedder

    def _fit_vectorizer_and_svd(self, docs: list[str], return_transformed: bool = False) -> np.ndarray | None:
        non_empty = sum(1 for d in docs if d and not d.isspace())
        if non_empty < 2:
            self._is_empty_corpus = True
            self.vectorizer = None
            self.svd = None
            self.output_dim = 1
            return np.zeros((len(docs), 1), dtype=np.float32) if return_transformed else None

        eff_min_df = min(self.min_df, max(1, non_empty // 4))
        eff_max_df = self.max_df if int(self.max_df * len(docs)) > eff_min_df else 1.0
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=eff_min_df,
            max_df=eff_max_df,
            stop_words="english",
            ngram_range=(1, 2),
            dtype=np.float32,
        )
        try:
            tfidf: spmatrix = self.vectorizer.fit_transform(docs)
        except ValueError:
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                min_df=1,
                max_df=1.0,
                dtype=np.float32,
            )
            tfidf = self.vectorizer.fit_transform(docs)

        n_samples, n_features = tfidf.shape
        if n_features == 0:
            self._is_empty_corpus = True
            self.svd = None
            self.output_dim = 1
            return np.zeros((len(docs), 1), dtype=np.float32) if return_transformed else None

        self._is_empty_corpus = False
        n_comp = min(self.svd_dims, n_features - 1, n_samples - 1)
        if n_comp >= 1:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            self.output_dim = n_comp
            if return_transformed:
                dense = np.asarray(self.svd.fit_transform(tfidf), dtype=np.float32)
                return _l2_normalize_rows_inplace(dense)
            self.svd.fit(tfidf)
            return None

        self.svd = None
        self.output_dim = n_features
        if return_transformed:
            dense = np.asarray(tfidf.toarray(), dtype=np.float32)
            return _l2_normalize_rows_inplace(dense)
        return None

    def fit(self, docs: list[str]) -> TextEncoder:
        """Fit TF-IDF + TruncatedSVD (or initialize sentence embedder) on training texts."""
        if self.use_sentence_embeddings:
            embedder = self._get_embedder()
            sample = embedder.encode([docs[0] if docs else "movie"], show_progress_bar=False)
            self.output_dim = int(np.asarray(sample).shape[1])
            self._is_empty_corpus = False
            return self

        self._fit_vectorizer_and_svd(docs, return_transformed=False)
        return self

    def transform(self, docs: list[str]) -> np.ndarray:
        """Transform text documents into L2-normalized float32 embeddings."""
        if len(docs) == 0:
            return np.empty((0, max(1, self.output_dim)), dtype=np.float32)

        if self.use_sentence_embeddings:
            embedder = self._get_embedder()
            vecs = np.array(
                embedder.encode(docs, show_progress_bar=False),
                dtype=np.float32,
                copy=True,
            )
            return _l2_normalize_rows_inplace(vecs)

        if self._is_empty_corpus or self.vectorizer is None:
            return np.zeros((len(docs), max(1, self.output_dim)), dtype=np.float32)

        tfidf = self.vectorizer.transform(docs)
        if self.svd is not None:
            dense = np.asarray(self.svd.transform(tfidf), dtype=np.float32)
        else:
            dense = np.asarray(tfidf.toarray(), dtype=np.float32)
        return _l2_normalize_rows_inplace(dense)

    def fit_transform(self, docs: list[str]) -> np.ndarray:
        """Fit on docs and return transformed L2-normalized float32 embeddings in one pass."""
        if self.use_sentence_embeddings:
            if not docs:
                return self.fit(docs).transform(docs)
            embedder = self._get_embedder()
            vecs = np.array(
                embedder.encode(docs, show_progress_bar=False),
                dtype=np.float32,
                copy=True,
            )
            self.output_dim = int(vecs.shape[1])
            self._is_empty_corpus = False
            return _l2_normalize_rows_inplace(vecs)

        result = self._fit_vectorizer_and_svd(docs, return_transformed=True)
        assert result is not None
        return result
