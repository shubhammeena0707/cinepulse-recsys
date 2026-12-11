"""Optional HNSW approximate nearest-neighbor index behind VectorIndex interface."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ANNIndex:
    """Approximate cosine nearest-neighbor index backed by hnswlib (optional extra)."""

    def __init__(
        self,
        matrix: np.ndarray,
        movie_ids: list[str],
        ef_construction: int = 200,
        m_links: int = 16,
        ef_search: int = 100,
        seed: int = 42,
    ) -> None:
        try:
            import hnswlib
        except ImportError as exc:
            raise ImportError(
                "hnswlib is required for ANNIndex (use_ann=True). "
                "Install it with `pip install entertainment-engine[ann]`."
            ) from exc

        self.matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        if self.matrix.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {self.matrix.shape}")
        if self.matrix.shape[0] != len(movie_ids):
            raise ValueError("matrix row count must match len(movie_ids)")
        if self.matrix.shape[1] == 0:
            raise ValueError("matrix must have at least 1 feature column")

        self.movie_ids = list(movie_ids)
        self.id_to_row = {mid: i for i, mid in enumerate(self.movie_ids)}
        self._dim = int(self.matrix.shape[1])
        self._size = int(self.matrix.shape[0])
        self._ef_search = ef_search

        self._index: Any = hnswlib.Index(space="cosine", dim=self._dim)
        self._index.init_index(
            max_elements=max(1, self._size),
            ef_construction=ef_construction,
            M=m_links,
            random_seed=seed,
        )
        if self._size > 0:
            self._index.add_items(self.matrix, np.arange(self._size))
            self._index.set_ef(max(ef_search, 64))

    @property
    def size(self) -> int:
        return self._size

    @property
    def dim(self) -> int:
        return self._dim

    def search(
        self,
        query: np.ndarray,
        mask: np.ndarray | None = None,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query HNSW index and filter by mask, over-fetching to preserve recall."""
        if top_k <= 0 or self._size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self._dim:
            raise ValueError(f"Query dim {q.shape[1]} does not match index dim {self._dim}")

        eligible: np.ndarray | None = None
        if mask is not None:
            eligible = np.asarray(mask, dtype=bool)
            if eligible.shape != (self._size,):
                raise ValueError(
                    f"Mask shape {eligible.shape} does not match index size ({self._size},)"
                )
            if not eligible.any():
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        fetch_k = min(self._size, max(top_k * 4, 200) if eligible is not None else top_k)
        self._index.set_ef(max(self._ef_search, fetch_k))
        labels, distances = self._index.knn_query(q, k=fetch_k)

        rows = labels[0].astype(np.int64)
        sims = (1.0 - distances[0]).astype(np.float32)
        if eligible is not None:
            keep = eligible[rows]
            rows = rows[keep]
            sims = sims[keep]
            if len(rows) < top_k and fetch_k < self._size:
                retry_k = min(self._size, max(fetch_k * 4, 1000))
                self._index.set_ef(max(self._ef_search, retry_k))
                labels, distances = self._index.knn_query(q, k=retry_k)
                rows = labels[0].astype(np.int64)
                sims = (1.0 - distances[0]).astype(np.float32)
                keep = eligible[rows]
                rows = rows[keep]
                sims = sims[keep]

        return rows[:top_k], sims[:top_k]

    def save(self, artifacts_dir: Path) -> None:
        """Persist HNSW binary graph alongside id mapping."""
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._index.save_index(str(artifacts_dir / "hnsw_index.bin"))
        (artifacts_dir / "id_mapping.json").write_text(
            json.dumps(self.movie_ids), encoding="utf-8"
        )
        logger.info("Saved ANNIndex (%d x %d) to %s", self.size, self.dim, artifacts_dir)
