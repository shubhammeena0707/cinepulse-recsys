"""Exact float32 cosine similarity index with pre-cut boolean masking."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class VectorIndex(Protocol):
    """Common interface for exact and approximate vector search indices."""

    @property
    def size(self) -> int: ...

    @property
    def dim(self) -> int: ...

    def search(
        self,
        query: np.ndarray,
        mask: np.ndarray | None = None,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(row_indices, similarity_scores)` sorted descending, masked BEFORE cut."""


class ExactCosineIndex:
    """Fast exact cosine similarity via single float32 BLAS matrix-vector multiply."""

    def __init__(self, matrix: np.ndarray, movie_ids: list[str]) -> None:
        if matrix.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {matrix.shape}")
        if matrix.shape[0] != len(movie_ids):
            raise ValueError("matrix row count must match len(movie_ids)")
        self.matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self.movie_ids = list(movie_ids)
        self.id_to_row: dict[str, int] = {mid: i for i, mid in enumerate(self.movie_ids)}

    @property
    def size(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1])

    def search(
        self,
        query: np.ndarray,
        mask: np.ndarray | None = None,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score all eligible rows and return top_k `(indices, scores)` using O(N) argpartition."""
        if top_k <= 0 or self.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"Query dim {q.shape[0]} does not match index dim {self.dim}")

        if mask is not None:
            eligible_mask = np.asarray(mask, dtype=bool)
            if eligible_mask.shape != (self.size,):
                raise ValueError(
                    f"Mask shape {eligible_mask.shape} does not match index size ({self.size},)"
                )
            eligible_count = int(np.count_nonzero(eligible_mask))
            if eligible_count == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
            scores = self.matrix @ q
            if eligible_count < self.size:
                scores[~eligible_mask] = np.float32(-np.inf)
        else:
            eligible_count = self.size
            scores = self.matrix @ q

        k = min(top_k, eligible_count)
        if k == 1:
            best = int(np.argmax(scores))
            best_score = np.float32(scores[best])
            if not np.isfinite(best_score):
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
            return np.array([best], dtype=np.int64), np.array([best_score], dtype=np.float32)

        if k < self.size:
            part_idx = np.argpartition(scores, -k)[-k:]
            order = np.argsort(scores[part_idx])[::-1]
            top_idx = part_idx[order]
        else:
            top_idx = np.argsort(scores)[::-1][:k]

        top_scores = scores[top_idx].astype(np.float32, copy=False)
        valid = np.isfinite(top_scores)
        if valid.all():
            return top_idx.astype(np.int64, copy=False), top_scores
        return top_idx[valid].astype(np.int64, copy=False), top_scores[valid]

    def search_batch(
        self,
        queries: np.ndarray,
        masks: np.ndarray | None = None,
        top_k: int = 400,
        chunk: int = 256,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Batch chunked `queries @ matrix.T` with pre-cut masking and vectorized argpartition."""
        q_mat = np.ascontiguousarray(queries, dtype=np.float32)
        if q_mat.ndim != 2:
            raise ValueError(f"Expected 2D queries array, got shape {q_mat.shape}")
        n_queries = q_mat.shape[0]
        if n_queries == 0 or top_k <= 0 or self.size == 0:
            return [np.empty(0, dtype=np.int64) for _ in range(n_queries)], [
                np.empty(0, dtype=np.float32) for _ in range(n_queries)
            ]
        if q_mat.shape[1] != self.dim:
            raise ValueError(f"Query dim {q_mat.shape[1]} does not match index dim {self.dim}")

        k_cap = min(top_k, self.size)
        all_indices: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for start in range(0, n_queries, chunk):
            end = min(start + chunk, n_queries)
            sim_block = q_mat[start:end] @ self.matrix.T
            if masks is not None:
                m_block = np.asarray(masks[start:end], dtype=bool)
                eligible_counts = np.count_nonzero(m_block, axis=1)
                sim_block[~m_block] = np.float32(-np.inf)
            else:
                eligible_counts = None

            for row_i in range(end - start):
                row_scores = sim_block[row_i]
                eligible_count = (
                    int(eligible_counts[row_i]) if eligible_counts is not None else self.size
                )
                if eligible_count == 0:
                    all_indices.append(np.empty(0, dtype=np.int64))
                    all_scores.append(np.empty(0, dtype=np.float32))
                    continue
                k = min(k_cap, eligible_count)
                if k == 1:
                    best = int(np.argmax(row_scores))
                    all_indices.append(np.array([best], dtype=np.int64))
                    all_scores.append(np.array([row_scores[best]], dtype=np.float32))
                    continue
                if k < self.size:
                    part_idx = np.argpartition(row_scores, -k)[-k:]
                    order = np.argsort(row_scores[part_idx])[::-1]
                    top_idx = part_idx[order]
                else:
                    top_idx = np.argsort(row_scores)[::-1][:k]
                all_indices.append(top_idx.astype(np.int64, copy=False))
                all_scores.append(row_scores[top_idx].astype(np.float32, copy=False))
        return all_indices, all_scores

    def save(self, artifacts_dir: Path) -> None:
        """Persist float32 feature matrix and movie_id row mapping to artifacts_dir."""
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        np.save(artifacts_dir / "feature_matrix.npy", self.matrix)
        (artifacts_dir / "id_mapping.json").write_text(
            json.dumps(self.movie_ids), encoding="utf-8"
        )
        logger.info("Saved ExactCosineIndex (%d x %d) to %s", self.size, self.dim, artifacts_dir)

    @classmethod
    def load(cls, artifacts_dir: Path) -> ExactCosineIndex:
        """Load ExactCosineIndex from artifacts_dir."""
        matrix = np.load(artifacts_dir / "feature_matrix.npy")
        movie_ids: list[str] = json.loads((artifacts_dir / "id_mapping.json").read_text(encoding="utf-8"))
        return cls(matrix=matrix, movie_ids=movie_ids)
