"""Offline index builder and startup RecommenderService facade."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from entertainment_engine.config import Settings
from entertainment_engine.evaluate.splits import load_movielens_joined
from entertainment_engine.features.build import FeaturePipeline
from entertainment_engine.index.ann import ANNIndex
from entertainment_engine.index.exact import ExactCosineIndex, VectorIndex
from entertainment_engine.recommend.cf import (
    build_item_user_cf_matrix,
    load_cf_matrix,
    save_cf_matrix,
)
from entertainment_engine.recommend.fallback import CatalogFastCache, recommend_with_fallback
from entertainment_engine.recommend.profile import build_user_profile
from entertainment_engine.recommend.resolve import TitleResolver
from entertainment_engine.recommend.retrieve import validate_audience

logger = logging.getLogger(__name__)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "catalog.parquet",
    "feature_pipeline.joblib",
    "feature_matrix.npy",
    "id_mapping.json",
)


def _resolve_artifacts_dir(
    artifacts_dir: Path | str | None = None,
    settings: Settings | None = None,
) -> tuple[Path, Settings]:
    cfg = settings or Settings()
    a_dir = Path(artifacts_dir) if artifacts_dir is not None else cfg.retrieval.artifacts_dir
    return a_dir, cfg


def build_and_save_index(
    settings: Settings,
    catalog_path: Path | None = None,
    artifacts_dir: Path | None = None,
) -> Path:
    """Build feature matrix and vector index ONCE offline and persist to artifacts/."""
    c_path = catalog_path or settings.data.catalog_path
    if not c_path.exists():
        raise FileNotFoundError(
            f"Catalog file not found at '{c_path}'. "
            "Run 'entertainment-engine data' first to build the catalog Parquet."
        )
    a_dir = artifacts_dir or settings.retrieval.artifacts_dir
    a_dir.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_parquet(c_path).reset_index(drop=True)
    pipeline = FeaturePipeline(config=settings.features, seed=settings.seed)
    matrix = pipeline.fit_transform(catalog)

    movie_ids = catalog["movie_id"].astype(str).tolist()
    index = ExactCosineIndex(matrix=matrix, movie_ids=movie_ids)
    index.save(a_dir)

    if settings.retrieval.use_ann:
        ann = ANNIndex(matrix=matrix, movie_ids=movie_ids, seed=settings.seed)
        ann.save(a_dir)

    pipeline.save(a_dir / "feature_pipeline.joblib")
    catalog.to_parquet(a_dir / "catalog.parquet", index=False, compression="zstd")
    bayesian_ratings = pipeline.numeric_encoder.score_bayesian_rating(catalog)
    np.save(a_dir / "bayesian_ratings.npy", bayesian_ratings)

    # Optionally persist sparse Item-CF matrix when MovieLens ratings are present locally
    ml_folder = "ml-25m" if settings.data.movielens_variant == "25m" else "ml-latest-small"
    ml_dir = settings.data.movielens_dir / ml_folder
    if (ml_dir / "ratings.csv").exists() and (ml_dir / "links.csv").exists():
        joined = load_movielens_joined(ml_dir, catalog)
        if not joined.empty:
            unique_users = joined["userId"].unique()
            if len(unique_users) > settings.evaluation.cf_max_users:
                rng = np.random.default_rng(settings.seed)
                sampled = set(
                    rng.choice(
                        unique_users,
                        size=settings.evaluation.cf_max_users,
                        replace=False,
                    ).tolist()
                )
                joined = joined[joined["userId"].isin(sampled)]
            cf_df = pd.DataFrame(
                {
                    "user_id": joined["userId"].astype(int).to_numpy(),
                    "catalog_row": joined["catalog_row"].astype(int).to_numpy(),
                    "rating": joined["rating"].astype(float).to_numpy(),
                }
            )
            item_user_cf = build_item_user_cf_matrix(cf_df, n_items=len(catalog))
            save_cf_matrix(item_user_cf, a_dir)

    logger.info(
        "Built and saved index artifacts for %d movies (%d dims) -> %s",
        len(catalog),
        matrix.shape[1],
        a_dir,
    )
    return a_dir


class RecommenderService:
    """Stateless-per-request recommender backed by prebuilt artifacts."""

    def __init__(
        self,
        catalog: pd.DataFrame,
        pipeline: FeaturePipeline,
        index: VectorIndex,
        matrix: np.ndarray,
        bayesian_ratings: np.ndarray,
        resolver: TitleResolver,
        settings: Settings,
        item_user_cf: csr_matrix | None = None,
    ) -> None:
        self.catalog = catalog
        self.pipeline = pipeline
        self.index = index
        self.matrix = matrix
        self.bayesian_ratings = bayesian_ratings
        self.resolver = resolver
        self.settings = settings
        self.item_user_cf = item_user_cf
        self._cached_cf_ref: csr_matrix | None = None
        self._user_item_cf: csr_matrix | None = None
        self.fast_cache = CatalogFastCache.from_catalog(catalog)

    def _get_user_item_cf(self) -> csr_matrix | None:
        if self.item_user_cf is None:
            self._cached_cf_ref = None
            self._user_item_cf = None
            return None
        if self._cached_cf_ref is not self.item_user_cf:
            self._user_item_cf = self.item_user_cf.T.tocsr()
            self._cached_cf_ref = self.item_user_cf
        return self._user_item_cf

    @classmethod
    def has_artifacts(
        cls,
        artifacts_dir: Path | str | None = None,
        settings: Settings | None = None,
    ) -> bool:
        """Return True when all required prebuilt artifacts exist in artifacts_dir."""
        a_dir, _ = _resolve_artifacts_dir(artifacts_dir, settings)
        return a_dir.is_dir() and all((a_dir / name).exists() for name in REQUIRED_ARTIFACTS)

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path | str | None = None,
        settings: Settings | None = None,
    ) -> RecommenderService:
        """Load prebuilt artifacts from disk once at startup."""
        a_dir, cfg = _resolve_artifacts_dir(artifacts_dir, settings)
        missing = [name for name in REQUIRED_ARTIFACTS if not (a_dir / name).exists()]
        if not a_dir.exists() or missing:
            missing_str = ", ".join(missing) if missing else "directory missing"
            raise FileNotFoundError(
                f"Recommender artifacts not found in '{a_dir}' ({missing_str}). "
                "Run 'entertainment-engine build-index' (or 'entertainment-engine data' first if the catalog is missing)."
            )

        catalog = pd.read_parquet(a_dir / "catalog.parquet").reset_index(drop=True)
        pipeline = FeaturePipeline.load(a_dir / "feature_pipeline.joblib")
        exact = ExactCosineIndex.load(a_dir)
        index: VectorIndex = (
            ANNIndex(matrix=exact.matrix, movie_ids=exact.movie_ids, seed=cfg.seed)
            if cfg.retrieval.use_ann
            else exact
        )
        bayes_path = a_dir / "bayesian_ratings.npy"
        bayesian_ratings = (
            np.load(bayes_path)
            if bayes_path.exists()
            else pipeline.numeric_encoder.score_bayesian_rating(catalog)
        )
        resolver = TitleResolver.from_catalog(catalog)
        item_user_cf = load_cf_matrix(a_dir)
        return cls(
            catalog=catalog,
            pipeline=pipeline,
            index=index,
            matrix=exact.matrix,
            bayesian_ratings=bayesian_ratings,
            resolver=resolver,
            settings=cfg,
            item_user_cf=item_user_cf,
        )

    @classmethod
    def from_catalog(cls, catalog: pd.DataFrame, settings: Settings | None = None) -> RecommenderService:
        """Build an in-memory service directly from a catalog DataFrame (useful for tests/eval)."""
        cfg = settings or Settings()
        df = catalog.reset_index(drop=True)
        pipeline = FeaturePipeline(config=cfg.features, seed=cfg.seed)
        matrix = pipeline.fit_transform(df)
        movie_ids = df["movie_id"].astype(str).tolist()
        index = ExactCosineIndex(matrix=matrix, movie_ids=movie_ids)
        bayesian_ratings = pipeline.numeric_encoder.score_bayesian_rating(df)
        resolver = TitleResolver.from_catalog(df)
        return cls(
            catalog=df,
            pipeline=pipeline,
            index=index,
            matrix=matrix,
            bayesian_ratings=bayesian_ratings,
            resolver=resolver,
            settings=cfg,
        )

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search catalog titles for autocomplete / interactive lookup."""
        return self.resolver.search(query, limit=limit)

    def recommend(
        self,
        liked_movies: list[str] | None = None,
        scores: list[float] | None = None,
        disliked_movies: list[str] | None = None,
        n: int = 10,
        audience: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        enforce_bounds: bool = True,
    ) -> pd.DataFrame:
        """Resolve titles, build taste profile, and return >= n explainable recommendations."""
        liked_list = liked_movies or []
        disliked_list = disliked_movies or []

        eff_audience = validate_audience(audience)
        if year_min is not None and year_max is not None and year_min > year_max:
            raise ValueError(f"year_min ({year_min}) cannot be greater than year_max ({year_max}).")

        liked_rows, merged_scores = self.resolver.resolve_scored(liked_list, scores)
        disliked_rows = self.resolver.resolve_many(disliked_list)
        profile = build_user_profile(
            self.matrix,
            liked_rows=liked_rows,
            liked_scores=merged_scores,
            disliked_rows=disliked_rows,
        )
        exclude_rows = set(liked_rows) | set(disliked_rows)
        return recommend_with_fallback(
            catalog=self.catalog,
            index=self.index,
            matrix=self.matrix,
            bayesian_ratings=self.bayesian_ratings,
            profile=profile,
            seed_rows=liked_rows,
            exclude_rows=exclude_rows,
            n=n,
            audience=eff_audience,
            year_min=year_min,
            year_max=year_max,
            cfg=self.settings.retrieval,
            enforce_bounds=enforce_bounds,
            fast_cache=self.fast_cache,
            item_user_cf=self.item_user_cf,
            user_item_cf=self._get_user_item_cf(),
            disliked_rows=disliked_rows,
        )

    def recommend_records(
        self,
        liked_movies: list[str] | None = None,
        scores: list[float] | None = None,
        disliked_movies: list[str] | None = None,
        n: int = 10,
        audience: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        enforce_bounds: bool = True,
    ) -> list[dict[str, Any]]:
        """Return recommendations as JSON-safe list of dicts with clean None values."""
        df = self.recommend(
            liked_movies=liked_movies,
            scores=scores,
            disliked_movies=disliked_movies,
            n=n,
            audience=audience,
            year_min=year_min,
            year_max=year_max,
            enforce_bounds=enforce_bounds,
        )
        records: list[dict[str, Any]] = df.to_dict(orient="records")
        return records
