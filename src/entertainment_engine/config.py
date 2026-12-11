"""Configuration models and YAML loader for Entertainment Engine."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """Settings for dataset download, ingestion, and cleaning."""

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    movielens_dir: Path = Path("data/movielens")
    catalog_path: Path = Path("data/processed/movies.parquet")
    data_quality_report_path: Path = Path("reports/data_quality.md")
    min_votes: int = 100
    min_catalog_size: int = 100_000
    fallback_vote_thresholds: list[int] = Field(default_factory=lambda: [100, 50, 25, 10, 5, 0])
    top_cast_limit: int = 5
    chunk_size: int = 250_000
    imdb_base_url: str = "https://datasets.imdbws.com"
    imdb_files: list[str] = Field(
        default_factory=lambda: [
            "title.basics.tsv.gz",
            "title.ratings.tsv.gz",
            "title.crew.tsv.gz",
            "title.principals.tsv.gz",
            "name.basics.tsv.gz",
        ]
    )
    tmdb_dataset_url: str = (
        "https://huggingface.co/datasets/ada-datadruids/full_tmdb_movies_dataset/"
        "resolve/main/TMDB_movie_dataset_v11.csv"
    )
    tmdb_dataset_sha256: str | None = (
        "a9c84f718dd5c02bc2e971656ee706f28aa0257b78d552a50cc9e91fdca1ef46"
    )
    tmdb_local_path: Path | None = None
    tmdb_api_enrich: bool = False
    tmdb_api_max_requests: int = 500
    movielens_variant: str = "small"
    movielens_urls: dict[str, str] = Field(
        default_factory=lambda: {
            "small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
            "25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
        }
    )
    movielens_hf_25m_base: str = "https://huggingface.co/datasets/terkyz/ML-25m/resolve/main"


class FeatureWeightsConfig(BaseModel):
    """Relative block weights applied after per-block L2 normalization."""

    genre: float = 1.0
    text: float = 1.5
    people: float = 0.5
    numeric: float = 0.3


class FeaturesConfig(BaseModel):
    """Settings for feature extraction and dimensionality reduction."""

    tfidf_max_features: int = 25_000
    tfidf_min_df: int = 5
    tfidf_max_df: float = 0.6
    text_svd_dims: int = 192
    use_sentence_embeddings: bool = False
    sentence_model_name: str = "all-MiniLM-L6-v2"
    people_max_features: int = 10_000
    people_min_df: int = 5
    people_svd_dims: int = 64
    bayesian_m: float = 100.0
    bayesian_m_percentile: float | None = 0.75
    weights: FeatureWeightsConfig = Field(default_factory=FeatureWeightsConfig)


class RetrievalConfig(BaseModel):
    """Settings for index serving, ranking, MMR diversity, and fallback."""

    artifacts_dir: Path = Path("artifacts")
    use_ann: bool = False
    candidate_pool_size: int = 400
    default_n: int = 10
    min_n: int = 10
    max_n: int = 100
    mmr_lambda: float = 0.75
    dedup_franchise: bool = True
    similarity_weight: float = 0.70
    rating_weight: float = 0.20
    popularity_weight: float = 0.10
    recency_weight: float = 0.00
    hybrid_alpha: float = 0.50
    use_dynamic_alpha: bool = True


class EvaluationConfig(BaseModel):
    """Settings for temporal MovieLens evaluation and benchmarking."""

    positive_rating_threshold: float = 4.0
    min_user_ratings: int = 10
    test_ratio: float = 0.2
    split: str = "global_time"
    k: int = 10
    max_eval_users: int = 1000
    random_search_trials: int = 35
    cf_max_users: int = 25000
    benchmarks_report_path: Path = Path("reports/benchmarks.md")


class Settings(BaseModel):
    """Top-level configuration container for Entertainment Engine."""

    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)


def find_project_root() -> Path:
    """Locate the repository root by walking up to pyproject.toml."""
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return here.parents[2]


def load_config(path: Path | str | None = None) -> Settings:
    """Load settings from a YAML config file, falling back to defaults when path is omitted."""
    if path is not None:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
    else:
        config_path = Path("configs/config.yaml")
        if not config_path.exists():
            return Settings()

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if loaded is None:
        return Settings()
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file '{config_path}' must contain a YAML mapping.")
    return Settings.model_validate(loaded)
