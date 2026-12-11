"""Backward-compatible thin CLI & helper wrapper around entertainment_engine."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from entertainment_engine.cli import _json_clean_records, format_recommendations_table
from entertainment_engine.config import Settings, load_config
from entertainment_engine.data.clean import clean_catalog
from entertainment_engine.exceptions import EntertainmentEngineError
from entertainment_engine.features.build import FeaturePipeline
from entertainment_engine.features.scalers import NumericFeatureEncoder
from entertainment_engine.index.exact import ExactCosineIndex
from entertainment_engine.recommend.fallback import recommend_with_fallback
from entertainment_engine.recommend.profile import build_user_profile
from entertainment_engine.recommend.resolve import TitleResolver
from entertainment_engine.recommend.service import RecommenderService


def load_and_clean_data(path: str | Path = "data/processed/movies.parquet") -> pd.DataFrame:
    """Load Parquet catalog (or legacy JSON) into the canonical cleaned DataFrame."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Catalog file not found: '{p}'. "
            "Run 'entertainment-engine quickstart' (or 'entertainment-engine data') first."
        )
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p).reset_index(drop=True)
    raw = pd.read_json(p)
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    if "tconst" not in raw.columns and "movie_id" not in raw.columns:
        raw["movie_id"] = [f"legacy_{i:06d}" for i in range(len(raw))]
    if "year" not in raw.columns and "release_date" in raw.columns:
        raw["year"] = pd.to_datetime(raw["release_date"], errors="coerce").dt.year
    if "genres" not in raw.columns and "major_genre" in raw.columns:
        raw["genres"] = raw["major_genre"]
    cleaned, _ = clean_catalog(raw)
    return cleaned


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Build float32 L2-normalized feature matrix from a catalog DataFrame."""
    pipeline = FeaturePipeline().fit(df)
    return df, pipeline.transform(df)


def build_profile(
    liked_titles: list[str],
    df: pd.DataFrame,
    matrix: np.ndarray,
    scores: list[float] | None = None,
) -> np.ndarray:
    """Resolve liked titles and compute a mean-centered user taste profile."""
    resolver = TitleResolver.from_catalog(df)
    liked_rows = resolver.resolve_many(liked_titles)
    return build_user_profile(matrix, liked_rows=liked_rows, liked_scores=scores)


def recommend_cosine(
    profile: np.ndarray,
    df: pd.DataFrame,
    matrix: np.ndarray,
    exclude_titles: list[str] | None = None,
    n: int = 10,
    audience: str | None = None,
) -> pd.DataFrame:
    """Recommend >= n movies via cosine retrieval + fallback chain."""
    resolver = TitleResolver.from_catalog(df)
    excl = set(resolver.resolve_many(exclude_titles or []))
    bayes = NumericFeatureEncoder().fit(df).score_bayesian_rating(df)
    index = ExactCosineIndex(matrix=matrix, movie_ids=df["movie_id"].astype(str).tolist())
    return recommend_with_fallback(
        catalog=df,
        index=index,
        matrix=matrix,
        bayesian_ratings=bayes,
        profile=profile,
        seed_rows=list(excl),
        exclude_rows=excl,
        n=n,
        audience=audience,
    )


def recommend_knn(
    liked_titles: list[str],
    df: pd.DataFrame,
    matrix: np.ndarray,
    k: int = 10,
    audience: str | None = None,
) -> pd.DataFrame:
    """Backward-compatible wrapper using prebuilt index retrieval + fallback."""
    profile = build_profile(liked_titles, df, matrix)
    return recommend_cosine(
        profile=profile,
        df=df,
        matrix=matrix,
        exclude_titles=liked_titles,
        n=k,
        audience=audience,
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for legacy recommend.py CLI."""
    parser = argparse.ArgumentParser(description="Content-based movie recommender CLI")
    parser.add_argument("--data", default=None, help="Optional Parquet or legacy JSON catalog path")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Prebuilt artifacts directory")
    parser.add_argument("--movies", nargs="+", required=True, help="Liked movie titles or IDs")
    parser.add_argument("--scores", nargs="+", type=float, help="Optional 1-10 scores")
    parser.add_argument("--disliked", nargs="+", default=[], help="Optional disliked movie titles")
    parser.add_argument(
        "--method",
        choices=["cosine", "knn"],
        default="cosine",
        help="Retrieval method ('cosine' index or legacy 'knn' wrapper)",
    )
    parser.add_argument("--audience", choices=["all", "15-25", "family"], default="all")
    parser.add_argument("--year-min", type=int, default=None)
    parser.add_argument("--year-max", type=int, default=None)
    parser.add_argument("-n", type=int, default=10, help="Number of recommendations (10-100)")
    parser.add_argument("--json", action="store_true", help="Print JSON output instead of table")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Thin backward-compatible CLI preserving old recommend.py flags."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        settings: Settings = load_config(None)
        artifacts_path = Path(args.artifacts_dir)
        aud = None if args.audience == "all" else args.audience

        if (
            args.method == "knn"
            and args.data is not None
            and not args.disliked
            and not args.scores
            and args.year_min is None
            and args.year_max is None
        ):
            df = load_and_clean_data(args.data)
            _, matrix = build_features(df)
            recs_df = recommend_knn(args.movies, df, matrix, k=args.n, audience=aud)
            records = recs_df.to_dict(orient="records")
        else:
            if args.data is None and RecommenderService.has_artifacts(artifacts_path, settings=settings):
                svc = RecommenderService.from_artifacts(artifacts_path, settings=settings)
            elif args.data is not None:
                svc = RecommenderService.from_catalog(
                    load_and_clean_data(args.data), settings=settings
                )
            elif settings.data.catalog_path.exists():
                svc = RecommenderService.from_catalog(
                    load_and_clean_data(settings.data.catalog_path), settings=settings
                )
            else:
                raise FileNotFoundError(
                    f"Neither artifacts in '{artifacts_path}' nor catalog at '{settings.data.catalog_path}' "
                    "were found. Run 'entertainment-engine quickstart' first."
                )

            records = svc.recommend_records(
                liked_movies=args.movies,
                scores=args.scores,
                disliked_movies=args.disliked,
                n=args.n,
                audience=aud,
                year_min=args.year_min,
                year_max=args.year_max,
            )

        if args.json:
            print(json.dumps(_json_clean_records(records), indent=2))
        else:
            print(format_recommendations_table(records))
        return 0
    except (EntertainmentEngineError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
