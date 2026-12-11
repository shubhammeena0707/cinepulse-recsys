"""End-to-end Phase 1 data ingestion pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from entertainment_engine.config import Settings
from entertainment_engine.data.clean import (
    clean_catalog,
    generate_data_quality_report,
    ingest_imdb_basics_and_ratings,
    ingest_imdb_people,
    ingest_movielens_small_catalog,
    ingest_tmdb_csv,
)
from entertainment_engine.data.download import (
    download_imdb,
    download_movielens,
    download_tmdb,
    fetch_tmdb_api_metadata,
)
from entertainment_engine.data.schema import validate_catalog

logger = logging.getLogger(__name__)


def run_ingestion(
    settings: Settings,
    download: bool = True,
    include_movielens: bool = False,
    tmdb_api_enrich: bool | None = None,
    source: str = "imdb-tmdb",
) -> tuple[pd.DataFrame, Path]:
    """Download, stream-ingest, join, clean, validate, and save catalog to Parquet.

    Args:
        settings: Loaded application settings.
        download: Whether to download missing raw files.
        include_movielens: Also download MovieLens ratings/links for evaluation.
        tmdb_api_enrich: Override TMDB API enrichment flag.
        source: `"imdb-tmdb"` (full 100k+ pipeline) or `"movielens-small"` (lightweight ~9.7k catalog).

    Returns:
        Tuple of `(cleaned_catalog_df, parquet_output_path)`.
    """
    cfg = settings.data
    if source in {"movielens", "movielens-small"}:
        variant = "small" if source == "movielens-small" else cfg.movielens_variant
        folder = "ml-25m" if variant == "25m" else "ml-latest-small"
        ml_dir = download_movielens(cfg, variant=variant) if download else cfg.movielens_dir / folder
        merged_df, steps = ingest_movielens_small_catalog(ml_dir)
    elif source == "imdb-tmdb":
        if download:
            imdb_paths = download_imdb(cfg)
            tmdb_path = download_tmdb(cfg)
            if include_movielens:
                download_movielens(cfg)
        else:
            imdb_paths = {name: cfg.raw_dir / "imdb" / name for name in cfg.imdb_files}
            tmdb_path = (
                Path(cfg.tmdb_local_path)
                if cfg.tmdb_local_path is not None
                else cfg.raw_dir / "tmdb" / "TMDB_movie_dataset_v11.csv"
            )

        basics_df, steps = ingest_imdb_basics_and_ratings(
            basics_path=imdb_paths["title.basics.tsv.gz"],
            ratings_path=imdb_paths["title.ratings.tsv.gz"],
            min_votes=cfg.min_votes,
            min_catalog_size=cfg.min_catalog_size,
            fallback_thresholds=cfg.fallback_vote_thresholds,
            chunk_size=cfg.chunk_size,
        )

        tconst_list = basics_df["tconst"].astype(str).tolist()
        target_tconsts = set(tconst_list)
        directors_map, cast_map = ingest_imdb_people(
            crew_path=imdb_paths["title.crew.tsv.gz"],
            principals_path=imdb_paths["title.principals.tsv.gz"],
            names_path=imdb_paths["name.basics.tsv.gz"],
            target_tconsts=target_tconsts,
            top_cast_limit=cfg.top_cast_limit,
            chunk_size=cfg.chunk_size,
        )
        basics_df["directors"] = [directors_map.get(t) for t in tconst_list]
        basics_df["cast"] = [cast_map.get(t) for t in tconst_list]

        if tmdb_path.exists():
            tmdb_df = ingest_tmdb_csv(
                tmdb_path=tmdb_path,
                target_tconsts=target_tconsts,
                chunk_size=min(cfg.chunk_size, 100_000),
            )
            steps["tmdb_matched_rows"] = len(tmdb_df)
            merged_df = basics_df.merge(tmdb_df, on="tconst", how="left")
        else:
            logger.warning(
                "TMDB dataset not found at %s; proceeding with IMDb columns only.", tmdb_path
            )
            steps["tmdb_matched_rows"] = 0
            merged_df = basics_df

        use_api = cfg.tmdb_api_enrich if tmdb_api_enrich is None else tmdb_api_enrich
        if use_api:
            if "overview" in merged_df.columns:
                ov_series = merged_df["overview"].astype("string").str.strip()
                missing_mask = ov_series.isna() | (ov_series == "") | (ov_series == r"\N")
                missing_overview_ids = merged_df.loc[missing_mask, "tconst"].astype(str).tolist()
            else:
                missing_overview_ids = merged_df["tconst"].astype(str).tolist()

            api_data = fetch_tmdb_api_metadata(
                missing_overview_ids, max_requests=cfg.tmdb_api_max_requests
            )
            if api_data:
                tconst_to_pos = {
                    tc: pos for pos, tc in enumerate(merged_df["tconst"].astype(str).tolist())
                }
                for col in ("overview", "tagline", "keywords", "tmdb_id"):
                    if col not in merged_df.columns:
                        col_vals: list[Any] = [None] * len(merged_df)
                    else:
                        col_vals = merged_df[col].tolist()
                    for tc, fields in api_data.items():
                        pos = tconst_to_pos.get(tc)
                        if pos is None or col not in fields:
                            continue
                        cur = col_vals[pos]
                        if cur is None or cur is pd.NA or (isinstance(cur, float) and pd.isna(cur)) or cur == "":
                            col_vals[pos] = fields[col]
                    merged_df[col] = col_vals
    else:
        raise ValueError(
            f"Unknown data source '{source}'. Expected 'imdb-tmdb', 'movielens', or 'movielens-small'."
        )

    cleaned_df, clean_stats = clean_catalog(merged_df)
    validate_catalog(cleaned_df)

    all_steps: dict[str, Any] = {**steps, **clean_stats}
    cfg.catalog_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_parquet(cfg.catalog_path, index=False, compression="zstd")
    logger.info("Saved %d movies to %s", len(cleaned_df), cfg.catalog_path)

    generate_data_quality_report(all_steps, cleaned_df, cfg.data_quality_report_path)
    return cleaned_df, cfg.catalog_path
