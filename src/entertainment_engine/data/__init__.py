"""Data download, ingestion, cleaning, and schema validation."""

from entertainment_engine.data.clean import (
    clean_catalog,
    format_display_title,
    generate_data_quality_report,
    parse_multi_value,
    sanitize_rating,
    sanitize_runtime,
    sanitize_votes,
    sanitize_year,
)
from entertainment_engine.data.pipeline import run_ingestion
from entertainment_engine.data.schema import CATALOG_COLUMNS, validate_catalog

__all__ = [
    "CATALOG_COLUMNS",
    "clean_catalog",
    "format_display_title",
    "generate_data_quality_report",
    "parse_multi_value",
    "run_ingestion",
    "sanitize_rating",
    "sanitize_runtime",
    "sanitize_votes",
    "sanitize_year",
    "validate_catalog",
]
