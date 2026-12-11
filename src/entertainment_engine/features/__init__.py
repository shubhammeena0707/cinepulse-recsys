"""Feature engineering pipeline for genres, text, cast/directors, and numeric metadata."""

from entertainment_engine.features.build import FeaturePipeline
from entertainment_engine.features.scalers import NumericFeatureEncoder, compute_bayesian_rating
from entertainment_engine.features.text import TextEncoder, compose_text_corpus

__all__ = [
    "FeaturePipeline",
    "NumericFeatureEncoder",
    "TextEncoder",
    "compose_text_corpus",
    "compute_bayesian_rating",
]
