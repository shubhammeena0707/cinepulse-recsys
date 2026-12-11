"""Recommendation resolution, profiling, retrieval, re-ranking, and fallback chain."""

from entertainment_engine.recommend.fallback import recommend_with_fallback
from entertainment_engine.recommend.profile import build_user_profile
from entertainment_engine.recommend.rerank import franchise_key, rerank_candidates
from entertainment_engine.recommend.resolve import TitleResolver, normalize_title
from entertainment_engine.recommend.retrieve import build_eligibility_mask, retrieve_candidates
from entertainment_engine.recommend.service import RecommenderService, build_and_save_index

__all__ = [
    "RecommenderService",
    "TitleResolver",
    "build_and_save_index",
    "build_eligibility_mask",
    "build_user_profile",
    "franchise_key",
    "normalize_title",
    "recommend_with_fallback",
    "rerank_candidates",
    "retrieve_candidates",
]
