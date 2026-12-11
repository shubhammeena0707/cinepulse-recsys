"""Guaranteed >= 10 results fallback chain across strict, relaxed, and popular tiers."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from entertainment_engine.config import RetrievalConfig
from entertainment_engine.exceptions import InsufficientCandidates
from entertainment_engine.index.exact import VectorIndex
from entertainment_engine.recommend.cf import dynamic_hybrid_alpha, hybrid_top_k
from entertainment_engine.recommend.rerank import RankedCandidate, franchise_key, rerank_candidates
from entertainment_engine.recommend.retrieve import (
    build_eligibility_mask,
    retrieve_candidates,
    validate_audience,
)

logger = logging.getLogger(__name__)

RECOMMEND_COLUMNS = [
    "movie_id",
    "title",
    "display_title",
    "year",
    "genres",
    "directors",
    "avg_rating",
    "n_ratings",
    "audience_bucket",
    "similarity",
    "score",
    "source",
    "closest_liked",
    "reasons",
]


def _coerce_str_list(val: object) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple, set, np.ndarray)):
        return [str(x) for x in val if str(x)]
    if isinstance(val, str):
        return [val] if val else []
    try:
        if pd.isna(val):  # type: ignore[call-overload]
            return []
    except (TypeError, ValueError):
        pass
    return [str(val)]


@dataclass
class CatalogFastCache:
    """Pre-extracted numpy/list arrays for low-latency masking, re-ranking, and output."""

    years: np.ndarray
    votes: np.ndarray
    audience_buckets: np.ndarray
    franchise_keys: list[str]
    movie_ids: list[str]
    titles: list[str]
    display_titles: list[str]
    genres: list[list[str]]
    directors: list[list[str]]
    cast: list[list[str]]
    ratings: list[float | None]
    genre_to_rows: dict[str, np.ndarray]

    @classmethod
    def from_catalog(cls, catalog: pd.DataFrame) -> CatalogFastCache:
        n_rows = len(catalog)
        years = (
            pd.to_numeric(catalog["year"], errors="coerce").to_numpy(dtype=np.float32)
            if "year" in catalog.columns
            else np.full(n_rows, np.nan, dtype=np.float32)
        )
        votes = (
            pd.to_numeric(catalog["n_ratings"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "n_ratings" in catalog.columns
            else np.zeros(n_rows, dtype=np.float32)
        )
        aud = (
            catalog["audience_bucket"].fillna("general").astype(str).to_numpy(dtype=str)
            if "audience_bucket" in catalog.columns
            else np.full(n_rows, "general", dtype=str)
        )
        titles = catalog["title"].astype(str).tolist()
        fkeys = [franchise_key(t) for t in titles]
        movie_ids = catalog["movie_id"].astype(str).tolist()
        display_titles = (
            catalog["display_title"].astype(str).tolist()
            if "display_title" in catalog.columns
            else titles
        )
        genres = (
            [_coerce_str_list(g) for g in catalog["genres"].tolist()]
            if "genres" in catalog.columns
            else [[] for _ in range(n_rows)]
        )
        directors = (
            [_coerce_str_list(d) for d in catalog["directors"].tolist()]
            if "directors" in catalog.columns
            else [[] for _ in range(n_rows)]
        )
        cast = (
            [_coerce_str_list(c) for c in catalog["cast"].tolist()]
            if "cast" in catalog.columns
            else [[] for _ in range(n_rows)]
        )
        ratings: list[float | None] = (
            [None if (r is None or pd.isna(r)) else round(float(r), 2) for r in catalog["avg_rating"].tolist()]
            if "avg_rating" in catalog.columns
            else [None] * n_rows
        )

        genre_buckets: dict[str, list[int]] = {}
        for idx, g_list in enumerate(genres):
            for g in g_list:
                if g and g != "Unknown":
                    genre_buckets.setdefault(g, []).append(idx)
        genre_to_rows = {g: np.asarray(idxs, dtype=np.int64) for g, idxs in genre_buckets.items()}

        return cls(
            years=years,
            votes=votes,
            audience_buckets=aud,
            franchise_keys=fkeys,
            movie_ids=movie_ids,
            titles=titles,
            display_titles=display_titles,
            genres=genres,
            directors=directors,
            cast=cast,
            ratings=ratings,
            genre_to_rows=genre_to_rows,
        )


def _popularity_backfill(
    catalog: pd.DataFrame,
    bayesian_ratings: np.ndarray,
    candidate_rows: np.ndarray,
    needed: int,
    reason: str,
    closest_liked: str | None = None,
    votes_arr: np.ndarray | None = None,
) -> list[tuple[int, float, list[str], str | None]]:
    n_cands = len(candidate_rows)
    if needed <= 0 or n_cands == 0:
        return []
    votes = (
        votes_arr[candidate_rows]
        if votes_arr is not None
        else pd.to_numeric(catalog["n_ratings"].iloc[candidate_rows], errors="coerce").fillna(0.0).to_numpy()
    )
    max_log = max(1.0, float(np.log1p(max(0.0, float(votes.max())))))
    pop_score = (bayesian_ratings[candidate_rows] / 10.0) * 0.7 + (
        np.log1p(np.clip(votes, 0.0, None)) / max_log
    ) * 0.3
    k_pick = min(needed, n_cands)
    if k_pick < n_cands:
        part_idx = np.argpartition(pop_score, -k_pick)[-k_pick:]
        order = part_idx[np.argsort(pop_score[part_idx])[::-1]]
    else:
        order = np.argsort(pop_score)[::-1][:k_pick]
    out: list[tuple[int, float, list[str], str | None]] = []
    for pos in order:
        r = int(candidate_rows[pos])
        out.append((r, float(pop_score[pos]), [reason], closest_liked))
    return out


def recommend_with_fallback(
    catalog: pd.DataFrame,
    index: VectorIndex,
    matrix: np.ndarray,
    bayesian_ratings: np.ndarray,
    profile: np.ndarray,
    seed_rows: list[int],
    exclude_rows: set[int],
    n: int = 10,
    audience: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    cfg: RetrievalConfig | None = None,
    enforce_bounds: bool = True,
    fast_cache: CatalogFastCache | None = None,
    include_explanations: bool = True,
    item_user_cf: csr_matrix | None = None,
    user_item_cf: csr_matrix | None = None,
    disliked_rows: list[int] | None = None,
    hybrid_alpha: float | None = None,
) -> pd.DataFrame:
    """Execute the 4-stage fallback chain so >= n recommendations are always returned.

    Fallback order:
    1. `similar` / `hybrid`: strict audience + year filters -> retrieval + MMR re-ranking
    2. `relaxed`: widen/drop year bounds, then relax audience filter to `'all'`
    3. `popular_backfill` (genre): Bayesian-popular movies sharing user's preferred genres
    4. `popular_backfill` (global): global Bayesian-popular unseen movies
    """
    rcfg = cfg or RetrievalConfig()
    if enforce_bounds and (n < rcfg.min_n or n > rcfg.max_n):
        raise ValueError(f"Requested n={n} must be between {rcfg.min_n} and {rcfg.max_n}.")
    if n <= 0:
        return pd.DataFrame(columns=RECOMMEND_COLUMNS)

    eff_audience = validate_audience(audience)
    if year_min is not None and year_max is not None and year_min > year_max:
        raise ValueError(f"year_min ({year_min}) cannot be greater than year_max ({year_max}).")

    cache = fast_cache or CatalogFastCache.from_catalog(catalog)
    n_items = len(cache.movie_ids)
    selected_rows: set[int] = set(exclude_rows)
    seen_franchises: set[str] = {
        cache.franchise_keys[r] for r in seed_rows if 0 <= r < n_items
    }
    records: list[dict[str, object]] = []

    def _build_record(
        r_idx: int,
        similarity: float,
        score: float,
        source: str,
        closest_liked: str | None,
        reasons: list[str],
    ) -> dict[str, object]:
        yr_val = cache.years[r_idx]
        return {
            "movie_id": cache.movie_ids[r_idx],
            "title": cache.titles[r_idx],
            "display_title": cache.display_titles[r_idx],
            "year": None if np.isnan(yr_val) else int(yr_val),
            "genres": cache.genres[r_idx],
            "directors": cache.directors[r_idx],
            "avg_rating": cache.ratings[r_idx],
            "n_ratings": int(cache.votes[r_idx]),
            "audience_bucket": str(cache.audience_buckets[r_idx]),
            "similarity": round(similarity, 4),
            "score": round(score, 4),
            "source": source,
            "closest_liked": closest_liked,
            "reasons": reasons,
        }

    def _append_ranked(items: list[RankedCandidate], source: str) -> None:
        for item in items:
            if item.row in selected_rows:
                continue
            selected_rows.add(item.row)
            records.append(
                _build_record(
                    item.row,
                    item.similarity,
                    item.score,
                    source,
                    item.closest_liked,
                    item.reasons,
                )
            )

    def _rerank_stage(c_rows: np.ndarray, c_sims: np.ndarray, top_n: int, dedup: bool) -> list[RankedCandidate]:
        return rerank_candidates(
            c_rows,
            c_sims,
            catalog,
            matrix,
            bayesian_ratings,
            seed_rows=seed_rows,
            top_n=top_n,
            similarity_weight=rcfg.similarity_weight,
            rating_weight=rcfg.rating_weight,
            popularity_weight=rcfg.popularity_weight,
            recency_weight=rcfg.recency_weight,
            mmr_lambda=rcfg.mmr_lambda,
            dedup_franchise=dedup,
            seen_franchises=seen_franchises,
            votes_arr=cache.votes,
            years_arr=cache.years,
            fkeys_arr=cache.franchise_keys,
            include_explanations=include_explanations,
            display_titles_col=cache.display_titles,
            genres_col=cache.genres,
            directors_col=cache.directors,
            cast_col=cache.cast,
        )

    def _backfill_from_mask(
        mask: np.ndarray,
        reason: str,
        closest_liked: str | None = None,
    ) -> None:
        if len(records) >= n:
            return
        cand_indices = np.flatnonzero(mask)
        picks = _popularity_backfill(
            catalog,
            bayesian_ratings,
            cand_indices,
            needed=n - len(records),
            reason=reason,
            closest_liked=closest_liked,
            votes_arr=cache.votes,
        )
        for r_idx, sc, rsns, cl in picks:
            selected_rows.add(r_idx)
            records.append(_build_record(r_idx, 0.0, sc, "popular_backfill", cl, rsns))

    # Stage 1: Strict filters ("hybrid" when CF blended, else "similar")
    strict_mask = build_eligibility_mask(
        catalog,
        audience=eff_audience,
        year_min=year_min,
        year_max=year_max,
        exclude_rows=selected_rows,
        apply_audience_year_rule=True,
        years_arr=cache.years,
        audience_arr=cache.audience_buckets,
    )
    has_profile = float(np.linalg.norm(profile)) >= 1e-8
    use_cf = item_user_cf is not None and len(seed_rows) >= 2
    if use_cf and item_user_cf is not None:
        eff_alpha = (
            hybrid_alpha
            if hybrid_alpha is not None
            else (dynamic_hybrid_alpha(len(seed_rows)) if rcfg.use_dynamic_alpha else rcfg.hybrid_alpha)
        )
        cand_rows, cand_sims, cf_active = hybrid_top_k(
            matrix=matrix,
            profile=profile,
            item_user=item_user_cf,
            liked_rows=seed_rows,
            mask=strict_mask,
            top_k=rcfg.candidate_pool_size,
            alpha=eff_alpha,
            disliked_rows=disliked_rows,
            user_item=user_item_cf,
        )
        stage1_source = "hybrid" if cf_active else "similar"
    else:
        cand_rows, cand_sims = retrieve_candidates(
            index, profile, strict_mask, pool_size=rcfg.candidate_pool_size
        )
        stage1_source = "similar"

    ranked = _rerank_stage(cand_rows, cand_sims, top_n=n, dedup=rcfg.dedup_franchise)
    _append_ranked(ranked, source=stage1_source)

    # Cold-start / zero-norm profile: apply popularity backfill within strict filters first,
    # then relax year while keeping audience before falling back to genre/global backfill.
    if len(records) < n and not has_profile and len(cand_rows) == 0:
        _backfill_from_mask(
            strict_mask,
            reason="Bayesian-weighted popular match for active filters",
        )
        if len(records) < n and (
            year_min is not None or year_max is not None or eff_audience == "15-25"
        ):
            logger.info(
                "Cold-start strict filter returned %d/%d; relaxing year constraints while keeping audience='%s'.",
                len(records),
                n,
                eff_audience,
            )
            relaxed_cold_mask = build_eligibility_mask(
                catalog,
                audience=eff_audience,
                year_min=None,
                year_max=None,
                exclude_rows=selected_rows,
                apply_audience_year_rule=False,
                years_arr=cache.years,
                audience_arr=cache.audience_buckets,
            )
            _backfill_from_mask(
                relaxed_cold_mask,
                reason=f"Bayesian-weighted popular {eff_audience} backfill",
            )

    # Stage 2: Relaxed filters ("relaxed") — widen year first, then relax audience
    if len(records) < n and (has_profile or len(cand_rows) > 0):
        logger.info("Stage 1 returned %d/%d; relaxing year constraints.", len(records), n)
        relaxed_year_mask = build_eligibility_mask(
            catalog,
            audience=eff_audience,
            year_min=None,
            year_max=None,
            exclude_rows=selected_rows,
            apply_audience_year_rule=False,
            years_arr=cache.years,
            audience_arr=cache.audience_buckets,
        )
        c_rows, c_sims = retrieve_candidates(
            index, profile, relaxed_year_mask, pool_size=rcfg.candidate_pool_size
        )
        ranked_rel = _rerank_stage(c_rows, c_sims, top_n=n - len(records), dedup=False)
        _append_ranked(ranked_rel, source="relaxed")

    if len(records) < n and (has_profile or len(cand_rows) > 0) and eff_audience != "all":
        logger.info("Relaxing audience='%s' to 'all' (%d/%d filled).", eff_audience, len(records), n)
        all_mask = build_eligibility_mask(
            catalog,
            audience="all",
            year_min=None,
            year_max=None,
            exclude_rows=selected_rows,
            apply_audience_year_rule=False,
            years_arr=cache.years,
            audience_arr=cache.audience_buckets,
        )
        c_rows, c_sims = retrieve_candidates(
            index, profile, all_mask, pool_size=rcfg.candidate_pool_size
        )
        ranked_all = _rerank_stage(c_rows, c_sims, top_n=n - len(records), dedup=False)
        _append_ranked(ranked_all, source="relaxed")

    # Stage 3: Genre-popular backfill ("popular_backfill")
    if len(records) < n and seed_rows:
        preferred_genres: set[str] = set()
        for r in seed_rows:
            if 0 <= r < n_items:
                preferred_genres.update(cache.genres[r])
        preferred_genres.discard("Unknown")

        if preferred_genres:
            genre_mask = np.zeros(n_items, dtype=bool)
            for g in preferred_genres:
                g_rows = cache.genre_to_rows.get(g)
                if g_rows is not None and g_rows.size > 0:
                    genre_mask[g_rows] = True
            valid_sel = [r for r in selected_rows if 0 <= r < n_items]
            if valid_sel:
                genre_mask[valid_sel] = False
            eligible_genre_rows = np.flatnonzero(genre_mask)

            closest_seed = cache.display_titles[seed_rows[0]] if 0 <= seed_rows[0] < n_items else None
            picks = _popularity_backfill(
                catalog,
                bayesian_ratings,
                eligible_genre_rows,
                needed=n - len(records),
                reason=f"Popular {', '.join(sorted(preferred_genres)[:2])} backfill",
                closest_liked=closest_seed,
                votes_arr=cache.votes,
            )
            for r_idx, sc, rsns, cl in picks:
                selected_rows.add(r_idx)
                records.append(_build_record(r_idx, 0.0, sc, "popular_backfill", cl, rsns))

    # Stage 4: Global Bayesian-popular backfill ("popular_backfill")
    if len(records) < n:
        avail_mask = np.ones(n_items, dtype=bool)
        valid_sel = [r for r in selected_rows if 0 <= r < n_items]
        if valid_sel:
            avail_mask[valid_sel] = False
        remaining_rows = np.flatnonzero(avail_mask)

        picks = _popularity_backfill(
            catalog,
            bayesian_ratings,
            remaining_rows,
            needed=n - len(records),
            reason="Global Bayesian-weighted popular backfill",
            closest_liked=None,
            votes_arr=cache.votes,
        )
        for r_idx, sc, rsns, cl in picks:
            selected_rows.add(r_idx)
            records.append(_build_record(r_idx, 0.0, sc, "popular_backfill", cl, rsns))

    if len(records) < n:
        raise InsufficientCandidates(
            f"Catalog only has {len(records)} eligible candidates after exclusions (< {n})."
        )

    sliced = records[:n]
    df_out = pd.DataFrame(sliced)
    # Preserve Python int/float/None instead of pandas coercing None to float64 NaN
    df_out["year"] = pd.Series([r["year"] for r in sliced], dtype=object)
    df_out["avg_rating"] = pd.Series([r["avg_rating"] for r in sliced], dtype=object)
    return df_out
