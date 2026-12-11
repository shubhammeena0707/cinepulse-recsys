"""Stage 2 re-ranking: quality/popularity blending, franchise dedup, MMR, and explainability."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

_FRANCHISE_SPLIT_RE = re.compile(r"\s*(?::|-|\bpart\b)\s*", re.IGNORECASE)
_TRAILING_NUMERAL_RE = re.compile(r"(?:\s+(?:\d+|[ivx]{1,4}))+$", re.IGNORECASE)


def franchise_key(title: str) -> str:
    """Extract a normalized franchise root key to avoid returning 5 sequels in top 10."""
    base = _FRANCHISE_SPLIT_RE.split(title.strip(), maxsplit=1)[0]
    base = _TRAILING_NUMERAL_RE.sub("", base).strip().lower()
    return base or title.strip().lower()


@dataclass
class RankedCandidate:
    """Re-ranked candidate row with scores and human-readable reasons."""

    row: int
    similarity: float
    score: float
    closest_liked: str | None
    reasons: list[str]


def _as_set(val: object) -> set[str]:
    if val is None:
        return set()
    if isinstance(val, (list, tuple, set, np.ndarray)):
        return {str(x) for x in val if str(x)}
    if isinstance(val, str):
        return {val} if val else set()
    try:
        if pd.isna(val):  # type: ignore[call-overload]
            return set()
    except (TypeError, ValueError):
        pass
    return {str(val)}


def _build_reasons(
    cand_genres: set[str],
    cand_dirs: set[str],
    cand_cast: set[str],
    seed_genres: set[str],
    seed_dirs: set[str],
    seed_cast: set[str],
    closest_display: str,
) -> list[str]:
    reasons: list[str] = []
    shared_genres = sorted(cand_genres & seed_genres)
    if shared_genres:
        reasons.append(f"Shares {', '.join(shared_genres[:3])} genre(s)")

    shared_dirs = sorted(cand_dirs & seed_dirs)
    if shared_dirs:
        reasons.append(f"Directed by {', '.join(shared_dirs[:2])}")
    else:
        shared_cast = sorted(cand_cast & seed_cast)
        if shared_cast:
            reasons.append(f"Stars {', '.join(shared_cast[:2])}")

    if len(reasons) < 2:
        reasons.append(f"Similar content profile to {closest_display}")
    return reasons[:2]


def explain_candidate(
    cand_row: int,
    seed_rows: list[int],
    catalog: pd.DataFrame,
    matrix: np.ndarray,
) -> tuple[str | None, list[str]]:
    """Produce closest liked movie and 1-2 grounded human-readable reasons."""
    if not seed_rows:
        return None, ["High overall quality and popularity match"]

    sims = matrix[seed_rows] @ matrix[cand_row]
    best_seed = seed_rows[int(np.argmax(sims))]

    closest_display = str(catalog["display_title"].iloc[best_seed])
    cand_genres = _as_set(catalog["genres"].iloc[cand_row]) - {"Unknown"}
    seed_genres: set[str] = set()
    seed_dirs: set[str] = set()
    seed_cast: set[str] = set()
    genres_s = catalog["genres"]
    dirs_s = catalog["directors"]
    cast_s = catalog["cast"]
    for s in seed_rows:
        seed_genres.update(_as_set(genres_s.iloc[s]))
        seed_dirs.update(_as_set(dirs_s.iloc[s]))
        seed_cast.update(_as_set(cast_s.iloc[s]))

    cand_dirs = _as_set(dirs_s.iloc[cand_row])
    cand_cast = _as_set(cast_s.iloc[cand_row])
    return closest_display, _build_reasons(
        cand_genres, cand_dirs, cand_cast, seed_genres, seed_dirs, seed_cast, closest_display
    )


def rerank_candidates(
    cand_rows: np.ndarray,
    cand_sims: np.ndarray,
    catalog: pd.DataFrame,
    matrix: np.ndarray,
    bayesian_ratings: np.ndarray,
    seed_rows: list[int],
    top_n: int,
    similarity_weight: float = 0.70,
    rating_weight: float = 0.20,
    popularity_weight: float = 0.10,
    recency_weight: float = 0.00,
    mmr_lambda: float = 0.75,
    dedup_franchise: bool = True,
    seen_franchises: set[str] | None = None,
    votes_arr: np.ndarray | None = None,
    years_arr: np.ndarray | None = None,
    fkeys_arr: list[str] | None = None,
    include_explanations: bool = True,
    display_titles_col: list[str] | None = None,
    genres_col: list[list[str]] | None = None,
    directors_col: list[list[str]] | None = None,
    cast_col: list[list[str]] | None = None,
) -> list[RankedCandidate]:
    """Re-rank candidates with quality/popularity signals, franchise dedup, and MMR diversity."""
    n_cands = len(cand_rows)
    if n_cands == 0 or top_n <= 0:
        return []

    sims_f = np.asarray(cand_sims, dtype=np.float32)
    # Cosine similarity lies in [-1, 1]; unbounded hybrid z-scores use logistic sigmoid so top items are not clipped flat.
    if float(sims_f.max()) > 1.0 + 1e-4 or float(sims_f.min()) < -1.0 - 1e-4:
        sims_norm = 1.0 / (1.0 + np.exp(-np.clip(sims_f, -10.0, 10.0)))
    else:
        sims_norm = np.clip((sims_f + 1.0) * 0.5, 0.0, 1.0)

    bayes_vals = bayesian_ratings[cand_rows]
    bayes_norm = np.clip(bayes_vals / 10.0, 0.0, 1.0)

    if popularity_weight != 0.0:
        votes = (
            votes_arr[cand_rows]
            if votes_arr is not None
            else pd.to_numeric(catalog["n_ratings"].iloc[cand_rows], errors="coerce").fillna(0.0).to_numpy()
        )
        log_pop = np.log1p(np.clip(votes, 0.0, None))
        max_pop_val = float(log_pop.max()) if len(log_pop) > 0 else 0.0
        pop_norm = log_pop / max_pop_val if max_pop_val > 0.0 else log_pop
    else:
        pop_norm = np.zeros(n_cands, dtype=np.float32)

    if recency_weight != 0.0:
        if years_arr is not None:
            raw_years = years_arr[cand_rows]
            years = np.where(np.isnan(raw_years), 1990.0, raw_years)
        else:
            years = pd.to_numeric(catalog["year"].iloc[cand_rows], errors="coerce").fillna(1990.0).to_numpy()
        recency_norm = np.clip((years - 1950.0) / 80.0, 0.0, 1.0)
    else:
        recency_norm = np.zeros(n_cands, dtype=np.float32)

    relevance = (
        similarity_weight * sims_norm
        + rating_weight * bayes_norm
        + popularity_weight * pop_norm
        + recency_weight * recency_norm
    )

    # Fast path when no MMR diversity penalty and no franchise deduplication
    if mmr_lambda >= 0.999 and not dedup_franchise:
        k_pick = min(top_n, n_cands)
        if k_pick < n_cands:
            part_idx = np.argpartition(relevance, -k_pick)[-k_pick:]
            selected_positions = part_idx[np.argsort(relevance[part_idx])[::-1]].tolist()
        else:
            selected_positions = np.argsort(relevance)[::-1][:k_pick].tolist()
    else:
        cand_vecs = matrix[cand_rows]
        if fkeys_arr is not None:
            cand_fkeys = [fkeys_arr[int(r)] for r in cand_rows]
        else:
            cand_titles = catalog["title"].iloc[cand_rows].astype(str).tolist()
            cand_fkeys = [franchise_key(t) for t in cand_titles]

        active_franchises = set(seen_franchises or set())
        fkey_to_positions: dict[str, list[int]] = {}
        franchise_eligible = np.ones(n_cands, dtype=bool)
        if dedup_franchise:
            for pos, fk in enumerate(cand_fkeys):
                fkey_to_positions.setdefault(fk, []).append(pos)
                if fk in active_franchises:
                    franchise_eligible[pos] = False

        selected_positions = []
        remaining_mask = np.ones(n_cands, dtype=bool)
        max_sim_to_sel = np.full(n_cands, -1.0, dtype=np.float32)
        dedup_active = dedup_franchise

        while remaining_mask.any() and len(selected_positions) < top_n:
            eligible = remaining_mask & franchise_eligible if dedup_active else remaining_mask
            if not eligible.any():
                dedup_active = False
                continue

            if not selected_positions or mmr_lambda >= 0.999:
                mmr_scores = relevance
            else:
                mmr_scores = mmr_lambda * relevance - (1.0 - mmr_lambda) * max_sim_to_sel

            masked_scores = np.where(eligible, mmr_scores, -np.inf)
            best_pos = int(np.argmax(masked_scores))
            if not np.isfinite(masked_scores[best_pos]):
                break

            selected_positions.append(best_pos)
            fk = cand_fkeys[best_pos]
            active_franchises.add(fk)
            if dedup_active:
                for p in fkey_to_positions[fk]:
                    franchise_eligible[p] = False
            remaining_mask[best_pos] = False
            if mmr_lambda < 0.999 and len(selected_positions) < top_n:
                sims_to_new = cand_vecs @ cand_vecs[best_pos]
                max_sim_to_sel = np.maximum(max_sim_to_sel, sims_to_new)

        if seen_franchises is not None:
            seen_franchises.update(active_franchises)

    # Build explanations in batch when requested
    explanations: list[tuple[str | None, list[str]]] = []
    if not include_explanations:
        explanations = [(None, []) for _ in selected_positions]
    elif not seed_rows:
        explanations = [(None, ["High overall quality and popularity match"]) for _ in selected_positions]
    else:
        sel_rows = [int(cand_rows[p]) for p in selected_positions]
        sim_to_seeds = matrix[sel_rows] @ matrix[seed_rows].T
        best_seed_indices = np.argmax(sim_to_seeds, axis=1)

        disp_src = display_titles_col if display_titles_col is not None else catalog["display_title"].astype(str).tolist()
        gen_src = genres_col if genres_col is not None else catalog["genres"].tolist()
        dir_src = directors_col if directors_col is not None else catalog["directors"].tolist()
        cast_src = cast_col if cast_col is not None else catalog["cast"].tolist()

        seed_genres: set[str] = set()
        seed_dirs: set[str] = set()
        seed_cast: set[str] = set()
        for s in seed_rows:
            seed_genres.update(_as_set(gen_src[s]))
            seed_dirs.update(_as_set(dir_src[s]))
            seed_cast.update(_as_set(cast_src[s]))

        for idx_in_sel, row_idx in enumerate(sel_rows):
            best_seed = seed_rows[int(best_seed_indices[idx_in_sel])]
            closest_disp = str(disp_src[best_seed])
            cand_genres = _as_set(gen_src[row_idx]) - {"Unknown"}
            cand_dirs = _as_set(dir_src[row_idx])
            cand_cast = _as_set(cast_src[row_idx])
            reasons = _build_reasons(
                cand_genres, cand_dirs, cand_cast, seed_genres, seed_dirs, seed_cast, closest_disp
            )
            explanations.append((closest_disp, reasons))

    results: list[RankedCandidate] = []
    for pos, (closest, reasons) in zip(selected_positions, explanations, strict=True):
        row_idx = int(cand_rows[pos])
        results.append(
            RankedCandidate(
                row=row_idx,
                similarity=float(cand_sims[pos]),
                score=float(relevance[pos]),
                closest_liked=closest,
                reasons=reasons,
            )
        )
    return results
