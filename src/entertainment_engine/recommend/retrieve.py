"""Stage 1 candidate retrieval with pre-cut audience, year, and exclusion masking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from entertainment_engine.index.exact import VectorIndex

VALID_AUDIENCES = frozenset({"all", "15-25", "family"})


def validate_audience(audience: str | None) -> str:
    """Normalize and validate an audience filter value."""
    aud = (audience or "all").strip().lower() or "all"
    if aud not in VALID_AUDIENCES:
        allowed = ", ".join(sorted(VALID_AUDIENCES))
        raise ValueError(f"Unsupported audience '{audience}'. Expected one of: {allowed}.")
    return aud


def build_eligibility_mask(
    catalog: pd.DataFrame,
    audience: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    exclude_rows: set[int] | None = None,
    apply_audience_year_rule: bool = True,
    years_arr: np.ndarray | None = None,
    audience_arr: np.ndarray | None = None,
) -> np.ndarray:
    """Build a boolean eligibility mask applied BEFORE top-k retrieval."""
    if year_min is not None and year_max is not None and year_min > year_max:
        raise ValueError(f"year_min ({year_min}) cannot be greater than year_max ({year_max}).")

    n_rows = len(catalog)
    mask = np.ones(n_rows, dtype=bool)
    aud = validate_audience(audience)

    def _get_years() -> np.ndarray:
        raw = (
            years_arr
            if years_arr is not None
            else pd.to_numeric(catalog["year"], errors="coerce").to_numpy()
        )
        return np.asarray(raw, dtype=np.float32)

    if aud == "family":
        aud_vals = (
            audience_arr
            if audience_arr is not None
            else catalog["audience_bucket"].fillna("general").astype(str).to_numpy(dtype=str)
        )
        mask &= aud_vals == "family"
    elif aud == "15-25":
        aud_vals = (
            audience_arr
            if audience_arr is not None
            else catalog["audience_bucket"].fillna("general").astype(str).to_numpy(dtype=str)
        )
        mask &= (aud_vals == "teen_adult") | (aud_vals == "general")
        if apply_audience_year_rule and year_min is None:
            yrs = _get_years()
            mask &= np.where(np.isnan(yrs), False, yrs >= 1995)

    if year_min is not None or year_max is not None:
        yrs = _get_years()
        if year_min is not None:
            mask &= np.where(np.isnan(yrs), False, yrs >= year_min)
        if year_max is not None:
            mask &= np.where(np.isnan(yrs), False, yrs <= year_max)

    if exclude_rows:
        valid_excl = [r for r in exclude_rows if 0 <= r < n_rows]
        if valid_excl:
            mask[valid_excl] = False
    return mask


def retrieve_candidates(
    index: VectorIndex,
    profile: np.ndarray,
    mask: np.ndarray,
    pool_size: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Retrieve top `pool_size` candidate `(row_indices, similarity_scores)` matching mask."""
    if pool_size <= 0 or float(np.linalg.norm(profile)) < 1e-8:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    return index.search(profile, mask=mask, top_k=pool_size)
