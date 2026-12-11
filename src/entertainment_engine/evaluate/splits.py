"""MovieLens catalog joining and temporal train/test splitting (global_time & per_user)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class UserSplit:
    """Per-user temporal rating split mapped onto catalog row indices."""

    user_id: int
    train_rows: list[int]
    train_ratings: list[float]
    train_positive_rows: list[int]
    test_positive_rows: set[int]


def load_movielens_joined(movielens_dir: Path, catalog: pd.DataFrame) -> pd.DataFrame:
    """Join MovieLens ratings.csv and links.csv to catalog row indices via IMDb tconst."""
    links_path = movielens_dir / "links.csv"
    ratings_path = movielens_dir / "ratings.csv"
    if not links_path.exists() or not ratings_path.exists():
        raise FileNotFoundError(
            f"MovieLens files (links.csv, ratings.csv) not found in '{movielens_dir}'."
        )

    links = pd.read_csv(links_path, dtype={"movieId": "int32", "imdbId": "string"})
    ratings = pd.read_csv(
        ratings_path,
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
    )

    digits = links["imdbId"].fillna("").str.strip().str.replace(r"\D", "", regex=True)
    has_digits = digits != ""
    fallback_ids = "ml" + links["movieId"].astype(int).astype(str).str.zfill(7)
    tconst_ids = "tt" + digits.str.zfill(7)
    links["movie_id"] = tconst_ids.where(has_digits, fallback_ids)

    id_to_row = {str(mid): idx for idx, mid in enumerate(catalog["movie_id"].astype(str).tolist())}
    links["catalog_row"] = links["movie_id"].map(id_to_row)
    valid_links = links.dropna(subset=["catalog_row"])[["movieId", "movie_id", "catalog_row"]].copy()
    valid_links["catalog_row"] = valid_links["catalog_row"].astype(int)

    joined = ratings.merge(valid_links, on="movieId", how="inner")
    logger.info(
        "Joined MovieLens ratings: %d/%d ratings matched %d catalog movies.",
        len(joined),
        len(ratings),
        joined["catalog_row"].nunique(),
    )
    return joined


def _partition_users(
    splits: list[UserSplit],
    max_users: int,
    val_fraction: float,
    seed: int,
) -> tuple[list[UserSplit], list[UserSplit]]:
    rng = np.random.default_rng(seed)
    if len(splits) > max_users:
        chosen = sorted(rng.choice(len(splits), size=max_users, replace=False).tolist())
        splits = [splits[i] for i in chosen]

    if not splits:
        return [], []
    perm = rng.permutation(len(splits))
    n_val = max(1, int(round(len(splits) * val_fraction))) if len(splits) >= 4 else max(1, len(splits) // 2)
    val_splits = [splits[i] for i in perm[:n_val]]
    test_splits = [splits[i] for i in perm[n_val:]] if len(splits) > n_val else val_splits
    return val_splits, test_splits


def temporal_user_split(
    joined_ratings: pd.DataFrame,
    positive_threshold: float = 4.0,
    min_user_ratings: int = 10,
    test_ratio: float = 0.2,
    max_users: int = 1000,
    val_fraction: float = 0.3,
    seed: int = 42,
) -> tuple[list[UserSplit], list[UserSplit], pd.DataFrame]:
    """Per-user temporal split (earlier 80% train, later 20% test per user)."""
    empty_df = pd.DataFrame(columns=["user_id", "catalog_row", "rating"])
    if joined_ratings.empty:
        return [], [], empty_df

    counts = joined_ratings["userId"].value_counts()
    eligible_uids = counts[counts >= min_user_ratings].index
    if len(eligible_uids) == 0:
        return [], [], empty_df

    sub = joined_ratings[joined_ratings["userId"].isin(eligible_uids)]
    ordered = sub.sort_values(["userId", "timestamp"], ascending=[True, True], kind="mergesort")
    uids_arr = ordered["userId"].to_numpy(dtype=np.int64)
    rows_arr = ordered["catalog_row"].to_numpy(dtype=np.int64)
    rats_arr = ordered["rating"].to_numpy(dtype=np.float64)

    split_pts = np.flatnonzero(np.diff(uids_arr)) + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [len(uids_arr)]))

    splits: list[UserSplit] = []
    tr_u_parts: list[np.ndarray] = []
    tr_r_parts: list[np.ndarray] = []
    tr_v_parts: list[np.ndarray] = []

    for start, end in zip(starts, ends, strict=True):
        length = int(end - start)
        n_test = max(1, int(round(length * test_ratio)))
        n_train = length - n_test
        if n_train < 2:
            continue

        t_end = int(start) + n_train
        t_rows = rows_arr[start:t_end]
        t_rats = rats_arr[start:t_end]
        te_rows = rows_arr[t_end:end]
        te_rats = rats_arr[t_end:end]

        train_pos = t_rows[t_rats >= positive_threshold].tolist()
        test_pos = set(te_rows[te_rats >= positive_threshold].tolist())
        if not train_pos or not test_pos:
            continue

        uid_int = int(uids_arr[start])
        tr_u_parts.append(np.full(n_train, uid_int, dtype=np.int64))
        tr_r_parts.append(t_rows)
        tr_v_parts.append(t_rats)

        splits.append(
            UserSplit(
                user_id=uid_int,
                train_rows=t_rows.tolist(),
                train_ratings=t_rats.tolist(),
                train_positive_rows=train_pos,
                test_positive_rows=test_pos,
            )
        )

    val_splits, test_splits = _partition_users(splits, max_users=max_users, val_fraction=val_fraction, seed=seed)
    if tr_u_parts:
        train_interactions = pd.DataFrame(
            {
                "user_id": np.concatenate(tr_u_parts),
                "catalog_row": np.concatenate(tr_r_parts),
                "rating": np.concatenate(tr_v_parts),
            }
        )
    else:
        train_interactions = empty_df
    return val_splits, test_splits, train_interactions


def global_time_split(
    joined_ratings: pd.DataFrame,
    positive_threshold: float = 4.0,
    min_user_ratings: int = 10,
    test_ratio: float = 0.2,
    max_users: int = 1000,
    val_fraction: float = 0.3,
    cf_max_users: int = 25_000,
    seed: int = 42,
) -> tuple[list[UserSplit], list[UserSplit], pd.DataFrame, dict[str, object]]:
    """Leakage-free global time split using the `(1 - test_ratio)` timestamp quantile.

    All Item-CF training interactions occur at `timestamp <= cutoff_ts`, eliminating
    future-rating leakage across users.
    """
    if joined_ratings.empty:
        return (
            [],
            [],
            pd.DataFrame(columns=["user_id", "catalog_row", "rating"]),
            {"split": "global_time", "cutoff_ts": 0, "eligible_cross_cutoff_users": 0, "cf_train_users": 0, "cf_sampled": False},
        )

    cutoff_ts = float(np.quantile(joined_ratings["timestamp"].to_numpy(dtype=np.float64), 1.0 - test_ratio))
    train_all = joined_ratings[joined_ratings["timestamp"] <= cutoff_ts]
    test_all = joined_ratings[joined_ratings["timestamp"] > cutoff_ts]

    # Users active across the cutoff with >= 2 train ratings, >= 1 train positive, >= 1 test positive
    train_pos_df = train_all[train_all["rating"] >= positive_threshold]
    test_pos_df = test_all[test_all["rating"] >= positive_threshold]

    train_counts = train_all.groupby("userId").size()
    total_counts = joined_ratings.groupby("userId").size()
    valid_user_ids = sorted(
        set(train_counts[train_counts >= 2].index)
        & set(total_counts[total_counts >= min_user_ratings].index)
        & set(train_pos_df["userId"].unique())
        & set(test_pos_df["userId"].unique())
    )

    rng = np.random.default_rng(seed)
    if len(valid_user_ids) > max_users:
        chosen = sorted(rng.choice(len(valid_user_ids), size=max_users, replace=False).tolist())
        eval_user_ids = [valid_user_ids[i] for i in chosen]
    else:
        eval_user_ids = valid_user_ids

    eval_set = set(eval_user_ids)
    train_eval = train_all[train_all["userId"].isin(eval_set)]
    test_pos_eval = test_pos_df[test_pos_df["userId"].isin(eval_set)]

    test_pos_map: dict[int, set[int]] = {
        int(uid): set(grp["catalog_row"].astype(int).tolist())
        for uid, grp in test_pos_eval.groupby("userId")
    }

    splits: list[UserSplit] = []
    for uid, grp in train_eval.groupby("userId", sort=True):
        uid_int = int(uid)
        t_pos = grp.loc[grp["rating"] >= positive_threshold, "catalog_row"].astype(int).tolist()
        test_pos = test_pos_map.get(uid_int, set())
        if not t_pos or not test_pos:
            continue
        splits.append(
            UserSplit(
                user_id=uid_int,
                train_rows=grp["catalog_row"].astype(int).tolist(),
                train_ratings=grp["rating"].astype(float).tolist(),
                train_positive_rows=t_pos,
                test_positive_rows=test_pos,
            )
        )

    val_splits, test_splits = _partition_users(splits, max_users=max_users, val_fraction=val_fraction, seed=seed)

    # Cap CF users cleanly (always keeping evaluated users) for large 25M scale
    all_train_users = train_all["userId"].unique()
    cf_sampled = False
    if len(all_train_users) > cf_max_users:
        cf_sampled = True
        eval_arr = np.fromiter(eval_set, dtype=all_train_users.dtype)
        non_eval = np.setdiff1d(all_train_users, eval_arr, assume_unique=True)
        need = max(0, cf_max_users - len(eval_set))
        picked = rng.choice(non_eval, size=min(need, len(non_eval)), replace=False).tolist() if need > 0 else []
        cf_user_set = eval_set | set(picked)
        cf_train_df = train_all[train_all["userId"].isin(cf_user_set)]
    else:
        cf_train_df = train_all

    train_interactions = pd.DataFrame(
        {
            "user_id": cf_train_df["userId"].astype(int).to_numpy(),
            "catalog_row": cf_train_df["catalog_row"].astype(int).to_numpy(),
            "rating": cf_train_df["rating"].astype(float).to_numpy(),
        }
    )
    meta: dict[str, object] = {
        "split": "global_time",
        "cutoff_ts": int(cutoff_ts),
        "eligible_cross_cutoff_users": len(valid_user_ids),
        "cf_train_users": int(cf_train_df["userId"].nunique()),
        "cf_sampled": cf_sampled,
    }
    return val_splits, test_splits, train_interactions, meta


def make_eval_splits(
    joined_ratings: pd.DataFrame,
    split_mode: str = "global_time",
    positive_threshold: float = 4.0,
    min_user_ratings: int = 10,
    test_ratio: float = 0.2,
    max_users: int = 1000,
    val_fraction: float = 0.3,
    cf_max_users: int = 25_000,
    seed: int = 42,
) -> tuple[list[UserSplit], list[UserSplit], pd.DataFrame, dict[str, object]]:
    """Dispatch temporal split creation (`global_time` or `per_user`)."""
    if split_mode == "global_time":
        val_u, test_u, train_df, meta = global_time_split(
            joined_ratings,
            positive_threshold=positive_threshold,
            min_user_ratings=min_user_ratings,
            test_ratio=test_ratio,
            max_users=max_users,
            val_fraction=val_fraction,
            cf_max_users=cf_max_users,
            seed=seed,
        )
        if val_u and test_u:
            return val_u, test_u, train_df, meta
        logger.warning("global_time split produced too few cross-cutoff users; falling back to per_user.")

    val_u, test_u, train_df = temporal_user_split(
        joined_ratings,
        positive_threshold=positive_threshold,
        min_user_ratings=min_user_ratings,
        test_ratio=test_ratio,
        max_users=max_users,
        val_fraction=val_fraction,
        seed=seed,
    )
    return val_u, test_u, train_df, {"split": "per_user", "cf_sampled": False, "cf_train_users": len(val_u) + len(test_u)}
