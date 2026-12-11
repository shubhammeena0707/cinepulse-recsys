"""Optional LightGBM LambdaMART stage-2 ranker on a 60/20/20 global timeline split."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from entertainment_engine.evaluate.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k
from entertainment_engine.features.build import FeaturePipeline
from entertainment_engine.index.exact import ExactCosineIndex
from entertainment_engine.recommend.cf import build_item_user_cf_matrix, compute_cf_scores
from entertainment_engine.recommend.profile import build_user_profiles_batch

logger = logging.getLogger(__name__)

RANKER_FEATURE_NAMES = [
    "sim_genre",
    "sim_text",
    "sim_people",
    "sim_numeric",
    "cf_score",
    "bayesian_wr",
    "log_popularity",
    "year_gap",
]


def _extract_candidate_features(
    cand_rows: np.ndarray,
    user_block_vecs: dict[str, np.ndarray],
    item_blocks: dict[str, np.ndarray],
    cf_scores: np.ndarray,
    bayes_wr: np.ndarray,
    log_pop: np.ndarray,
    years: np.ndarray,
    user_mean_year: float,
) -> np.ndarray:
    sim_g = item_blocks["genre"][cand_rows] @ user_block_vecs["genre"]
    sim_t = item_blocks["text"][cand_rows] @ user_block_vecs["text"]
    sim_p = item_blocks["people"][cand_rows] @ user_block_vecs["people"]
    sim_n = item_blocks["numeric"][cand_rows] @ user_block_vecs["numeric"]
    cf = cf_scores[cand_rows]
    wr = bayes_wr[cand_rows]
    pop = log_pop[cand_rows]
    yg = np.abs(years[cand_rows] - user_mean_year)
    return np.column_stack([sim_g, sim_t, sim_p, sim_n, cf, wr, pop, yg]).astype(np.float32)


def _batch_block_profiles(
    blocks_raw: dict[str, np.ndarray],
    rows_list: list[list[int]],
    scores_list: list[list[float] | None],
) -> dict[str, np.ndarray]:
    return {
        bname: build_user_profiles_batch(bmat, rows_list, scores_list)
        for bname, bmat in blocks_raw.items()
    }


def run_lgbm_ranker_experiment(
    catalog: pd.DataFrame,
    joined_ratings: pd.DataFrame,
    pipeline: FeaturePipeline,
    positive_threshold: float = 4.0,
    max_users: int = 300,
    pool_size: int = 100,
    k: int = 10,
    seed: int = 42,
    chart_path: Path | None = Path("charts/07_ranker_feature_importance.png"),
) -> dict[str, Any]:
    """Train and evaluate a LightGBM LambdaMART stage-2 ranker on a 60/20/20 timeline split."""
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError(
            "lightgbm is required for run_lgbm_ranker_experiment. "
            "Install with `pip install entertainment-engine[ranker]`."
        ) from exc

    if joined_ratings.empty:
        return {"status": "skipped", "reason": "Empty joined_ratings for 60/20/20 ranker."}

    ts = joined_ratings["timestamp"].to_numpy(dtype=np.float64)
    q60 = float(np.quantile(ts, 0.60))
    q80 = float(np.quantile(ts, 0.80))

    df_60 = joined_ratings[joined_ratings["timestamp"] <= q60]
    df_20_val = joined_ratings[(joined_ratings["timestamp"] > q60) & (joined_ratings["timestamp"] <= q80)]
    df_20_test = joined_ratings[joined_ratings["timestamp"] > q80]

    # Build item blocks + full matrix
    blocks_raw = pipeline.transform_blocks(
        catalog, weights_override={"genre": 1.0, "text": 1.0, "people": 1.0, "numeric": 1.0}
    )
    full_matrix = pipeline.transform(catalog)
    n_items = len(catalog)
    index = ExactCosineIndex(full_matrix, catalog["movie_id"].astype(str).tolist())
    bayes_wr = pipeline.numeric_encoder.score_bayesian_rating(catalog)
    votes = pd.to_numeric(catalog["n_ratings"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    log_pop = np.log1p(np.clip(votes, 0.0, None)).astype(np.float32)
    years = pd.to_numeric(catalog["year"], errors="coerce").fillna(2000.0).to_numpy(dtype=np.float32)

    # CF matrix from first 60%
    cf_60_df = pd.DataFrame(
        {
            "user_id": df_60["userId"].astype(int).to_numpy(),
            "catalog_row": df_60["catalog_row"].astype(int).to_numpy(),
            "rating": df_60["rating"].astype(float).to_numpy(),
        }
    )
    item_user_60 = build_item_user_cf_matrix(cf_60_df, n_items=n_items)
    user_item_60: csr_matrix = item_user_60.T.tocsr()

    rng = np.random.default_rng(seed)
    pos_60 = set(df_60[df_60["rating"] >= positive_threshold]["userId"].unique())
    pos_val = set(df_20_val[df_20_val["rating"] >= positive_threshold]["userId"].unique())
    pos_test = set(df_20_test[df_20_test["rating"] >= positive_threshold]["userId"].unique())

    train_users = sorted(pos_60 & pos_val)
    test_users = sorted((pos_60 | pos_val) & pos_test)
    if len(train_users) > max_users:
        train_users = sorted(rng.choice(train_users, size=max_users, replace=False).tolist())
    if len(test_users) > max_users:
        test_users = sorted(rng.choice(test_users, size=max_users, replace=False).tolist())

    if not train_users or not test_users:
        return {"status": "skipped", "reason": "Insufficient cross-split users for 60/20/20 ranker."}

    # Collect training data from 60% -> 20% val period
    val_pos_map = {
        int(u): set(g["catalog_row"].astype(int).tolist())
        for u, g in df_20_val[df_20_val["rating"] >= positive_threshold].groupby("userId")
    }
    grp_60 = {int(u): g for u, g in df_60.groupby("userId")}

    tr_rows_list: list[list[int]] = []
    tr_scores_list: list[list[float] | None] = []
    tr_pos_list: list[list[int]] = []
    tr_rel_list: list[set[int]] = []
    for uid in train_users:
        u_df = grp_60[uid]
        u_rows = u_df["catalog_row"].astype(int).tolist()
        u_pos = u_df.loc[u_df["rating"] >= positive_threshold, "catalog_row"].astype(int).tolist()
        rel_set = val_pos_map.get(uid, set())
        if not u_pos or not rel_set:
            continue
        tr_rows_list.append(u_rows)
        tr_scores_list.append((u_df["rating"].astype(float) * 2.0).tolist())
        tr_pos_list.append(u_pos)
        tr_rel_list.append(rel_set)

    if not tr_rows_list:
        return {"status": "skipped", "reason": "No valid LambdaMART training groups."}

    tr_profs = build_user_profiles_batch(full_matrix, tr_rows_list, tr_scores_list)
    tr_block_profs = _batch_block_profiles(blocks_raw, tr_rows_list, tr_scores_list)
    tr_masks = np.ones((len(tr_rows_list), n_items), dtype=bool)
    for i, u_rows in enumerate(tr_rows_list):
        tr_masks[i, u_rows] = False
    tr_pools, _ = index.search_batch(tr_profs, masks=tr_masks, top_k=pool_size, chunk=128)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    groups: list[int] = []
    for i, (u_pos, rel_set) in enumerate(zip(tr_pos_list, tr_rel_list, strict=True)):
        cand_rows = tr_pools[i]
        cand_set = set(cand_rows.tolist())
        mask = tr_masks[i]
        missing_rel = [r for r in rel_set if r not in cand_set and mask[r]]
        if missing_rel:
            cand_rows = np.concatenate([cand_rows, np.array(missing_rel[:5], dtype=np.int64)])
        if len(cand_rows) == 0:
            continue

        cf_scores = compute_cf_scores(item_user_60, u_pos, user_item=user_item_60)
        u_year = float(np.mean(years[u_pos]))
        b_vecs = {bname: bmat[i] for bname, bmat in tr_block_profs.items()}
        feats = _extract_candidate_features(
            cand_rows, b_vecs, blocks_raw, cf_scores, bayes_wr, log_pop, years, u_year
        )
        labels = np.array([1 if int(r) in rel_set else 0 for r in cand_rows], dtype=np.int32)
        if labels.sum() == 0:
            continue
        X_list.append(feats)
        y_list.append(labels)
        groups.append(len(cand_rows))

    if not X_list:
        return {"status": "skipped", "reason": "No valid LambdaMART training groups."}

    X_train = np.vstack(X_list)
    y_train = np.concatenate(y_list)
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=15,
        random_state=seed,
        verbose=-1,
    )
    ranker.fit(X_train, y_train, group=groups)

    # Evaluate on last 20% using first 80% as history
    df_80 = joined_ratings[joined_ratings["timestamp"] <= q80]
    cf_80_df = pd.DataFrame(
        {
            "user_id": df_80["userId"].astype(int).to_numpy(),
            "catalog_row": df_80["catalog_row"].astype(int).to_numpy(),
            "rating": df_80["rating"].astype(float).to_numpy(),
        }
    )
    item_user_80 = build_item_user_cf_matrix(cf_80_df, n_items=n_items)
    user_item_80: csr_matrix = item_user_80.T.tocsr()
    grp_80 = {int(u): g for u, g in df_80.groupby("userId")}
    test_pos_map = {
        int(u): set(g["catalog_row"].astype(int).tolist())
        for u, g in df_20_test[df_20_test["rating"] >= positive_threshold].groupby("userId")
    }

    te_rows_list: list[list[int]] = []
    te_scores_list: list[list[float] | None] = []
    te_pos_list: list[list[int]] = []
    te_rel_list: list[set[int]] = []
    for uid in test_users:
        u_df = grp_80.get(uid)
        if u_df is None or u_df.empty:
            continue
        u_rows = u_df["catalog_row"].astype(int).tolist()
        u_pos = u_df.loc[u_df["rating"] >= positive_threshold, "catalog_row"].astype(int).tolist()
        rel_set = test_pos_map.get(uid, set())
        if not u_pos or not rel_set:
            continue
        te_rows_list.append(u_rows)
        te_scores_list.append((u_df["rating"].astype(float) * 2.0).tolist())
        te_pos_list.append(u_pos)
        te_rel_list.append(rel_set)

    ndcgs, recalls, hits = [], [], []
    if te_rows_list:
        te_profs = build_user_profiles_batch(full_matrix, te_rows_list, te_scores_list)
        te_block_profs = _batch_block_profiles(blocks_raw, te_rows_list, te_scores_list)
        te_masks = np.ones((len(te_rows_list), n_items), dtype=bool)
        for i, u_rows in enumerate(te_rows_list):
            te_masks[i, u_rows] = False
        te_pools, _ = index.search_batch(te_profs, masks=te_masks, top_k=pool_size, chunk=128)

        for i, (u_pos, rel_set) in enumerate(zip(te_pos_list, te_rel_list, strict=True)):
            cand_rows = te_pools[i]
            if len(cand_rows) == 0:
                continue
            cf_scores = compute_cf_scores(item_user_80, u_pos, user_item=user_item_80)
            u_year = float(np.mean(years[u_pos]))
            b_vecs = {bname: bmat[i] for bname, bmat in te_block_profs.items()}
            feats = _extract_candidate_features(
                cand_rows, b_vecs, blocks_raw, cf_scores, bayes_wr, log_pop, years, u_year
            )
            preds = ranker.predict(feats)
            order = np.argsort(preds)[::-1][:k]
            rec_rows = [int(cand_rows[j]) for j in order]
            ndcgs.append(ndcg_at_k(rec_rows, rel_set, k=k))
            recalls.append(recall_at_k(rec_rows, rel_set, k=k))
            hits.append(hit_rate_at_k(rec_rows, rel_set, k=k))

    importances = dict(
        zip(RANKER_FEATURE_NAMES, [int(x) for x in ranker.feature_importances_], strict=True)
    )
    if chart_path is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        chart_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sorted_items = sorted(importances.items(), key=lambda kv: kv[1])
        ax.barh([k_ for k_, _ in sorted_items], [v_ for _, v_ in sorted_items], color="#2E6F95")
        ax.set_title("LightGBM LambdaMART Feature Importance (60/20/20 Split)")
        ax.set_xlabel("Split Importance Count")
        plt.tight_layout()
        fig.savefig(chart_path, dpi=150)
        plt.close(fig)

    return {
        "status": "ok",
        "test_users": len(ndcgs),
        "ndcg@10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        "recall@10": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "hit_rate@10": round(float(np.mean(hits)) if hits else 0.0, 4),
        "feature_importances": importances,
        "chart_path": str(chart_path) if chart_path else None,
    }
