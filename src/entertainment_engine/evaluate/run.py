"""End-to-end offline evaluation: CIs, segments, hybrid CF, random search, and benchmarks."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from entertainment_engine.config import RetrievalConfig, Settings
from entertainment_engine.evaluate.metrics import (
    average_precision_at_k,
    catalog_coverage,
    hit_rate_at_k,
    intra_list_diversity,
    ndcg_at_k,
    novelty_at_k,
    precision_at_k,
    recall_at_k,
)
from entertainment_engine.evaluate.splits import UserSplit, load_movielens_joined, make_eval_splits
from entertainment_engine.evaluate.stats import bootstrap_ci, format_ci, paired_bootstrap_diff
from entertainment_engine.features.build import FeaturePipeline
from entertainment_engine.features.scalers import compute_bayesian_rating
from entertainment_engine.index.ann import ANNIndex
from entertainment_engine.index.exact import ExactCosineIndex
from entertainment_engine.recommend.cf import (
    build_item_user_cf_matrix,
    compute_cf_scores_chunk,
    dynamic_hybrid_alpha,
)
from entertainment_engine.recommend.fallback import CatalogFastCache, recommend_with_fallback
from entertainment_engine.recommend.profile import build_user_profiles_batch, zscore_masked
from entertainment_engine.recommend.rerank import rerank_candidates

logger = logging.getLogger(__name__)


def _combine_weighted_blocks(
    base_blocks: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Combine precomputed L2-normalized feature blocks with custom weights in <50 ms."""
    active: list[np.ndarray] = []
    for name in ("genre", "text", "people", "numeric"):
        w = float(weights.get(name, 0.0))
        if w > 0.0 and np.any(base_blocks[name]):
            active.append(base_blocks[name] * np.float32(w))
    if not active:
        active.append(base_blocks["genre"])
    combined = np.hstack(active).astype(np.float32)
    return np.asarray(normalize(combined, norm="l2", copy=False), dtype=np.float32)


def _history_bucket(n_train: int) -> str:
    if n_train <= 25:
        return "<=25"
    if n_train <= 60:
        return "26-60"
    if n_train <= 150:
        return "61-150"
    return "150+"


def _evaluate_predictions(
    name: str,
    predictions: list[tuple[list[int], list[str]]],
    users: list[UserSplit],
    eval_matrix: np.ndarray,
    pop_prob: np.ndarray,
    item_deciles: np.ndarray,
    k: int,
    seed: int = 42,
    compute_ci: bool = True,
) -> dict[str, Any]:
    recalls, precs, ndcgs, aps, hits, divs, novs = [], [], [], [], [], [], []
    all_recs: list[list[int]] = []
    total_slots = 0
    fallback_slots = 0

    bucket_ndcgs: dict[str, list[float]] = {"<=25": [], "26-60": [], "61-150": [], "150+": []}
    decile_hits = np.zeros(10, dtype=np.int64)
    decile_totals = np.zeros(10, dtype=np.int64)
    rec_decile_counts = np.zeros(10, dtype=np.int64)

    for (rec_rows, sources), u in zip(predictions, users, strict=True):
        top_k = rec_rows[:k]
        top_set = set(top_k)
        all_recs.append(top_k)
        rel = u.test_positive_rows

        r_val = recall_at_k(top_k, rel, k=k)
        p_val = precision_at_k(top_k, rel, k=k)
        n_val = ndcg_at_k(top_k, rel, k=k)
        a_val = average_precision_at_k(top_k, rel, k=k)
        h_val = hit_rate_at_k(top_k, rel, k=k)

        recalls.append(r_val)
        precs.append(p_val)
        ndcgs.append(n_val)
        aps.append(a_val)
        hits.append(h_val)
        divs.append(intra_list_diversity(top_k, eval_matrix))
        novs.append(novelty_at_k(top_k, pop_prob))

        total_slots += len(sources[:k])
        fallback_slots += sum(1 for s in sources[:k] if s in {"relaxed", "popular_backfill"})
        bucket_ndcgs[_history_bucket(len(u.train_rows))].append(n_val)

        for item in rel:
            d = int(item_deciles[item])
            decile_totals[d] += 1
            if item in top_set:
                decile_hits[d] += 1
        for item in top_k:
            rec_decile_counts[int(item_deciles[item])] += 1

    ndcg_arr = np.asarray(ndcgs, dtype=np.float64)
    rec_arr = np.asarray(recalls, dtype=np.float64)
    prec_arr = np.asarray(precs, dtype=np.float64)
    map_arr = np.asarray(aps, dtype=np.float64)
    hit_arr = np.asarray(hits, dtype=np.float64)

    if compute_ci:
        ndcg_ci = bootstrap_ci(ndcg_arr, seed=seed)
        rec_ci = bootstrap_ci(rec_arr, seed=seed)
        prec_ci = bootstrap_ci(prec_arr, seed=seed)
        map_ci = bootstrap_ci(map_arr, seed=seed)
        hit_ci = bootstrap_ci(hit_arr, seed=seed)
    else:
        ndcg_ci = (float(np.mean(ndcg_arr)) if ndcg_arr.size else 0.0, 0.0, 0.0)
        rec_ci = (float(np.mean(rec_arr)) if rec_arr.size else 0.0, 0.0, 0.0)
        prec_ci = (float(np.mean(prec_arr)) if prec_arr.size else 0.0, 0.0, 0.0)
        map_ci = (float(np.mean(map_arr)) if map_arr.size else 0.0, 0.0, 0.0)
        hit_ci = (float(np.mean(hit_arr)) if hit_arr.size else 0.0, 0.0, 0.0)

    seg_history = {
        b: round(float(np.mean(vals)), 4) if vals else None for b, vals in bucket_ndcgs.items()
    }
    seg_decile_recall = {
        str(d + 1): round(float(decile_hits[d] / decile_totals[d]), 4)
        if decile_totals[d] > 0
        else None
        for d in range(10)
    }
    rec_decile_share = [
        round(float(rec_decile_counts[d] / max(1, total_slots)), 4) for d in range(10)
    ]

    return {
        "model": name,
        "users": len(users),
        "recall@10": round(rec_ci[0], 4),
        "recall@10_ci": format_ci(*rec_ci),
        "precision@10": round(prec_ci[0], 4),
        "precision@10_ci": format_ci(*prec_ci),
        "ndcg@10": round(ndcg_ci[0], 4),
        "ndcg@10_ci": format_ci(*ndcg_ci),
        "ndcg@10_lo": round(ndcg_ci[1], 4),
        "ndcg@10_hi": round(ndcg_ci[2], 4),
        "map@10": round(map_ci[0], 4),
        "map@10_ci": format_ci(*map_ci),
        "hit_rate@10": round(hit_ci[0], 4),
        "hit_rate@10_ci": format_ci(*hit_ci),
        "coverage": round(catalog_coverage(all_recs, eval_matrix.shape[0]), 4),
        "diversity": round(float(np.mean(divs)) if divs else 0.0, 4),
        "novelty": round(float(np.mean(novs)) if novs else 0.0, 3),
        "fallback_pct": round((fallback_slots / total_slots) * 100.0 if total_slots else 0.0, 2),
        "history_buckets": seg_history,
        "decile_recall": seg_decile_recall,
        "rec_decile_share": rec_decile_share,
        "per_user": {
            "ndcg@10": ndcg_arr.tolist(),
            "recall@10": rec_arr.tolist(),
            "hit_rate@10": hit_arr.tolist(),
            "precision@10": prec_arr.tolist(),
            "map@10": map_arr.tolist(),
        },
    }


def _build_candidate_pools(
    matrix: np.ndarray,
    users: list[UserSplit],
    pool_size: int = 400,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Batch-build user profiles via sparse W @ matrix and retrieve top-k pools via search_batch."""
    if not users:
        return [], []
    n_items = matrix.shape[0]
    liked_rows_list = [u.train_rows for u in users]
    liked_scores_list: list[list[float] | None] = [[r * 2.0 for r in u.train_ratings] for u in users]
    profiles = build_user_profiles_batch(matrix, liked_rows_list, liked_scores_list)

    masks = np.ones((len(users), n_items), dtype=bool)
    for idx, u in enumerate(users):
        masks[idx, u.train_rows] = False

    index = ExactCosineIndex(matrix=matrix, movie_ids=[str(i) for i in range(n_items)])
    return index.search_batch(profiles, masks=masks, top_k=pool_size, chunk=256)


def _rerank_from_pools(
    cand_rows_list: list[np.ndarray],
    cand_sims_list: list[np.ndarray],
    catalog: pd.DataFrame,
    matrix: np.ndarray,
    bayesian_ratings: np.ndarray,
    users: list[UserSplit],
    k: int,
    rcfg: RetrievalConfig,
    fast_cache: CatalogFastCache,
    global_pop_order: list[int],
    source_label: str | list[str] = "similar",
) -> list[tuple[list[int], list[str]]]:
    """Re-rank pre-cached candidate pools (using joblib parallelization for large user batches)."""

    def _rerank_one(u_idx: int) -> tuple[list[int], list[str]]:
        u = users[u_idx]
        c_rows = cand_rows_list[u_idx]
        c_sims = cand_sims_list[u_idx]
        ranked = rerank_candidates(
            c_rows,
            c_sims,
            catalog,
            matrix,
            bayesian_ratings,
            seed_rows=u.train_positive_rows,
            top_n=k,
            similarity_weight=rcfg.similarity_weight,
            rating_weight=rcfg.rating_weight,
            popularity_weight=rcfg.popularity_weight,
            recency_weight=rcfg.recency_weight,
            mmr_lambda=rcfg.mmr_lambda,
            dedup_franchise=rcfg.dedup_franchise,
            votes_arr=fast_cache.votes,
            years_arr=fast_cache.years,
            fkeys_arr=fast_cache.franchise_keys,
            include_explanations=False,
        )
        lbl = source_label[u_idx] if isinstance(source_label, list) else source_label
        rows = [item.row for item in ranked]
        sources = [lbl] * len(rows)
        if len(rows) < k:
            seen = set(u.train_rows) | set(rows)
            for g_r in global_pop_order:
                if g_r not in seen:
                    rows.append(g_r)
                    sources.append("popular_backfill")
                    seen.add(g_r)
                if len(rows) >= k:
                    break
        return rows[:k], sources[:k]

    if len(users) >= 250:
        return list(
            Parallel(n_jobs=2, prefer="threads")(delayed(_rerank_one)(i) for i in range(len(users)))
        )
    return [_rerank_one(i) for i in range(len(users))]


def _top_k_from_scores(
    raw_scores: np.ndarray,
    eligible_mask: np.ndarray,
    eligible_count: int,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if eligible_count == 0 or top_k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    masked = np.where(eligible_mask, raw_scores, np.float32(-np.inf))
    k_take = min(top_k, eligible_count)
    if k_take < len(masked):
        part_idx = np.argpartition(masked, -k_take)[-k_take:]
        top_idx = part_idx[np.argsort(masked[part_idx])[::-1]]
    else:
        top_idx = np.argsort(masked)[::-1][:k_take]
    top_scores = masked[top_idx].astype(np.float32)
    valid = np.isfinite(top_scores)
    return top_idx[valid].astype(np.int64), top_scores[valid]


def _recommend_hybrid_batch(
    catalog: pd.DataFrame,
    matrix: np.ndarray,
    bayesian_ratings: np.ndarray,
    item_user_cf: csr_matrix,
    user_item_cf: csr_matrix,
    users: list[UserSplit],
    k: int,
    rcfg: RetrievalConfig,
    fast_cache: CatalogFastCache,
    global_pop_order: list[int],
    alpha_specs: list[float | None],
    chunk: int = 128,
) -> list[list[tuple[list[int], list[str]]]]:
    """Compute hybrid predictions for multiple alpha specs in a single batched content+CF pass."""
    n_items = len(catalog)
    n_users = len(users)
    if n_users == 0:
        return [[] for _ in alpha_specs]

    index = ExactCosineIndex(matrix=matrix, movie_ids=fast_cache.movie_ids)
    profiles = build_user_profiles_batch(
        matrix,
        [u.train_rows for u in users],
        [[r * 2.0 for r in u.train_ratings] for u in users],
    )
    pos_rows_all = [u.train_positive_rows for u in users]

    n_specs = len(alpha_specs)
    pool_rows_per_spec: list[list[np.ndarray]] = [[] for _ in range(n_specs)]
    pool_scores_per_spec: list[list[np.ndarray]] = [[] for _ in range(n_specs)]
    sources_per_spec: list[list[str]] = [[] for _ in range(n_specs)]

    for start in range(0, n_users, chunk):
        end = min(start + chunk, n_users)
        prof_chunk = profiles[start:end]
        content_block = np.asarray(prof_chunk @ matrix.T, dtype=np.float32)
        cf_block = compute_cf_scores_chunk(item_user_cf, user_item_cf, pos_rows_all[start:end])

        for local_i, u_idx in enumerate(range(start, end)):
            u = users[u_idx]
            mask = np.ones(n_items, dtype=bool)
            mask[u.train_rows] = False
            eligible_count = int(mask.sum())

            prof = prof_chunk[local_i]
            has_profile = float(np.linalg.norm(prof)) >= 1e-8
            c_scores = content_block[local_i]
            cf_scores = cf_block[local_i]
            used_cf = float(np.max(np.abs(cf_scores))) > 1e-8

            z_content = zscore_masked(c_scores, mask=mask) if (has_profile and used_cf) else None
            z_cf = zscore_masked(cf_scores, mask=mask) if used_cf else None

            for s_idx, fixed_alpha in enumerate(alpha_specs):
                if used_cf and has_profile and z_content is not None and z_cf is not None:
                    alpha = (
                        fixed_alpha
                        if fixed_alpha is not None
                        else dynamic_hybrid_alpha(len(u.train_positive_rows))
                    )
                    raw_scores = (np.float32(alpha) * z_content + np.float32(1.0 - alpha) * z_cf).astype(
                        np.float32
                    )
                elif used_cf and z_cf is not None:
                    raw_scores = z_cf
                elif has_profile:
                    raw_scores = c_scores
                else:
                    pool_rows_per_spec[s_idx].append(np.empty(0, dtype=np.int64))
                    pool_scores_per_spec[s_idx].append(np.empty(0, dtype=np.float32))
                    sources_per_spec[s_idx].append("popular_backfill")
                    continue

                p_rows, p_scores = _top_k_from_scores(
                    raw_scores, mask, eligible_count, rcfg.candidate_pool_size
                )
                pool_rows_per_spec[s_idx].append(p_rows)
                pool_scores_per_spec[s_idx].append(p_scores)
                sources_per_spec[s_idx].append("hybrid" if used_cf else "similar")

    all_preds: list[list[tuple[list[int], list[str]]]] = []
    for s_idx in range(n_specs):
        p_rows_list = pool_rows_per_spec[s_idx]
        p_scores_list = pool_scores_per_spec[s_idx]
        src_list = sources_per_spec[s_idx]
        preds_s = _rerank_from_pools(
            p_rows_list,
            p_scores_list,
            catalog,
            matrix,
            bayesian_ratings,
            users,
            k=k,
            rcfg=rcfg,
            fast_cache=fast_cache,
            global_pop_order=global_pop_order,
            source_label=src_list,
        )
        # Ensure empty-pool users match recommend_with_fallback when no signals exist
        for u_idx, p_rows in enumerate(p_rows_list):
            if len(p_rows) == 0:
                u = users[u_idx]
                df_rec = recommend_with_fallback(
                    catalog=catalog,
                    index=index,
                    matrix=matrix,
                    bayesian_ratings=bayesian_ratings,
                    profile=profiles[u_idx],
                    seed_rows=u.train_positive_rows,
                    exclude_rows=set(u.train_rows),
                    n=k,
                    cfg=rcfg,
                    enforce_bounds=False,
                    fast_cache=fast_cache,
                    include_explanations=False,
                )
                id_map = index.id_to_row
                preds_s[u_idx] = (
                    [id_map[m] for m in df_rec["movie_id"].astype(str).tolist()],
                    df_rec["source"].astype(str).tolist(),
                )
        all_preds.append(preds_s)
    return all_preds


def _recommend_hybrid_users(
    catalog: pd.DataFrame,
    matrix: np.ndarray,
    bayesian_ratings: np.ndarray,
    item_user_cf: csr_matrix,
    users: list[UserSplit],
    k: int,
    rcfg: RetrievalConfig,
    fast_cache: CatalogFastCache,
    fixed_alpha: float | None = None,
    global_pop_order: list[int] | None = None,
    user_item_cf: csr_matrix | None = None,
) -> list[tuple[list[int], list[str]]]:
    ui_cf = user_item_cf if user_item_cf is not None else item_user_cf.T.tocsr()
    pop_ord = (
        global_pop_order
        if global_pop_order is not None
        else np.argsort(bayesian_ratings)[::-1].tolist()
    )
    return _recommend_hybrid_batch(
        catalog=catalog,
        matrix=matrix,
        bayesian_ratings=bayesian_ratings,
        item_user_cf=item_user_cf,
        user_item_cf=ui_cf,
        users=users,
        k=k,
        rcfg=rcfg,
        fast_cache=fast_cache,
        global_pop_order=pop_ord,
        alpha_specs=[fixed_alpha],
    )[0]


def run_scalability_benchmarks(
    dims: int = 256,
    sizes: tuple[int, ...] = (10_000, 50_000, 100_000),
    n_queries: int = 100,
    seed: int = 42,
    real_matrix: np.ndarray | None = None,
    benchmark_ann: bool = True,
) -> list[dict[str, Any]]:
    """Benchmark exact cosine (+ optional hnswlib ANN recall@400) on synthetic & real matrices."""
    rng = np.random.default_rng(seed)
    rows_out: list[dict[str, Any]] = []

    def _bench_matrix(label: str, mat: np.ndarray, is_synthetic: bool) -> dict[str, Any]:
        n, d = mat.shape
        t0 = time.perf_counter()
        movie_ids = [f"tt{i:07d}" for i in range(n)]
        index = ExactCosineIndex(matrix=mat, movie_ids=movie_ids)
        build_ms = (time.perf_counter() - t0) * 1000.0
        mem_mb = mat.nbytes / (1024 * 1024)
        mask: np.ndarray = np.asarray(rng.random(n) > 0.05, dtype=bool)

        queries = rng.standard_normal((n_queries, d), dtype=np.float32)
        queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8)

        _ = index.search(queries[0], mask=mask, top_k=400)
        latencies_ms: list[float] = []
        exact_sets: list[set[int]] = []
        for q in queries:
            q_start = time.perf_counter()
            r_idx, _ = index.search(q, mask=mask, top_k=400)
            latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
            exact_sets.append(set(r_idx.tolist()))

        rec: dict[str, Any] = {
            "label": label,
            "kind": "synthetic" if is_synthetic else "real_catalog",
            "catalog_size": n,
            "dims": d,
            "build_time_ms": round(build_ms, 2),
            "matrix_mem_mb": round(mem_mb, 2),
            "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "ann_p95_ms": None,
            "ann_recall@400": None,
        }

        if benchmark_ann and n >= 10_000:
            try:
                ann = ANNIndex(matrix=mat, movie_ids=movie_ids, ef_search=400, seed=seed)
                ann_lats: list[float] = []
                recalls_400: list[float] = []
                for q, ex_set in zip(queries[:50], exact_sets[:50], strict=True):
                    t_a = time.perf_counter()
                    a_idx, _ = ann.search(q, mask=mask, top_k=400)
                    ann_lats.append((time.perf_counter() - t_a) * 1000.0)
                    if ex_set:
                        recalls_400.append(len(set(a_idx.tolist()) & ex_set) / len(ex_set))
                rec["ann_p95_ms"] = round(float(np.percentile(ann_lats, 95)), 2)
                rec["ann_recall@400"] = round(float(np.mean(recalls_400)), 4)
            except ImportError:
                pass
        return rec

    for n in sizes:
        raw = rng.standard_normal((n, dims), dtype=np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        mat = (raw / np.maximum(norms, 1e-8)).astype(np.float32)
        rows_out.append(_bench_matrix(f"Synthetic {n:,}", mat, is_synthetic=True))

    if real_matrix is not None and len(real_matrix) > 0:
        rows_out.append(
            _bench_matrix(f"Real Catalog ({len(real_matrix):,})", real_matrix, is_synthetic=False)
        )
    return rows_out


def benchmark_http_recommend(
    catalog: pd.DataFrame,
    matrix: np.ndarray,
    pipeline: FeaturePipeline,
    bayes: np.ndarray,
    item_user_cf: csr_matrix | None,
    settings: Settings,
    n_requests: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure end-to-end FastAPI POST /recommend latency (retrieval + rerank + fallback) over 200 requests."""
    from fastapi.testclient import TestClient

    from entertainment_engine.api import create_app
    from entertainment_engine.recommend.resolve import TitleResolver
    from entertainment_engine.recommend.service import RecommenderService

    index = ExactCosineIndex(matrix=matrix, movie_ids=catalog["movie_id"].astype(str).tolist())
    resolver = TitleResolver.from_catalog(catalog)
    svc = RecommenderService(
        catalog=catalog,
        pipeline=pipeline,
        index=index,
        matrix=matrix,
        bayesian_ratings=bayes,
        resolver=resolver,
        settings=settings,
        item_user_cf=item_user_cf,
    )
    app = create_app(service=svc)
    rng = np.random.default_rng(seed)
    popular_titles = (
        catalog.sort_values("n_ratings", ascending=False)
        .drop_duplicates(subset=["display_title"], keep=False)["display_title"]
        .head(500)
        .tolist()
    )
    audiences = ["all", "15-25", "family"]

    lats_ms: list[float] = []
    with TestClient(app) as client:
        # Warmup
        _ = client.post("/recommend", json={"liked_movies": [popular_titles[0]], "n": 10})

        for i in range(n_requests):
            n_seeds = 1 if i % 4 == 0 else 2
            seeds = [popular_titles[int(j)] for j in rng.choice(len(popular_titles), size=n_seeds, replace=False)]
            aud = audiences[i % len(audiences)]
            t0 = time.perf_counter()
            resp = client.post("/recommend", json={"liked_movies": seeds, "n": 10, "audience": aud})
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP /recommend benchmark failed: {resp.status_code} {resp.text}")

    return {
        "n_requests": n_requests,
        "p50_ms": round(float(np.percentile(lats_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(lats_ms, 95)), 2),
        "mean_ms": round(float(np.mean(lats_ms)), 2),
    }


def _compute_item_popularity_deciles(
    train_interactions: pd.DataFrame,
    n_items: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pop_prob, item_deciles)` where decile 0 = top-10% head, 9 = long tail."""
    counts = np.zeros(n_items, dtype=np.float64)
    if not train_interactions.empty and n_items > 0:
        rows = train_interactions["catalog_row"].to_numpy(dtype=np.int64)
        valid = rows[(rows >= 0) & (rows < n_items)]
        if valid.size > 0:
            counts = np.bincount(valid, minlength=n_items).astype(np.float64)

    pop_prob = (counts + 1.0) / (counts.sum() + max(1, n_items))
    # Sort descending so rank 0..N/10-1 -> decile 0 (head), tail -> decile 9
    order = np.argsort(-counts, kind="mergesort")
    deciles = np.zeros(n_items, dtype=np.int64)
    if n_items > 0:
        deciles[order] = np.minimum(9, (np.arange(n_items, dtype=np.int64) * 10) // n_items)
    return pop_prob, deciles


def run_evaluation(
    settings: Settings,
    catalog_path: Path | None = None,
    movielens_dir: Path | None = None,
    report_path: Path | None = None,
    run_scale_bench: bool = True,
) -> dict[str, Any]:
    """Run temporal MovieLens evaluation with CIs, segments, random search, hybrid CF, and benchmarks."""
    t_eval_start = time.perf_counter()
    c_path = catalog_path or settings.data.catalog_path
    ml_dir = movielens_dir or (
        settings.data.movielens_dir
        / ("ml-25m" if settings.data.movielens_variant == "25m" else "ml-latest-small")
    )
    out_report = report_path or settings.evaluation.benchmarks_report_path

    catalog = pd.read_parquet(c_path).reset_index(drop=True)
    joined = load_movielens_joined(ml_dir, catalog)

    ecfg = settings.evaluation
    val_users, test_users, train_interactions, split_meta = make_eval_splits(
        joined,
        split_mode=ecfg.split,
        positive_threshold=ecfg.positive_rating_threshold,
        min_user_ratings=ecfg.min_user_ratings,
        test_ratio=ecfg.test_ratio,
        max_users=ecfg.max_eval_users,
        cf_max_users=ecfg.cf_max_users,
        seed=settings.seed,
    )
    k = ecfg.k
    n_items = len(catalog)
    pop_prob, item_deciles = _compute_item_popularity_deciles(train_interactions, n_items=n_items)

    # Fit FeaturePipeline ONCE and precompute the 4 unweighted L2-normalized blocks ONCE
    base_pipe = FeaturePipeline(config=settings.features, seed=settings.seed).fit(catalog)
    base_blocks = base_pipe.transform_blocks(
        catalog, weights_override={"genre": 1.0, "text": 1.0, "people": 1.0, "numeric": 1.0}
    )
    full_matrix = _combine_weighted_blocks(
        base_blocks,
        {
            "genre": settings.features.weights.genre,
            "text": settings.features.weights.text,
            "people": settings.features.weights.people,
            "numeric": settings.features.weights.numeric,
        },
    )
    bayes = base_pipe.numeric_encoder.score_bayesian_rating(catalog)
    fast_cache = CatalogFastCache.from_catalog(catalog)
    logger.info("Precomputed 4 feature blocks for %d movies (%d val / %d test users).", n_items, len(val_users), len(test_users))

    # Validate bayesian_m_percentile choices (0.50, 0.75, 0.90 vs fixed 1000)
    votes_raw = pd.to_numeric(catalog["n_ratings"], errors="coerce").fillna(0.0)
    ratings_raw = pd.to_numeric(catalog["avg_rating"], errors="coerce")
    prior_mean = float(ratings_raw.dropna().mean()) if not ratings_raw.dropna().empty else 6.5
    pos_votes = votes_raw[votes_raw > 0].to_numpy(dtype=np.float64)
    val_pools_default = _build_candidate_pools(full_matrix, val_users, pool_size=settings.retrieval.candidate_pool_size)

    bayes_validation: list[dict[str, Any]] = []
    for label, pct in [("p50", 0.50), ("p75", 0.75), ("p90", 0.90), ("fixed_1000", None)]:
        m_val = (
            max(1.0, float(np.quantile(pos_votes, pct)))
            if (pct is not None and len(pos_votes) > 0)
            else 1000.0
        )
        wr_cand = compute_bayesian_rating(ratings_raw, votes_raw, prior_mean=prior_mean, m=m_val)
        preds_b = _rerank_from_pools(
            val_pools_default[0],
            val_pools_default[1],
            catalog,
            full_matrix,
            wr_cand,
            val_users,
            k=k,
            rcfg=settings.retrieval,
            fast_cache=fast_cache,
            global_pop_order=[],
        )
        m_res = _evaluate_predictions(
            label, preds_b, val_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed, compute_ci=False
        )
        bayes_validation.append(
            {"label": label, "m_value": round(m_val, 2), "ndcg@10": m_res["ndcg@10"], "recall@10": m_res["recall@10"]}
        )

    global_pop_scores = (bayes / 10.0) * 0.7 + (
        np.log1p(np.clip(fast_cache.votes, 0.0, None)) / max(1.0, float(np.log1p(fast_cache.votes.max())))
    ) * 0.3
    global_pop_order = np.argsort(global_pop_scores)[::-1].tolist()

    # 1. Seeded Validation Random Search (Dirichlet block weights + mmr_lambda in [0.6, 1.0])
    rng = np.random.default_rng(settings.seed)
    n_trials = max(1, ecfg.random_search_trials)
    best_trial: tuple[dict[str, float], float, float] = (
        {"genre": 1.0, "text": 1.5, "people": 0.5, "numeric": 0.3},
        0.75,
        -1.0,
    )
    tuning_rows: list[dict[str, Any]] = []
    for t_idx in range(n_trials):
        w_sample = rng.dirichlet([1.5, 1.5, 1.0, 1.0]) * 4.0
        w_dict = {
            "genre": round(float(w_sample[0]), 3),
            "text": round(float(w_sample[1]), 3),
            "people": round(float(w_sample[2]), 3),
            "numeric": round(float(w_sample[3]), 3),
        }
        lam = round(float(rng.uniform(0.6, 1.0)), 3)
        mat_t = _combine_weighted_blocks(base_blocks, w_dict)
        pools_t = _build_candidate_pools(mat_t, val_users, pool_size=settings.retrieval.candidate_pool_size)
        rcfg_t = settings.retrieval.model_copy(update={"mmr_lambda": lam, "dedup_franchise": True})
        preds_t = _rerank_from_pools(
            pools_t[0], pools_t[1], catalog, mat_t, bayes, val_users, k, rcfg_t, fast_cache, global_pop_order
        )
        res_t = _evaluate_predictions(
            f"trial_{t_idx}", preds_t, val_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed, compute_ci=False
        )
        tuning_rows.append(
            {
                "trial": t_idx,
                "weights": w_dict,
                "mmr_lambda": lam,
                "ndcg@10": res_t["ndcg@10"],
                "recall@10": res_t["recall@10"],
                "coverage": res_t["coverage"],
            }
        )
        if res_t["ndcg@10"] > best_trial[2]:
            best_trial = (w_dict, lam, float(res_t["ndcg@10"]))

    best_weights, best_lam, _ = best_trial
    best_mat = _combine_weighted_blocks(base_blocks, best_weights)
    logger.info("Random search complete (%d trials); best weights=%s, mmr_lambda=%s", n_trials, best_weights, best_lam)

    # MMR lambda sweep on cached validation pool
    mmr_sweep_rows: list[dict[str, Any]] = []
    best_val_pools = _build_candidate_pools(best_mat, val_users, pool_size=settings.retrieval.candidate_pool_size)
    for lam_sweep in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        rcfg_sw = settings.retrieval.model_copy(update={"mmr_lambda": lam_sweep, "dedup_franchise": True})
        preds_sw = _rerank_from_pools(
            best_val_pools[0], best_val_pools[1], catalog, best_mat, bayes, val_users, k, rcfg_sw, fast_cache, global_pop_order
        )
        res_sw = _evaluate_predictions(
            f"mmr={lam_sweep}", preds_sw, val_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed, compute_ci=False
        )
        mmr_sweep_rows.append(
            {"mmr_lambda": lam_sweep, "ndcg@10": res_sw["ndcg@10"], "coverage": res_sw["coverage"], "diversity": res_sw["diversity"]}
        )

    # 2. Build Item-CF Matrix & Tune hybrid alpha on validation users (single batched content+CF pass)
    cf_mat = build_item_user_cf_matrix(train_interactions, n_items=n_items)
    user_item_cf = cf_mat.T.tocsr()
    best_alpha = 0.5
    best_alpha_ndcg = -1.0
    alpha_tuning_rows: list[dict[str, Any]] = []
    rcfg_best = settings.retrieval.model_copy(update={"mmr_lambda": best_lam, "dedup_franchise": True})
    alpha_candidates: list[float | None] = [0.0, 0.25, 0.5, 0.75, 1.0]
    alpha_preds_all = _recommend_hybrid_batch(
        catalog,
        best_mat,
        bayes,
        cf_mat,
        user_item_cf,
        val_users,
        k=k,
        rcfg=rcfg_best,
        fast_cache=fast_cache,
        global_pop_order=global_pop_order,
        alpha_specs=alpha_candidates,
    )
    for a_cand, preds_a in zip(alpha_candidates, alpha_preds_all, strict=True):
        assert a_cand is not None
        res_a = _evaluate_predictions(
            f"alpha={a_cand}", preds_a, val_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed, compute_ci=False
        )
        alpha_tuning_rows.append({"alpha": a_cand, "ndcg@10": res_a["ndcg@10"], "recall@10": res_a["recall@10"]})
        if res_a["ndcg@10"] > best_alpha_ndcg:
            best_alpha_ndcg = float(res_a["ndcg@10"])
            best_alpha = a_cand

    # 3. Evaluate Baselines ONCE on held-out test_users
    rand_preds: list[tuple[list[int], list[str]]] = []
    pop_preds: list[tuple[list[int], list[str]]] = []
    for u in test_users:
        seen = set(u.train_rows)
        pool = [i for i in range(n_items) if i not in seen]
        r_pick = rng.choice(pool, size=min(k, len(pool)), replace=False).tolist()
        rand_preds.append((r_pick, ["popular_backfill"] * len(r_pick)))
        p_pick = [i for i in global_pop_order if i not in seen][:k]
        pop_preds.append((p_pick, ["popular_backfill"] * len(p_pick)))

    pure_cos_rcfg = RetrievalConfig(
        similarity_weight=1.0,
        rating_weight=0.0,
        popularity_weight=0.0,
        recency_weight=0.0,
        mmr_lambda=1.0,
        dedup_franchise=False,
    )
    genre_only_mat = _combine_weighted_blocks(
        base_blocks, {"genre": 1.0, "text": 0.0, "people": 0.0, "numeric": 0.0}
    )
    genre_test_pools = _build_candidate_pools(
        genre_only_mat, test_users, pool_size=max(k + 20, pure_cos_rcfg.candidate_pool_size)
    )
    genre_preds = _rerank_from_pools(
        genre_test_pools[0], genre_test_pools[1], catalog, genre_only_mat, bayes, test_users, k, pure_cos_rcfg, fast_cache, global_pop_order
    )

    cf_preds: list[tuple[list[int], list[str]]] = []
    for start in range(0, len(test_users), 128):
        end = min(start + 128, len(test_users))
        cf_chunk = compute_cf_scores_chunk(
            cf_mat, user_item_cf, [u.train_positive_rows for u in test_users[start:end]]
        )
        for local_i, u in enumerate(test_users[start:end]):
            seen = set(u.train_rows)
            cf_scores = cf_chunk[local_i]
            if float(np.max(np.abs(cf_scores))) < 1e-8:
                p_pick = [i for i in global_pop_order if i not in seen][:k]
                cf_preds.append((p_pick, ["popular_backfill"] * len(p_pick)))
                continue
            cf_scores[u.train_rows] = -np.inf
            eligible_cnt = n_items - len(seen)
            k_take = min(k, max(0, eligible_cnt))
            if k_take > 0:
                if k_take < n_items:
                    part = np.argpartition(cf_scores, -k_take)[-k_take:]
                    top_cf = part[np.argsort(cf_scores[part])[::-1]]
                else:
                    top_cf = np.argsort(cf_scores)[::-1][:k_take]
                top_list = [int(r) for r in top_cf if np.isfinite(cf_scores[r])]
            else:
                top_list = []
            srcs = ["similar"] * len(top_list)
            if len(top_list) < k:
                seen_plus = seen | set(top_list)
                for g_r in global_pop_order:
                    if g_r not in seen_plus:
                        top_list.append(g_r)
                        srcs.append("popular_backfill")
                        seen_plus.add(g_r)
                    if len(top_list) >= k:
                        break
            cf_preds.append((top_list[:k], srcs[:k]))

    # 4. Content Ablations + Hybrid (Fixed vs Dynamic) ONCE on held-out test_users
    ablation_specs: list[tuple[str, dict[str, float], RetrievalConfig]] = [
        ("1. Genres only", {"genre": 1.0, "text": 0.0, "people": 0.0, "numeric": 0.0}, pure_cos_rcfg),
        ("2. + Text (TF-IDF/SVD)", {"genre": 1.0, "text": 1.5, "people": 0.0, "numeric": 0.0}, pure_cos_rcfg),
        ("3. + People (Cast/Dir)", {"genre": 1.0, "text": 1.5, "people": 0.5, "numeric": 0.0}, pure_cos_rcfg),
        ("4. + Numeric (Year/Bayes)", {"genre": 1.0, "text": 1.5, "people": 0.5, "numeric": 0.3}, pure_cos_rcfg),
        ("5. Content + MMR (Tuned)", best_weights, rcfg_best),
    ]
    ablation_results: list[dict[str, Any]] = []
    genre_res = _evaluate_predictions(
        "Genre-Only Cosine", genre_preds, test_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed
    )
    for idx_ab, (lbl, w_ovr, r_cfg) in enumerate(ablation_specs):
        if idx_ab == 0 and r_cfg.candidate_pool_size == pure_cos_rcfg.candidate_pool_size:
            preds_ab = genre_preds
        else:
            m_ab = _combine_weighted_blocks(base_blocks, w_ovr)
            p_ab = _build_candidate_pools(m_ab, test_users, pool_size=r_cfg.candidate_pool_size)
            preds_ab = _rerank_from_pools(
                p_ab[0], p_ab[1], catalog, m_ab, bayes, test_users, k, r_cfg, fast_cache, global_pop_order
            )
        ablation_results.append(
            _evaluate_predictions(lbl, preds_ab, test_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed)
        )

    hybrid_fixed_preds, hybrid_dyn_preds = _recommend_hybrid_batch(
        catalog,
        best_mat,
        bayes,
        cf_mat,
        user_item_cf,
        test_users,
        k=k,
        rcfg=rcfg_best,
        fast_cache=fast_cache,
        global_pop_order=global_pop_order,
        alpha_specs=[best_alpha, None],
    )

    hybrid_fixed_res = _evaluate_predictions(
        f"6. Hybrid (alpha={best_alpha})", hybrid_fixed_preds, test_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed
    )
    hybrid_dyn_res = _evaluate_predictions(
        "7. Hybrid (Dynamic alpha)", hybrid_dyn_preds, test_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed
    )

    item_cf_res = _evaluate_predictions(
        "Item-Item CF (Train)", cf_preds, test_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed
    )
    baseline_results = [
        _evaluate_predictions("Random Baseline", rand_preds, test_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed),
        _evaluate_predictions("Global Popularity", pop_preds, test_users, full_matrix, pop_prob, item_deciles, k=k, seed=settings.seed),
        genre_res,
        item_cf_res,
    ]

    # Paired bootstrap diff: best Hybrid vs Item-CF
    best_hybrid_res = (
        hybrid_fixed_res if hybrid_fixed_res["ndcg@10"] >= hybrid_dyn_res["ndcg@10"] else hybrid_dyn_res
    )
    delta_mean, delta_lo, delta_hi, contains_zero = paired_bootstrap_diff(
        best_hybrid_res["per_user"]["ndcg@10"],
        item_cf_res["per_user"]["ndcg@10"],
        seed=settings.seed,
    )
    paired_diff_summary = {
        "comparison": f"{best_hybrid_res['model']} vs Item-Item CF",
        "delta_ndcg@10": round(delta_mean, 4),
        "ci_lo": round(delta_lo, 4),
        "ci_hi": round(delta_hi, 4),
        "contains_zero": contains_zero,
        "formatted": f"{format_ci(delta_mean, delta_lo, delta_hi)} ({'no significant difference' if contains_zero else 'statistically significant'})",
    }

    scale_results = (
        run_scalability_benchmarks(
            dims=max(256, full_matrix.shape[1]),
            seed=settings.seed,
            real_matrix=full_matrix,
        )
        if run_scale_bench
        else []
    )
    http_bench = (
        benchmark_http_recommend(
            catalog=catalog,
            matrix=best_mat,
            pipeline=base_pipe,
            bayes=bayes,
            item_user_cf=cf_mat,
            settings=settings,
            n_requests=200,
            seed=settings.seed,
        )
        if run_scale_bench
        else None
    )
    eval_elapsed_s = round(time.perf_counter() - t_eval_start, 2)

    all_models_for_segments = [
        baseline_results[1],  # Global Popularity
        baseline_results[2],  # Genre-Only
        item_cf_res,
        ablation_results[-1],  # Content + MMR
        hybrid_fixed_res,
        hybrid_dyn_res,
    ]

    summary_payload: dict[str, Any] = {
        "catalog_size": n_items,
        "joined_ratings": len(joined),
        "split_meta": split_meta,
        "val_users": len(val_users),
        "test_users": len(test_users),
        "eval_runtime_s": eval_elapsed_s,
        "bayesian_m_used": round(float(base_pipe.numeric_encoder.bayesian_m_), 2),
        "bayesian_validation": bayes_validation,
        "best_weights": best_weights,
        "best_mmr_lambda": best_lam,
        "best_alpha": best_alpha,
        "alpha_tuning": alpha_tuning_rows,
        "mmr_sweep": mmr_sweep_rows,
        "baselines": baseline_results,
        "ablations": ablation_results + [hybrid_fixed_res, hybrid_dyn_res],
        "paired_hybrid_vs_cf": paired_diff_summary,
        "segments_models": all_models_for_segments,
        "scalability": scale_results,
        "http_bench": http_bench,
        "weights_cfg": settings.features.weights.model_dump(),
        "report_path": str(out_report),
    }

    summary_json_path = out_report.parent / "eval_summary.json"
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    # Strip bulky per_user arrays from persisted JSON summary to keep repo/artifacts clean
    compact_payload = {
        k_: (
            [{mk: mv for mk, mv in m.items() if mk != "per_user"} for m in v_]
            if k_ in {"baselines", "ablations", "segments_models"}
            else v_
        )
        for k_, v_ in summary_payload.items()
    }
    summary_json_path.write_text(json.dumps(compact_payload, indent=2), encoding="utf-8")

    _write_benchmarks_report(out_report=out_report, payload=summary_payload)
    return summary_payload


def _md_table(rows: list[dict[str, Any]], cols: list[str]) -> list[str]:
    if not rows:
        return ["_(no rows)_"]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(":---:" if i > 0 else ":---" for i in range(len(cols))) + " |"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return [header, sep, *body]


def _write_benchmarks_report(out_report: Path, payload: dict[str, Any]) -> None:
    out_report.parent.mkdir(parents=True, exist_ok=True)
    ci_cols = [
        "model",
        "recall@10_ci",
        "precision@10_ci",
        "ndcg@10_ci",
        "map@10_ci",
        "hit_rate@10_ci",
        "coverage",
        "diversity",
        "novelty",
        "fallback_pct",
    ]
    split_meta = payload["split_meta"]
    paired = payload["paired_hybrid_vs_cf"]

    # Build segment tables
    hist_rows = []
    decile_rows = []
    for m in payload["segments_models"]:
        hb = m["history_buckets"]
        hist_rows.append({"model": m["model"], **hb})
        dr = m["decile_recall"]
        decile_rows.append(
            {
                "model": m["model"],
                "D1 (Head)": dr.get("1"),
                "D2": dr.get("2"),
                "D3": dr.get("3"),
                "D5": dr.get("5"),
                "D8": dr.get("8"),
                "D10 (Tail)": dr.get("10"),
            }
        )

    lines: list[str] = [
        "# Evaluation & Scalability Benchmarks",
        "",
        "## 1. Evaluation Setup",
        "",
        f"- **Catalog evaluated:** {payload['catalog_size']:,} movies",
        f"- **Joined MovieLens ratings:** {payload['joined_ratings']:,}",
        f"- **Split protocol:** `{split_meta.get('split')}` (CF train users={split_meta.get('cf_train_users')}, sampled={split_meta.get('cf_sampled')})",
        f"- **Validation users:** {payload['val_users']} | **Held-out test users:** {payload['test_users']}",
        f"- **Data-driven Bayesian `m` (75th percentile):** `{payload['bayesian_m_used']}`",
        f"- **Selected random-search content weights (validation-only):** `{payload['best_weights']}`, `mmr_lambda={payload['best_mmr_lambda']}`",
        f"- **Selected hybrid `alpha` (validation-only):** `{payload['best_alpha']}`",
        f"- **Total evaluation runtime:** `{payload['eval_runtime_s']} s`",
        "",
        "## 2. Baselines vs. Content & Hybrid Models (95% Bootstrap CI @10)",
        "",
        *_md_table(
            payload["baselines"] + [payload["ablations"][-3], payload["ablations"][-2], payload["ablations"][-1]],
            ci_cols,
        ),
        "",
        f"- **Paired Test ({paired['comparison']} delta NDCG@10 with 95% CI):** `{paired['formatted']}`",
        "",
        "## 3. Feature, MMR & Hybrid Ablation Study (Held-Out Test Users @10)",
        "",
        *_md_table(payload["ablations"], ci_cols),
        "",
        "## 4. Segment Analysis: NDCG@10 by User History Length",
        "",
        *_md_table(hist_rows, ["model", "<=25", "26-60", "61-150", "150+"]),
        "",
        "## 5. Segment Analysis: Recall@10 by Item Popularity Decile (D1=Head, D10=Tail)",
        "",
        *_md_table(decile_rows, ["model", "D1 (Head)", "D2", "D3", "D5", "D8", "D10 (Tail)"]),
        "",
        "## 6. Validation Tuning (Bayesian `m`, Hybrid `alpha`, MMR Sweep)",
        "",
        *_md_table(payload["bayesian_validation"], ["label", "m_value", "ndcg@10", "recall@10"]),
        "",
        *_md_table(payload["alpha_tuning"], ["alpha", "ndcg@10", "recall@10"]),
        "",
        "## 7. Scalability Benchmarks (Index + Pre-Cut Masking Only; Synthetic vs. Real)",
        "",
        *(
            _md_table(
                payload["scalability"],
                ["label", "kind", "catalog_size", "dims", "build_time_ms", "matrix_mem_mb", "p50_ms", "p95_ms", "ann_p95_ms", "ann_recall@400"],
            )
            if payload["scalability"]
            else ["_(Scalability benchmarks skipped)_"]
        ),
        *(
            [
                "",
                f"- **End-to-End FastAPI `POST /recommend` ({payload['http_bench']['n_requests']} requests, retrieval + rerank + fallback):** p50 = `{payload['http_bench']['p50_ms']} ms`, p95 = `{payload['http_bench']['p95_ms']} ms`, mean = `{payload['http_bench']['mean_ms']} ms`",
            ]
            if payload.get("http_bench")
            else []
        ),
        "",
        "## 8. What This Evaluation Can and Cannot Prove",
        "",
        "- **What it CAN prove:** Relative offline ranking quality (`Recall@10`, `NDCG@10`, `MAP@10`, `HitRate@10`) with 95% bootstrap confidence intervals across `global_time` temporal splits, segment behavior across user activity levels and item popularity deciles, and retrieval latency at 10k–100k scale.",
        "- **What it CANNOT prove:** Online user satisfaction, click-through/watch completion, or causal lift under randomized exposure. Offline MovieLens logs contain strong popularity and survivorship bias.",
    ]
    out_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote evaluation & benchmark report to %s", out_report)
