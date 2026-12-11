"""Generate publication-quality evaluation and EDA charts from real run outputs."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def _save_figure(
    fig: Figure,
    out_path: Path,
    tight_rect: tuple[float, float, float, float] | None = None,
) -> Path:
    """Apply tight layout, write PNG at 150 DPI, and release figure resources."""
    import matplotlib.pyplot as plt

    if tight_rect is not None:
        fig.tight_layout(rect=tight_rect)
    else:
        fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _load_chart_catalog(catalog_path: Path) -> pd.DataFrame:
    """Read only the columns required for EDA charts."""
    cols = ["genres", "n_ratings", "year"]
    try:
        return pd.read_parquet(catalog_path, columns=cols)
    except Exception:
        return pd.read_parquet(catalog_path)


def generate_all_charts(
    summary_path: Path = Path("reports/eval_summary.json"),
    catalog_path: Path = Path("data/processed/movies.parquet"),
    charts_dir: Path = Path("charts"),
) -> list[Path]:
    """Render all 6 evaluation and EDA PNG charts strictly from real run artifacts."""
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Evaluation summary not found: {summary_path}. "
            "Run `entertainment-engine evaluate` (or `make eval`) first."
        )
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Catalog Parquet not found: {catalog_path}. "
            "Run `entertainment-engine data` (or `make data`) first."
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    catalog = _load_chart_catalog(catalog_path)

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10})
    saved: list[Path] = []

    # (a) NDCG@10 by model with 95% bootstrap CI error bars
    models_a = list(summary.get("baselines", [])) + list(summary.get("ablations", []))[-3:]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if models_a:
        names_a = [m["model"] for m in models_a]
        means_a = np.array([m["ndcg@10"] for m in models_a], dtype=float)
        err_lo = np.maximum(
            0.0, means_a - np.array([m.get("ndcg@10_lo", m["ndcg@10"]) for m in models_a], dtype=float)
        )
        err_hi = np.maximum(
            0.0, np.array([m.get("ndcg@10_hi", m["ndcg@10"]) for m in models_a], dtype=float) - means_a
        )
        y_pos = np.arange(len(names_a))
        ax.barh(y_pos, means_a, xerr=[err_lo, err_hi], capsize=4, color="#2E6F95", alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names_a)
        ax.invert_yaxis()
    ax.set_xlabel("NDCG@10 (Mean with 95% Bootstrap CI)")
    ax.set_title(f"Model Comparison: NDCG@10 on Held-Out Test Users (n={summary.get('test_users', 0)})")
    ax.grid(axis="x", alpha=0.25)
    saved.append(_save_figure(fig, charts_dir / "01_ndcg_with_ci.png"))

    # (b) Accuracy (NDCG@10) vs Coverage scatter with MMR lambda sweep
    sweep = summary.get("mmr_sweep", [])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if sweep:
        covs = [r["coverage"] for r in sweep]
        ndcgs = [r["ndcg@10"] for r in sweep]
        ax.plot(covs, ndcgs, "-o", color="#D95F02", linewidth=2, markersize=7)
        for r in sweep:
            ax.annotate(
                f"λ={r['mmr_lambda']}",
                (r["coverage"], r["ndcg@10"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=9,
            )
    ax.set_xlabel("Catalog Coverage@10")
    ax.set_ylabel("Validation NDCG@10")
    ax.set_title("Accuracy vs. Catalog Coverage Across MMR λ Sweep")
    ax.grid(alpha=0.25)
    saved.append(_save_figure(fig, charts_dir / "02_accuracy_vs_coverage_mmr.png"))

    # (c) Share of recommendations by item popularity decile per model (D1=Head .. D10=Tail)
    seg_models = summary.get("segments_models", [])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    deciles = np.arange(1, 11)
    has_deciles = False
    for m in seg_models:
        shares = m.get("rec_decile_share", [])
        if shares:
            ax.plot(deciles, [s * 100.0 for s in shares], marker="o", linewidth=1.8, label=m["model"])
            has_deciles = True
    ax.set_xticks(deciles)
    ax.set_xticklabels([f"D{d}" for d in deciles])
    ax.set_xlabel("Item Popularity Decile (D1 = Top 10% Head, D10 = Long Tail)")
    ax.set_ylabel("Share of Recommended Slots (%)")
    ax.set_title("Popularity Bias: Where Each Model Recommends From")
    if has_deciles:
        ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    saved.append(_save_figure(fig, charts_dir / "03_popularity_bias_deciles.png"))

    # (d) NDCG@10 by user history length bucket
    buckets = ["<=25", "26-60", "61-150", "150+"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(buckets))
    n_m = max(1, len(seg_models))
    width = 0.8 / n_m
    for idx, m in enumerate(seg_models):
        hb = m.get("history_buckets", {})
        vals = [float(hb.get(b) or 0.0) for b in buckets]
        ax.bar(x + (idx - (n_m - 1) / 2.0) * width, vals, width=width, label=m["model"])
    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.set_xlabel("User Training History Length (Ratings)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("NDCG@10 by User Activity Segment")
    if seg_models:
        ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    saved.append(_save_figure(fig, charts_dir / "04_ndcg_by_history_bucket.png"))

    # (e) Retrieval latency vs catalog size, labeled synthetic vs real
    scale = summary.get("scalability", [])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    syn = sorted([s for s in scale if s.get("kind") == "synthetic"], key=lambda r: r["catalog_size"])
    real = [s for s in scale if s.get("kind") == "real_catalog"]
    if syn:
        sx = [s["catalog_size"] for s in syn]
        ax.plot(sx, [s["p50_ms"] for s in syn], "-o", color="#1B9E77", label="Synthetic p50 (index + mask)")
        ax.plot(sx, [s["p95_ms"] for s in syn], "-s", color="#2E6F95", label="Synthetic p95 (index + mask)")
    if real:
        rx = [r["catalog_size"] for r in real]
        ax.scatter(
            rx,
            [r["p50_ms"] for r in real],
            s=90,
            marker="^",
            color="#D95F02",
            zorder=5,
            label="Real Catalog p50 (index + mask)",
        )
        ax.scatter(
            rx,
            [r["p95_ms"] for r in real],
            s=90,
            marker="D",
            color="#7570B3",
            zorder=5,
            label="Real Catalog p95 (index + mask)",
        )
    ax.axhline(100.0, linestyle="--", color="gray", linewidth=1.2, label="100 ms Target")
    ax.set_xlabel("Catalog Size (Number of Movies)")
    ax.set_ylabel("Retrieval Latency (ms)")
    ax.set_title("Exact Float32 Retrieval Latency vs. Catalog Size (Synthetic vs. Real)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    saved.append(_save_figure(fig, charts_dir / "05_latency_vs_catalog_size.png"))

    # (f) EDA: Genre counts, ratings-per-movie long tail (log-log), release-year coverage
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    if "genres" in catalog.columns:
        genre_counts = catalog["genres"].explode().dropna().value_counts().head(12)
        if not genre_counts.empty:
            genre_counts.sort_values().plot(kind="barh", ax=axes[0], color="#2E6F95")
    axes[0].set_title("Top 12 Genres")
    axes[0].set_xlabel("Movie Count")

    if "n_ratings" in catalog.columns:
        votes_sorted = np.sort(
            pd.to_numeric(catalog["n_ratings"], errors="coerce").fillna(0).to_numpy()
        )[::-1]
        votes_pos = votes_sorted[votes_sorted > 0]
        if len(votes_pos) > 0:
            ranks = np.arange(1, len(votes_pos) + 1)
            axes[1].loglog(ranks, votes_pos, color="#D95F02", linewidth=1.6)
    axes[1].set_title("Ratings per Movie Long Tail (Log-Log)")
    axes[1].set_xlabel("Movie Rank (log)")
    axes[1].set_ylabel("Number of Ratings (log)")
    axes[1].grid(True, which="both", alpha=0.25)

    if "year" in catalog.columns:
        per_year = catalog["year"].dropna().astype(int).value_counts().sort_index()
        if not per_year.empty:
            axes[2].plot(per_year.index, per_year.values, color="#1B9E77", linewidth=1.6)
            axes[2].fill_between(per_year.index, per_year.values, alpha=0.15, color="#1B9E77")
    axes[2].set_title("Release-Year Coverage")
    axes[2].set_xlabel("Release Year")
    axes[2].set_ylabel("Movies")
    axes[2].grid(alpha=0.25)

    fig.suptitle(f"Catalog Exploratory Data Analysis ({len(catalog):,} Movies)", fontsize=13)
    saved.append(_save_figure(fig, charts_dir / "06_eda_catalog.png", tight_rect=(0.0, 0.0, 1.0, 0.94)))

    logger.info("Generated %d charts in %s", len(saved), charts_dir)
    return saved
