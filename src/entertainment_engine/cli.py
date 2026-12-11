"""Command-line interface for Entertainment Engine."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from entertainment_engine.config import Settings
    from entertainment_engine.recommend.service import RecommenderService

_SERVICE_CACHE: dict[tuple[str, bool, float], RecommenderService] = {}


def clear_service_cache() -> None:
    """Clear the in-process RecommenderService cache (primarily for tests)."""
    _SERVICE_CACHE.clear()


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _json_clean_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip empty lists, None, and NaN values for clean CLI JSON output."""
    cleaned: list[dict[str, Any]] = []
    for row in records:
        item: dict[str, Any] = {}
        for k, v in row.items():
            if v is None or v == []:
                continue
            if isinstance(v, float) and math.isnan(v):
                continue
            item[k] = v
        cleaned.append(item)
    return cleaned


def format_recommendations_table(records: list[dict[str, Any]]) -> str:
    """Format recommendation records into a readable, untruncated terminal table."""
    if not records:
        return "No recommendations found."

    lines: list[str] = []
    header = f"{'#':>2}  {'Title':<38}  {'Rating':>6}  {'Genres':<22}  {'Score':>5}  {'Source':<16}  Why"
    lines.append(header)
    lines.append("-" * len(header))
    for idx, rec in enumerate(records, start=1):
        title = str(rec.get("display_title") or rec.get("title") or "")
        if len(title) > 38:
            title = title[:35] + "..."
        avg_r = rec.get("avg_rating")
        rating_str = f"{float(avg_r):.1f}" if avg_r is not None else "  n/a"
        genres_list = rec.get("genres") or []
        genres_str = ", ".join(str(g) for g in genres_list[:3])
        if len(genres_str) > 22:
            genres_str = genres_str[:19] + "..."
        score = float(rec.get("score") or 0.0)
        source = str(rec.get("source") or "")[:16]
        reasons = "; ".join(str(r) for r in (rec.get("reasons") or [])[:2])
        lines.append(
            f"{idx:>2}  {title:<38}  {rating_str:>6}  {genres_str:<22}  {score:>5.2f}  {source:<16}  {reasons}"
        )
    return "\n".join(lines)


def _resolve_artifacts_path(artifacts_dir: Path | None, settings: Settings) -> Path:
    return artifacts_dir if artifacts_dir is not None else settings.retrieval.artifacts_dir


def _get_service(artifacts_dir: Path | None, settings: Settings) -> RecommenderService:
    """Load RecommenderService once per (artifacts_dir, use_ann, catalog_mtime) in-process."""
    from entertainment_engine.recommend.service import RecommenderService

    a_dir = _resolve_artifacts_path(artifacts_dir, settings)
    cat_file = a_dir / "catalog.parquet"
    mtime = cat_file.stat().st_mtime if cat_file.exists() else -1.0
    key = (str(a_dir.resolve()), bool(settings.retrieval.use_ann), mtime)
    cached = _SERVICE_CACHE.get(key)
    if cached is not None:
        return cached
    svc = RecommenderService.from_artifacts(a_dir, settings=settings)
    _SERVICE_CACHE[key] = svc
    return svc


def _missing_artifacts_hint(a_dir: Path, include_auto_setup: bool = False) -> str:
    extra = " (or pass --auto-setup)" if include_auto_setup else ""
    return (
        f"Recommender artifacts not found in '{a_dir}'. "
        f"Run 'entertainment-engine quickstart'{extra} or 'entertainment-engine data && entertainment-engine build-index'."
    )


def _run_quickstart(
    settings: Settings,
    *,
    source: str,
    catalog_path: Path | None,
    artifacts_dir: Path | None,
    download: bool,
    force: bool,
) -> tuple[Path, Path]:
    """Ensure catalog and index artifacts exist, building only what is missing."""
    from entertainment_engine.data.pipeline import run_ingestion
    from entertainment_engine.recommend.service import RecommenderService, build_and_save_index

    c_path = catalog_path or settings.data.catalog_path
    a_dir = _resolve_artifacts_path(artifacts_dir, settings)

    if force or not c_path.exists():
        print(f"[1/2] Building movie catalog (source={source}) -> {c_path}")
        df, c_path = run_ingestion(
            settings,
            download=download,
            source=source,
        )
        print(f"      Catalog ready: {len(df):,} movies.")
    else:
        print(f"[1/2] Using existing catalog -> {c_path}")

    if force or not RecommenderService.has_artifacts(a_dir, settings=settings):
        print(f"[2/2] Building feature matrix & vector index -> {a_dir}")
        clear_service_cache()
        a_dir = build_and_save_index(settings, catalog_path=c_path, artifacts_dir=a_dir)
        print(f"      Index artifacts ready -> {a_dir}")
    else:
        print(f"[2/2] Using existing index artifacts -> {a_dir}")

    return c_path, a_dir


def _collect_status(
    settings: Settings,
    *,
    config_path: Path,
    catalog_path: Path | None,
    artifacts_dir: Path | None,
) -> dict[str, Any]:
    """Inspect local workspace readiness for config, catalog, index, and reports."""
    from entertainment_engine.recommend.service import REQUIRED_ARTIFACTS, RecommenderService

    c_path = catalog_path or settings.data.catalog_path
    a_dir = _resolve_artifacts_path(artifacts_dir, settings)
    missing_artifacts = [name for name in REQUIRED_ARTIFACTS if not (a_dir / name).exists()]
    artifacts_ready = RecommenderService.has_artifacts(a_dir, settings=settings)
    eval_summary = Path("reports/eval_summary.json")
    charts_dir = Path("charts")
    chart_count = len(list(charts_dir.glob("*.png"))) if charts_dir.is_dir() else 0

    next_steps: list[str] = []
    if not c_path.exists() and not artifacts_ready:
        next_steps.append("entertainment-engine quickstart")
    elif not artifacts_ready:
        next_steps.append("entertainment-engine build-index")
    else:
        next_steps.append('entertainment-engine recommend --movies "The Matrix (1999)" -n 10')
        next_steps.append("entertainment-engine serve")

    return {
        "config_path": str(config_path),
        "config_exists": config_path.exists(),
        "catalog_path": str(c_path),
        "catalog_exists": c_path.exists(),
        "artifacts_dir": str(a_dir),
        "artifacts_ready": artifacts_ready,
        "missing_artifacts": missing_artifacts,
        "cf_matrix_ready": (a_dir / "item_user_cf.npz").exists(),
        "eval_summary_exists": eval_summary.exists(),
        "charts_count": chart_count,
        "next_steps": next_steps,
    }


def _run_interactive_loop(
    svc: RecommenderService,
    *,
    audience: str,
    n: int,
) -> int:
    """Guided terminal loop for interactive movie search and recommendations."""
    print(f"Interactive mode ready ({len(svc.catalog):,} movies indexed).")
    print("Enter liked movie titles separated by commas (e.g. The Matrix (1999), Inception (2010)).")
    print("Commands: 'search <text>', 'audience <all|15-25|family>', 'n <10-100>', 'quit'")

    cur_audience = audience
    cur_n = n
    while True:
        try:
            raw = input("\nmovies> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not raw:
            continue
        low = raw.lower()
        if low in {"q", "quit", "exit"}:
            return 0
        if low.startswith("search "):
            q = raw[7:].strip()
            hits = svc.search(q, limit=8)
            if not hits:
                print(f"No matches for '{q}'.")
            else:
                for h in hits:
                    genres = ", ".join(h.get("genres") or [])
                    print(f"  - {h['display_title']} [{h['movie_id']}] ({genres})")
            continue
        if low.startswith("audience "):
            val = raw.split(None, 1)[1].strip()
            if val in {"all", "15-25", "family"}:
                cur_audience = val
                print(f"Audience set to '{cur_audience}'.")
            else:
                print("Audience must be one of: all, 15-25, family")
            continue
        if low.startswith("n "):
            try:
                val_n = int(raw.split(None, 1)[1].strip())
                if 10 <= val_n <= 100:
                    cur_n = val_n
                    print(f"Recommendation count set to {cur_n}.")
                else:
                    print("n must be between 10 and 100.")
            except ValueError:
                print("Usage: n <10-100>")
            continue

        movies = [part.strip() for part in raw.split(",") if part.strip()]
        try:
            records = svc.recommend_records(liked_movies=movies, n=cur_n, audience=cur_audience)
            print()
            print(format_recommendations_table(records))
        except Exception as exc:
            print(f"Could not recommend: {exc}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="entertainment-engine",
        description="Scalable content-based and hybrid movie recommendation system.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=False)

    # quickstart
    p_qs = sub.add_parser(
        "quickstart",
        help="One-command setup: ensure catalog and index artifacts are built",
    )
    p_qs.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_qs.add_argument(
        "--source",
        choices=["movielens", "movielens-small", "imdb-tmdb"],
        default="movielens",
        help="Dataset source ('movielens-small' for fast ~1MB setup, 'movielens' for configured variant)",
    )
    p_qs.add_argument("--catalog", type=Path, default=None, help="Override catalog Parquet path")
    p_qs.add_argument("--artifacts-dir", type=Path, default=None, help="Override artifacts dir")
    p_qs.add_argument("--no-download", action="store_true", help="Use existing local raw files")
    p_qs.add_argument("--force", action="store_true", help="Rebuild catalog and index even if present")

    # status / doctor
    p_st = sub.add_parser(
        "status",
        aliases=["doctor"],
        help="Check catalog, index artifacts, and workspace readiness",
    )
    p_st.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_st.add_argument("--catalog", type=Path, default=None)
    p_st.add_argument("--artifacts-dir", type=Path, default=None)
    p_st.add_argument("--json", action="store_true", help="Print status as JSON")

    # data
    p_data = sub.add_parser("data", help="Download, clean, and export movie catalog to Parquet")
    p_data.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_data.add_argument(
        "--source",
        choices=["imdb-tmdb", "movielens", "movielens-small"],
        default="imdb-tmdb",
        help="Catalog source ('imdb-tmdb' for 100k+ catalog, 'movielens' for configured MovieLens variant)",
    )
    p_data.add_argument("--no-download", action="store_true", help="Use existing local raw files")
    p_data.add_argument("--with-movielens", action="store_true", help="Also download MovieLens")
    p_data.add_argument("--tmdb-api-enrich", action="store_true", help="Enrich via TMDB_API_KEY")

    # build-index
    p_idx = sub.add_parser("build-index", help="Build offline feature matrix and vector index")
    p_idx.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_idx.add_argument("--catalog", type=Path, default=None, help="Override input Parquet path")
    p_idx.add_argument("--artifacts-dir", type=Path, default=None, help="Override artifacts dir")

    # search
    p_srch = sub.add_parser("search", help="Search movie titles and IDs in the indexed catalog")
    p_srch.add_argument("query", nargs="+", help="Movie title query")
    p_srch.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_srch.add_argument("--artifacts-dir", type=Path, default=None)
    p_srch.add_argument("--limit", type=int, default=10, help="Maximum results to return")
    p_srch.add_argument("--json", action="store_true", help="Print JSON output")

    # recommend
    p_rec = sub.add_parser("recommend", help="Generate >= 10 movie recommendations")
    p_rec.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_rec.add_argument("--artifacts-dir", type=Path, default=None)
    p_rec.add_argument("--movies", nargs="+", default=[], help="Liked movie titles or IMDb IDs")
    p_rec.add_argument("--scores", nargs="+", type=float, default=None, help="Optional 1-10 ratings")
    p_rec.add_argument("--disliked", nargs="+", default=[], help="Optional disliked movie titles")
    p_rec.add_argument("--audience", choices=["all", "15-25", "family"], default="all")
    p_rec.add_argument("--year-min", type=int, default=None)
    p_rec.add_argument("--year-max", type=int, default=None)
    p_rec.add_argument("-n", "--n", type=int, default=10, help="Number of recommendations (10-100)")
    p_rec.add_argument("--json", action="store_true", help="Print JSON output instead of table")
    p_rec.add_argument(
        "--auto-setup",
        action="store_true",
        help="Automatically ingest data and build index if artifacts are missing",
    )

    # interactive
    p_int = sub.add_parser(
        "interactive",
        aliases=["chat"],
        help="Interactive terminal movie recommender session",
    )
    p_int.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_int.add_argument("--artifacts-dir", type=Path, default=None)
    p_int.add_argument("--audience", choices=["all", "15-25", "family"], default="all")
    p_int.add_argument("-n", "--n", type=int, default=10, help="Number of recommendations (10-100)")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run MovieLens temporal evaluation & scalability benchmarks")
    p_eval.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_eval.add_argument("--catalog", type=Path, default=None)
    p_eval.add_argument("--movielens-dir", type=Path, default=None)
    p_eval.add_argument("--report", type=Path, default=None)
    p_eval.add_argument("--skip-scale", action="store_true", help="Skip 10k/50k/100k latency benchmark")

    # serve
    p_srv = sub.add_parser("serve", help="Run FastAPI HTTP service & interactive web playground")
    p_srv.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_srv.add_argument("--artifacts-dir", type=Path, default=None)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument(
        "--allow-uninitialized",
        action="store_true",
        help="Start server even if artifacts are missing (returns 503 until built)",
    )

    # charts
    p_ch = sub.add_parser("charts", help="Generate PNG evaluation & EDA charts into charts/")
    p_ch.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p_ch.add_argument("--summary", type=Path, default=Path("reports/eval_summary.json"))
    p_ch.add_argument("--catalog", type=Path, default=None)
    p_ch.add_argument("--charts-dir", type=Path, default=Path("charts"))

    return parser


def _load_cli_settings(config_arg: Path) -> Settings:
    from entertainment_engine.config import load_config

    if config_arg == Path("configs/config.yaml") and not config_arg.exists():
        return load_config(None)
    return load_config(config_arg)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command is None:
        parser.print_help()
        print("\nQuickstart:")
        print("  entertainment-engine quickstart")
        print('  entertainment-engine recommend --movies "The Matrix (1999)" -n 10')
        print("  entertainment-engine serve")
        return 0

    _setup_logging(args.verbose)

    from entertainment_engine.exceptions import EntertainmentEngineError

    try:
        settings = _load_cli_settings(args.config)

        if args.command == "quickstart":
            c_path, a_dir = _run_quickstart(
                settings,
                source=args.source,
                catalog_path=args.catalog,
                artifacts_dir=args.artifacts_dir,
                download=not args.no_download,
                force=args.force,
            )
            print("\nNext steps:")
            print(f'  entertainment-engine recommend --movies "The Matrix (1999)" -n 10  (artifacts: {a_dir})')
            print("  entertainment-engine interactive")
            print("  entertainment-engine serve")
            return 0

        if args.command in {"status", "doctor"}:
            info = _collect_status(
                settings,
                config_path=args.config,
                catalog_path=args.catalog,
                artifacts_dir=args.artifacts_dir,
            )
            if args.json:
                print(json.dumps(info, indent=2))
            else:
                print(f"Config:    {info['config_path']} ({'found' if info['config_exists'] else 'using defaults'})")
                print(f"Catalog:   {info['catalog_path']} ({'ready' if info['catalog_exists'] else 'missing'})")
                print(
                    f"Artifacts: {info['artifacts_dir']} "
                    f"({'ready' if info['artifacts_ready'] else 'missing: ' + ', '.join(info['missing_artifacts'])})"
                )
                print(f"Item-CF:   {'enabled' if info['cf_matrix_ready'] else 'not built (content-only)'}")
                print(f"Eval JSON: {'present' if info['eval_summary_exists'] else 'not generated'}")
                print(f"Charts:    {info['charts_count']} PNG(s) in charts/")
                print("Suggested next command(s):")
                for step in info["next_steps"]:
                    print(f"  {step}")
            return 0

        if args.command == "data":
            from entertainment_engine.data.pipeline import run_ingestion

            df, out_path = run_ingestion(
                settings,
                download=not args.no_download,
                include_movielens=args.with_movielens,
                tmdb_api_enrich=args.tmdb_api_enrich,
                source=args.source,
            )
            print(f"Catalog built: {len(df):,} movies -> {out_path}")
            return 0

        if args.command == "build-index":
            from entertainment_engine.recommend.service import build_and_save_index

            clear_service_cache()
            out_dir = build_and_save_index(
                settings,
                catalog_path=args.catalog,
                artifacts_dir=args.artifacts_dir,
            )
            print(f"Index artifacts built -> {out_dir}")
            return 0

        if args.command == "search":
            from entertainment_engine.recommend.service import RecommenderService

            a_dir = _resolve_artifacts_path(args.artifacts_dir, settings)
            if not RecommenderService.has_artifacts(a_dir, settings=settings):
                print(f"Error: {_missing_artifacts_hint(a_dir)}", file=sys.stderr)
                return 1
            svc = _get_service(args.artifacts_dir, settings)
            query = " ".join(args.query)
            hits = svc.search(query, limit=args.limit)
            if args.json:
                print(json.dumps({"query": query, "count": len(hits), "results": hits}, indent=2))
            elif not hits:
                print(f"No matches found for '{query}'.")
            else:
                for h in hits:
                    genres = ", ".join(h.get("genres") or [])
                    print(
                        f"{h['display_title']} | id={h['movie_id']} | "
                        f"votes={h['n_ratings']:,} | genres={genres}"
                    )
            return 0

        if args.command == "recommend":
            from entertainment_engine.recommend.service import RecommenderService

            a_dir = _resolve_artifacts_path(args.artifacts_dir, settings)
            if not RecommenderService.has_artifacts(a_dir, settings=settings):
                if args.auto_setup:
                    _run_quickstart(
                        settings,
                        source="movielens",
                        catalog_path=None,
                        artifacts_dir=args.artifacts_dir,
                        download=True,
                        force=False,
                    )
                else:
                    print(
                        f"Error: {_missing_artifacts_hint(a_dir, include_auto_setup=True)}",
                        file=sys.stderr,
                    )
                    return 1

            svc = _get_service(args.artifacts_dir, settings)
            records = svc.recommend_records(
                liked_movies=args.movies,
                scores=args.scores,
                disliked_movies=args.disliked,
                n=args.n,
                audience=args.audience,
                year_min=args.year_min,
                year_max=args.year_max,
            )
            if args.json:
                print(json.dumps(_json_clean_records(records), indent=2))
            else:
                print(format_recommendations_table(records))
            return 0

        if args.command in {"interactive", "chat"}:
            from entertainment_engine.recommend.service import RecommenderService

            a_dir = _resolve_artifacts_path(args.artifacts_dir, settings)
            if not RecommenderService.has_artifacts(a_dir, settings=settings):
                print(f"Error: {_missing_artifacts_hint(a_dir)}", file=sys.stderr)
                return 1
            svc = _get_service(args.artifacts_dir, settings)
            return _run_interactive_loop(svc, audience=args.audience, n=args.n)

        if args.command == "evaluate":
            from entertainment_engine.evaluate.run import run_evaluation

            summary = run_evaluation(
                settings,
                catalog_path=args.catalog,
                movielens_dir=args.movielens_dir,
                report_path=args.report,
                run_scale_bench=not args.skip_scale,
            )
            print(f"Evaluation complete. Report written to {summary['report_path']}")
            print(
                f"Best validation config: weights={summary['best_weights']}, "
                f"mmr_lambda={summary['best_mmr_lambda']}, alpha={summary['best_alpha']}"
            )
            return 0

        if args.command == "serve":
            from entertainment_engine.recommend.service import RecommenderService

            a_dir = _resolve_artifacts_path(args.artifacts_dir, settings)
            if not args.allow_uninitialized and not RecommenderService.has_artifacts(
                a_dir, settings=settings
            ):
                print(f"Error: {_missing_artifacts_hint(a_dir)}", file=sys.stderr)
                return 1

            import uvicorn

            from entertainment_engine.api import create_app

            print(f"Starting Entertainment Engine at http://{args.host}:{args.port}")
            print(f"  Playground UI: http://{args.host}:{args.port}/")
            print(f"  Swagger Docs:  http://{args.host}:{args.port}/docs")
            app_inst = create_app(artifacts_dir=args.artifacts_dir, config_path=args.config)
            uvicorn.run(app_inst, host=args.host, port=args.port)
            return 0

        if args.command == "charts":
            from entertainment_engine.charts import generate_all_charts

            c_path = args.catalog or settings.data.catalog_path
            saved = generate_all_charts(
                summary_path=args.summary,
                catalog_path=c_path,
                charts_dir=args.charts_dir,
            )
            print(f"Generated {len(saved)} charts -> {args.charts_dir}")
            return 0

    except (EntertainmentEngineError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


def app() -> None:
    """Console script entrypoint."""
    raise SystemExit(main())
