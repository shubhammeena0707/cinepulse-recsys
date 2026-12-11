# Entertainment Engine

[![CI](https://github.com/shm63/entertainment-engine/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

Content-based and hybrid movie recommender evaluated on **MovieLens 25M** (62,423 movies, 25M ratings); retrieval latency benchmarked up to 100k items.

---

## Evaluation Results (`make eval`, MovieLens 25M)

Evaluated using a leakage-free `global_time` split (80th percentile timestamp cutoff across 25,000,095 ratings; positives `rating >= 4.0`; 300 validation users for seeded random search / `alpha` tuning; 700 held-out test users; sparse Item-CF trained on a seeded sample of 25,000 users). Full details are in [reports/benchmarks.md](reports/benchmarks.md).

### Results Summary

On the 62,423-movie MovieLens 25M catalog, tuning multi-block feature vectors with TF-IDF/SVD over MovieLens tags and MMR re-ranking (`Content + MMR (Tuned)`) lifts `NDCG@10` from `0.0092` (`Genre-Only Cosine`) to `0.1022` (**11.1×** improvement) and `HitRate@10` from `0.0714` to `0.4100`, while covering **12.9×** more of the catalog (`2.70%` vs `0.21%`) than `Global Popularity` (`NDCG@10 = 0.1163`). However, `Item-Item CF` (`NDCG@10 = 0.1576 [0.1419, 0.1742]`) and `Global Popularity` still win on raw offline accuracy: MovieLens ratings exhibit strong blockbuster skew, and the MovieLens catalog lacks IMDb directors/cast and TMDB plot overviews. Blending z-scored content with CF (`Hybrid (alpha=1.0)`, `NDCG@10 = 0.0861`) trails `Item-Item CF` (`delta NDCG@10 = -0.0715 [-0.0842, -0.0587]`) because pure CF relies on co-watch popularity concentration that content and MMR re-ranking intentionally diversify away from.

![Model Comparison: NDCG@10 with 95% Bootstrap CI](charts/01_ndcg_with_ci.png)

| Model | Recall@10 (95% CI) | Precision@10 (95% CI) | NDCG@10 (95% CI) | MAP@10 (95% CI) | HitRate@10 (95% CI) | Coverage | Diversity | Novelty | Fallback % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Baseline | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.1060 | 0.8702 | 20.377 | 100.0% |
| Global Popularity | 0.0349 [0.0283, 0.0420] | 0.1039 [0.0916, 0.1161] | 0.1163 [0.1028, 0.1307] | 0.0641 [0.0539, 0.0745] | 0.4329 [0.3957, 0.4714] | 0.0021 | 0.5316 | 9.248 | 100.0% |
| Genre-Only Cosine | 0.0033 [0.0013, 0.0069] | 0.0086 [0.0060, 0.0116] | 0.0092 [0.0064, 0.0124] | 0.0032 [0.0020, 0.0047] | 0.0714 [0.0529, 0.0914] | 0.0767 | 0.5340 | 19.752 | 0.0% |
| Item-Item CF (Train) | 0.0458 [0.0386, 0.0532] | 0.1386 [0.1243, 0.1526] | 0.1576 [0.1419, 0.1742] | 0.0918 [0.0798, 0.1046] | 0.5186 [0.4814, 0.5543] | 0.0063 | 0.6055 | 9.707 | 0.0% |
| **Content + MMR (Tuned)** | **0.0334 [0.0262, 0.0413]** | **0.0889 [0.0773, 0.0996]** | **0.1022 [0.0890, 0.1148]** | **0.0536 [0.0444, 0.0629]** | **0.4100 [0.3728, 0.4457]** | **0.0270** | **0.5020** | **11.800** | **0.0%** |
| Hybrid (`alpha=1.0`) | 0.0216 [0.0170, 0.0272] | 0.0706 [0.0614, 0.0801] | 0.0861 [0.0744, 0.0981] | 0.0433 [0.0357, 0.0515] | 0.3729 [0.3371, 0.4100] | 0.0276 | 0.6241 | 12.007 | 0.0% |
| Hybrid (Dynamic `alpha`) | 0.0196 [0.0142, 0.0259] | 0.0603 [0.0521, 0.0683] | 0.0751 [0.0648, 0.0851] | 0.0358 [0.0292, 0.0427] | 0.3457 [0.3100, 0.3814] | 0.0076 | 0.8148 | 10.335 | 0.0% |
| **Hybrid vs Item-CF (`delta NDCG@10`)** | — | — | **-0.0715 [-0.0842, -0.0587]** | — | — | — | — | — | — |

### Feature, MMR & Hybrid Ablations

| Configuration | Recall@10 (95% CI) | NDCG@10 (95% CI) | HitRate@10 (95% CI) | Coverage | Diversity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Genres only | 0.0034 [0.0013, 0.0069] | 0.0088 [0.0062, 0.0120] | 0.0686 [0.0500, 0.0871] | 0.0766 | 0.5360 |
| 2. + Text (TF-IDF/SVD) | 0.0147 [0.0097, 0.0203] | 0.0496 [0.0408, 0.0592] | 0.2400 [0.2057, 0.2729] | 0.0392 | 0.2951 |
| 3. + People (Cast/Dir)* | 0.0147 [0.0097, 0.0203] | 0.0496 [0.0408, 0.0592] | 0.2400 [0.2057, 0.2729] | 0.0392 | 0.2951 |
| 4. + Numeric (Year/Bayes) | 0.0147 [0.0097, 0.0203] | 0.0495 [0.0407, 0.0592] | 0.2414 [0.2085, 0.2743] | 0.0355 | 0.3006 |
| 5. Content + MMR (Tuned) | 0.0334 [0.0262, 0.0413] | 0.1022 [0.0890, 0.1148] | 0.4100 [0.3728, 0.4457] | 0.0270 | 0.5020 |

*\*`directors` and `cast` are empty in the MovieLens 25M source; `--source imdb-tmdb` populates them when IMDb/TMDB raw dumps are ingested.*

### Diagnostics & Segment Analysis

| MMR & Coverage Trade-off | Popularity Bias by Item Decile | User History Length Segments | Catalog EDA |
| :---: | :---: | :---: | :---: |
| ![MMR Sweep](charts/02_accuracy_vs_coverage_mmr.png) | ![Popularity Bias](charts/03_popularity_bias_deciles.png) | ![User History](charts/04_ndcg_by_history_bucket.png) | ![Catalog EDA](charts/06_eda_catalog.png) |

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Streaming Ingestion"]
        A["MovieLens / IMDb + TMDB"] --> B["Chunked Filter & Join (tconst)"]
        B --> C["Clean & Validate (Parquet + data_quality.md)"]
    end

    subgraph Offline["2. Offline Indexing"]
        C --> D["FeaturePipeline (Genre + Text + People + Numeric)"]
        D --> E["Per-Block L2 Norm & Weights -> float32 Matrix"]
        E --> F["artifacts/ (ExactCosineIndex, item_user_cf.npz, joblib)"]
    end

    subgraph Serving["3. Online Retrieval & Ranking"]
        G["CLI / FastAPI Request"] --> H["TitleResolver (rapidfuzz + Disambiguation)"]
        H --> I["Mean-Centered Profile + Optional Item-CF Blend"]
        I --> J["Pre-Cut Mask -> Top-400 Pool (float32)"]
        J --> K["Reranker (Bayesian WR + Franchise Dedup + MMR)"]
        K --> L{"len >= n?"}
        L -- "No" --> M["Fallback Chain (Relaxed -> Genre/Global Popular)"]
        L -- "Yes" --> N["Explainable Top-N (min 10) + source"]
        M --> N
    end
```

Key design choices:
- **Stable Primary Key (`movie_id` = IMDb `tconst`):** Preserves 4,281 shared-title remakes (`"Title (Year)"`) and 3,376 unrated films in the 62,423-movie catalog instead of dropping duplicates on `title`.
- **Multi-Block Feature Vectors:** Multi-hot genres, TF-IDF + `TruncatedSVD` over tags/plot/tagline (optional `sentence-transformers` behind `use_sentence_embeddings`), sparse cast/director tokens, and numeric metadata with a data-driven Bayesian prior (`bayesian_m_percentile: 0.75` -> `m = 36.0` on MovieLens 25M vs hardcoded `1000.0` which collapsed low-vote counts to the global mean).
- **Pre-Cut Masking & Vectorized Retrieval:** Audience/year/exclusion masks are applied *before* `np.argpartition` so filters never shrink results below `n` (`10 <= n <= 100`). Batch evaluation uses sparse `W @ matrix` user profiling and chunked `search_batch`.

---

## Scalability Benchmarks

![Retrieval Latency vs Catalog Size](charts/05_latency_vs_catalog_size.png)

> **Benchmark Scope Note:** Synthetic rows (`10k`, `50k`, `100k` x `256` dims) use **synthetic L2-normalized random vectors and measure only index search + pre-cut boolean masking cost** (`top_k=400`), excluding reranking, explanations, and fallback. The end-to-end HTTP measurement covers the full FastAPI `POST /recommend` pipeline (retrieval + rerank + fallback).

| Benchmark | Kind | Catalog Size | Dims | Build Time | Matrix RAM | Exact p50 | Exact p95 | HNSW p95 | HNSW Recall@400 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Synthetic 10,000 | synthetic | 10,000 | 256 | 7.62 ms | 9.77 MB | 2.08 ms | 5.68 ms | 6.18 ms | 0.9983 |
| Synthetic 50,000 | synthetic | 50,000 | 256 | 52.87 ms | 48.83 MB | 8.63 ms | 25.82 ms | 109.39 ms | 0.8799 |
| Synthetic 100,000 | synthetic | 100,000 | 256 | 168.47 ms | 97.66 MB | 14.08 ms | 37.50 ms | 41.29 ms | 0.7270 |
| **Real Catalog (62,423)** | **real_catalog** | **62,423** | **216** | **77.90 ms** | **51.43 MB** | **12.30 ms** | **20.36 ms** | **27.88 ms** | **0.9344** |

- **End-to-End FastAPI `POST /recommend` (200 requests, 62,423 movies, retrieval + rerank + fallback):** `p50 = 50.64 ms`, `p95 = 109.38 ms`, `mean = 58.47 ms`.
- **Why Exact BLAS over ANN:** Below ~1M items, single-matrix `float32` BLAS (`p95 = 20.36 ms` real / `37.50 ms` at 100k) is faster and 100% exact compared to `hnswlib` (`recall@400 = 0.7270` at 100k, `98.8s` graph build). `ANNIndex` remains available behind `retrieval.use_ann: true`.

---

## Quickstart

Activate the virtual environment first (PowerShell: `.\.venv\Scripts\Activate.ps1`, Command Prompt: `.\.venv\Scripts\activate.bat`, Linux/macOS: `source .venv/bin/activate`):

```bash
# 1. Install package & dev tools
pip install -e ".[dev]"

# 2. One-command setup: ingests MovieLens 25M and builds offline index + CF artifacts
#    (Tip: use `--source movielens-small` for a ~1 MB fast demo setup)
entertainment-engine quickstart

# 3. Get >= 10 explainable recommendations (or run `entertainment-engine interactive`)
entertainment-engine recommend --movies "The Matrix (1999)" "Inception (2010)" -n 10
```

Useful everyday CLI commands (`python -m entertainment_engine` works identically):
- `entertainment-engine status` — Checks config, catalog, index artifacts, and suggests the next step
- `entertainment-engine search "Matrix"` — Searches movie titles and IMDb IDs in the catalog
- `entertainment-engine interactive` — Guided terminal recommender loop (supports `search`, `audience`, `n`)
- `entertainment-engine recommend --movies "Inception (2010)" --auto-setup` — Auto-builds missing artifacts on first run
- `entertainment-engine serve` — Launches the Web Playground (`http://127.0.0.1:8000/`) and Swagger Docs (`http://127.0.0.1:8000/docs`)

Other targets in [Makefile](Makefile):
- `make quickstart` / `make status` — One-command setup and readiness check
- `make test` — Runs offline `pytest` with `>= 80%` coverage gate on [tests/fixtures](tests/fixtures)
- `make lint` — Runs `ruff check` and `mypy`
- `make eval` — Reproduces [reports/benchmarks.md](reports/benchmarks.md)
- `make charts` — Regenerates PNGs in [charts](charts)
- `make report` — Runs `eval`, `charts`, and executes [notebooks/eda_and_results.ipynb](notebooks/eda_and_results.ipynb) in place
- `make serve` — Starts FastAPI (`http://0.0.0.0:8000`)

Legacy CLI via [recommend.py](recommend.py):
```bash
python recommend.py --movies "The Matrix (1999)" --audience 15-25 -n 10
```

---

## Configuration Reference ([configs/config.yaml](configs/config.yaml))

| Section | Key | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `data` | `movielens_variant` | `25m` | MovieLens catalog/eval dataset (`small` or `25m`) |
| `data` | `min_votes` | `100` | Minimum IMDb `numVotes` in `imdb-tmdb` mode |
| `features` | `tfidf_max_features` / `text_svd_dims` | `25000` / `192` | Sparse TF-IDF vocabulary cap and SVD dimensions |
| `features` | `bayesian_m_percentile` | `0.75` | Data-driven Bayesian prior quantile (falls back to `bayesian_m: 100.0`) |
| `features` | `weights` | `genre: 1.0, text: 1.5, people: 0.5, numeric: 0.3` | Block weights applied after per-block L2 normalization |
| `retrieval` | `mmr_lambda` / `dedup_franchise` | `0.75` / `true` | MMR relevance-diversity trade-off and sequel deduplication |
| `retrieval` | `hybrid_alpha` / `use_dynamic_alpha` | `0.50` / `true` | Fixed blend weight or dynamic `clip(1 - n_pos/50, 0.2, 0.9)` |
| `evaluation` | `split` / `random_search_trials` | `global_time` / `35` | Global 80th-percentile cutoff split and validation search budget |

---

## HTTP API & Web Playground (`FastAPI`)

Start with `entertainment-engine serve` (or `uvicorn entertainment_engine.api:app`).

Endpoints:
- `GET /` — Interactive browser playground with live title autocomplete, filters, and explainable result cards
- `GET /docs` — OpenAPI / Swagger UI
- `GET /health` — Service readiness, catalog size, feature dims, and CF status (`503` if artifacts are not built yet)
- `GET /search?q=Matrix&limit=5` — Fast title search
- `GET /recommend?movies=The+Matrix+(1999)&n=10` and `POST /recommend` — Returns `>= 10` explained recommendations (`404` + top-3 `rapidfuzz` suggestions on typos, `409` + candidates on ambiguous titles)

Real sample output from `python -m entertainment_engine recommend --movies "The Matrix (1999)" "Inception (2010)" -n 10 --json`:
```json
[
  {
    "movie_id": "tt0111161",
    "title": "The Shawshank Redemption",
    "display_title": "The Shawshank Redemption (1994)",
    "year": 1994,
    "genres": ["Crime", "Drama"],
    "avg_rating": 8.83,
    "n_ratings": 81482,
    "audience_bucket": "teen_adult",
    "similarity": 4.5938,
    "score": 0.9765,
    "source": "hybrid",
    "closest_liked": "Inception (2010)",
    "reasons": [
      "Shares Crime, Drama genre(s)",
      "Similar content profile to Inception (2010)"
    ]
  },
  {
    "movie_id": "tt1260502",
    "title": "Ghost in the Shell 2.0",
    "display_title": "Ghost in the Shell 2.0 (2008)",
    "year": 2008,
    "genres": ["Action", "Animation", "Sci-Fi"],
    "avg_rating": 8.09,
    "n_ratings": 600,
    "audience_bucket": "family",
    "similarity": 3.7052,
    "score": 0.9161,
    "source": "hybrid",
    "closest_liked": "The Matrix (1999)",
    "reasons": [
      "Shares Action, Sci-Fi genre(s)",
      "Similar content profile to The Matrix (1999)"
    ]
  }
]
```

---

## Data Sources, Licenses & Attribution

- **MovieLens 25M / Latest-Small (GroupLens Research):** Non-commercial research use. Citation: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4: 19:1–19:19.
- **IMDb Non-Commercial Datasets (`--source imdb-tmdb`):** Personal and non-commercial use only. *Information courtesy of IMDb (https://www.imdb.com). Used with permission.*
- **TMDB Dataset (`TMDB_movie_dataset_v11.csv` / `TMDB_API_KEY`):** ODC-By + TMDB API attribution. *This product uses the TMDB API but is not endorsed or certified by TMDB.*

---

## Limitations & What This Evaluation Cannot Prove

- **Popularity & survivorship bias:** MovieLens ratings reflect movies users self-selected to watch and rate, heavily skewing accuracy toward head blockbusters (`D1`) and penalizing long-tail discovery (`D5–D10`).
- **Global-time split & CF sampling:** Using an 80th-percentile `global_time` cutoff prevents future-rating leakage across users, and the CF matrix samples 25,000 training users (`cf_max_users: 25000`) for memory efficiency—restricting evaluation to users active both before and after the cutoff.
- **Cold start & missing content metadata:** New users with `< 2` liked titles fall back to content-only (`source="similar"`); MovieLens lacks IMDb cast/directors and TMDB plot overviews (`100%` empty in `movielens` mode).
- **Heuristic audience bucket:** Because MovieLens and public IMDb TSVs omit MPAA certificates, `audience_bucket` (`family`, `teen_adult`, `general`) is derived heuristically from genres.
- **IMDb non-commercial license:** Commercial deployment requires licensed metadata rather than raw IMDb non-commercial TSVs.

---

## Roadmap

1. **Full IMDb + TMDB Ingestion + Sentence Embeddings:** Run `--source imdb-tmdb` with `all-MiniLM-L6-v2` to activate plot overviews and cast/director blocks at 140k+ scale.
2. **Stage-2 Learned Ranker (`pip install .[ranker]`):** Expand the optional `LightGBM LambdaMART` ranker (`src/entertainment_engine/evaluate/ranker.py`) over per-block cosine, CF, and quality features.
3. **Online Evaluation:** Measure watch completion and long-tail CTR via interleaved A/B testing.
