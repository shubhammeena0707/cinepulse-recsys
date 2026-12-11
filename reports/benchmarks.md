# Evaluation & Scalability Benchmarks

## 1. Evaluation Setup

- **Catalog evaluated:** 62,423 movies
- **Joined MovieLens ratings:** 25,000,095
- **Split protocol:** `global_time` (CF train users=25000, sampled=True)
- **Validation users:** 300 | **Held-out test users:** 700
- **Data-driven Bayesian `m` (75th percentile):** `36.0`
- **Selected random-search content weights (validation-only):** `{'genre': 0.788, 'text': 1.546, 'people': 1.453, 'numeric': 0.212}`, `mmr_lambda=0.834`
- **Selected hybrid `alpha` (validation-only):** `1.0`
- **Total evaluation runtime:** `577.79 s`

## 2. Baselines vs. Content & Hybrid Models (95% Bootstrap CI @10)

| model | recall@10_ci | precision@10_ci | ndcg@10_ci | map@10_ci | hit_rate@10_ci | coverage | diversity | novelty | fallback_pct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Baseline | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.106 | 0.8702 | 20.377 | 100.0 |
| Global Popularity | 0.0349 [0.0283, 0.0420] | 0.1039 [0.0916, 0.1161] | 0.1163 [0.1028, 0.1307] | 0.0641 [0.0539, 0.0745] | 0.4329 [0.3957, 0.4714] | 0.0021 | 0.5316 | 9.248 | 100.0 |
| Genre-Only Cosine | 0.0033 [0.0013, 0.0069] | 0.0086 [0.0060, 0.0116] | 0.0092 [0.0064, 0.0124] | 0.0032 [0.0020, 0.0047] | 0.0714 [0.0529, 0.0914] | 0.0767 | 0.534 | 19.752 | 0.0 |
| Item-Item CF (Train) | 0.0458 [0.0386, 0.0532] | 0.1386 [0.1243, 0.1526] | 0.1576 [0.1419, 0.1742] | 0.0918 [0.0798, 0.1046] | 0.5186 [0.4814, 0.5543] | 0.0063 | 0.6055 | 9.707 | 0.0 |
| 5. Content + MMR (Tuned) | 0.0334 [0.0262, 0.0413] | 0.0889 [0.0773, 0.0996] | 0.1022 [0.0890, 0.1148] | 0.0536 [0.0444, 0.0629] | 0.4100 [0.3728, 0.4457] | 0.027 | 0.502 | 11.8 | 0.0 |
| 6. Hybrid (alpha=1.0) | 0.0216 [0.0170, 0.0272] | 0.0706 [0.0614, 0.0801] | 0.0861 [0.0744, 0.0981] | 0.0433 [0.0357, 0.0515] | 0.3729 [0.3371, 0.4100] | 0.0276 | 0.6241 | 12.007 | 0.0 |
| 7. Hybrid (Dynamic alpha) | 0.0196 [0.0142, 0.0259] | 0.0603 [0.0521, 0.0683] | 0.0751 [0.0648, 0.0851] | 0.0358 [0.0292, 0.0427] | 0.3457 [0.3100, 0.3814] | 0.0076 | 0.8148 | 10.335 | 0.0 |

- **Paired Test (6. Hybrid (alpha=1.0) vs Item-Item CF delta NDCG@10 with 95% CI):** `-0.0715 [-0.0842, -0.0587] (statistically significant)`

## 3. Feature, MMR & Hybrid Ablation Study (Held-Out Test Users @10)

| model | recall@10_ci | precision@10_ci | ndcg@10_ci | map@10_ci | hit_rate@10_ci | coverage | diversity | novelty | fallback_pct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Genres only | 0.0034 [0.0013, 0.0069] | 0.0084 [0.0059, 0.0116] | 0.0088 [0.0062, 0.0120] | 0.0031 [0.0019, 0.0045] | 0.0686 [0.0500, 0.0871] | 0.0766 | 0.536 | 19.747 | 0.0 |
| 2. + Text (TF-IDF/SVD) | 0.0147 [0.0097, 0.0203] | 0.0417 [0.0349, 0.0490] | 0.0496 [0.0408, 0.0592] | 0.0240 [0.0180, 0.0306] | 0.2400 [0.2057, 0.2729] | 0.0392 | 0.2951 | 15.099 | 0.0 |
| 3. + People (Cast/Dir) | 0.0147 [0.0097, 0.0203] | 0.0417 [0.0349, 0.0490] | 0.0496 [0.0408, 0.0592] | 0.0240 [0.0180, 0.0306] | 0.2400 [0.2057, 0.2729] | 0.0392 | 0.2951 | 15.099 | 0.0 |
| 4. + Numeric (Year/Bayes) | 0.0147 [0.0097, 0.0203] | 0.0416 [0.0347, 0.0489] | 0.0495 [0.0407, 0.0592] | 0.0239 [0.0180, 0.0305] | 0.2414 [0.2085, 0.2743] | 0.0355 | 0.3006 | 15.004 | 0.0 |
| 5. Content + MMR (Tuned) | 0.0334 [0.0262, 0.0413] | 0.0889 [0.0773, 0.0996] | 0.1022 [0.0890, 0.1148] | 0.0536 [0.0444, 0.0629] | 0.4100 [0.3728, 0.4457] | 0.027 | 0.502 | 11.8 | 0.0 |
| 6. Hybrid (alpha=1.0) | 0.0216 [0.0170, 0.0272] | 0.0706 [0.0614, 0.0801] | 0.0861 [0.0744, 0.0981] | 0.0433 [0.0357, 0.0515] | 0.3729 [0.3371, 0.4100] | 0.0276 | 0.6241 | 12.007 | 0.0 |
| 7. Hybrid (Dynamic alpha) | 0.0196 [0.0142, 0.0259] | 0.0603 [0.0521, 0.0683] | 0.0751 [0.0648, 0.0851] | 0.0358 [0.0292, 0.0427] | 0.3457 [0.3100, 0.3814] | 0.0076 | 0.8148 | 10.335 | 0.0 |

## 4. Segment Analysis: NDCG@10 by User History Length

| model | <=25 | 26-60 | 61-150 | 150+ |
| :--- | :---: | :---: | :---: | :---: |
| Global Popularity | 0.216 | 0.1225 | 0.1436 | 0.0943 |
| Genre-Only Cosine | 0.0068 | 0.0212 | 0.0113 | 0.0066 |
| Item-Item CF (Train) | 0.205 | 0.1688 | 0.1964 | 0.1362 |
| 5. Content + MMR (Tuned) | 0.1049 | 0.0984 | 0.126 | 0.0936 |
| 6. Hybrid (alpha=1.0) | 0.0943 | 0.088 | 0.1151 | 0.0741 |
| 7. Hybrid (Dynamic alpha) | 0.1405 | 0.0899 | 0.0897 | 0.0602 |

## 5. Segment Analysis: Recall@10 by Item Popularity Decile (D1=Head, D10=Tail)

| model | D1 (Head) | D2 | D3 | D5 | D8 | D10 (Tail) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Global Popularity | 0.0321 | 0.0013 | 0.0 | 0.0002 | 0.0 | 0.0 |
| Genre-Only Cosine | 0.0023 | 0.0008 | 0.0 | 0.0011 | 0.0 | 0.0 |
| Item-Item CF (Train) | 0.0431 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5. Content + MMR (Tuned) | 0.0258 | 0.0017 | 0.0024 | 0.006 | 0.0 | 0.0 |
| 6. Hybrid (alpha=1.0) | 0.0205 | 0.0004 | 0.0024 | 0.005 | 0.0 | 0.0 |
| 7. Hybrid (Dynamic alpha) | 0.0187 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 6. Validation Tuning (Bayesian `m`, Hybrid `alpha`, MMR Sweep)

| label | m_value | ndcg@10 | recall@10 |
| :--- | :---: | :---: | :---: |
| p50 | 6.0 | 0.0742 | 0.0187 |
| p75 | 36.0 | 0.074 | 0.0186 |
| p90 | 413.0 | 0.0756 | 0.0189 |
| fixed_1000 | 1000.0 | 0.0772 | 0.0186 |

| alpha | ndcg@10 | recall@10 |
| :--- | :---: | :---: |
| 0.0 | 0.0667 | 0.0126 |
| 0.25 | 0.0671 | 0.0132 |
| 0.5 | 0.0685 | 0.013 |
| 0.75 | 0.072 | 0.0169 |
| 1.0 | 0.0762 | 0.0176 |

## 7. Scalability Benchmarks (Index + Pre-Cut Masking Only; Synthetic vs. Real)

| label | kind | catalog_size | dims | build_time_ms | matrix_mem_mb | p50_ms | p95_ms | ann_p95_ms | ann_recall@400 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic 10,000 | synthetic | 10000 | 256 | 7.62 | 9.77 | 2.08 | 5.68 | 6.18 | 0.9983 |
| Synthetic 50,000 | synthetic | 50000 | 256 | 52.87 | 48.83 | 8.63 | 25.82 | 109.39 | 0.8799 |
| Synthetic 100,000 | synthetic | 100000 | 256 | 168.47 | 97.66 | 14.08 | 37.5 | 41.29 | 0.727 |
| Real Catalog (62,423) | real_catalog | 62423 | 216 | 77.9 | 51.43 | 12.3 | 20.36 | 27.88 | 0.9344 |

- **End-to-End FastAPI `POST /recommend` (200 requests, retrieval + rerank + fallback):** p50 = `50.64 ms`, p95 = `109.38 ms`, mean = `58.47 ms`

## 8. What This Evaluation Can and Cannot Prove

- **What it CAN prove:** Relative offline ranking quality (`Recall@10`, `NDCG@10`, `MAP@10`, `HitRate@10`) with 95% bootstrap confidence intervals across `global_time` temporal splits, segment behavior across user activity levels and item popularity deciles, and retrieval latency at 10k–100k scale.
- **What it CANNOT prove:** Online user satisfaction, click-through/watch completion, or causal lift under randomized exposure. Offline MovieLens logs contain strong popularity and survivorship bias.
