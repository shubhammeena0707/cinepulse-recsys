# Data Quality Report

Generated: 2026-12-06 09:44:14 UTC

## 1. Ingestion & Filtering Funnel

| Stage | Row Count | Notes |
| :--- | ---: | :--- |
| `movielens_movies_total` | 62,423 | Movies in MovieLens `movies.csv` (lightweight source) |
| `movielens_ratings_total` | 25,000,095 | User ratings aggregated from MovieLens `ratings.csv` |
| `raw_rows` | 62,423 | Merged catalog before cleaning |
| `after_required_keys` | 62,423 | After dropping rows missing `movie_id` or `title` |
| `after_movie_id_dedup` | 62,423 | After deduplicating on `movie_id` (remakes preserved) |
| `final_rows` | 62,423 | Final cleaned Parquet catalog |

## 2. Catalog Summary

- **Total Movies:** 62,423
- **Unique `movie_id` (`tconst`):** 62,423
- **Unique Titles:** 58,142
- **Movies Sharing a Title (remakes / same-name films preserved):** 4,281
- **Rated Movies (`is_rated=True`):** 59,047
- **Unrated Movies (`is_rated=False`, retained with Bayesian fallback):** 3,376
- **Year Range:** 1888 – 2019

## 3. Column Null / Empty Rates (Post-Cleaning)

| Column | Dtype | Missing / Empty Count | Missing / Empty Rate |
| :--- | :--- | ---: | ---: |
| `movie_id` | `str` | 0 | 0.00% |
| `title` | `str` | 0 | 0.00% |
| `original_title` | `str` | 0 | 0.00% |
| `display_title` | `str` | 0 | 0.00% |
| `year` | `Int32` | 417 | 0.67% |
| `runtime_minutes` | `Int32` | 62,423 | 100.00% |
| `genres` | `object` | 5,062 | 8.11% |
| `avg_rating` | `float32` | 3,376 | 5.41% |
| `n_ratings` | `int64` | 0 | 0.00% |
| `is_rated` | `bool` | 0 | 0.00% |
| `directors` | `object` | 62,423 | 100.00% |
| `cast` | `object` | 62,423 | 100.00% |
| `overview` | `str` | 62,423 | 100.00% |
| `tagline` | `str` | 62,423 | 100.00% |
| `keywords` | `object` | 17,172 | 27.51% |
| `tmdb_id` | `Int64` | 107 | 0.17% |
| `tmdb_rating` | `float32` | 62,423 | 100.00% |
| `tmdb_votes` | `int64` | 0 | 0.00% |
| `tmdb_popularity` | `float32` | 0 | 0.00% |
| `original_language` | `str` | 62,423 | 100.00% |
| `audience_bucket` | `str` | 0 | 0.00% |
