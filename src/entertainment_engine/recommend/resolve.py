"""Normalized title resolution and rapidfuzz typo suggestions at scale."""

from __future__ import annotations

import heapq
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from entertainment_engine.exceptions import AmbiguousTitle, TitleNotFound

_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")
_TITLE_YEAR_RE = re.compile(r"^(?P<title>.+?)\s*\((?P<year>\d{4})\)\s*$")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    if decomposed == text and text.isascii():
        return text
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_title(text: str, strip_article: bool = True) -> str:
    """Normalize a movie title for lookup (lowercase, fold accents, strip punctuation and leading articles)."""
    cleaned = _strip_accents(text.strip()).lower()
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if strip_article:
        cleaned = _LEADING_ARTICLE_RE.sub("", cleaned).strip()
    return cleaned


def _coerce_str_list(val: object) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple, set, np.ndarray)):
        return [str(x) for x in val if str(x)]
    if isinstance(val, str):
        return [val] if val else []
    try:
        if pd.isna(val):  # type: ignore[call-overload]
            return []
    except (TypeError, ValueError):
        pass
    return [str(val)]


def _safe_int_votes(val: object) -> int:
    if val is None:
        return 0
    try:
        if pd.isna(val):  # type: ignore[call-overload]
            return 0
    except (TypeError, ValueError):
        pass
    try:
        return int(float(val))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


@dataclass
class TitleEntry:
    """Compact indexed metadata for one movie row."""

    row: int
    movie_id: str
    title: str
    display_title: str
    year: int | None
    genres: list[str]
    n_ratings: int


class TitleResolver:
    """Fast O(1) exact/normalized lookup + rapidfuzz top-3 typo suggestions."""

    def __init__(self, entries: list[TitleEntry]) -> None:
        self.entries = entries
        self.id_to_row: dict[str, int] = {}
        self.display_to_rows: dict[str, list[int]] = {}
        self.exact_title_to_rows: dict[str, list[int]] = {}
        self.norm_title_to_rows: dict[str, list[int]] = {}
        self.norm_choices: list[str] = []
        self.display_choices: list[str] = []
        self.display_lower: list[str] = []

        for e in entries:
            self.id_to_row[e.movie_id.lower()] = e.row
            disp_l = e.display_title.lower()
            self.display_to_rows.setdefault(disp_l, []).append(e.row)
            self.exact_title_to_rows.setdefault(e.title.lower(), []).append(e.row)
            norm = normalize_title(e.title)
            self.norm_title_to_rows.setdefault(norm, []).append(e.row)
            self.norm_choices.append(norm)
            self.display_choices.append(e.display_title)
            self.display_lower.append(disp_l)

    @classmethod
    def from_catalog(cls, df: pd.DataFrame) -> TitleResolver:
        """Build a TitleResolver directly from a cleaned catalog DataFrame."""
        entries: list[TitleEntry] = []
        n_rows = len(df)
        titles_col = df["title"].tolist()
        disp_col = df["display_title"].tolist() if "display_title" in df.columns else titles_col
        years_col = df["year"].tolist() if "year" in df.columns else [None] * n_rows
        genres_col = df["genres"].tolist() if "genres" in df.columns else [[] for _ in range(n_rows)]
        votes_col = df["n_ratings"].tolist() if "n_ratings" in df.columns else [0] * n_rows
        for idx, (mid, title, disp, y_val, g_val, v_val) in enumerate(
            zip(
                df["movie_id"].tolist(),
                titles_col,
                disp_col,
                years_col,
                genres_col,
                votes_col,
                strict=True,
            )
        ):
            year_int = int(y_val) if y_val is not None and not pd.isna(y_val) else None
            entries.append(
                TitleEntry(
                    row=idx,
                    movie_id=str(mid),
                    title=str(title),
                    display_title=str(disp),
                    year=year_int,
                    genres=_coerce_str_list(g_val),
                    n_ratings=_safe_int_votes(v_val),
                )
            )
        return cls(entries)

    def get_entry(self, row: int) -> TitleEntry:
        """Return indexed TitleEntry for a catalog row index."""
        return self.entries[row]

    def _pick_or_raise_ambiguous(self, query: str, rows: list[int]) -> int:
        if len(rows) == 1:
            return rows[0]
        ordered = sorted(rows, key=lambda r: self.entries[r].n_ratings, reverse=True)
        options = [self.entries[r].display_title for r in ordered[:8]]
        raise AmbiguousTitle(query, options)

    def _suggest_titles(self, query: str, limit: int = 3) -> list[str]:
        if not self.norm_choices or limit <= 0:
            return []
        m = _TITLE_YEAR_RE.match(query.strip())
        base_query = m.group("title") if m else query
        norm_q = normalize_title(base_query)
        if not norm_q:
            return []
        matches = process.extract(
            norm_q,
            self.norm_choices,
            scorer=fuzz.WRatio,
            limit=limit * 4,
            score_cutoff=50.0,
        )
        # Prioritize popular matches among high fuzzy scores, deduplicated by display_title
        ranked = sorted(
            matches,
            key=lambda item: (round(item[1], 1), self.entries[item[2]].n_ratings),
            reverse=True,
        )
        suggestions: list[str] = []
        seen: set[str] = set()
        for _choice, _score, row_idx in ranked:
            disp = self.entries[row_idx].display_title
            if disp not in seen:
                seen.add(disp)
                suggestions.append(disp)
            if len(suggestions) >= limit:
                break
        return suggestions

    def resolve_one(self, query: str) -> int:
        """Resolve a movie_id, 'Title (Year)', or title to a catalog row index."""
        q = query.strip()
        if not q:
            raise TitleNotFound(query, [])

        q_lower = q.lower()
        if q_lower in self.id_to_row:
            return self.id_to_row[q_lower]

        if q_lower in self.display_to_rows:
            return self._pick_or_raise_ambiguous(query, self.display_to_rows[q_lower])

        ym = _TITLE_YEAR_RE.match(q)
        if ym:
            target_year = int(ym.group("year"))
            norm_part = normalize_title(ym.group("title"))
            cand_rows = [
                r for r in self.norm_title_to_rows.get(norm_part, [])
                if self.entries[r].year == target_year
            ]
            if cand_rows:
                return self._pick_or_raise_ambiguous(query, cand_rows)

        if q_lower in self.exact_title_to_rows:
            return self._pick_or_raise_ambiguous(query, self.exact_title_to_rows[q_lower])

        norm_q = normalize_title(q)
        if norm_q in self.norm_title_to_rows:
            return self._pick_or_raise_ambiguous(query, self.norm_title_to_rows[norm_q])

        raise TitleNotFound(query, suggestions=self._suggest_titles(query, limit=3))

    def resolve_many(self, queries: list[str]) -> list[int]:
        """Resolve a sequence of movie queries into unique row indices."""
        resolved: list[int] = []
        seen: set[int] = set()
        for q in queries:
            row = self.resolve_one(q)
            if row not in seen:
                seen.add(row)
                resolved.append(row)
        return resolved

    def resolve_scored(
        self,
        queries: list[str],
        scores: list[float] | None = None,
    ) -> tuple[list[int], list[float] | None]:
        """Resolve queries alongside optional aligned scores, averaging scores on duplicate movies."""
        if scores is None:
            return self.resolve_many(queries), None
        if len(scores) != len(queries):
            raise ValueError(
                f"scores length ({len(scores)}) must match liked_movies length ({len(queries)})."
            )
        if not queries:
            return [], []

        ordered_rows: list[int] = []
        score_buckets: dict[int, list[float]] = {}
        for q, sc in zip(queries, scores, strict=True):
            row = self.resolve_one(q)
            if row not in score_buckets:
                ordered_rows.append(row)
                score_buckets[row] = []
            score_buckets[row].append(float(sc))

        merged_scores = [float(sum(score_buckets[r]) / len(score_buckets[r])) for r in ordered_rows]
        return ordered_rows, merged_scores

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search catalog titles for autocomplete / GET /search?q=."""
        q = query.strip()
        if not q or limit <= 0:
            return []

        q_lower = q.lower()
        norm_q = normalize_title(q, strip_article=False)
        hits: list[tuple[float, int]] = []
        seen_rows: set[int] = set()

        # Exact normalized / ID matches first
        if q_lower in self.id_to_row:
            r = self.id_to_row[q_lower]
            hits.append((110.0, r))
            seen_rows.add(r)

        # Fast substring pass over pre-lowercased display titles
        for row_idx, disp_l in enumerate(self.display_lower):
            if q_lower in disp_l and row_idx not in seen_rows:
                prefix_bonus = 100.0 if disp_l.startswith(q_lower) else 85.0
                hits.append((prefix_bonus, row_idx))
                seen_rows.add(row_idx)

        if len(hits) < limit and norm_q:
            fuzzy_hits = process.extract(
                norm_q,
                self.norm_choices,
                scorer=fuzz.WRatio,
                limit=limit * 2,
                score_cutoff=55.0,
            )
            for _m, score, r in fuzzy_hits:
                if r not in seen_rows:
                    hits.append((float(score), r))
                    seen_rows.add(r)

        top_hits = (
            heapq.nlargest(limit, hits, key=lambda x: (round(x[0], 1), self.entries[x[1]].n_ratings))
            if len(hits) > limit
            else sorted(
                hits,
                key=lambda x: (round(x[0], 1), self.entries[x[1]].n_ratings),
                reverse=True,
            )
        )
        out: list[dict[str, Any]] = []
        for score, r in top_hits:
            e = self.entries[r]
            out.append(
                {
                    "movie_id": e.movie_id,
                    "title": e.title,
                    "display_title": e.display_title,
                    "year": e.year,
                    "genres": e.genres,
                    "n_ratings": e.n_ratings,
                    "match_score": round(score, 2),
                }
            )
        return out
