"""FastAPI serving layer and interactive playground for Entertainment Engine."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from entertainment_engine import __version__
from entertainment_engine.config import Settings, load_config
from entertainment_engine.exceptions import AmbiguousTitle, InsufficientCandidates, TitleNotFound
from entertainment_engine.recommend.service import RecommenderService


class RecommendRequest(BaseModel):
    """Request body for POST /recommend."""

    liked_movies: list[str] = Field(
        default_factory=list,
        description="Titles or IMDb IDs liked by the user",
    )
    scores: list[float] | None = Field(
        default=None,
        description="Optional 1-10 ratings aligned with liked_movies",
    )
    disliked_movies: list[str] = Field(
        default_factory=list,
        description="Optional disliked titles or IMDb IDs",
    )
    n: int = Field(default=10, ge=10, le=100, description="Number of recommendations (10-100)")
    audience: str = Field(default="all", description="Audience filter: all | 15-25 | family")
    year_min: int | None = Field(default=None, description="Optional minimum release year")
    year_max: int | None = Field(default=None, description="Optional maximum release year")


class RecommendationItem(BaseModel):
    """Single recommended movie with explainability metadata."""

    movie_id: str
    title: str
    display_title: str
    year: int | None
    genres: list[str]
    directors: list[str]
    avg_rating: float | None
    n_ratings: int
    audience_bucket: str
    similarity: float
    score: float
    source: str
    closest_liked: str | None
    reasons: list[str]


class RecommendResponse(BaseModel):
    """Response payload for /recommend."""

    count: int
    recommendations: list[RecommendationItem]


_PLAYGROUND_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Entertainment Engine — Movie Recommender</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f8fafc;
      --accent: #38bdf8; --accent2: #818cf8; --border: #334155; --danger: #f87171;
      --ok: #34d399;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    .wrap { max-width: 980px; margin: 0 auto; padding: 28px 18px 60px; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 22px; }
    h1 { margin: 0; font-size: 1.65rem; background: linear-gradient(90deg, var(--accent), var(--accent2)); -webkit-background-clip: text; color: transparent; }
    .nav a { color: var(--accent); text-decoration: none; margin-left: 14px; font-size: 0.92rem; }
    .nav a:hover { text-decoration: underline; }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px; }
    .banner { padding: 12px 14px; border-radius: 10px; margin-bottom: 16px; font-size: 0.92rem; border: 1px solid var(--border); }
    .banner.warn { background: rgba(248,113,113,0.12); border-color: var(--danger); color: #fecaca; }
    .banner.ok { background: rgba(52,211,153,0.10); border-color: rgba(52,211,153,0.35); color: #a7f3d0; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }
    input, select {
      width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: #0b1220; color: var(--text); font-size: 0.95rem;
    }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-top: 12px; }
    .search-box { position: relative; }
    .dropdown {
      position: absolute; z-index: 20; top: 100%; left: 0; right: 0; background: #0b1220;
      border: 1px solid var(--border); border-radius: 8px; margin-top: 4px; max-height: 260px; overflow-y: auto; display: none;
    }
    .dropdown button {
      width: 100%; text-align: left; background: none; border: none; color: var(--text);
      padding: 9px 12px; cursor: pointer; font-size: 0.9rem; border-bottom: 1px solid #1e293b;
    }
    .dropdown button:hover { background: #1e293b; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; min-height: 28px; }
    .chip {
      display: inline-flex; align-items: center; gap: 8px; padding: 5px 10px;
      border-radius: 999px; background: #0b1220; border: 1px solid var(--accent); font-size: 0.86rem;
    }
    .chip button { background: none; border: none; color: var(--muted); cursor: pointer; font-size: 1rem; padding: 0; }
    .actions { display: flex; gap: 10px; margin-top: 16px; align-items: center; flex-wrap: wrap; }
    .btn {
      background: linear-gradient(90deg, var(--accent), var(--accent2)); color: #0f172a;
      font-weight: 600; border: none; border-radius: 8px; padding: 10px 18px; cursor: pointer; font-size: 0.95rem;
    }
    .btn.secondary { background: #0b1220; color: var(--text); border: 1px solid var(--border); }
    .results { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 14px; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 15px;
      display: flex; flex-direction: column; gap: 8px;
    }
    .card h3 { margin: 0; font-size: 1.04rem; }
    .meta { font-size: 0.83rem; color: var(--muted); }
    .badges { display: flex; flex-wrap: wrap; gap: 6px; }
    .badge { font-size: 0.75rem; padding: 2px 8px; border-radius: 999px; background: #0b1220; border: 1px solid var(--border); color: var(--accent); }
    .reasons { margin: 4px 0 0; padding-left: 18px; font-size: 0.85rem; color: #cbd5e1; }
    code { background: #0b1220; padding: 2px 6px; border-radius: 5px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Entertainment Engine</h1>
        <div class="meta" id="subtitle">Checking catalog status...</div>
      </div>
      <nav class="nav">
        <a href="/docs">Swagger Docs</a>
        <a href="/health">Health JSON</a>
      </nav>
    </header>

    <div id="statusBanner" class="banner" style="display:none;"></div>

    <div class="panel">
      <label for="searchInput">Search and add movies you like (leave empty for top popular picks)</label>
      <div class="search-box">
        <input id="searchInput" type="text" placeholder="Type a movie title, e.g. The Matrix, Inception, Toy Story..." autocomplete="off" />
        <div id="dropdown" class="dropdown"></div>
      </div>
      <div id="chips" class="chips"></div>

      <div class="grid">
        <div>
          <label for="audience">Audience</label>
          <select id="audience">
            <option value="all">All audiences</option>
            <option value="15-25">Teen &amp; Young Adult (15-25)</option>
            <option value="family">Family</option>
          </select>
        </div>
        <div>
          <label for="yearMin">Year Min</label>
          <input id="yearMin" type="number" placeholder="e.g. 1990" />
        </div>
        <div>
          <label for="yearMax">Year Max</label>
          <input id="yearMax" type="number" placeholder="e.g. 2025" />
        </div>
        <div>
          <label for="countN">Count (10-100)</label>
          <input id="countN" type="number" min="10" max="100" value="10" />
        </div>
      </div>

      <div class="actions">
        <button id="goBtn" class="btn" type="button">Get Recommendations</button>
        <button id="clearBtn" class="btn secondary" type="button">Clear Movies</button>
        <span id="msg" class="meta"></span>
      </div>
    </div>

    <div id="results" class="results"></div>
  </div>

  <script>
    const liked = [];
    const searchInput = document.getElementById("searchInput");
    const dropdown = document.getElementById("dropdown");
    const chips = document.getElementById("chips");
    const results = document.getElementById("results");
    const msg = document.getElementById("msg");
    const banner = document.getElementById("statusBanner");
    const subtitle = document.getElementById("subtitle");
    let timer = null;

    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, (c) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[c]));
    }

    function renderChips() {
      chips.innerHTML = "";
      liked.forEach((title, idx) => {
        const span = document.createElement("span");
        span.className = "chip";
        span.textContent = title + " ";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = "×";
        btn.onclick = () => { liked.splice(idx, 1); renderChips(); };
        span.appendChild(btn);
        chips.appendChild(span);
      });
    }

    function addMovie(title) {
      if (title && !liked.includes(title)) {
        liked.push(title);
        renderChips();
      }
      searchInput.value = "";
      dropdown.style.display = "none";
    }

    async function loadHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        if (res.ok && data.status === "ok") {
          subtitle.textContent = `${data.catalog_size.toLocaleString()} movies indexed (${data.feature_dims} dims${data.cf_enabled ? ", Hybrid CF enabled" : ""})`;
        } else {
          subtitle.textContent = "Artifacts not built yet";
          banner.className = "banner warn";
          banner.style.display = "block";
          banner.innerHTML = `<strong>Setup required:</strong> ${data.detail || "Index artifacts missing."} Run <code>entertainment-engine quickstart</code> and refresh.`;
        }
      } catch (e) {
        subtitle.textContent = "Unable to reach /health";
      }
    }

    searchInput.addEventListener("input", () => {
      clearTimeout(timer);
      const q = searchInput.value.trim();
      if (!q) { dropdown.style.display = "none"; return; }
      timer = setTimeout(async () => {
        const res = await fetch(`/search?q=${encodeURIComponent(q)}&limit=8`);
        if (!res.ok) return;
        const data = await res.json();
        dropdown.innerHTML = "";
        if (!data.results.length) { dropdown.style.display = "none"; return; }
        data.results.forEach((item) => {
          const b = document.createElement("button");
          b.type = "button";
          b.textContent = `${item.display_title} — ${(item.genres || []).slice(0, 3).join(", ")}`;
          b.onclick = () => addMovie(item.display_title);
          dropdown.appendChild(b);
        });
        dropdown.style.display = "block";
      }, 180);
    });

    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && searchInput.value.trim()) {
        e.preventDefault();
        addMovie(searchInput.value.trim());
      }
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".search-box")) dropdown.style.display = "none";
    });

    document.getElementById("clearBtn").onclick = () => {
      liked.length = 0;
      renderChips();
      results.innerHTML = "";
      msg.textContent = "";
    };

    document.getElementById("goBtn").onclick = async () => {
      msg.textContent = "Loading recommendations...";
      results.innerHTML = "";
      const payload = {
        liked_movies: [...liked],
        n: Math.min(100, Math.max(10, parseInt(document.getElementById("countN").value || "10", 10))),
        audience: document.getElementById("audience").value,
        year_min: document.getElementById("yearMin").value ? parseInt(document.getElementById("yearMin").value, 10) : null,
        year_max: document.getElementById("yearMax").value ? parseInt(document.getElementById("yearMax").value, 10) : null,
      };
      const res = await fetch("/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        const d = data.detail;
        if (d && d.suggestions && d.suggestions.length) {
          msg.textContent = `${d.message} Try: ${d.suggestions.join(", ")}`;
        } else if (d && d.candidates && d.candidates.length) {
          msg.textContent = `${d.message}`;
        } else {
          msg.textContent = typeof d === "string" ? d : (d && d.message) || "Request failed";
        }
        return;
      }
      msg.textContent = `Showing ${data.count} recommendations.`;
      data.recommendations.forEach((rec, i) => {
        const card = document.createElement("div");
        card.className = "card";
        const rating = rec.avg_rating != null ? `${rec.avg_rating.toFixed(1)}/10` : "Unrated";
        const reasons = (rec.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
        card.innerHTML = `
          <h3>#${i + 1} ${esc(rec.display_title)}</h3>
          <div class="meta">Rating: ${rating} (${rec.n_ratings.toLocaleString()} votes)</div>
          <div class="badges">
            ${(rec.genres || []).slice(0, 3).map((g) => `<span class="badge">${esc(g)}</span>`).join("")}
            <span class="badge">score ${rec.score.toFixed(2)}</span>
            <span class="badge">${esc(rec.source)}</span>
          </div>
          <ul class="reasons">${reasons}</ul>
        `;
        results.appendChild(card);
      });
    };

    loadHealth();
  </script>
</body>
</html>
"""


def _execute_recommend(
    svc: RecommenderService,
    *,
    liked_movies: list[str],
    scores: list[float] | None,
    disliked_movies: list[str],
    n: int,
    audience: str,
    year_min: int | None,
    year_max: int | None,
) -> RecommendResponse:
    """Shared recommendation handler mapping domain errors to HTTP status codes."""
    try:
        records = svc.recommend_records(
            liked_movies=liked_movies,
            scores=scores,
            disliked_movies=disliked_movies,
            n=n,
            audience=audience,
            year_min=year_min,
            year_max=year_max,
        )
    except TitleNotFound as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "title_not_found",
                "message": str(exc),
                "suggestions": exc.suggestions,
            },
        ) from exc
    except AmbiguousTitle as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "ambiguous_title",
                "message": str(exc),
                "candidates": exc.candidates,
            },
        ) from exc
    except (ValueError, InsufficientCandidates) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    items = [RecommendationItem(**row) for row in records]
    return RecommendResponse(count=len(items), recommendations=items)


def create_app(
    artifacts_dir: Path | None = None,
    config_path: Path | None = None,
    service: RecommenderService | None = None,
) -> FastAPI:
    """Create and configure a FastAPI app instance with startup artifact loading."""

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app_inst.state.service = service
            app_inst.state.startup_error = None
        else:
            try:
                settings: Settings = load_config(config_path)
                a_dir = artifacts_dir or settings.retrieval.artifacts_dir
                app_inst.state.service = RecommenderService.from_artifacts(a_dir, settings=settings)
                app_inst.state.startup_error = None
            except FileNotFoundError as exc:
                app_inst.state.service = None
                app_inst.state.startup_error = str(exc)
        yield

    app_inst = FastAPI(
        title="Entertainment Engine API",
        version=__version__,
        description="Scalable content-based and hybrid movie recommendation service.",
        lifespan=lifespan,
    )
    if service is not None:
        app_inst.state.service = service
        app_inst.state.startup_error = None

    def _get_service(request: Request) -> RecommenderService:
        svc: RecommenderService | None = getattr(request.app.state, "service", None)
        if svc is None:
            detail = getattr(request.app.state, "startup_error", None) or (
                "Recommender service is not initialized. "
                "Run 'entertainment-engine quickstart' to build data and index artifacts."
            )
            raise HTTPException(status_code=503, detail=detail)
        return svc

    @app_inst.get("/", response_class=HTMLResponse, include_in_schema=False)
    def playground() -> HTMLResponse:
        return HTMLResponse(content=_PLAYGROUND_HTML)

    @app_inst.get("/health")
    def health(request: Request) -> JSONResponse:
        svc: RecommenderService | None = getattr(request.app.state, "service", None)
        if svc is None:
            detail = getattr(request.app.state, "startup_error", None) or (
                "Recommender service is not initialized."
            )
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "version": __version__, "detail": detail},
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "version": __version__,
                "catalog_size": len(svc.catalog),
                "feature_dims": int(svc.matrix.shape[1]),
                "cf_enabled": svc.item_user_cf is not None,
            },
        )

    @app_inst.get("/search")
    def search(
        request: Request,
        q: str = Query(..., min_length=1, description="Title search query"),
        limit: int = Query(10, ge=1, le=50),
    ) -> dict[str, Any]:
        svc = _get_service(request)
        results = svc.search(q, limit=limit)
        return {"query": q, "count": len(results), "results": results}

    @app_inst.get("/recommend", response_model=RecommendResponse)
    def recommend_get(
        request: Request,
        movies: Annotated[
            list[str] | None,
            Query(description="Liked movie titles or IMDb IDs"),
        ] = None,
        scores: Annotated[
            list[float] | None,
            Query(description="Optional 1-10 ratings"),
        ] = None,
        disliked: Annotated[
            list[str] | None,
            Query(description="Optional disliked titles or IDs"),
        ] = None,
        n: int = Query(default=10, ge=10, le=100, description="Number of recommendations (10-100)"),
        audience: str = Query(default="all", description="Audience filter: all | 15-25 | family"),
        year_min: int | None = Query(default=None, description="Optional minimum release year"),
        year_max: int | None = Query(default=None, description="Optional maximum release year"),
    ) -> RecommendResponse:
        svc = _get_service(request)
        return _execute_recommend(
            svc,
            liked_movies=movies or [],
            scores=scores,
            disliked_movies=disliked or [],
            n=n,
            audience=audience,
            year_min=year_min,
            year_max=year_max,
        )

    @app_inst.post("/recommend", response_model=RecommendResponse)
    def recommend_post(request: Request, body: RecommendRequest) -> RecommendResponse:
        svc = _get_service(request)
        return _execute_recommend(
            svc,
            liked_movies=body.liked_movies,
            scores=body.scores,
            disliked_movies=body.disliked_movies,
            n=body.n,
            audience=body.audience,
            year_min=body.year_min,
            year_max=body.year_max,
        )

    return app_inst


app = create_app()
