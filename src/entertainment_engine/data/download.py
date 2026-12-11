"""Resilient, resumable, checksum-verified dataset downloader."""

from __future__ import annotations

import hashlib
import logging
import os
import time
import zipfile
from pathlib import Path

import httpx
from tqdm import tqdm

from entertainment_engine.config import DataConfig
from entertainment_engine.exceptions import DownloadError

logger = logging.getLogger(__name__)

CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MiB


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checksum_manifest(manifest_path: Path) -> dict[str, str]:
    """Read `<sha256>  <filename>` manifest if it exists."""
    if not manifest_path.exists():
        return {}
    mapping: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            mapping[parts[1].strip()] = parts[0].strip()
    return mapping


def _save_checksum_manifest(manifest_path: Path, mapping: dict[str, str]) -> None:
    """Persist `<sha256>  <filename>` manifest cleanly sorted."""
    lines = [f"{sha}  {name}" for name, sha in sorted(mapping.items())]
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def download_file(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    timeout: float = 60.0,
    max_retries: int = 3,
) -> Path:
    """Download a file with HTTP Range resume, progress reporting, and SHA-256 verification.

    Args:
        url: Remote HTTP/HTTPS URL.
        dest: Destination file path.
        expected_sha256: Optional expected SHA-256 hex digest.
        timeout: Request/read timeout in seconds.
        max_retries: Number of retry attempts for transient network errors.

    Returns:
        The verified destination Path.

    Raises:
        DownloadError: If download fails or checksum verification does not match.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = dest.parent / "checksums.sha256"
    manifest = _load_checksum_manifest(manifest_path)

    if dest.exists():
        actual = compute_sha256(dest)
        recorded = expected_sha256 or manifest.get(dest.name)
        if recorded is not None:
            if actual.lower() == recorded.lower():
                logger.info("Using verified cached file %s (sha256=%s...)", dest.name, actual[:12])
                return dest
            logger.warning(
                "Cached file %s failed checksum (got %s, expected %s); re-downloading.",
                dest.name,
                actual[:12],
                recorded[:12],
            )
            dest.unlink()
        else:
            manifest[dest.name] = actual
            _save_checksum_manifest(manifest_path, manifest)
            logger.info("Using existing file %s (recorded sha256=%s...)", dest.name, actual[:12])
            return dest

    part_path = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None
    range_reset_used = False

    attempt = 1
    while attempt <= max_retries:
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}

        try:
            with httpx.Client(follow_redirects=True, timeout=timeout) as client, client.stream(
                "GET", url, headers=headers
            ) as resp:
                if resp.status_code == 416 and existing_bytes > 0 and not range_reset_used:
                    # Range not satisfiable usually means part file is already complete or stale
                    part_path.unlink(missing_ok=True)
                    range_reset_used = True
                    continue

                if resp.status_code not in (200, 206):
                    raise DownloadError(
                        f"HTTP {resp.status_code} while downloading {url} -> {dest}"
                    )

                is_resumed = resp.status_code == 206 and existing_bytes > 0
                mode = "ab" if is_resumed else "wb"
                if not is_resumed:
                    existing_bytes = 0

                content_len = resp.headers.get("Content-Length")
                total_size = (
                    existing_bytes + int(content_len) if content_len and content_len.isdigit() else None
                )

                with part_path.open(mode) as f, tqdm(
                    total=total_size,
                    initial=existing_bytes,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                ) as pbar:
                    for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE_BYTES):
                        f.write(chunk)
                        pbar.update(len(chunk))

            actual = compute_sha256(part_path)
            if expected_sha256 and actual.lower() != expected_sha256.lower():
                part_path.unlink(missing_ok=True)
                raise DownloadError(
                    f"Checksum mismatch for {dest.name}: got {actual}, expected {expected_sha256}"
                )

            part_path.replace(dest)
            manifest[dest.name] = actual
            _save_checksum_manifest(manifest_path, manifest)
            logger.info("Downloaded and verified %s (sha256=%s...)", dest.name, actual[:12])
            return dest

        except DownloadError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            last_err = exc
            logger.warning(
                "Download attempt %d/%d failed for %s: %s", attempt, max_retries, url, exc
            )
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
            attempt += 1

    raise DownloadError(
        f"Failed to download {url} after {max_retries} attempts. Last error: {last_err}"
    )


def download_imdb(config: DataConfig) -> dict[str, Path]:
    """Download all configured IMDb non-commercial TSV.GZ datasets."""
    paths: dict[str, Path] = {}
    for filename in config.imdb_files:
        url = f"{config.imdb_base_url.rstrip('/')}/{filename}"
        dest = config.raw_dir / "imdb" / filename
        paths[filename] = download_file(url, dest)
    return paths


def download_tmdb(config: DataConfig) -> Path:
    """Resolve local TMDB CSV dump or download the configured TMDB dataset."""
    if config.tmdb_local_path is not None:
        local_path = Path(config.tmdb_local_path)
        if not local_path.exists():
            raise DownloadError(
                f"Configured tmdb_local_path does not exist: {local_path}. "
                "Either provide a valid CSV path or set tmdb_local_path: null."
            )
        return local_path

    dest = config.raw_dir / "tmdb" / "TMDB_movie_dataset_v11.csv"
    return download_file(
        config.tmdb_dataset_url,
        dest,
        expected_sha256=config.tmdb_dataset_sha256,
    )


def download_movielens(config: DataConfig, variant: str | None = None) -> Path:
    """Download and extract MovieLens ('small' or '25m') into movielens_dir."""
    chosen = variant or config.movielens_variant
    if chosen not in config.movielens_urls:
        raise DownloadError(
            f"Unknown MovieLens variant '{chosen}'. Choose from {list(config.movielens_urls)}."
        )

    url = config.movielens_urls[chosen]
    folder_name = "ml-latest-small" if chosen == "small" else "ml-25m"
    extract_dir = config.movielens_dir / folder_name
    if (extract_dir / "ratings.csv").exists() and (extract_dir / "links.csv").exists():
        logger.info("Using existing MovieLens directory at %s", extract_dir)
        return extract_dir

    zip_path = config.movielens_dir / f"{folder_name}.zip"
    try:
        download_file(url, zip_path)
        config.movielens_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(config.movielens_dir)
        return extract_dir
    except (DownloadError, zipfile.BadZipFile) as exc:
        if chosen != "25m":
            raise DownloadError(f"Could not download MovieLens '{chosen}': {exc}") from exc
        logger.warning(
            "Primary MovieLens 25M download failed (%s); falling back to HuggingFace mirror.", exc
        )
        extract_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("links.csv", "movies.csv", "ratings.csv", "README.txt"):
            mirror_url = f"{config.movielens_hf_25m_base.rstrip('/')}/{fname}"
            download_file(mirror_url, extract_dir / fname)
        return extract_dir


def fetch_tmdb_api_metadata(
    tconsts: list[str],
    api_key: str | None = None,
    max_requests: int = 500,
    timeout: float = 15.0,
) -> dict[str, dict[str, object]]:
    """Optional TMDB API enrichment for movies missing plot overview/keywords.

    Reads `TMDB_API_KEY` from environment if `api_key` is omitted.
    Returns mapping of `tconst -> {overview, tagline, keywords, tmdb_id}`.
    """
    token = api_key or os.environ.get("TMDB_API_KEY")
    if not token or max_requests <= 0 or not tconsts:
        if not token:
            logger.info("TMDB_API_KEY not set; skipping TMDB API enrichment.")
        return {}

    enriched: dict[str, dict[str, object]] = {}
    with httpx.Client(timeout=timeout) as client:
        for tconst in tconsts[:max_requests]:
            try:
                find_resp = client.get(
                    f"https://api.themoviedb.org/3/find/{tconst}",
                    params={"api_key": token, "external_source": "imdb_id"},
                )
                if find_resp.status_code != 200:
                    continue
                results = find_resp.json().get("movie_results") or []
                if not results:
                    continue
                tmdb_id = results[0].get("id")
                if not tmdb_id:
                    continue
                try:
                    tmdb_id_int = int(tmdb_id)
                except (TypeError, ValueError):
                    continue
                detail_resp = client.get(
                    f"https://api.themoviedb.org/3/movie/{tmdb_id_int}",
                    params={"api_key": token, "append_to_response": "keywords"},
                )
                if detail_resp.status_code != 200:
                    continue
                detail = detail_resp.json()
                kw_items = (detail.get("keywords") or {}).get("keywords") or []
                keywords = [str(k["name"]).strip() for k in kw_items if k.get("name")]
                enriched[tconst] = {
                    "tmdb_id": tmdb_id_int,
                    "overview": str(detail.get("overview") or "").strip(),
                    "tagline": str(detail.get("tagline") or "").strip(),
                    "keywords": keywords,
                }
            except httpx.HTTPError as exc:
                logger.debug("TMDB API lookup failed for %s: %s", tconst, exc)
                continue
    return enriched
