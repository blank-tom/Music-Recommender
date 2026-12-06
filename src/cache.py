"""
Disk cache for a cleaned/merged catalog, keyed by a fingerprint of the source
file(s) and the loading parameters that affect the result. Parsing and
cleaning a multi-million-row CSV (or a fuzzy merge over one) is the dominant
cost in this pipeline -- refitting StandardScaler/OneHotEncoder afterwards is
comparatively cheap, so only the catalog DataFrame is cached, not the fitted
FeaturePipeline.

Correctness depends only on the fingerprint, never on trusting a stale file:
the fingerprint includes each source file's resolved path, size and mtime,
the loading parameters passed in, and the current GENRES/AUDIO_FEATURES from
config.py, so editing config.py or swapping the source file produces a
different fingerprint and a rebuild, not a silently stale cache hit.
"""
import hashlib
import logging
import os
import pickle
from pathlib import Path
from typing import Callable, Iterable, Optional

import pandas as pd

from src.config import (
    AUDIO_FEATURES,
    CACHE_MAX_TOTAL_SIZE_MB,
    GENRE_ALIASES,
    GENRES,
    PROCESSED_DATA_DIR,
)

logger = logging.getLogger(__name__)

# Bump this if the pickled cache format itself ever changes shape, so old
# cache files are treated as a miss instead of being loaded incorrectly.
CACHE_FORMAT_VERSION = 1

# Overrides PROCESSED_DATA_DIR when set (e.g. so tests, or a container with a
# read-only project directory, don't write into the real data/processed/).
# Resolved at call time, not import time, so setting it late (or per-test)
# still works.
CACHE_DIR_ENV_VAR = "MUSIC_RECOMMENDER_CACHE_DIR"


def _resolve_cache_dir(cache_dir: Optional[Path]) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    override = os.environ.get(CACHE_DIR_ENV_VAR)
    return Path(override) if override else PROCESSED_DATA_DIR


def _fingerprint(paths: Iterable[str], params: dict) -> str:
    parts = [f"cache_format={CACHE_FORMAT_VERSION}"]
    for p in paths:
        path = Path(p)
        try:
            stat = path.stat()
        except FileNotFoundError:
            # Match DataLoader's own message so a missing file reads the same
            # whether or not caching is involved.
            raise FileNotFoundError(
                f"Catalog file not found: {path}. "
                "Add your dataset there or pass a different path."
            ) from None
        parts.append(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}")
    parts.append(f"genres={GENRES}")
    parts.append(f"genre_aliases={sorted(GENRE_ALIASES.items())}")
    parts.append(f"audio_features={AUDIO_FEATURES}")
    parts.append(f"params={sorted(params.items())}")
    return hashlib.sha256("||".join(parts).encode()).hexdigest()[:16]


def cache_path(paths: Iterable[str], params: dict, cache_dir: Optional[Path] = None) -> Path:
    """The file a given (source files, params) combination would be cached at."""
    return _resolve_cache_dir(cache_dir) / f"catalog_{_fingerprint(paths, params)}.pkl"


def list_cache_files(cache_dir: Optional[Path] = None) -> list:
    """
    Every cache file currently on disk (both catalog_*.pkl and genre_midpoint_*.pkl),
    sorted by name. Empty if none exist.
    """
    resolved = _resolve_cache_dir(cache_dir)
    if not resolved.is_dir():
        return []
    return sorted(list(resolved.glob("catalog_*.pkl")) + list(resolved.glob("genre_midpoint_*.pkl")))


def clear_cache(cache_dir: Optional[Path] = None) -> int:
    """
    Delete every cache file (catalog_*.pkl and genre_midpoint_*.pkl). Returns the
    number actually removed.

    This is the manual, all-at-once counterpart to the automatic eviction in
    _evict_if_over_budget (see config.CACHE_MAX_TOTAL_SIZE_MB): eviction only
    trims the oldest files down to a size budget after each write, so some
    cache files always remain unless cleared by hand (or the budget is 0,
    which disables eviction and lets everything accumulate). A file that
    can't be deleted (permissions, or removed by something else between
    listing and deleting) is logged and skipped, not raised, so one bad file
    doesn't stop the rest from clearing.
    """
    removed = 0
    for path in list_cache_files(cache_dir):
        try:
            path.unlink()
            removed += 1
        except OSError as exc:
            logger.warning("Could not delete cache file %s (%s).", path.name, exc)
    return removed


def _evict_if_over_budget(cache_dir: Path, just_written: Path) -> None:
    """
    If the cache directory's total size (catalog_*.pkl + genre_midpoint_*.pkl
    together) exceeds config.CACHE_MAX_TOTAL_SIZE_MB, delete the oldest files
    (by modified time, oldest first, across both kinds) until it's back under
    budget. `just_written` is never evicted by this call -- see its own
    docstring note in config.py. A file that disappears or can't be stat'd
    between listing and deleting (another process cleared it, a permissions
    change, etc.) is skipped rather than raised; eviction is best-effort
    housekeeping, not a correctness requirement.
    """
    budget_bytes = CACHE_MAX_TOTAL_SIZE_MB * 1024 * 1024
    if budget_bytes <= 0:
        return

    entries = []
    total = 0
    for path in list_cache_files(cache_dir):
        try:
            stat = path.stat()
        except OSError:
            continue
        total += stat.st_size
        if path != just_written:
            entries.append((path, stat.st_size, stat.st_mtime))

    if total <= budget_bytes:
        return

    entries.sort(key=lambda entry: entry[2])  # oldest mtime first
    removed = 0
    for path, size, _ in entries:
        if total <= budget_bytes:
            break
        try:
            path.unlink()
            total -= size
            removed += 1
        except OSError as exc:
            logger.warning("Could not evict cache file %s (%s).", path.name, exc)

    if removed:
        logger.info(
            "Cache eviction: removed %d old file(s) to stay under the %d MB budget.",
            removed,
            CACHE_MAX_TOTAL_SIZE_MB,
        )


def calibration_path(paths: Iterable[str], params: dict, cache_dir: Optional[Path] = None) -> Path:
    """
    Sibling file to cache_path() storing a genre-midpoint calibration result (see
    evaluation.calibrate_genre_midpoint) for the same catalog. `params` should be
    the catalog-loading params merged with the calibration hyperparameters (so
    changing either invalidates this independently of the catalog cache itself).
    """
    return _resolve_cache_dir(cache_dir) / f"genre_midpoint_{_fingerprint(paths, params)}.pkl"


def load_or_calibrate_genre_midpoint(
    paths: Iterable[str],
    params: dict,
    calibrate_fn: Callable[[], dict],
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
    force_rebuild: bool = False,
) -> dict:
    """
    Return a genre-midpoint calibration result dict, using a disk cache when
    possible -- same hit/miss/atomic-write logic as load_or_build, kept separate
    so a change to calibration alone doesn't invalidate the (much more expensive)
    catalog cache, and vice versa. See calibration_path for what `params` should
    contain.
    """
    resolved_cache_dir = _resolve_cache_dir(cache_dir)
    path = calibration_path(paths, params, resolved_cache_dir)

    if use_cache and not force_rebuild and path.is_file():
        try:
            with open(path, "rb") as f:
                cached = pickle.load(f)
            if not isinstance(cached, dict) or "genre_midpoint_weight" not in cached:
                raise TypeError("expected a calibration result dict")
            logger.info("Loaded cached genre midpoint calibration from %s", path.name)
            return cached
        except Exception as exc:  # corrupt/incompatible cache file: recalibrate, don't crash
            logger.warning(
                "Calibration cache file %s could not be read (%s); recalibrating.", path.name, exc
            )

    result = calibrate_fn()

    if use_cache:
        try:
            resolved_cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".pkl.tmp")
            with open(tmp_path, "wb") as f:
                pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_path.replace(path)  # atomic on the same filesystem
            logger.info("Cached genre midpoint calibration to %s", path.name)
            try:
                _evict_if_over_budget(resolved_cache_dir, path)
            except Exception as exc:  # eviction is housekeeping; must never undo a good write
                logger.warning("Cache eviction failed (%s); continuing.", exc)
        except OSError as exc:
            logger.warning(
                "Could not write calibration cache file %s (%s); continuing without caching.",
                path.name,
                exc,
            )

    return result


def load_or_build(
    paths: Iterable[str],
    params: dict,
    build_fn: Callable[[], pd.DataFrame],
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """
    Return a cleaned catalog DataFrame, using a disk cache when possible.

    If use_cache and a cache file matching the exact fingerprint of `paths`
    (path/size/mtime) plus `params` and the current GENRES/AUDIO_FEATURES
    exists, it's loaded directly. Otherwise `build_fn()` (the normal
    DataLoader path) runs, and the result is written to that cache file for
    next time (best-effort: a write failure is logged, not raised).

    cache_dir defaults to PROCESSED_DATA_DIR, or the MUSIC_RECOMMENDER_CACHE_DIR
    environment variable if set (see CACHE_DIR_ENV_VAR) -- used by tests so a
    throwaway source CSV's cache doesn't get written into the real project's
    data/processed/ directory.

    force_rebuild=True skips the read attempt (always calls build_fn()) but
    still writes the fresh result, refreshing a cache the person doesn't trust.
    use_cache=False disables both reading and writing entirely.
    """
    resolved_cache_dir = _resolve_cache_dir(cache_dir)
    path = cache_path(paths, params, resolved_cache_dir)

    if use_cache and not force_rebuild and path.is_file():
        try:
            with open(path, "rb") as f:
                cached = pickle.load(f)
            if not isinstance(cached, pd.DataFrame):
                raise TypeError(f"expected a DataFrame, got {type(cached).__name__}")
            logger.info("Loaded cached catalog (%d rows) from %s", len(cached), path.name)
            return cached
        except Exception as exc:  # corrupt/incompatible cache file: rebuild, don't crash
            logger.warning("Cache file %s could not be read (%s); rebuilding.", path.name, exc)

    df = build_fn()

    if use_cache:
        try:
            resolved_cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".pkl.tmp")
            with open(tmp_path, "wb") as f:
                pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_path.replace(path)  # atomic on the same filesystem
            logger.info("Cached cleaned catalog (%d rows) to %s", len(df), path.name)
            try:
                _evict_if_over_budget(resolved_cache_dir, path)
            except Exception as exc:  # eviction is housekeeping; must never undo a good write
                logger.warning("Cache eviction failed (%s); continuing.", exc)
        except OSError as exc:
            logger.warning("Could not write cache file %s (%s); continuing without caching.", path.name, exc)

    return df
