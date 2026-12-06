"""
Offline sanity-check metrics for the recommender.

There is no ground-truth relevance data for either target dataset -- no
"listeners who liked X also liked Y" labels exist for the Genius lyrics
dataset or the Spotify audio-features dataset -- so genre_match_rate here is
a self-consistency check against a feature the model itself takes as input,
not precision against real feedback. Treat these as sanity checks (did the
weights do roughly what they should) rather than a claim about real-world
recommendation quality.
"""
import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances

from src.config import (
    DEFAULT_MAX_TRACKS_PER_ARTIST,
    DEFAULT_MIN_SIMILARITY_PCT,
    DEFAULT_WEIGHTS,
    EVAL_DEFAULT_N_QUERIES,
    EVAL_DEFAULT_SEED,
    EVAL_DEFAULT_TOP_K,
    EVAL_TIE_EPSILON,
    GENRE_CALIBRATION_MAX_ITERS,
    GENRE_CALIBRATION_MAX_BOUND_EXPANSIONS,
    GENRE_CALIBRATION_N_QUERIES,
    GENRE_CALIBRATION_SEED,
    GENRE_CALIBRATION_TARGET_FRACTION,
    GENRE_CALIBRATION_TOLERANCE,
    GENRE_CALIBRATION_TOP_K,
    GENRE_CALIBRATION_WEIGHT_UPPER_BOUND,
    GENRE_MIDPOINT_WEIGHT,
)
from src.models.knn_recommender import KNNMusicRecommender
from src.pipeline import fetch_recommendations

logger = logging.getLogger(__name__)


def sample_query_indices(
    catalog_df: pd.DataFrame, n: int, random_state: Optional[int] = None
) -> List[int]:
    """n distinct row positions to use as evaluation queries (all of them if fewer exist)."""
    n = min(n, len(catalog_df))
    rng = np.random.default_rng(random_state)
    return sorted(rng.choice(len(catalog_df), size=n, replace=False).tolist())


def evaluate(
    recommender: KNNMusicRecommender,
    catalog_df: pd.DataFrame,
    n_queries: int = EVAL_DEFAULT_N_QUERIES,
    top_k: int = EVAL_DEFAULT_TOP_K,
    random_state: Optional[int] = EVAL_DEFAULT_SEED,
    w_audio: float = DEFAULT_WEIGHTS["w_audio"],
    w_genre: float = DEFAULT_WEIGHTS["w_genre"],
    max_tracks_per_artist: Optional[int] = DEFAULT_MAX_TRACKS_PER_ARTIST,
    min_similarity_pct: float = DEFAULT_MIN_SIMILARITY_PCT,
    tie_epsilon: float = EVAL_TIE_EPSILON,
) -> dict:
    """
    Run n_queries random queries through the real recommend+post-process path
    (src.pipeline.fetch_recommendations -- the same one main.py uses, artist
    cap and similarity threshold included) and report:

    - genre_match_rate: average, across queries, of the fraction of a query's
      returned recommendations that share its genre. Self-consistency check
      only (see module docstring) -- 1.0 with w_genre>0, w_audio=0 is expected,
      not a bug.
    - intra_list_diversity: average pairwise cosine distance (0-2) between the
      *recommended items themselves* within a result list, averaged across
      queries with 2+ results. Near 0 across many queries means the
      recommendations are near-duplicates of each other, not just of the
      query -- the degenerate "genre-only" case this project's README
      describes for a catalog with too little audio signal.
    - catalog_coverage: fraction of the whole catalog that appears at least
      once across every result list combined (aggregate diversity: does the
      system explore the catalog, or keep recommending the same tracks).
    - tie_rate: fraction of all returned recommendations whose distance to
      the query is an exact tie (< tie_epsilon) -- a "perfect" but likely
      meaningless match caused by identical feature vectors.
    - n_queries_used / n_queries_skipped: not every sampled query necessarily
      returns results (e.g. min_similarity_pct filters everything out for a
      thinly-populated genre); skipped queries are excluded from the rates
      above and counted separately rather than silently ignored.

    Any metric is None if no query produced the data it needs (e.g. every
    query returned zero or one result).
    """
    query_indices = sample_query_indices(catalog_df, n_queries, random_state)

    genre_match_fractions = []
    diversity_scores = []
    tie_count = 0
    total_returned = 0
    recommended_keys = set()
    skipped = 0

    for idx in query_indices:
        row = catalog_df.iloc[idx]
        try:
            recs = fetch_recommendations(
                recommender,
                row["song_name"],
                top_k=top_k,
                w_audio=w_audio,
                w_genre=w_genre,
                artist=row["artist"],
                max_tracks_per_artist=max_tracks_per_artist,
                min_similarity_pct=min_similarity_pct,
            )
        except ValueError:
            skipped += 1
            continue

        if recs.empty:
            skipped += 1
            continue

        total_returned += len(recs)
        recommended_keys.update(zip(recs["Song Title"], recs["Artist"]))
        tie_count += int((recs["Cosine Distance"] < tie_epsilon).sum())
        genre_match_fractions.append(float((recs["Genres"] == row["genre"]).mean()))

        if len(recs) >= 2:
            positions = [
                recommender.resolve_track(title, artist)
                for title, artist in zip(recs["Song Title"], recs["Artist"])
            ]
            vectors = recommender.get_feature_matrix(w_audio, w_genre)[positions]
            distances = cosine_distances(vectors)
            upper = distances[np.triu_indices(len(positions), k=1)]
            diversity_scores.append(float(upper.mean()))

    n_used = len(query_indices) - skipped
    report = {
        "n_queries_requested": len(query_indices),
        "n_queries_used": n_used,
        "n_queries_skipped": skipped,
        "top_k": top_k,
        "weights": {"w_audio": w_audio, "w_genre": w_genre},
        "genre_match_rate": float(np.mean(genre_match_fractions)) if genre_match_fractions else None,
        "intra_list_diversity": float(np.mean(diversity_scores)) if diversity_scores else None,
        "catalog_coverage": (len(recommended_keys) / len(catalog_df)) if len(catalog_df) else None,
        "tie_rate": (tie_count / total_returned) if total_returned else None,
    }
    logger.info("Evaluation (w_audio=%s, w_genre=%s): %s", w_audio, w_genre, report)
    return report


def format_report(report: dict) -> str:
    """Human-readable summary of an evaluate() report, for CLI printing."""

    def pct(value):
        return "n/a" if value is None else f"{value * 100:.1f}%"

    diversity = report["intra_list_diversity"]
    diversity_str = "n/a" if diversity is None else f"{diversity:.3f}"

    return "\n".join(
        [
            f"Queries: {report['n_queries_used']} used, {report['n_queries_skipped']} skipped "
            f"(of {report['n_queries_requested']} sampled), top_k={report['top_k']}, "
            f"weights={report['weights']}",
            f"Genre match rate (self-consistency check, not precision against real feedback): "
            f"{pct(report['genre_match_rate'])}",
            f"Intra-list diversity, 0=identical / 2=opposite: {diversity_str}",
            f"Catalog coverage: {pct(report['catalog_coverage'])}",
            f"Tie rate (exact-distance duplicates): {pct(report['tie_rate'])}",
        ]
    )


def compare_weight_settings(
    recommender: KNNMusicRecommender,
    catalog_df: pd.DataFrame,
    weight_settings: List[Tuple[float, float]],
    n_queries: int = EVAL_DEFAULT_N_QUERIES,
    top_k: int = EVAL_DEFAULT_TOP_K,
    random_state: Optional[int] = EVAL_DEFAULT_SEED,
    max_tracks_per_artist: Optional[int] = DEFAULT_MAX_TRACKS_PER_ARTIST,
    min_similarity_pct: float = DEFAULT_MIN_SIMILARITY_PCT,
) -> pd.DataFrame:
    """
    Run evaluate() once per (w_audio, w_genre) pair in weight_settings and return one
    row per setting, so different weights can be compared side by side instead of one
    report at a time.

    The same random_state is reused for every setting, and sample_query_indices() is a
    pure function of (catalog_df, n_queries, random_state), so every setting is scored
    against the *same* sampled queries -- differences in the result are due to the
    weights, not to a different random sample. n_queries_used can still differ between
    rows: a query that returns results at one weight setting can be skipped at another
    (e.g. min_similarity_pct filtering everything out once w_audio dominates).
    """
    if not weight_settings:
        raise ValueError("weight_settings must have at least one (w_audio, w_genre) pair.")

    rows = []
    for w_audio, w_genre in weight_settings:
        report = evaluate(
            recommender,
            catalog_df,
            n_queries=n_queries,
            top_k=top_k,
            random_state=random_state,
            w_audio=w_audio,
            w_genre=w_genre,
            max_tracks_per_artist=max_tracks_per_artist,
            min_similarity_pct=min_similarity_pct,
        )
        rows.append(
            {
                "w_audio": w_audio,
                "w_genre": w_genre,
                "genre_match_rate": report["genre_match_rate"],
                "intra_list_diversity": report["intra_list_diversity"],
                "catalog_coverage": report["catalog_coverage"],
                "tie_rate": report["tie_rate"],
                "n_queries_used": report["n_queries_used"],
            }
        )
    return pd.DataFrame(rows)


def format_comparison(comparison: pd.DataFrame) -> str:
    """Human-readable table of a compare_weight_settings() result, for CLI printing."""

    def pct(value):
        return "n/a" if value is None or pd.isna(value) else f"{value * 100:.1f}%"

    def ratio(value):
        return "n/a" if value is None or pd.isna(value) else f"{value:.3f}"

    display = comparison.copy()
    for col in ("genre_match_rate", "catalog_coverage", "tie_rate"):
        display[col] = display[col].map(pct)
    display["intra_list_diversity"] = display["intra_list_diversity"].map(ratio)
    return display.to_string(index=False)


def calibrate_genre_midpoint(
    recommender: KNNMusicRecommender,
    catalog_df: pd.DataFrame,
    n_queries: int = GENRE_CALIBRATION_N_QUERIES,
    top_k: int = GENRE_CALIBRATION_TOP_K,
    random_state: Optional[int] = GENRE_CALIBRATION_SEED,
    target_fraction: float = GENRE_CALIBRATION_TARGET_FRACTION,
    tolerance: float = GENRE_CALIBRATION_TOLERANCE,
    max_iters: int = GENRE_CALIBRATION_MAX_ITERS,
    weight_upper_bound: float = GENRE_CALIBRATION_WEIGHT_UPPER_BOUND,
) -> dict:
    """
    Find the internal genre-block weight g such that, on THIS catalog, strictness=1's
    same-genre rate sits target_fraction of the way from the audio-only baseline
    (g=0) to 100% (exact match) -- i.e. genuinely "in the middle" in measured
    outcome, not just in the weight formula (see config section 9).

    config.GENRE_MIDPOINT_WEIGHT is a reasonable default, but it was tuned on one
    specific catalog and does not transfer to a catalog with a different genre
    distribution or size; this measures the real value directly instead of assuming it.

    Bisection search over a fixed sample of n_queries (random_state is fixed and
    independent of --eval-seed, so calibration is reproducible for a given catalog).
    Uses KNNMusicRecommender.genre_match_rate_at_raw_weight, which bypasses strictness
    resolution entirely, so this doesn't depend on (and doesn't need to know) the
    recommender's current genre_midpoint_weight.

    Returns a dict: genre_midpoint_weight (the result), baseline_rate (rate at g=0),
    target_rate, achieved_rate, iterations, degenerate (True if the baseline was
    already >= ~100%, e.g. one dominant genre -- calibration can't mean anything
    there, so the static GENRE_MIDPOINT_WEIGHT fallback is returned instead).

    Raises ValueError if the catalog is too small, or if even the baseline query
    returns no results (top_k likely too large for the catalog).
    """
    query_positions = sample_query_indices(catalog_df, n_queries, random_state)
    if len(query_positions) < 2:
        raise ValueError("Need at least 2 catalog tracks to calibrate the genre midpoint.")

    baseline = recommender.genre_match_rate_at_raw_weight(query_positions, 0.0, top_k)
    if baseline is None:
        raise ValueError(
            "Calibration queries returned no results at all; check top_k against the catalog size."
        )

    if baseline >= 1.0 - tolerance:
        # Genre is already ~guaranteed by audio alone (e.g. one dominant genre) --
        # a calibrated weight can't mean anything here. Fall back to the static default.
        logger.info(
            "Genre midpoint calibration: baseline already %.1f%% same-genre; "
            "falling back to the static default (%.4f).",
            baseline * 100,
            GENRE_MIDPOINT_WEIGHT,
        )
        return {
            "genre_midpoint_weight": GENRE_MIDPOINT_WEIGHT,
            "baseline_rate": baseline,
            "target_rate": baseline,
            "achieved_rate": baseline,
            "iterations": 0,
            "degenerate": True,
        }

    target = baseline + target_fraction * (1.0 - baseline)
    lo, hi = 0.0, weight_upper_bound

    # weight_upper_bound is a static guess; if it doesn't even reach the target,
    # bisection would silently converge on it as a false "answer". Double hi until
    # it does (or we give up and bisect anyway, reporting an honest shortfall).
    rate_at_hi = recommender.genre_match_rate_at_raw_weight(query_positions, hi, top_k)
    expansions = 0
    while (
        rate_at_hi is not None
        and rate_at_hi < target
        and expansions < GENRE_CALIBRATION_MAX_BOUND_EXPANSIONS
    ):
        hi *= 2
        rate_at_hi = recommender.genre_match_rate_at_raw_weight(query_positions, hi, top_k)
        expansions += 1
    if expansions:
        logger.info(
            "Genre midpoint calibration: default upper bound too low for this catalog; "
            "expanded to %.4f (%d doubling(s)).",
            hi,
            expansions,
        )

    mid, rate, iterations = GENRE_MIDPOINT_WEIGHT, None, 0

    for iterations in range(1, max_iters + 1):
        mid = (lo + hi) / 2
        rate = recommender.genre_match_rate_at_raw_weight(query_positions, mid, top_k)
        if rate is None:
            # Every query at this candidate weight returned zero results -- not expected
            # for any catalog past the size check above, but if it happens there is no
            # trustworthy weight to report. Fall back rather than return an unverified
            # `mid` as if it were a real calibration result.
            logger.warning(
                "Genre midpoint calibration: candidate weight %.4f produced no results "
                "(iteration %d); falling back to the static default (%.4f).",
                mid,
                iterations,
                GENRE_MIDPOINT_WEIGHT,
            )
            return {
                "genre_midpoint_weight": GENRE_MIDPOINT_WEIGHT,
                "baseline_rate": baseline,
                "target_rate": target,
                "achieved_rate": None,
                "iterations": iterations,
                "degenerate": True,
            }
        if abs(rate - target) <= tolerance:
            break
        if rate < target:
            lo = mid
        else:
            hi = mid

    result = {
        "genre_midpoint_weight": mid,
        "baseline_rate": baseline,
        "target_rate": target,
        "achieved_rate": rate,
        "iterations": iterations,
        "degenerate": False,
    }
    logger.info("Genre midpoint calibration: %s", result)
    return result


def format_calibration(result: dict) -> str:
    """Human-readable summary of a calibrate_genre_midpoint() result, for CLI printing."""

    def pct(value):
        return "n/a" if value is None else f"{value * 100:.1f}%"

    if result["degenerate"]:
        return (
            f"Genre midpoint: baseline already {pct(result['baseline_rate'])} same-genre "
            f"(audio alone) -- calibration wouldn't be meaningful here, using the static "
            f"default (internal weight {result['genre_midpoint_weight']:.4f})."
        )
    return (
        f"Genre midpoint calibrated: internal weight {result['genre_midpoint_weight']:.4f} "
        f"(baseline {pct(result['baseline_rate'])} -> target {pct(result['target_rate'])} "
        f"-> achieved {pct(result['achieved_rate'])} same-genre, {result['iterations']} iteration(s))"
    )
