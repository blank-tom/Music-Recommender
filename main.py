import argparse
import logging
import math
import sys
import traceback
from datetime import datetime
from typing import Callable, List, Optional, Tuple

from src.cache import clear_cache, list_cache_files, load_or_build, load_or_calibrate_genre_midpoint
from src.config import (
    AUDIO_FEATURES,
    DEFAULT_MAX_TRACKS_PER_ARTIST,
    DEFAULT_MIN_SIMILARITY_PCT,
    DEFAULT_TOP_K,
    DEFAULT_WEIGHTS,
    EVAL_DEFAULT_N_QUERIES,
    EVAL_DEFAULT_SEED,
    EVAL_DEFAULT_TOP_K,
    FUZZY_TITLE_THRESHOLD,
    GENRE_CALIBRATION_MAX_ITERS,
    GENRE_CALIBRATION_N_QUERIES,
    GENRE_CALIBRATION_SEED,
    GENRE_CALIBRATION_TARGET_FRACTION,
    GENRE_CALIBRATION_TOLERANCE,
    GENRE_CALIBRATION_TOP_K,
    GENRE_CALIBRATION_WEIGHT_UPPER_BOUND,
    GENRES,
    RAW_DATA_PATH,
    UNKNOWN_GENRE_POLICY,
    USE_CATALOG_CACHE,
    resolve_default_catalog_path,
)

logger = logging.getLogger(__name__)
from src.data_loader import DataLoader
from src.evaluation import (
    calibrate_genre_midpoint,
    compare_weight_settings,
    evaluate,
    format_calibration,
    format_comparison,
    format_report,
)
from src.models.knn_recommender import AmbiguousTrackError, KNNMusicRecommender
from src.pipeline import fetch_recommendations
from src.postprocessing import RecommendationPostProcessor


def prompt_float(prompt_text: str, default_value: float) -> float:
    """Prompts the user for a non-negative float with a default fallback."""
    user_input = input(f"{prompt_text} [Default {default_value}]: ").strip()
    if not user_input:
        return default_value
    try:
        val = float(user_input)
    except ValueError:
        val = float("nan")
    if not math.isfinite(val):
        print(f"Invalid input. Falling back to default: {default_value}")
        return default_value
    return max(0.0, val)


def prompt_int(prompt_text: str, default_value: int) -> int:
    """Prompts the user for a positive integer with a default fallback."""
    user_input = input(f"{prompt_text} [Default {default_value}]: ").strip()
    if not user_input:
        return default_value
    try:
        val = int(user_input)
        return max(1, val)
    except ValueError:
        print(f"Invalid input. Falling back to default: {default_value}")
        return default_value


def choose_artist(candidates: List[Tuple[str, str]]) -> Optional[str]:
    """Let the user pick which track they meant when several share a title."""
    print("\nMultiple tracks share that title:")
    for number, (title, artist) in enumerate(candidates, start=1):
        print(f"  {number}. {title} - {artist}")
    choice = input("Pick a number (blank to cancel): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(candidates):
        return candidates[int(choice) - 1][1]
    return None


def load_catalog(
    csv_file_path: str,
    audio_data_path: Optional[str] = None,
    fuzzy: bool = False,
    fuzzy_title_threshold: Optional[float] = None,
    use_cache: bool = USE_CATALOG_CACHE,
    force_rebuild_cache: bool = False,
):
    """
    Load (one file, or two merged), printing progress. Uses the disk cache in
    src/cache.py unless disabled: a fingerprint of the source file(s), these
    parameters, and the current GENRES/AUDIO_FEATURES decides cache hit/miss,
    so a stale cache is never silently reused after the source or config changes.

    fuzzy_title_threshold: None (the default) auto-calibrates the acceptance
    threshold from this file pair's own score distribution (see config.py section
    11 / DataLoader._auto_fuzzy_threshold) instead of a fixed dial; pass a float
    in (0, 1] to override with a fixed threshold.

    Returns (df_catalog, paths, params): paths/params are exactly what fingerprinted
    the catalog cache, reused by build_recommender() so the genre midpoint
    calibration cache is invalidated together with the catalog it was calibrated on.
    """
    if audio_data_path:
        print(f"\n[1/3] Loading identity+genre from: {csv_file_path}")
        print(f"      Loading audio features from: {audio_data_path}")
        if fuzzy:
            threshold_desc = (
                "auto-calibrated from the data"
                if fuzzy_title_threshold is None
                else f"fixed at {fuzzy_title_threshold}"
            )
            print(f"      Fuzzy merge enabled (title threshold: {threshold_desc})")
        paths = [csv_file_path, audio_data_path]
        params = {
            "mode": "merged",
            "on_unknown_genre": UNKNOWN_GENRE_POLICY,
            "fuzzy": fuzzy,
            "fuzzy_title_threshold": fuzzy_title_threshold,
        }
        build_fn = lambda: DataLoader.load_merged_catalog(
            csv_file_path, audio_data_path, fuzzy=fuzzy, fuzzy_title_threshold=fuzzy_title_threshold
        )
    else:
        print(f"\n[1/3] Loading catalog from: {csv_file_path}")
        paths = [csv_file_path]
        params = {"mode": "single", "on_unknown_genre": UNKNOWN_GENRE_POLICY}
        build_fn = lambda: DataLoader.load_csv_catalog(csv_file_path)

    df_catalog = load_or_build(
        paths, params, build_fn, use_cache=use_cache, force_rebuild=force_rebuild_cache
    )
    print(f"-> Successfully loaded {len(df_catalog)} unique tracks.")
    return df_catalog, paths, params


def build_recommender(
    df_catalog,
    paths: List[str],
    params: dict,
    use_cache: bool = USE_CATALOG_CACHE,
    force_rebuild_cache: bool = False,
    skip_calibration: bool = False,
) -> KNNMusicRecommender:
    """
    Build a KNNMusicRecommender and, unless skip_calibration, calibrate its genre
    midpoint for THIS catalog (see src.evaluation.calibrate_genre_midpoint / config
    section 9) instead of leaving it at the static config.GENRE_MIDPOINT_WEIGHT
    fallback -- a constant tuned on one catalog does not transfer to another.

    The calibration result is cached alongside the catalog (same use_cache/
    force_rebuild_cache controls), keyed by paths/params (from load_catalog) plus
    the calibration hyperparameters, so it only runs once per distinct catalog +
    settings, not on every invocation.
    """
    recommender = KNNMusicRecommender(df_catalog)
    if skip_calibration:
        return recommender

    calibration_params = {
        **params,
        "calibration_n_queries": GENRE_CALIBRATION_N_QUERIES,
        "calibration_top_k": GENRE_CALIBRATION_TOP_K,
        "calibration_seed": GENRE_CALIBRATION_SEED,
        "calibration_target_fraction": GENRE_CALIBRATION_TARGET_FRACTION,
        "calibration_tolerance": GENRE_CALIBRATION_TOLERANCE,
        "calibration_max_iters": GENRE_CALIBRATION_MAX_ITERS,
        "calibration_weight_upper_bound": GENRE_CALIBRATION_WEIGHT_UPPER_BOUND,
    }
    print("      Calibrating genre midpoint for this catalog (one-time per catalog, cached)...")
    result = load_or_calibrate_genre_midpoint(
        paths,
        calibration_params,
        lambda: calibrate_genre_midpoint(recommender, df_catalog),
        use_cache=use_cache,
        force_rebuild=force_rebuild_cache,
    )
    recommender.genre_midpoint_weight = result["genre_midpoint_weight"]
    print(f"      {format_calibration(result)}")
    return recommender


def run_recommender_pipeline(
    csv_file_path: str,
    query_song_title: str,
    top_k: int = DEFAULT_TOP_K,
    w_audio: float = DEFAULT_WEIGHTS["w_audio"],
    w_genre: float = DEFAULT_WEIGHTS["w_genre"],
    max_tracks_per_artist: Optional[int] = DEFAULT_MAX_TRACKS_PER_ARTIST,
    min_similarity_pct: float = DEFAULT_MIN_SIMILARITY_PCT,
    query_artist: Optional[str] = None,
    on_ambiguous: Optional[Callable[[List[Tuple[str, str]]], Optional[str]]] = None,
    audio_data_path: Optional[str] = None,
    fuzzy: bool = False,
    fuzzy_title_threshold: Optional[float] = None,
    use_cache: bool = USE_CATALOG_CACHE,
    force_rebuild_cache: bool = False,
    skip_genre_calibration: bool = False,
):
    """
    Load, fit, search and print. Raises on bad input (main() reports the error).

    on_ambiguous: called with [(title, artist), ...] when several tracks share the
    query title; it returns the artist to use, or None to give up (the error is raised).

    audio_data_path/fuzzy/fuzzy_title_threshold: see DataLoader.load_merged_catalog
    (fuzzy_title_threshold=None auto-calibrates; see load_catalog).
    use_cache/force_rebuild_cache: see src/cache.py.
    skip_genre_calibration: see build_recommender.
    """
    print("=" * 65)
    print("MUSIC RECOMMENDER SYSTEM")
    print("=" * 65)

    df_catalog, paths, params = load_catalog(
        csv_file_path,
        audio_data_path=audio_data_path,
        fuzzy=fuzzy,
        fuzzy_title_threshold=fuzzy_title_threshold,
        use_cache=use_cache,
        force_rebuild_cache=force_rebuild_cache,
    )

    # Initialize recommender and fit preprocessing pipeline
    print("\n[2/3] Initializing vector pipeline and fitting KNN model...")
    recommender = build_recommender(
        df_catalog,
        paths,
        params,
        use_cache=use_cache,
        force_rebuild_cache=force_rebuild_cache,
        skip_calibration=skip_genre_calibration,
    )

    # Query nearest neighbors, then apply post-processing rules
    print(f"\n[3/3] Searching nearest neighbors for query: '{query_song_title}'")
    print(f"      Weights -> Audio: {w_audio}, Genre: {w_genre}")
    def search(artist: Optional[str]):
        return fetch_recommendations(
            recommender,
            query_song_title,
            top_k=top_k,
            w_audio=w_audio,
            w_genre=w_genre,
            artist=artist,
            max_tracks_per_artist=max_tracks_per_artist,
            min_similarity_pct=min_similarity_pct,
        )

    try:
        final_recommendations = search(query_artist)
    except AmbiguousTrackError as error:
        chosen_artist = on_ambiguous(error.candidates) if on_ambiguous else None
        if chosen_artist is None:
            raise
        final_recommendations = search(chosen_artist)

    # Display Output
    print("\n" + "=" * 65)
    print(f"FINAL RECOMMENDATIONS FOR: '{query_song_title}'")
    print("=" * 65)

    if final_recommendations.empty:
        print("No matching recommendations met the post-processing criteria.")
    else:
        display_df = RecommendationPostProcessor.format_for_display(final_recommendations)
        print(display_df.to_string(index=False))

    return final_recommendations


def run_track_query(
    csv_file_path: str,
    audio_values: dict,
    genre: Optional[str] = None,
    top_k: int = DEFAULT_TOP_K,
    w_audio: float = DEFAULT_WEIGHTS["w_audio"],
    w_genre: float = DEFAULT_WEIGHTS["w_genre"],
    audio_data_path: Optional[str] = None,
    fuzzy: bool = False,
    fuzzy_title_threshold: Optional[float] = None,
    use_cache: bool = USE_CATALOG_CACHE,
    force_rebuild_cache: bool = False,
    skip_genre_calibration: bool = False,
):
    """
    Load the catalog, then find its nearest tracks to a track NOT necessarily in
    it (e.g. a brand-new release), given as raw audio_values + an optional genre.
    See KNNMusicRecommender.recommend_for_track.
    """
    print("=" * 65)
    print("MUSIC RECOMMENDER - TRACK QUERY")
    print("=" * 65)

    df_catalog, paths, params = load_catalog(
        csv_file_path,
        audio_data_path=audio_data_path,
        fuzzy=fuzzy,
        fuzzy_title_threshold=fuzzy_title_threshold,
        use_cache=use_cache,
        force_rebuild_cache=force_rebuild_cache,
    )

    print("\n[2/2] Initializing vector pipeline and searching for the given track's neighbours...")
    recommender = build_recommender(
        df_catalog,
        paths,
        params,
        use_cache=use_cache,
        force_rebuild_cache=force_rebuild_cache,
        skip_calibration=skip_genre_calibration,
    )
    result = recommender.recommend_for_track(
        audio_values, genre=genre, top_k=top_k, w_audio=w_audio, w_genre=w_genre
    )

    print("\n" + "=" * 65)
    print("NEAREST CATALOG TRACKS TO THE GIVEN TRACK")
    print("=" * 65)
    if result.empty:
        print("No results.")
    else:
        print(RecommendationPostProcessor.format_for_display(result).to_string(index=False))
    return result


def run_evaluation(
    csv_file_path: str,
    audio_data_path: Optional[str] = None,
    fuzzy: bool = False,
    fuzzy_title_threshold: Optional[float] = None,
    use_cache: bool = USE_CATALOG_CACHE,
    force_rebuild_cache: bool = False,
    n_queries: int = EVAL_DEFAULT_N_QUERIES,
    top_k: int = EVAL_DEFAULT_TOP_K,
    random_state: Optional[int] = EVAL_DEFAULT_SEED,
    w_audio: float = DEFAULT_WEIGHTS["w_audio"],
    w_genre: float = DEFAULT_WEIGHTS["w_genre"],
    max_tracks_per_artist: Optional[int] = DEFAULT_MAX_TRACKS_PER_ARTIST,
    min_similarity_pct: float = DEFAULT_MIN_SIMILARITY_PCT,
    weight_sweep: Optional[List[Tuple[float, float]]] = None,
    skip_genre_calibration: bool = False,
):
    """
    Load the catalog, then either run one src.evaluation.evaluate() report (default)
    or, when weight_sweep is given, src.evaluation.compare_weight_settings() across
    every (w_audio, w_genre) pair in it -- w_audio/w_genre are ignored in that case.
    """
    print("=" * 65)
    print("MUSIC RECOMMENDER - EVALUATION")
    print("=" * 65)

    df_catalog, paths, params = load_catalog(
        csv_file_path,
        audio_data_path=audio_data_path,
        fuzzy=fuzzy,
        fuzzy_title_threshold=fuzzy_title_threshold,
        use_cache=use_cache,
        force_rebuild_cache=force_rebuild_cache,
    )

    if weight_sweep:
        print(f"\n[2/2] Initializing vector pipeline and comparing {len(weight_sweep)} weight setting(s)...")
        recommender = build_recommender(
            df_catalog,
            paths,
            params,
            use_cache=use_cache,
            force_rebuild_cache=force_rebuild_cache,
            skip_calibration=skip_genre_calibration,
        )
        comparison = compare_weight_settings(
            recommender,
            df_catalog,
            weight_sweep,
            n_queries=n_queries,
            top_k=top_k,
            random_state=random_state,
            max_tracks_per_artist=max_tracks_per_artist,
            min_similarity_pct=min_similarity_pct,
        )
        print("\n" + "=" * 65)
        print("WEIGHT COMPARISON")
        print("=" * 65)
        print(format_comparison(comparison))
        return comparison

    print("\n[2/2] Initializing vector pipeline and running evaluation queries...")
    recommender = build_recommender(
        df_catalog,
        paths,
        params,
        use_cache=use_cache,
        force_rebuild_cache=force_rebuild_cache,
        skip_calibration=skip_genre_calibration,
    )
    report = evaluate(
        recommender,
        df_catalog,
        n_queries=n_queries,
        top_k=top_k,
        random_state=random_state,
        w_audio=w_audio,
        w_genre=w_genre,
        max_tracks_per_artist=max_tracks_per_artist,
        min_similarity_pct=min_similarity_pct,
    )

    print("\n" + "=" * 65)
    print("EVALUATION REPORT")
    print("=" * 65)
    print(format_report(report))
    return report


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _non_negative_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return value


def _unit_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or not (0.0 < value <= 1.0):
        raise argparse.ArgumentTypeError("must be a number in (0, 1]")
    return value


def _weight_sweep(text: str) -> List[Tuple[float, float]]:
    """Parse 'w_audio,w_genre w_audio,w_genre ...' into a list of (w_audio, w_genre) pairs."""
    settings = []
    for chunk in text.split():
        parts = chunk.split(",")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f"invalid weight pair '{chunk}', expected 'w_audio,w_genre' (e.g. '1,1')"
            )
        try:
            w_audio, w_genre = float(parts[0]), float(parts[1])
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid weight pair '{chunk}': not two numbers")
        if not math.isfinite(w_audio) or not math.isfinite(w_genre) or w_audio < 0 or w_genre < 0:
            raise argparse.ArgumentTypeError(f"invalid weight pair '{chunk}': must be finite and >= 0")
        settings.append((w_audio, w_genre))
    if not settings:
        raise argparse.ArgumentTypeError("needs at least one 'w_audio,w_genre' pair")
    return settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KNN Music Recommender System - Interactive Search"
    )
    parser.add_argument("--song", type=str, help="Title of the song to search for.")
    parser.add_argument(
        "--artist", type=str, help="Artist of the song (to disambiguate shared titles)."
    )
    parser.add_argument(
        "--top_k", type=_positive_int, help="Number of recommendations to return."
    )
    parser.add_argument(
        "--w_audio", type=_non_negative_float, help="Weight multiplier for audio features."
    )
    parser.add_argument(
        "--w_genre",
        type=_non_negative_float,
        help="Genre strictness on a 0-2 scale: 0 = genre ignored, 1 = balanced "
        "(default), 2 = only tracks of the query's genre. Values above 2 behave like 2.",
    )
    parser.add_argument(
        "--max_per_artist",
        type=_positive_int,
        default=DEFAULT_MAX_TRACKS_PER_ARTIST,
        help="Maximum recommended tracks per artist (default: %(default)s).",
    )
    parser.add_argument(
        "--min_similarity",
        type=_non_negative_float,
        default=DEFAULT_MIN_SIMILARITY_PCT,
        help="Drop recommendations below this similarity percent (default: %(default)s).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to the catalog CSV. If omitted, the first existing file from "
        "default candidates ('songs.csv', 'spotify-tracks-dataset-detailed.csv') "
        "in data/raw/ is used. With --audio-data, this is the identity+genre source instead.",
    )
    parser.add_argument(
        "--audio-data",
        dest="audio_data",
        type=str,
        default=None,
        help="Path to a second CSV supplying audio features; merges it with --data "
        "by (song_name, artist). Use this when --data has no audio columns.",
    )
    parser.add_argument(
        "--fuzzy-merge",
        dest="fuzzy_merge",
        action="store_true",
        help="With --audio-data, also try artist-blocked fuzzy title matching for "
        "rows the exact (song_name, artist) key misses. See README for cost/caveats.",
    )
    parser.add_argument(
        "--fuzzy-threshold",
        dest="fuzzy_threshold",
        type=_unit_float,
        default=None,
        help="Minimum title similarity (0-1] for a fuzzy merge match. Default: "
        "auto-calibrated from this file pair's own score distribution (see README "
        f"'Fuzzy merge matching'; static fallback {FUZZY_TITLE_THRESHOLD}). Pass a "
        "value here to use a fixed threshold instead.",
    )
    parser.add_argument(
        "--no-cache",
        dest="no_cache",
        action="store_true",
        help="Don't read or write the catalog cache; always reload from CSV.",
    )
    parser.add_argument(
        "--refresh-cache",
        dest="refresh_cache",
        action="store_true",
        help="Reload from CSV even if a cache file exists, then overwrite it.",
    )
    parser.add_argument(
        "--no-genre-calibration",
        dest="no_genre_calibration",
        action="store_true",
        help="Skip per-catalog genre-midpoint calibration (see README 'Genre midpoint "
        "calibration'); use the static config.GENRE_MIDPOINT_WEIGHT fallback instead. "
        "Faster on a catalog seen for the first time, at the cost of 'genre weight 1' "
        "no longer being tuned to sit at the midpoint on THIS catalog.",
    )
    parser.add_argument(
        "--no_prompt",
        action="store_true",
        help="Never ask questions; use flags and defaults (requires --song).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print full Python tracebacks for caught errors and enable DEBUG-level logging.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run offline sanity-check metrics instead of a single query. See README "
        "'Evaluation' section for what each metric means (none are precision against "
        "real user feedback -- no such labels exist for the target datasets).",
    )
    parser.add_argument(
        "--eval-queries",
        dest="eval_queries",
        type=_positive_int,
        default=EVAL_DEFAULT_N_QUERIES,
        help="Number of random queries to sample for --evaluate (default: %(default)s).",
    )
    parser.add_argument(
        "--eval-top-k",
        dest="eval_top_k",
        type=_positive_int,
        default=EVAL_DEFAULT_TOP_K,
        help="top_k used for --evaluate queries (default: %(default)s).",
    )
    parser.add_argument(
        "--eval-seed",
        dest="eval_seed",
        type=int,
        default=EVAL_DEFAULT_SEED,
        help="Random seed for --evaluate's query sample (default: %(default)s).",
    )
    parser.add_argument(
        "--eval-sweep",
        dest="eval_sweep",
        type=_weight_sweep,
        default=None,
        help="Compare several weight settings instead of one: space-separated "
        "'w_audio,w_genre' pairs (w_genre is the 0-2 genre strictness), e.g. "
        "--eval-sweep \"1,0 1,1 1,2\". Implies --evaluate and overrides --w_audio/--w_genre.",
    )
    parser.add_argument(
        "--clear-cache",
        dest="clear_cache",
        action="store_true",
        help="Delete every cached catalog file, then exit (ignores all other flags).",
    )
    parser.add_argument(
        "--list-cache",
        dest="list_cache",
        action="store_true",
        help="List cached catalog files (name, size, modified time), then exit.",
    )
    parser.add_argument(
        "--query-track",
        dest="query_track",
        action="store_true",
        help="Find recommendations for a track NOT in the catalog, given its raw "
        "audio features (e.g. a new, unreleased or external track). Requires every "
        "--track-<feature> flag; --song/--artist are not used in this mode.",
    )
    for _feature in AUDIO_FEATURES:
        parser.add_argument(
            f"--track-{_feature}",
            dest=f"track_{_feature}",
            type=float,
            default=None,
            help=f"{_feature} value for --query-track (required if --query-track is set).",
        )
    parser.add_argument(
        "--track-genre",
        dest="track_genre",
        type=str,
        default=None,
        choices=GENRES,
        help="Genre for --query-track. Omit for no genre signal (an all-zero genre vector).",
    )
    return parser


def _value(cli_value, default, prompt_text, prompt_fn, no_prompt):
    """CLI flag if given, else the default (no_prompt) or an interactive prompt."""
    if cli_value is not None:
        return cli_value
    return default if no_prompt else prompt_fn(prompt_text, default)


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "debug", False):
        logging.getLogger().setLevel(logging.DEBUG)

    if args.clear_cache and args.list_cache:
        parser.error("--clear-cache and --list-cache can't be used together")
    if args.clear_cache:
        removed = clear_cache()
        print(f"Removed {removed} cache file(s).")
        return 0
    if args.list_cache:
        files = list_cache_files()
        if not files:
            print("No cache files found.")
        else:
            for path in files:
                stat = path.stat()
                modified = datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds")
                print(f"{path.name}  {stat.st_size / 1024:.1f} KB  modified {modified}")
        return 0

    try:
        if args.no_cache and args.refresh_cache:
            parser.error("--no-cache and --refresh-cache can't be used together")
        do_evaluate = args.evaluate or args.eval_sweep is not None
        if do_evaluate and args.query_track:
            parser.error("--evaluate/--eval-sweep and --query-track can't be used together")
        if args.query_track and args.song:
            parser.error("--song is not used with --query-track")

        use_cache = not args.no_cache
        force_rebuild_cache = args.refresh_cache
        skip_genre_calibration = args.no_genre_calibration

        if args.data is None:
            args.data = str(resolve_default_catalog_path())
            logger.info("Auto-selected catalog: %s", args.data)

        if args.query_track:
            missing = [f for f in AUDIO_FEATURES if getattr(args, f"track_{f}") is None]
            if missing:
                parser.error("--query-track requires: " + ", ".join(f"--track-{f}" for f in missing))
            audio_values = {f: getattr(args, f"track_{f}") for f in AUDIO_FEATURES}
            run_track_query(
                csv_file_path=args.data,
                audio_values=audio_values,
                genre=args.track_genre,
                top_k=args.top_k or DEFAULT_TOP_K,
                w_audio=args.w_audio if args.w_audio is not None else DEFAULT_WEIGHTS["w_audio"],
                w_genre=args.w_genre if args.w_genre is not None else DEFAULT_WEIGHTS["w_genre"],
                audio_data_path=args.audio_data,
                fuzzy=args.fuzzy_merge,
                fuzzy_title_threshold=args.fuzzy_threshold,
                use_cache=use_cache,
                force_rebuild_cache=force_rebuild_cache,
                skip_genre_calibration=skip_genre_calibration,
            )
            return 0

        if do_evaluate:
            run_evaluation(
                csv_file_path=args.data,
                audio_data_path=args.audio_data,
                fuzzy=args.fuzzy_merge,
                fuzzy_title_threshold=args.fuzzy_threshold,
                use_cache=use_cache,
                force_rebuild_cache=force_rebuild_cache,
                n_queries=args.eval_queries,
                top_k=args.eval_top_k,
                random_state=args.eval_seed,
                w_audio=args.w_audio if args.w_audio is not None else DEFAULT_WEIGHTS["w_audio"],
                w_genre=args.w_genre if args.w_genre is not None else DEFAULT_WEIGHTS["w_genre"],
                max_tracks_per_artist=args.max_per_artist,
                min_similarity_pct=args.min_similarity,
                weight_sweep=args.eval_sweep,
                skip_genre_calibration=skip_genre_calibration,
            )
            return 0

        if args.no_prompt and not args.song:
            parser.error("--song is required with --no_prompt")

        print("=" * 65)
        print("MUSIC RECOMMENDER - INTERACTIVE SETUP")
        print("=" * 65)

        target_song = args.song.strip() if args.song else input("Enter song title: ").strip()
        if not target_song:
            print("Error: Song title cannot be empty. Exiting.")
            return 1

        top_k = _value(
            args.top_k, DEFAULT_TOP_K, "Enter number of recommendations", prompt_int, args.no_prompt
        )

        weights_missing = any(
            getattr(args, name) is None for name in ("w_audio", "w_genre")
        )
        if weights_missing and not args.no_prompt:
            print("\n--- Weights (audio: 1.0 = standard influence; genre: 0 ignore, 1 balanced, 2 exact) ---")
        w_audio = _value(
            args.w_audio, DEFAULT_WEIGHTS["w_audio"], "Audio Vibe Weight", prompt_float, args.no_prompt
        )
        w_genre = _value(
            args.w_genre,
            DEFAULT_WEIGHTS["w_genre"],
            "Genre Strictness (0-2)",
            prompt_float,
            args.no_prompt,
        )

        artist = args.artist.strip() if args.artist else None

        run_recommender_pipeline(
            csv_file_path=args.data,
            query_song_title=target_song,
            top_k=top_k,
            w_audio=w_audio,
            w_genre=w_genre,
            max_tracks_per_artist=args.max_per_artist,
            min_similarity_pct=args.min_similarity,
            query_artist=artist,
            on_ambiguous=None if args.no_prompt else choose_artist,
            audio_data_path=args.audio_data,
            fuzzy=args.fuzzy_merge,
            fuzzy_title_threshold=args.fuzzy_threshold,
            use_cache=use_cache,
            force_rebuild_cache=force_rebuild_cache,
            skip_genre_calibration=skip_genre_calibration,
        )
        return 0

    except (FileNotFoundError, ValueError) as error:
        # includes TrackNotFoundError and AmbiguousTrackError (both ValueError subclasses)
        if getattr(args, "debug", False):
            traceback.print_exc()
        else:
            print(f"\nError: {error}")
        return 1
    except EOFError:
        if getattr(args, "debug", False):
            traceback.print_exc()
        else:
            print("No input available. Run with --song \"<title>\" --no_prompt for non-interactive use.")
        return 1
    except KeyboardInterrupt:
        if getattr(args, "debug", False):
            traceback.print_exc()
        else:
            print("Cancelled.")
        return 130


if __name__ == "__main__":
    # Avoid UnicodeEncodeError for non-ASCII titles on Windows consoles
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sys.exit(main())
