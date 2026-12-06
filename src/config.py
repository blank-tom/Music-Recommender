from pathlib import Path
from typing import Optional, Tuple

# 1. Directory paths (DIR = directory)

# Automatically finds the project's root folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Standard data directory locations
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DEFAULT_CATALOG_CANDIDATES: Tuple[str, ...] = ("songs.csv", "spotify-tracks-dataset-detailed.csv")
RAW_DATA_PATH = RAW_DATA_DIR / "songs.csv"


def resolve_default_catalog_path(raw_dir: Optional[Path] = None) -> Path:
    """
    Find the first existing candidate from DEFAULT_CATALOG_CANDIDATES in raw_dir.
    Raises FileNotFoundError with a detailed message listing candidates tried and
    files actually present in the directory if none exist.
    """
    directory = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    for candidate in DEFAULT_CATALOG_CANDIDATES:
        path = directory / candidate
        if path.is_file():
            return path

    present_files = []
    if directory.is_dir():
        present_files = sorted(p.name for p in directory.iterdir() if p.is_file())

    present_desc = ", ".join(present_files) if present_files else "(none)"
    candidates_desc = ", ".join(DEFAULT_CATALOG_CANDIDATES)
    raise FileNotFoundError(
        f"No default catalog found in '{directory}'. "
        f"Tried candidates in order: [{candidates_desc}]. "
        f"Files present in directory: [{present_desc}]. "
        f"Specify a catalog with --data (or merge with --data and --audio-data)."
    )

# 2. Genres for one-hot encoding
# The order defines the one-hot column order, so it must stay fixed.
# "R&B" was added for the Genius/5-Million-Song-Lyrics dataset's "rb" tag: its
# normalized key ('rb', letters/digits only) matches that tag directly, no
# alias needed. Remove it to go back to the original 7 canonical genres.
GENRES = ["Pop", "Rock", "Hip-Hop", "Country", "EDM", "Jazz", "Classical", "R&B"]

# Alternative labels -> canonical genre.
# Keys are compared after lower-casing and removing every non-alphanumeric
# character ("Hip Hop", "hip-hop" and "HIPHOP" all become "hiphop").
# The canonical names in GENRES are matched automatically; list only extras here.
GENRE_ALIASES = {
    # Hip-Hop sub-genres & aliases
    "rap": "Hip-Hop",
    "hiphoprap": "Hip-Hop",
    "trip-hop": "Hip-Hop",
    # EDM sub-genres & aliases
    "electronic": "EDM",
    "electronica": "EDM",
    "electronicdance": "EDM",
    "electronicdancemusic": "EDM",
    "breakbeat": "EDM",
    "chicago-house": "EDM",
    "club": "EDM",
    "dance": "EDM",
    "deep-house": "EDM",
    "detroit-techno": "EDM",
    "disco": "EDM",
    "drum-and-bass": "EDM",
    "dub": "EDM",
    "dubstep": "EDM",
    "electro": "EDM",
    "garage": "EDM",
    "groove": "EDM",
    "hardstyle": "EDM",
    "house": "EDM",
    "idm": "EDM",
    "j-dance": "EDM",
    "minimal-techno": "EDM",
    "progressive-house": "EDM",
    "techno": "EDM",
    "trance": "EDM",
    # Rock sub-genres & heavy metal
    "alt-rock": "Rock",
    "alternative": "Rock",
    "black-metal": "Rock",
    "death-metal": "Rock",
    "emo": "Rock",
    "goth": "Rock",
    "grindcore": "Rock",
    "grunge": "Rock",
    "hard-rock": "Rock",
    "heavy-metal": "Rock",
    "industrial": "Rock",
    "j-rock": "Rock",
    "metal": "Rock",
    "metalcore": "Rock",
    "psych-rock": "Rock",
    "punk": "Rock",
    "punk-rock": "Rock",
    "rock-n-roll": "Rock",
    "rockabilly": "Rock",
    # Pop sub-genres & regional pop
    "cantopop": "Pop",
    "indie-pop": "Pop",
    "j-idol": "Pop",
    "j-pop": "Pop",
    "k-pop": "Pop",
    "mandopop": "Pop",
    "pop-film": "Pop",
    "power-pop": "Pop",
    "synth-pop": "Pop",
    # Country sub-genres
    "bluegrass": "Country",
    "honky-tonk": "Country",
    # Classical sub-genres
    "opera": "Classical",
    # R&B sub-genres & aliases
    "r-n-b": "R&B",
    "rnb": "R&B",
    "soul": "R&B",
    "funk": "R&B",
}

# What the loader does with genres it cannot map to GENRES:
#   "drop"  -> remove those tracks (a warning reports what was removed)
#   "error" -> raise ValueError
#   "keep"  -> keep them with an all-zero genre vector
UNKNOWN_GENRE_POLICY = "drop"

# Raw CSV column names -> the canonical names the pipeline uses:
#   song_name, artist, genre, tempo, danceability, energy, acousticness, valence
# Keys are matched case-insensitively, with spaces/hyphens treated as underscores
# ("Track Name" matches "track_name"). Canonical names always match themselves.
# Columns that are neither canonical nor listed here are ignored when loading, so
# large unused columns (e.g. lyrics text) are never read into memory.
COLUMN_ALIASES = {
    # song title
    "title": "song_name",
    "track_name": "song_name",
    "song": "song_name",
    # artist
    "artists": "artist",
    "artist_name": "artist",
    "singer": "artist",
    # genre
    "tag": "genre",  # Genius / 5 Million Song Lyrics dataset
    "track_genre": "genre",  # Spotify tracks datasets
    "genres": "genre",
}

# 3. Features

# Audio features
AUDIO_FEATURES = ["tempo", "danceability", "energy", "acousticness", "valence"]

# Scale the standardized audio block by 1/sqrt(n_columns) so it has the same
# expected vector length as the one-hot genre block (1.0). Without it the
# 5-column audio block would outweigh genre at equal weights.
NORMALIZE_BLOCKS = True

# 4. Weights and settings

# Starting weights
#   w_audio: multiplier on the audio block (1.0 = normal influence)
#   w_genre: genre STRICTNESS on a 0-2 scale, not a raw multiplier -- see section 4b
DEFAULT_WEIGHTS = {
    "w_audio": 1.0,
    "w_genre": 1.0,
}

# 4b. Genre strictness scale (the user-facing w_genre / --w_genre)
#   0            genre ignored entirely
#   0 < s < 2    soft: genre nudges the ranking; more s = more same-genre results
#   1            balanced (the midpoint of the scale)
#   >= 2         exact: only tracks with the query's genre are candidates
#                (a hard filter, not a big weight, so it is a guarantee)
# Between 0 and 2 the internal genre-block weight is
#   midpoint_weight * sqrt(s / (GENRE_STRICTNESS_EXACT - s))
# which is 0 at s=0, midpoint_weight at s=1, and grows without bound as
# s -> 2 (so the soft scale joins smoothly onto the exact end).
# GENRE_MIDPOINT_WEIGHT below is only the FALLBACK value of midpoint_weight --
# see section 9. By default main.py auto-calibrates the real value per catalog,
# since what "balanced" means in numbers depends on the catalog's genre
# distribution and size (a fixed constant tuned on one catalog does not
# transfer to another). The fallback is used only when calibration is skipped
# (--no-genre-calibration) or degenerate (see section 9).
GENRE_STRICTNESS_EXACT = 2.0
GENRE_MIDPOINT_WEIGHT = 0.1

# KNN settings
DEFAULT_TOP_K = 5
KNN_METRIC = "cosine"

# 5. Post-processing defaults
DEFAULT_MAX_TRACKS_PER_ARTIST = 1
DEFAULT_MIN_SIMILARITY_PCT = 0.0

# Initial candidate pool = top_k * CANDIDATE_MULTIPLIER. The pool doubles
# automatically if post-processing filters leave fewer than top_k results.
CANDIDATE_MULTIPLIER = 3

# 6. Two-dataset merge: fuzzy matching
# merge_catalogs() always tries an exact (song_name, artist) key first. When
# fuzzy=True, it also tries two cheaper passes, both blocked by "primary
# artist" (the first name in a multi-artist field) so cost stays close to
# O(unmatched rows), not O(n*m):
#   1. same primary artist, exact title -- catches multi-artist field
#      differences ("Artist A" vs "Artist A;Featured Guest")
#   2. same primary artist, fuzzy title above the acceptance threshold --
#      catches remix/version suffixes and small punctuation/typo differences
# A candidate with more than one equally-good match is skipped and logged,
# never guessed. FUZZY_TITLE_THRESHOLD below is the FALLBACK threshold for
# pass 2 -- see section 11. By default main.py auto-calibrates the real
# threshold from this file pair's own score distribution, since no single
# fixed cutoff suits every pair of datasets.
ARTIST_SPLIT_PATTERN = r"\s*(?:;|,|&|/|\bfeat\.?\b|\bfeaturing\b|\bft\.?\b|\bx\b)\s*"
FUZZY_TITLE_THRESHOLD = 0.85

# 7. Catalog cache
# load_csv_catalog()/load_merged_catalog() are cheap; parsing and cleaning a
# multi-million-row source CSV (or running a fuzzy merge over it) is not. When
# enabled, main.py caches the *cleaned* catalog DataFrame in PROCESSED_DATA_DIR,
# keyed by a fingerprint of each source file's path/size/mtime plus the loading
# parameters and the current GENRES/AUDIO_FEATURES -- so editing config.py or
# swapping the source file invalidates the cache instead of silently reusing a
# stale one. See src/cache.py.
PROCESSED_DATA_DIR = DATA_DIR / "processed"
USE_CATALOG_CACHE = True

# 8. Evaluation defaults (src/evaluation.py)
# No ground-truth relevance labels exist for either target dataset, so these
# are self-consistency / sanity metrics, not precision against real feedback.
EVAL_DEFAULT_N_QUERIES = 200
EVAL_DEFAULT_TOP_K = 10
EVAL_DEFAULT_SEED = 42
# Two recommendations count as an exact tie if their cosine distance to the
# query differs by less than this (float rounding, not a meaningful gap).
EVAL_TIE_EPSILON = 1e-9

# 9. Genre midpoint auto-calibration (src/evaluation.py: calibrate_genre_midpoint)
# GENRE_MIDPOINT_WEIGHT above is a static fallback, tuned on one specific catalog
# (~31k tracks, ~55% Pop) -- it does not transfer to a catalog with a different
# genre distribution or size. By default main.py instead calibrates it PER
# CATALOG: sample GENRE_CALIBRATION_N_QUERIES queries and bisection-search for
# the internal genre weight g such that strictness=1's same-genre rate sits
# GENRE_CALIBRATION_TARGET_FRACTION of the way from the audio-only baseline
# (g=0) to 100% (exact match) -- i.e. genuinely "in the middle" in measured
# outcome, on THIS catalog, not just in the weight formula. Cached alongside
# the catalog (src/cache.py) so it only runs once per distinct catalog + these
# settings, not on every run. Falls back to GENRE_MIDPOINT_WEIGHT if the
# catalog is too small, or degenerate (audio alone already gives ~100% -- a
# single dominant genre, say), or with --no-genre-calibration.
GENRE_CALIBRATION_N_QUERIES = 60
GENRE_CALIBRATION_TOP_K = 10
GENRE_CALIBRATION_SEED = 0  # fixed and independent of --eval-seed, for reproducibility
GENRE_CALIBRATION_TARGET_FRACTION = 0.5  # 0.5 = literal midpoint between baseline and 100%
GENRE_CALIBRATION_TOLERANCE = 0.02
GENRE_CALIBRATION_MAX_ITERS = 10
GENRE_CALIBRATION_WEIGHT_UPPER_BOUND = 5.0
# If weight_upper_bound doesn't reach the target rate (an unusually weak genre
# signal, e.g. many genres, or genre and audio only loosely correlated), it's
# doubled up to this many times before bisecting anyway with whatever bound was
# reached -- caps worst-case extra queries at this many evaluate() calls.
GENRE_CALIBRATION_MAX_BOUND_EXPANSIONS = 3

# 10. Cache eviction (src/cache.py)
# Cache files otherwise accumulate forever: one per distinct fingerprint ever
# run, across both catalog_*.pkl and genre_midpoint_*.pkl. After writing a new
# cache file, if the cache directory's total size exceeds this budget, the
# OLDEST files (by modified time, across both kinds together) are deleted
# until it's back under budget. The file just written is never evicted by its
# own write, even if it alone exceeds the budget -- a cache that refuses to
# ever hold today's result isn't useful; it becomes eligible once something
# newer exists. 0 (or negative) disables eviction entirely, back to the old
# "accumulates forever, --clear-cache by hand" behavior.
CACHE_MAX_TOTAL_SIZE_MB = 500

# 11. Fuzzy merge auto-thresholding (src/data_loader.py: _auto_fuzzy_threshold)
# FUZZY_TITLE_THRESHOLD above is a static fallback. By default, leaving
# --fuzzy-threshold unset calibrates the acceptance threshold from THIS file
# pair's own score distribution instead: for every unmatched identity row with
# at least one same-primary-artist audio candidate (but no exact title match
# among them), take its best fuzzy-title ratio. Across many rows, genuine
# title variants (remixes, typos, punctuation) and coincidental best-matches
# (nothing in the block really matches) tend to separate into two clusters --
# the threshold is set at the midpoint of the single biggest gap between
# consecutive scores, restricted to AUTO_FUZZY_SEARCH_RANGE so stray very-low
# or near-1.0 scores can't distort it. Falls back to FUZZY_TITLE_THRESHOLD if
# there isn't enough data (AUTO_FUZZY_MIN_SAMPLES) or no gap stands out
# (AUTO_FUZZY_MIN_GAP) -- never guesses from too little signal.
AUTO_FUZZY_SEARCH_RANGE = (0.5, 0.97)
AUTO_FUZZY_MIN_SAMPLES = 20
AUTO_FUZZY_MIN_GAP = 0.05
