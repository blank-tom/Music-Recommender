# Music Recommender System: Architecture, File Structure & Data Flow Guide

> Revised to match the implemented code. Changes from the original blueprint are
> listed in section 6.

## 1. System Overview & Guidelines

A modular **Music Recommender System** in Python using $k$-Nearest Neighbors ($k$-NN) over
audio features and genre.

### Core Principles
1. **Modularity**: every module has one responsibility (configuration, ingestion, feature scaling, weighting, model querying, post-processing, orchestration).
2. **Dynamic Feature Weighting**: `w_audio` is a plain multiplier on the audio block. `w_genre` is a 0-2 **genre strictness** dial, not a multiplier: 0 ignores genre, 1 (the default) is a soft mid-point nudge, and 2 (or above) is a hard filter to exact genre matches -- not just a large weight. Values in `(0, 2)` map onto an internal genre-block weight via `VectorBuilder.resolve_genre_strictness` (`config.py` section 4b): `GENRE_MIDPOINT_WEIGHT * sqrt(s / (2 - s))`, which is 0 at s=0, `GENRE_MIDPOINT_WEIGHT` at the midpoint, and grows without bound approaching s=2, joining smoothly onto the hard filter.
3. **Robust Category Encoding**: the genre space is fixed to 8 categories (**Pop, Rock, Hip-Hop, Country, EDM, Jazz, Classical, R&B**) so matrix dimensions never change between catalogs or subsets. Raw labels are normalized onto these 8 by the loader.
4. **Vector-Space Matching**: **Cosine Distance** compares the direction of feature vectors, not their magnitude.
5. **Comparable Blocks**: each standardized block is scaled by $1/\sqrt{n_{\text{cols}}}$ before weighting, so audio (5 columns) and genre (one-hot) have the same expected vector length and the weights mean what they say.
6. **Fail Loudly, Not Silently**: invalid input raises a descriptive error or is dropped with a logged warning. Nothing degrades into a zero vector unnoticed. A catalog with no audio columns at all raises a specific error rather than running on genre alone unannounced.
7. **Flexible Ingestion**: raw CSV headers are mapped onto the canonical schema via `COLUMN_ALIASES` (case/spacing-insensitive), so a differently-named dataset doesn't need to be edited by hand. Unrecognized columns are read but ignored, not errors.
8. **Two-Dataset Merge**: a genre/identity source (e.g. a large lyrics dataset with no audio columns) can be combined with a separate audio-features source, inner-joined on a normalized (song_name, artist) key, with an optional fuzzy pass for what the exact key misses. The merged catalog is the *intersection* of the two, not their sum; unmatched-row counts are logged, never silently dropped unremarked.
9. **Disk Cache**: the cleaned catalog is cached under `data/processed/`, keyed by a fingerprint of the source file(s) (path/size/mtime), the load parameters, and the current `GENRES`/`AUDIO_FEATURES` -- so a source or config change invalidates the cache instead of silently reusing a stale one. After each write, the directory is kept under a size budget (`CACHE_MAX_TOTAL_SIZE_MB`) by automatically evicting the oldest files first; `--list-cache`/`--clear-cache` handle manual inspection and full clearing on top of that.
10. **Queries Outside the Catalog**: a track not in the catalog can be scored against it directly from raw audio features (`recommend_for_track`), using the catalog's already-fitted scaler/encoder so the query can't shift what "similar" means for the index.
11. **Self-Consistency Evaluation**: `--evaluate` reports genre-match rate, intra-list diversity, catalog coverage and tie rate over sampled queries -- explicitly not precision against real feedback, since neither target dataset has relevance/interaction labels. `--eval-sweep` runs several weight settings through the same sampled queries for direct comparison.
12. **Genre Midpoint Calibration**: since a fixed `w_genre=1` doesn't mean the same thing on two catalogs with different genre distributions, `evaluation.calibrate_genre_midpoint` bisection-searches, per catalog, for the internal genre weight that makes strictness=1's measured genre-match rate sit genuinely halfway between the audio-only baseline and the guaranteed 100% at strictness=2 -- on by default, cached separately from the catalog (`genre_midpoint_*.pkl`), skippable with `--no-genre-calibration`. Falls back to the static `config.GENRE_MIDPOINT_WEIGHT` if the catalog is degenerate (one genre already ~100% by audio alone) or a candidate weight produces no results.
13. **Fuzzy Threshold Auto-Calibration**: the same reasoning as principle 12 applies to `--fuzzy-threshold` -- no single fixed cutoff suits every pair of datasets, since what counts as "close enough" depends on how that specific pair tends to spell the same track differently. `DataLoader._auto_fuzzy_threshold` calibrates it from the file pair's own score distribution (the largest gap between consecutive best-match scores) instead, on by default (`--fuzzy-threshold` left unset); falls back to the static `FUZZY_TITLE_THRESHOLD` if there's too little data or no gap stands out. Passing `--fuzzy-threshold` explicitly overrides this with a fixed value, same as `--no-genre-calibration` does for principle 12.

---

## 2. Directory & File Structure

```text
Music Recommender/
├── data/
│   ├── raw/                    # Real song datasets (default: songs.csv)
│   └── processed/              # Catalog cache (src/cache.py); safe to delete, rebuilds on demand
│
├── src/
│   ├── __init__.py
│   ├── config.py               # Paths, genres + aliases, column aliases, weights, defaults (module constants)
│   ├── data_loader.py          # Load -> map columns -> validate schema -> clean/normalize;
│   │                            # also load_identity_and_genre / load_audio_source /
│   │                            # merge_catalogs (exact + optional fuzzy) / load_merged_catalog
│   ├── cache.py                 # Disk cache for the cleaned catalog (principle 9) AND the
│   │                            # genre-midpoint calibration result (principle 12)
│   ├── preprocessing.py        # FeaturePipeline: StandardScaler, OneHotEncoder, block scaling,
│   │                            # transform_track() for a track outside the catalog
│   ├── pipeline.py             # fetch_recommendations(): search + post-process with pool expansion
│   ├── postprocessing.py       # Artist cap, similarity threshold, display formatting
│   ├── evaluation.py            # --evaluate diagnostics (principle 11); calibrate_genre_midpoint (principle 12)
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── vector_builder.py   # Weight validation + weighted block concatenation
│   │
│   └── models/
│       ├── __init__.py
│       └── knn_recommender.py  # Title lookup, cached cosine k-NN index, self-exclusion by row ID,
│                                # recommend_for_track() for a track outside the catalog
│
├── tests/                      # unittest suite (synthetic catalogs, no dataset needed)
├── _archive/                   # Retired code kept for reference (TF-IDF helper, PCA/SVD reducer)
├── main.py                     # CLI entry point (flags + interactive prompts)
├── requirements.txt
└── README.md
```

---

## 3. Data Flow & Pipeline Mechanics

Five sequential stages:

```text
[ Raw CSV Catalog ]
        │
        ▼
[ 1. DataLoader ] ──► Maps columns, validates schema, then cleans and normalizes genres
        │
        ▼
[ 2. FeaturePipeline ] ──► StandardScaler (audio), OneHotEncoder (8 genres), block scaling
        │
        ▼
[ 3. VectorBuilder ] ──► Applies weights and concatenates blocks into one matrix
        │
        ▼
[ 4. KNN Engine ] ──► Cosine brute-force index; neighbours of the query, query excluded by row ID
        │
        ▼
[ 5. Post-Processing ] ──► Artist cap, similarity threshold; pool doubles if too few rows survive
        │
        ▼
[ Output Recommendations ]
```

### Stage Breakdown

1. **Ingestion (`data_loader.py`, `cache.py`)**
   - `load_csv_catalog(path)` checks the file exists, reads only recognized columns, applies `map_columns()` (raw header -> canonical name via `COLUMN_ALIASES`, case/spacing-insensitive; two headers mapping to the same field raises rather than guessing), runs `validate_catalog()` (required columns present, non-empty; a catalog with none of the 5 audio columns gets a specific message), then `clean_catalog()`.
   - `main.py` wraps every load in `cache.load_or_build()`: on a cache hit (fingerprint of source file path/size/mtime + load params + `GENRES`/`AUDIO_FEATURES` matches an existing file under `data/processed/`), the cleaned catalog is unpickled directly, skipping ingestion entirely. `--no-cache` disables this; `--refresh-cache` forces a rebuild.
   - **Two-dataset alternative**: `load_merged_catalog(identity_path, audio_path)` runs `load_identity_and_genre(identity_path)` (needs only `song_name`/`artist`/`genre`, no audio required) and `load_audio_source(audio_path)` (needs `song_name`/`artist`/the 5 audio columns; ignores a `genre` column if present) separately, then `merge_catalogs(...)` inner-joins them on a case/space-insensitive `(song_name, artist)` key. The merged result is the *intersection*, not the sum, of the two sources -- match counts are logged, and an empty result raises. `fuzzy=True` (CLI: `--fuzzy-merge`) adds two more passes over what the exact key misses, blocked by primary artist (`config.ARTIST_SPLIT_PATTERN`): same artist + exact title, then same artist + fuzzy title above an acceptance threshold (`difflib.SequenceMatcher` ratio). That threshold is **auto-calibrated by default** from this file pair's own score distribution (`_auto_fuzzy_threshold`, principle 13) -- `--fuzzy-threshold` left unset means "calibrate it," not "use `FUZZY_TITLE_THRESHOLD`"; passing a value explicitly overrides with a fixed threshold instead. An ambiguous (multi-way-tied) candidate is skipped and logged, never guessed. CLI: `--data` + `--audio-data` [`--fuzzy-merge` [`--fuzzy-threshold`]].
   - Required columns after mapping: `song_name`, `artist`, `genre`, `tempo`, `danceability`, `energy`, `acousticness`, `valence`.
   - Cleaning: strips text; drops rows missing title/artist; coerces numbers; treats `tempo <= 0` as invalid; drops rows with invalid audio features; maps genres onto the 8 categories via `GENRE_ALIASES` (e.g. Genius dataset tags `rap`->Hip-Hop, `rb`->R&B; `misc` is not a genre and is dropped); drops case-insensitive duplicate (title, artist) pairs; resets the index.
   - Unmappable genres follow `UNKNOWN_GENRE_POLICY`: `"drop"` (default), `"error"` or `"keep"` (zero genre vector).

2. **Preprocessing (`preprocessing.py`)**
   - **Audio** (`tempo`, `danceability`, `energy`, `acousticness`, `valence`): `StandardScaler` ($\mu=0, \sigma=1$), then $\div\sqrt{5}$.
   - **Genre**: `OneHotEncoder(categories=[GENRES], handle_unknown="ignore")`. Canonical-genre check first; a missing genre becomes an all-zero row. The catalog's genre block is never additionally scaled (a one-hot row already has squared length 1, matching the audio block *after* its own scaling) -- `transform_track()` must not scale it either, since both feed the same index (see §6's fixed-bug entry).
   - **`transform_track(audio_values, genre)`**: scores a track that may not be in the catalog (e.g. a new release) using the already-fitted scaler/encoder (`.transform()`, never `.fit_transform()`, so a query can't shift what "similar" means for the index). Feeds `KNNMusicRecommender.recommend_for_track()` / CLI `--query-track`.

3. **Vector Construction (`features/vector_builder.py`)**
   - `VectorBuilder.resolve_weights(w_audio, w_genre)` turns the user-facing `(w_audio, genre strictness)` into `(audio_weight, internal_genre_weight, exact)`. `exact=True` (strictness >= 2) drops the genre block from the vector entirely -- the hard filter in stage 4 already guarantees every candidate shares the genre, so weighting it further would be redundant. Rejects `w_audio=0` combined with exact matching (nothing left to rank candidates within the genre) and the all-zero-weights case.
   - `validate_weights`/`build_matrix`: finite, non-negative, not all zero; multiplies each block by its resolved weight and horizontally stacks them (row counts verified).

4. **Nearest Neighbor Search (`models/knn_recommender.py`)**
   - Title lookup is case-insensitive. No match raises `TrackNotFoundError` (with close-title suggestions); several matches raise `AmbiguousTrackError` until an artist is given.
   - **Soft matching** (strictness < 2): `NearestNeighbors(metric="cosine", algorithm="brute")`, cached per weight set. Queries `k = \min(\text{top\_k}+1, N)` neighbours and skips the row whose ID equals the query's (never "the first result"), then keeps `top_k`.
   - **Exact genre matching** (strictness >= 2): candidates are filtered to rows sharing the query's genre *before* any distance computation (`_exact_genre_search`), then ranked by cosine distance on audio alone within that subset. Returns fewer than `top_k` rows if the genre has fewer tracks than requested -- exact means exact, never topped up from another genre. Raises if the query track (or `--query-track`'s given track) has no genre, since there's nothing to filter on.
   - Returns numeric columns: `Similarity Score` (percent) and `Cosine Distance`.

5. **Post-Processing (`postprocessing.py`, `pipeline.py`)**
   - Similarity: $\text{Similarity} = \max(0, (1 - d) \times 100)$. Features are centered by standardization, so $d$ ranges over $[0, 2]$ and this is a *relative* match score, not a probability.
   - `apply_business_rules`: `min_similarity_pct` threshold and a per-artist cap (case-insensitive; `None` disables it).
   - `fetch_recommendations` over-fetches `top_k * CANDIDATE_MULTIPLIER` candidates and doubles the pool until `top_k` rows survive or the whole catalog was searched.
   - `format_for_display` renders `85.3%` and 4-decimal distances at print time only.

6. **Evaluation (`evaluation.py`)**
   - `evaluate(recommender, catalog_df, n_queries, top_k, ...)` samples `n_queries` random catalog rows and runs each through the real `fetch_recommendations()` path (same artist cap / threshold as a normal query). No relevance/interaction labels exist for either target dataset, so every metric is a self-consistency or coverage check, not precision: genre match rate (share of results sharing the query's genre -- verified to track `w_genre` directly, see README), intra-list diversity (mean pairwise cosine distance *among the results themselves*), catalog coverage (unique tracks ever recommended / catalog size), tie rate (share of results at an exact-distance tie). Queries that error or return nothing are counted as skipped, not folded into the rates. CLI: `--evaluate` [`--eval-queries` `--eval-top-k` `--eval-seed`].
   - `compare_weight_settings(recommender, catalog_df, weight_settings, ...)` runs `evaluate()` once per `(w_audio, w_genre)` pair, reusing the same `random_state` (hence the same sampled queries) across every setting so the comparison isolates the weights' effect. CLI: `--eval-sweep "w_audio,w_genre ..."` (overrides `--w_audio`/`--w_genre`, implies `--evaluate`).
   - `calibrate_genre_midpoint(recommender, catalog_df, ...)` (principle 12): measures the baseline genre-match rate with `w_genre=0` (audio only), then bisection-searches the internal genre weight that makes strictness=1's real measured rate land `target_fraction` (default 0.5) of the way from that baseline to 100%, using `KNNMusicRecommender.genre_match_rate_at_raw_weight` (bypasses strictness resolution entirely, so calibration doesn't depend on the recommender's current `genre_midpoint_weight`). Falls back to the static `config.GENRE_MIDPOINT_WEIGHT` with `degenerate: True` if the baseline is already ~100% (audio alone already isolates one genre) or if any candidate weight during the search returns no results for every sampled query. `main.py`'s `build_recommender` runs this on every load by default (cached in `cache.py` separately from the catalog, keyed by the catalog's fingerprint plus the calibration hyperparameters) and sets it on the `KNNMusicRecommender` before any query runs; `--no-genre-calibration` skips it.

---

## 4. Key Implementation Guidelines

- **Never hardcode datasets**: load via `DataLoader.load_csv_catalog(file_path)`; the CLI takes `--data`.
- **Single source of truth**: genres, genre aliases, column aliases, features, weight keys (`w_audio`, `w_genre`) and defaults live in `src/config.py` as module constants (`from src.config import GENRES`). Pass `categories=[GENRES]` to `OneHotEncoder` so column counts never shift.
- **Validate before cleaning**: schema errors must surface as `ValueError`, never as a `KeyError` from a later step.
- **Identify tracks by row ID, not position in a result list**: ties and duplicate vectors make "drop the first neighbour" incorrect.
- **Keep numbers numeric** until display.
- **One weighting implementation**: `VectorBuilder`. `FeaturePipeline.build_feature_matrix` only delegates to it.

---

## 5. Not Yet Implemented / Roadmap

- **Genre strictness calibration is catalog-specific, and now handled automatically**: `GENRE_MIDPOINT_WEIGHT` (0.1) was calibrated on one specific catalog and does not transfer to another with a different genre distribution or size -- confirmed directly (that fixed weight gave ~79-82% same-genre at strictness=1 on the catalog it was NOT tuned for, well above the true ~74% midpoint measured there). This is no longer a manual-recalibration burden: `evaluation.calibrate_genre_midpoint` (principle 12, §3.6) now measures the real per-catalog value automatically, on by default, cached, skippable with `--no-genre-calibration`. The static constant survives only as the degenerate-case/no-result fallback.
- **Fuzzy merge coverage**: even with the threshold auto-calibrated (principle 13), it's still a single acceptance cutoff for the whole file pair, so it can't simultaneously be lenient about one kind of spelling difference and strict about another within the same pair. Confirmed directly: `"Song 7"` vs `"Song 7 (Remix)"` scores `0.6`, below the static `0.85` fallback and often below what a real calibration run lands on too (depends on the pair's actual score distribution) -- recoverable with an explicit lower `--fuzzy-threshold`, at the cost of more risk of matching the wrong same-artist track. No per-row or adaptive-per-candidate threshold exists.
- **`key` (pitch class) excluded on purpose**: the confirmed audio source (Kaggle `saichaitanyareddyai/spotify-tracks-dataset-audio-features`) has a `key` column, but it's circular (0 and 11 are adjacent), so `StandardScaler` would misrepresent it as a straight numeric line. Never added to `AUDIO_FEATURES`; dropped automatically at read time. Would need one-hot or sin/cos encoding to add properly.
- **Lyric sentiment (cut)**: there was no realistic source for it across the datasets considered, so the block, its weight (`w_lyrics`) and its tests were removed rather than left half-wired.
- **Dimensionality reduction (cut)**: the vector is now 13 columns (5 audio + 8 genre), PCA would scramble the blocks the weights act on, and the old reducer had no `transform()`. Revisit only if high-dimensional features (e.g. lyric embeddings) are added.
- **Genre depth**: multi-hot genres; broader label mapping for 100+ label datasets.
- **More audio features** (loudness, speechiness, instrumentalness, liveness, mode).
- **True precision evaluation**: would need real relevance/interaction labels, which don't exist for either target dataset; `--evaluate`'s metrics are self-consistency/coverage checks, not this (see §3.6).
- Multi-seed queries, fuzzy search UI, approximate nearest neighbours for very large catalogs.

---

## 6. Changes From the Original Blueprint

| Original | Now |
|---|---|
| "Six sequential stages" | Five (diagram and breakdown agree) |
| `Config.GENRES` class access | Module constants: `from src.config import GENRES` |
| Genre label `Hip-Hop` in the guide, `Hiphop` in code | `Hip-Hop` everywhere, aliases for other spellings |
| Example file `spotify_catalog.csv` | Default `data/raw/songs.csv` (or `--data`) |
| Post-processing "strips query (index 0)" | k-NN stage excludes the query by row ID |
| Post-processing "deduplication" | De-duplication happens in the loader; post-processing does artist cap and threshold |
| Required columns unspecified | Listed in Stage 1 |
| `pipeline.py`, `dimensionality.py` absent | `pipeline.py` documented; `dimensionality.py` and the TF-IDF/sentiment lyric helper retired to `_archive/` |
| `Similarity` and `Cosine distances` as formatted strings | Numeric columns; formatting only at display |
| Lyric sentiment block (`w_lyrics`, `sentiment_score`) | Removed: no realistic source found. Genres extended to 8 (added R&B) for the Genius dataset's `rb` tag |
| Fixed CSV column names | `COLUMN_ALIASES` maps raw headers (`title`, `tag`, ...) onto the canonical schema |
| Single-file ingestion only | `load_merged_catalog()` supports a two-file genre+audio merge (`--data` + `--audio-data`, optional `--fuzzy-merge`); Million Song Dataset considered and rejected (HDF5 format, broken danceability/energy, no genre field) |
| Audio source unspecified | Confirmed: Kaggle `saichaitanyareddyai/spotify-tracks-dataset-audio-features` (~114k tracks). Its columns already match `COLUMN_ALIASES`/`AUDIO_FEATURES` with zero config changes; `key` deliberately excluded (see §5) |
| No persistence | Cleaned catalog cached under `data/processed/`, fingerprinted on source file(s) + load params + config (`src/cache.py`); on by default, `--no-cache`/`--refresh-cache` to control it, automatic size-budget eviction (`CACHE_MAX_TOTAL_SIZE_MB`, oldest-first, across catalog and calibration files together) keeps the directory from growing unbounded, `--list-cache`/`--clear-cache` for manual inspection/full clearing |
| No evaluation | `--evaluate`: genre match rate, intra-list diversity, catalog coverage, tie rate -- self-consistency checks, not precision against real feedback (§3.6). `--eval-sweep` compares several weight settings on the same sampled queries |
| Single-file merge matching only | `--fuzzy-merge`: artist-blocked exact-title and fuzzy-title passes over what the exact key misses, threshold auto-calibrated by default from the file pair's own data (§3.1, principle 13) |
| Genre weight was an unbounded multiplier | `w_genre` is a 0-2 genre strictness dial (0 = ignore, 1 = balanced default, >=2 = exact hard filter); verified on the real 31k-track catalog to move genre-match rate monotonically from ~50% to 100% across the scale (§5) |
| "Balanced" (`w_genre=1`) was a fixed constant tuned on one catalog | Calibrated automatically per catalog by default (`evaluation.calibrate_genre_midpoint`, principle 12), cached separately from the catalog, skippable with `--no-genre-calibration`; the fixed constant survives only as the degenerate/no-result fallback |
| No way to score a track outside the catalog | `--query-track` / `recommend_for_track()` + `FeaturePipeline.transform_track()` (§3.1-2) |
| *(bug, not a blueprint change)* `transform_track()` scaled the query's genre vector by `1/sqrt(8)`; the catalog's genre block was never scaled | Fixed: genre block is never passed through `_block_scale` in either path. Caught by a round-trip test (a `--query-track` call matching an existing row should reproduce that row's vectors exactly) |
| *(bug, not a blueprint change)* `--fuzzy-threshold` defaulted to a concrete float (`FUZZY_TITLE_THRESHOLD`), not `None` -- auto-calibration (principle 13) only triggers on `None`, so it was unreachable from the CLI despite being fully implemented and correct when called directly | Fixed: flag now defaults to `None`, threaded as `Optional[float]` through every call site. Caught by inspection (no test exercised the literal default), then regression-tested: a real CLI run omitting the flag now logs auto-calibration; reverting the fix makes that same test fail, showing the static default was used instead |
