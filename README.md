# Music Recommender

Content-based song recommender. Each track becomes a weighted vector of audio
features and genre; recommendations are the nearest tracks by cosine distance
(k-NN).

## Run

Run everything from this folder (imports use the `src` package).

```bash
pip install -r requirements.txt

python main.py                                   # interactive prompts
python main.py --song "Blinding Lights" --top_k 5
python main.py --song "Home" --artist "Alice"    # disambiguate shared titles
python main.py --song "Home" --w_genre 0          # genre ignored entirely
python main.py --song "Home" --w_genre 2          # exact genre matches only
python main.py --song "Home" --max_per_artist 2 --min_similarity 30 --no_prompt
python main.py --data path/to/other.csv --song "Home"
python main.py --song "Home" --data identity.csv --audio-data audio.csv   # two-dataset merge, see below
python main.py --song "Home" --data identity.csv --audio-data audio.csv --fuzzy-merge
python main.py --data identity.csv --audio-data audio.csv --evaluate       # diagnostics, see below
python main.py --data identity.csv --audio-data audio.csv --eval-sweep "1,1 0.5,2 2,0.5"  # compare weights
python main.py --list-cache                        # see what's cached
python main.py --clear-cache                        # delete every cached file (catalog + calibration)
python main.py --song "Home" --data catalog.csv --no-genre-calibration  # skip per-catalog calibration
python main.py --data catalog.csv --query-track --track-tempo 120 --track-danceability 0.6 \
    --track-energy 0.6 --track-acousticness 0.3 --track-valence 0.5 --track-genre Pop
python main.py --song "Home" --debug             # show full Python traceback on error
```

`--no_prompt` never asks questions (uses flags and defaults; requires `--song`).
`--debug` prints full tracebacks for caught errors and turns on `DEBUG` logging.
Exit codes: `0` = success, `1` = error (missing dataset, invalid flags/input, prompt EOF), `130` = cancelled (`Ctrl+C`).
Defaults live in `src/config.py`.

## Tests

No dataset is needed; tests build small synthetic catalogs. Standard library only.

```bash
python -m unittest -v
```

## Data

The catalog is loaded from `--data` if provided. If `--data` is omitted, the CLI
automatically selects the first existing file in `data/raw/` from default candidates
(`songs.csv`, then `spotify-tracks-dataset-detailed.csv`). Other files in `data/raw/`
(like `ds2.csv`, which lacks audio features) are never auto-selected. If no candidate
exists, specify `--data <path>` explicitly. Internally the pipeline needs these columns:

| Column | Notes |
|---|---|
| `song_name`, `artist` | Text. Rows missing either are dropped. Duplicates (case-insensitive title + artist) are deterministically resolved (preferring mapped canonical rows, majority genre vote, then fixed canonical priority). |
| `genre` | Mapped onto `Pop, Rock, Hip-Hop, Country, EDM, Jazz, Classical, R&B`. Over 60 sub-genre labels (e.g. `house`, `techno`, `metal`, `punk`, `synth-pop`, `k-pop`, `r-n-b`, `soul`, `funk`, `bluegrass`, `opera`, `trip-hop`) are mapped to their canonical parents (see `GENRE_ALIASES` in `src/config.py`). |
| `tempo`, `danceability`, `energy`, `acousticness`, `valence` | Numeric. Rows with missing/non-numeric values, or `tempo <= 0`, are dropped. |

Tracks whose genre cannot be mapped are **dropped** by default (a warning and funnel summary log detail what was removed). Change `UNKNOWN_GENRE_POLICY` in `src/config.py` to `"keep"` (zero genre vector) or `"error"`. On non-cached builds, a full funnel log records: raw rows, missing/invalid, unmapped genres, duplicates collapsed, and final retention.

### Using a CSV with different column names

Your CSV doesn't need those exact header names. `src/config.py` has
`COLUMN_ALIASES`, e.g. `"tag": "genre"`, `"title": "song_name"`, matched
case-insensitively with spaces/hyphens treated as underscores. Columns that
are neither canonical nor aliased are read from the file but otherwise
ignored (so a large `lyrics` column, for instance, is never loaded into the
audio/genre pipeline). Add an entry to `COLUMN_ALIASES` for any header your
dataset uses that isn't already covered.

### This project doesn't (yet) work on a lyrics-only dataset alone

The Kaggle dataset at
`kaggle.com/code/carlosgdcj/song-lyrics` (built on
`carlosgdcj/genius-song-lyrics-with-language-information`, the "5 Million
Song Lyrics Dataset") has columns `title, tag, artist, year, views, features,
id, language*, lyrics` — genre and lyrics text, **no audio features**
(`tempo`, `danceability`, `energy`, `acousticness`, `valence`). `tag` values
are `pop, rock, rb, rap, country, misc`; `rb` and `rap` are mapped (to `R&B`
and `Hip-Hop`), and `misc` is correctly dropped as not a real genre.

The Million Song Dataset (`millionsongdataset.com`) isn't used here: it ships
as per-track HDF5 files (280GB full / 1.8GB for the 10k-track subset), not
CSV, and its own field list documents `danceability`/`energy` as "0 =>
not analyzed" for effectively the whole dataset — real columns, fake data.
Using them would be worse than not having them (a constant sails through
validation as if it were signal). It also has no genre field; that would need
a separate companion dataset (tagtraum, Top MAGD, or Last.fm tags).

`COLUMN_ALIASES` already maps `title`/`tag` for the Genius dataset, but audio
is the primary signal the k-NN search runs on, so loading a lyrics-only file
alone still raises a clear error rather than silently running on genre alone
(see "Why genre alone doesn't work" below). Use the two-dataset merge instead.

### Two-dataset merge: identity+genre from one CSV, audio from another

The two datasets this project targets:
- **Identity + genre**: Kaggle `carlosgdcj/song-lyrics` / `carlosgdcj/genius-song-lyrics-with-language-information` ("5 Million Song Lyrics Dataset"). Columns `title, tag, artist, year, views, features, id, language*, lyrics`; no audio.
- **Audio features**: Kaggle `saichaitanyareddyai/spotify-tracks-dataset-audio-features` (~114k tracks, a re-upload of the well-known `maharshipandya/-spotify-tracks-dataset`). Columns `Unnamed: 0, track_id, artists, album_name, track_name, popularity, duration_ms, explicit, danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence, tempo, time_signature, track_genre`.

Both already work with **no config changes**: `track_name`/`artists`/`track_genre` are already in `COLUMN_ALIASES`, and `tempo`/`danceability`/`energy`/`acousticness`/`valence` are already the exact raw column names Spotify uses. Every other column on the audio side (`key`, `loudness`, `popularity`, ...) is simply never read — `key` in particular was deliberately left out (see below), not overlooked. `track_genre` on the audio side is read but ignored: genre always comes from the identity file. This was verified end-to-end against synthetic data built to match both schemas exactly (21 columns on the audio side, including the stray `Unnamed: 0` index column pandas' `to_csv` sometimes leaves behind), not just asserted.

```bash
python main.py --song "Some Song" --data song_lyrics.csv --audio-data spotify_tracks_dataset_audio_features.csv
```

`DataLoader.load_merged_catalog(identity_path, audio_path)` is what runs
under the hood:
1. `load_identity_and_genre(identity_path)` — needs only `song_name`,
   `artist`, `genre` (after column mapping); no audio columns required.
2. `load_audio_source(audio_path)` — needs `song_name`, `artist`, and the 5
   audio columns; a `genre` column here, if present, is read but ignored —
   genre always comes from the identity source.
3. `merge_catalogs(...)` — inner-joins the two on a case/space-insensitive
   `(song_name, artist)` key, logs how many identity rows matched, and raises
   if nothing matched at all.

**The merged catalog is the intersection, not the sum.** With the real files
you get at most ~114k, and fewer once titles/artists are spelled differently
between the two files (`feat.`, punctuation, casing all cause logged misses
under the exact-normalized match; `--fuzzy-merge` recovers some, not all, of
these -- see below). Check the "Matched N of M" log line to see the actual
yield before assuming the merge worked as hoped.

One confirmed instance of this: the Spotify dataset's `artists` column is
`;`-separated for collaborations (`"Artist A;Artist B"`), while the Genius
dataset lists one artist per track. A featured collaborator present in one
file and not the other breaks the exact-match key (fixed by `--fuzzy-merge`'s
same-artist-prefix pass, below), and that track is otherwise silently dropped
from the merge (tested directly: a track with `"Artist 3;Featured Guest"` on
one side and `"Artist 3"` on the other did not match without it). Check the
match-count log line; a lower-than-expected match rate is often this, not a bug.

### Fuzzy merge matching

`--fuzzy-merge` runs two more passes, blocked by *primary artist* (the first
name before `;`, `,`, `&`, `/`, `feat.`, `ft.` or `x` -- see
`config.ARTIST_SPLIT_PATTERN`) so cost stays close to O(unmatched rows), not
O(n×m):
1. Same primary artist, exact title -- recovers the multi-artist-field case
   above (`"Artist 3;Featured Guest"` vs `"Artist 3"`).
2. Same primary artist, fuzzy title above an acceptance threshold (a ratio in
   `(0, 1]` from `difflib.SequenceMatcher`) -- recovers small typos and
   punctuation differences. The threshold is **auto-calibrated by default**
   from this file pair's own score distribution (see "Fuzzy threshold
   auto-calibration" below), not a fixed `0.85` -- pass `--fuzzy-threshold`
   to override with a fixed value instead.

A candidate with more than one equally-good match is skipped and logged,
never guessed, and each audio row is used at most once.

**A fixed threshold is conservative and will miss suffix-style differences on
purpose.** Tested directly: `"Song 7"` vs `"Song 7 (Remix)"` scores `0.6` on
this ratio -- below the static `0.85` fallback -- so a plain remix or version
suffix is *not* recovered at that threshold unless you pass `--fuzzy-threshold
0.6` (or similar) explicitly. Lowering it trades recall for precision risk: a
shorter or more generic title becomes more likely to match the wrong track by
the same artist. There's no single right threshold; check the "N exact + N
fuzzy" log line and spot-check a few matches after changing it, rather than
assuming a lower number is strictly better.

### Fuzzy threshold auto-calibration

Leaving `--fuzzy-threshold` unset (the default) doesn't use a fixed value at
all: `DataLoader._auto_fuzzy_threshold` calibrates it from this file pair's
own data. For every unmatched identity row with at least one same-primary-
artist audio candidate (but no exact title match among them), it takes the
best fuzzy-title ratio. Across many rows, genuine title variants and
coincidental best-matches (nothing in the block really matches) tend to
separate into two clusters -- the threshold is set at the midpoint of the
single biggest gap between consecutive scores, restricted to
`AUTO_FUZZY_SEARCH_RANGE` (default `(0.5, 0.97)`) so a stray very-low or
near-1.0 score can't distort it. Two real runs, not invented examples:

```
# a clear gap found (two genuinely separated score clusters)
INFO: Auto-calibrated fuzzy title threshold: 0.758 (gap of 0.373 between 0.571 and 0.944, 50 candidate score(s)).

# no gap stood out -- falls back rather than guessing from weak signal
INFO: Could not auto-calibrate a fuzzy title threshold (no clear separation); using the static default 0.85.
```

It also falls back to the static default (`FUZZY_TITLE_THRESHOLD`, `0.85`)
when there are fewer than `AUTO_FUZZY_MIN_SAMPLES` candidate scores to work
with. Either fallback still runs the merge -- it never blocks on a threshold
it couldn't calibrate.

`key` (pitch class, 0–11) is deliberately **excluded**, even though the
Spotify dataset has it: it's circular (11 is musically closer to 0 than to 6),
and `StandardScaler` would treat it as a straight numeric line, misrepresenting
it. It was never added to `AUDIO_FEATURES`, so it's dropped automatically at
read time along with every other column the pipeline doesn't need. Adding it
later would need either one-hot encoding (like genre) or a sin/cos transform.

### Why genre alone doesn't work

With no audio and no lyrics-text features, the vector is just an 8-dim
genre one-hot. Cosine distance between two tracks of the *same* genre is then
exactly 0 (identical unit vectors) — every same-genre track ties at 100%
similarity, and the ranking within a genre is arbitrary row order, not a real
recommendation. This is why loading a lyrics-only file alone is blocked
rather than silently degrading to this.

## Catalog cache

Parsing and cleaning a multi-million-row CSV (or a fuzzy merge over one) is
the dominant cost in this pipeline; caching is **on by default** (disable with
`--no-cache`) and stores the cleaned catalog DataFrame -- not the fitted
scaler/encoder, which are cheap to refit -- under `data/processed/` as a
pickle file, one per distinct (source files, load parameters) combination.

The cache key (see `src/cache.py`) is a fingerprint of each source file's
resolved path, size and mtime, the load parameters (`--audio-data`,
`--fuzzy-merge`, `--fuzzy-threshold`), and the current `GENRES`/`AUDIO_FEATURES`
from `config.py`. Editing the source CSV, changing these flags, or changing
`config.py` all produce a different fingerprint -- a stale cache is never
silently reused; verified directly by touching a source file between two runs
and confirming the second run rebuilt rather than reused the first's cache.
`--refresh-cache` forces a rebuild even when a matching cache exists (useful
if you don't trust one, or changed something the fingerprint doesn't cover).

Old cache files used to accumulate forever; they no longer do by default. A
normal run writes **two** cache files, not one: the cleaned catalog
(`catalog_*.pkl`) and, unless `--no-genre-calibration` was given, the genre
midpoint calibration result (`genre_midpoint_*.pkl` -- see "Genre midpoint
calibration" above). After each write, if the cache directory's total size
exceeds `config.CACHE_MAX_TOTAL_SIZE_MB` (default 500 MB), the **oldest**
files by modified time -- across both kinds together, not one kind first --
are deleted until it's back under budget. The file just written is never
evicted by its own write, even if it alone exceeds the budget; it becomes
eligible once something newer exists. Set `CACHE_MAX_TOTAL_SIZE_MB = 0` (or
negative) in `config.py` to disable eviction and let everything accumulate,
as before. Eviction failing for any reason never undoes a successful cache
write (verified directly: a forced eviction error still leaves the just-written
file on disk, readable on the next run) -- it's housekeeping, not correctness.

`--list-cache` shows every cached file of both kinds together, with its size
and modified time; `--clear-cache` deletes all of them in one go regardless
of kind, for when you want the directory empty rather than just under
budget. Both exit immediately without loading any catalog (verified
directly: `--clear-cache` still works even when `--data` points at a file
that doesn't exist).

**Scale**: measured on synthetic data, a 1M-row identity file merged against a
100k-row audio file loads in ~6s with the exact match and ~13s with
`--fuzzy-merge`. Extrapolating linearly, a 5M-row file would take roughly
30-65s, paid once per cache miss. Not measured at the full ~9GB size or with
real-length lyrics text, so treat the extrapolation as an estimate.

## Querying a track that isn't in the catalog

`--query-track` finds the catalog's nearest tracks to a track described by
raw audio features (e.g. a brand-new or external release), rather than by
title lookup:

```bash
python main.py --data catalog.csv --query-track \
    --track-tempo 120 --track-danceability 0.6 --track-energy 0.6 \
    --track-acousticness 0.3 --track-valence 0.5 --track-genre Pop
```

Every `--track-<feature>` flag (one per `AUDIO_FEATURES` entry) is required;
`--track-genre` is optional (omit it for an all-zero genre vector, same as a
missing genre in the catalog). Unlike a normal query, there's no catalog row
to exclude by ID -- if the given track happens to coincide with a catalog
row, that row is returned like any other neighbour, not silently dropped.
Under the hood, `FeaturePipeline.transform_track()` runs the *already-fitted*
scaler/encoder (`.transform()`, never `.fit_transform()`), so a single query
can't shift what "similar" means for the indexed catalog.

## Evaluation

**No ground-truth relevance data exists for either target dataset** -- there
is no "listeners who liked X also liked Y" signal in the Genius lyrics dataset
or the Spotify audio-features dataset. `--evaluate` therefore reports
self-consistency and coverage diagnostics, not precision against real
feedback -- useful for comparing weight settings or catching regressions, not
for claiming recommendation "accuracy":

```bash
python main.py --data identity.csv --audio-data audio.csv --evaluate \
    --eval-queries 200 --eval-top-k 10
```

It samples `--eval-queries` random catalog tracks as queries, runs each
through the real `fetch_recommendations()` path (artist cap and similarity
threshold included, same as a normal query), and reports:

- **Genre match rate**: average share of a query's recommendations sharing
  its genre. `w_genre` is a 0-2 **genre strictness** dial, not a raw
  multiplier (see `config.py` section 4b) -- 0 ignores genre, 2 is a hard
  filter to exact genre matches, and values in between interpolate smoothly.
  What "1 = balanced" means in numbers is catalog-specific, so it's
  **calibrated per catalog by default** rather than fixed -- see "Genre
  midpoint calibration" below. On the real merged Genius+Spotify catalog
  (31,255 tracks), a real calibration run measured baseline (genre ignored)
  at 47.5% and tuned strictness=1 to land at 74.0% -- close to the true
  halfway point (73.8%) between that baseline and the guaranteed 100% at
  strictness=2, and notably lower than the ~79-82% an earlier, uncalibrated
  fixed weight gave on that same catalog. Exact numbers will differ on your
  catalog; that's the point.
- **Intra-list diversity**: average pairwise cosine distance between the
  recommended items themselves (not to the query), 0=identical, 2=opposite.
  A value near 0 across many queries means recommendations are near-duplicates
  of *each other* -- the degenerate genre-only case above, made measurable.
- **Catalog coverage**: fraction of the whole catalog that appears at least
  once across every result list combined -- does the system explore the
  catalog, or keep recommending the same few tracks.
- **Tie rate**: fraction of returned recommendations at an exact-distance tie
  (identical feature vectors) -- a "perfect" match that's likely meaningless.

Queries that error or return zero results (e.g. `--min_similarity` filtering
everything out for a thinly-populated genre) are counted as skipped and
excluded from the rates above, not silently folded in.

### Comparing weight settings: `--eval-sweep`

A single `--evaluate` report is a snapshot at one `(w_audio, w_genre)` pair;
`--eval-sweep` runs several through the *same* sampled queries (same
`--eval-seed`) and prints one row per setting, so differences in the table
are from the weights, not from a different random sample:

```bash
python main.py --data identity.csv --audio-data audio.csv \
    --eval-sweep "1,0 1,1 1,2 0,1" --eval-queries 80
```

Outputs a table like this (real run against the actual 31,255-track merged
catalog, 100 queries):

```
 w_audio  w_genre genre_match_rate intra_list_diversity catalog_coverage tie_rate  n_queries_used
     1.0      0.0            52.0%                 0.020            12.0%     0.0%             100
     1.0      1.0            82.0%                 0.028            11.9%     0.0%             100
     1.0      2.0           100.0%                 0.030            11.8%     0.0%             100
     0.0      1.0           100.0%                 0.000             0.2%   100.0%             100
```

The last row (`w_audio=0`, genre-only) is the degenerate case made concrete:
100% tie rate (every same-genre track is an exact distance-0 match to every
other -- cosine similarity only sees direction, and every row's vector is
now just a scaled copy of its genre's one-hot, so same-genre rows are
*identical* in direction regardless of the scalar), 0.000 diversity, and
coverage collapses to 0.2% because ties mean only a handful of the catalog's
~55%-Pop tracks can ever be the "nearest" to a Pop query. Note `w_audio=0`
with `w_genre=2` isn't a valid combination -- exact genre matching still
needs an audio weight above 0 to rank tracks *within* the genre, so that
pair raises an error instead of running (see "Genre strictness" below).
`--eval-sweep` overrides `--w_audio`/`--w_genre` and implies `--evaluate`
(no need to pass both). Takes space-separated `w_audio,w_genre` pairs; a
malformed pair is rejected by argparse before any catalog is loaded.

### Genre midpoint calibration

A fixed `w_genre=1` doesn't mean the same thing on two different catalogs:
how much genre nudges the ranking depends on the catalog's genre
distribution and size. By default, **every run calibrates this per catalog**
(`src.evaluation.calibrate_genre_midpoint`) instead of using the static
`config.GENRE_MIDPOINT_WEIGHT` fallback:

1. Measure the baseline genre-match rate with genre ignored entirely
   (`w_genre=0`, audio only).
2. Bisection-search (up to `GENRE_CALIBRATION_MAX_ITERS` iterations, default
   10) for the internal genre weight that makes strictness=1's real,
   measured genre-match rate land `GENRE_CALIBRATION_TARGET_FRACTION`
   (default `0.5`, i.e. literally halfway) between that baseline and 100%.
3. **Degenerate case**: if the baseline is already ~100% (e.g. the catalog
   is almost all one genre, so audio alone already picks it out), a
   calibrated weight can't mean anything -- falls back to the static
   `GENRE_MIDPOINT_WEIGHT` instead, flagged `degenerate: True`.
4. **No-result case**: if a candidate weight during the search produces zero
   results for every sampled query (not expected for any catalog past the
   size check, but handled rather than assumed away), it also falls back to
   the static default with `degenerate: True`, instead of returning an
   unverified weight as if it were real. (Regression-tested directly: a
   mocked mid-search failure used to silently return whatever weight it
   happened to be testing.)

The result is cached separately from the catalog itself (`genre_midpoint_*.pkl`
alongside `catalog_*.pkl` in `data/processed/` -- same `--no-cache`/
`--refresh-cache` controls, same fingerprinting), since it costs real time on
top of a plain catalog load: measured directly on the real 31,255-track
merged catalog, calibration alone took ~2.5s (default settings, `GENRE_CALIBRATION_N_QUERIES=60`);
expect more on a larger catalog or with more calibration queries.
`--no-genre-calibration` skips it entirely and uses the static fallback,
e.g. for a quick one-off query on a catalog you haven't calibrated (and
won't cache) yet:

```bash
python main.py --song "Some Song" --data catalog.csv --no-genre-calibration
```

Every run prints what happened -- this is a real run against the actual
31,255-track merged catalog, not a made-up example:

```
Genre midpoint calibrated: internal weight 0.0879 (baseline 47.5% -> target 73.8% -> achieved 74.0% same-genre, 9 iteration(s))
```

## Layout

```
main.py                     CLI entry point (flags + interactive prompts)
src/config.py                paths, genres/aliases, column aliases, weights, defaults
src/data_loader.py           load -> map columns -> validate schema -> clean/normalize; also
                              load_identity_and_genre / load_audio_source / merge_catalogs
                              (with fuzzy matching) / load_merged_catalog
src/cache.py                  disk cache for the cleaned catalog AND the genre-midpoint
                              calibration result, each keyed by its own source-file +
                              parameter + config fingerprint (see "Catalog cache" and
                              "Genre midpoint calibration" above); also automatic
                              size-budget eviction (CACHE_MAX_TOTAL_SIZE_MB) and
                              list_cache_files()/clear_cache() (--list-cache/--clear-cache)
src/preprocessing.py         StandardScaler + fixed-category OneHotEncoder (FeaturePipeline);
                              also transform_track() for a track outside the catalog
src/features/vector_builder.py   weight validation + weighted block concatenation
src/models/knn_recommender.py    title lookup, cached cosine k-NN index, self-exclusion by row ID,
                              recommend_for_track() for --query-track
src/postprocessing.py        artist cap, similarity threshold, display formatting
src/pipeline.py              search + post-process with automatic candidate-pool expansion
src/evaluation.py             --evaluate diagnostics (see "Evaluation" above); also
                              compare_weight_settings()/format_comparison() for --eval-sweep,
                              and calibrate_genre_midpoint()/format_calibration() for the
                              per-catalog genre midpoint (see "Genre midpoint calibration")
tests/                       unittest suite
_archive/                     retired code kept for reference; safe to delete
```

## Removed on purpose

- **Lyric sentiment**: there was no realistic source for it (no dataset in hand
  ships a usable sentiment score), so the block, its weight and its tests were
  removed rather than kept half-wired. See "lyrics-only dataset" above for the
  more general lyrics question.
- **TF-IDF lyrics**: the schema had no lyric text to build it from (and lyrics
  are copyrighted), and 10 word-frequency columns would add noise to an
  audio-feature vector.
- **PCA/SVD reduction**: the vector is only 13 columns (12 once R&B's slot is
  counted with the rest), reduction would scramble the blocks the weights act
  on, and the old reducer had no `transform()` for new queries. It only makes
  sense for high-dimensional inputs (embeddings), which this project doesn't
  use — revisit if that changes (see option 2 above).

## Fixed

- **`--fuzzy-threshold` defaulted to a concrete float (`FUZZY_TITLE_THRESHOLD`,
  `0.85`), not `None`.** Auto-calibration (`DataLoader._auto_fuzzy_threshold`)
  only runs when the threshold passed in is `None` -- a concrete value, however
  it got there, is treated as an explicit override. Since `main.py` always
  passed `args.fuzzy_threshold` straight through, and argparse always supplied
  *some* float for it, auto-calibration was unreachable from the CLI entirely:
  every `--fuzzy-merge` run silently used the static `0.85` fallback regardless
  of the file pair's actual score distribution, even though the calibration
  code itself was fully implemented and worked correctly when called directly.
  Fixed by defaulting the flag to `None` and threading `Optional[float]`
  through `load_catalog`/`run_recommender_pipeline`/`run_track_query`/
  `run_evaluation`. Caught by inspection (no test exercised the actual CLI
  default value), then regression-tested: a real subprocess run omitting
  `--fuzzy-threshold` now logs `"title threshold: auto-calibrated from the
  data"`; reverting the fix and rerunning the same test fails exactly there,
  with the log instead showing `"title threshold: fixed at 0.85"`.
- **`transform_track()` was scaling the query's genre vector, the catalog's
  genre block never was.** `_block_scale` divides by `sqrt(n_columns)` to
  bring the 5-column audio block down to the one-hot genre block's expected
  length of 1 — it should never touch the genre block itself. `transform_track`
  (used by `--query-track`) called it on the genre one-hot anyway, dividing a
  matched category's `1.0` by `sqrt(8)` (the genre count) down to `~0.354`
  while the catalog's own genre vectors stayed at `1.0` — silently shrinking
  genre's real contribution for every `--query-track` call. Caught by
  `tests/test_preprocessing.py`'s round-trip test (a `--query-track` call with
  the same values as an existing catalog row should reproduce that row's
  vectors exactly; it didn't, off by exactly `1/sqrt(8)` in the genre slot).

## How scoring works

1. Audio columns are standardized; genre is one-hot over the fixed genre list.
2. Each block is scaled so audio and genre have the same expected length
   (`NORMALIZE_BLOCKS`), then multiplied by its weight (`w_audio`, `w_genre`).
   A weight of 0 switches that block off.
3. Cosine distance `d` is converted to `Similarity = max(0, (1 - d) * 100)`.
   Features are centered by standardization, so this is a *relative* match
   score, not a probability.
4. The query track is excluded by row ID, then the artist cap and similarity
   threshold are applied. If too few rows survive, the candidate pool doubles
   until `top_k` rows are found or the whole catalog was searched.
