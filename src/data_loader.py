import difflib
import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIST_SPLIT_PATTERN,
    AUDIO_FEATURES,
    AUTO_FUZZY_MIN_GAP,
    AUTO_FUZZY_MIN_SAMPLES,
    AUTO_FUZZY_SEARCH_RANGE,
    COLUMN_ALIASES,
    FUZZY_TITLE_THRESHOLD,
    GENRE_ALIASES,
    GENRES,
    UNKNOWN_GENRE_POLICY,
)

logger = logging.getLogger(__name__)

TEXT_COLUMNS = ["song_name", "artist", "genre"]
REQUIRED_COLUMNS = TEXT_COLUMNS + AUDIO_FEATURES
UNKNOWN_GENRE_POLICIES = ("drop", "error", "keep")


def _column_key(name) -> str:
    """Normalize a column header: trimmed, lower-case, spaces/hyphens -> underscores."""
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


# Lookup of normalized header -> canonical column (canonical names + config aliases)
_COLUMN_LOOKUP = {_column_key(col): col for col in REQUIRED_COLUMNS}
_COLUMN_LOOKUP.update({_column_key(k): v for k, v in COLUMN_ALIASES.items()})


def _genre_key(value) -> str:
    """Lower-case and strip everything except letters/digits ('Hip-Hop' -> 'hiphop')."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


# Lookup of normalized label -> canonical genre (canonical names + config aliases)
_GENRE_LOOKUP = {_genre_key(genre): genre for genre in GENRES}
_GENRE_LOOKUP.update({_genre_key(k): v for k, v in GENRE_ALIASES.items()})


def _clean_text(series: pd.Series) -> pd.Series:
    """Convert to stripped strings; blanks and missing values become NaN."""
    cleaned = series.map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
    return cleaned.where(cleaned != "", np.nan)


def _track_key(df: pd.DataFrame) -> pd.Series:
    """Case/space-insensitive (song_name, artist) key, used for de-duplication and merging."""
    return (
        df["song_name"].astype(str).str.strip().str.lower()
        + "||"
        + df["artist"].astype(str).str.strip().str.lower()
    )


def _primary_artist_key(artist) -> str:
    """First name in a multi-artist field, normalized ('Artist A;Feat.' -> 'artist a')."""
    first = re.split(ARTIST_SPLIT_PATTERN, str(artist), maxsplit=1, flags=re.IGNORECASE)[0]
    return first.strip().lower()


def _title_key(title) -> str:
    return str(title).strip().lower()


def _auto_fuzzy_threshold(
    best_scores,
    search_range: Tuple[float, float] = AUTO_FUZZY_SEARCH_RANGE,
    min_samples: int = AUTO_FUZZY_MIN_SAMPLES,
    min_gap: float = AUTO_FUZZY_MIN_GAP,
    fallback: float = FUZZY_TITLE_THRESHOLD,
) -> Tuple[float, dict]:
    """
    Pick a fuzzy-title acceptance threshold from the empirical distribution of
    best-available match scores (one entry per unmatched row that had at least
    one same-primary-artist candidate), instead of a fixed manual dial -- see
    config.py section 11 for the reasoning. Returns (threshold, info), where
    info always has at least {"auto": True, "accepted": bool, ...}; `accepted`
    is False when falling back to the static default.
    """
    lo, hi = search_range
    in_range = sorted(s for s in best_scores if lo <= s <= hi)
    if len(in_range) < min_samples:
        return fallback, {
            "auto": True,
            "accepted": False,
            "reason": "too few candidate scores",
            "n_samples": len(in_range),
        }

    gaps = [in_range[i + 1] - in_range[i] for i in range(len(in_range) - 1)]
    gap_idx = max(range(len(gaps)), key=lambda i: gaps[i])
    gap_size = gaps[gap_idx]
    if gap_size < min_gap:
        return fallback, {
            "auto": True,
            "accepted": False,
            "reason": "no clear separation",
            "best_gap": gap_size,
            "n_samples": len(in_range),
        }

    threshold = (in_range[gap_idx] + in_range[gap_idx + 1]) / 2
    return threshold, {
        "auto": True,
        "accepted": True,
        "n_samples": len(in_range),
        "gap_size": gap_size,
        "gap_lo": in_range[gap_idx],
        "gap_hi": in_range[gap_idx + 1],
    }


def _check_unknown_genre_policy(on_unknown_genre: str) -> None:
    if on_unknown_genre not in UNKNOWN_GENRE_POLICIES:
        raise ValueError(
            f"on_unknown_genre must be one of {UNKNOWN_GENRE_POLICIES}, "
            f"got '{on_unknown_genre}'."
        )


class DataLoader:
    # ---- single-file loading (identity + genre + audio, all in one CSV) ----

    @staticmethod
    def load_csv_catalog(
        file_path: str, on_unknown_genre: str = UNKNOWN_GENRE_POLICY
    ) -> pd.DataFrame:
        """Read a CSV catalog, map its columns, validate its schema, then clean it."""
        df = DataLoader._read_mapped_csv(file_path)

        # Fail fast on schema problems before any cleaning touches the columns
        DataLoader.validate_catalog(df)

        return DataLoader.clean_catalog(df, on_unknown_genre=on_unknown_genre)

    # ---- two-file loading (identity+genre from one CSV, audio from another) ----

    @staticmethod
    def load_identity_and_genre(
        file_path: str, on_unknown_genre: str = UNKNOWN_GENRE_POLICY
    ) -> pd.DataFrame:
        """
        Load a catalog that supplies song identity and genre but not audio features
        (e.g. a large lyrics-only dataset). On its own this can't feed FeaturePipeline
        (which requires the audio columns); use it as the identity side of
        merge_catalogs()/load_merged_catalog().
        """
        _check_unknown_genre_policy(on_unknown_genre)
        df = DataLoader._read_mapped_csv(file_path)

        missing = [col for col in TEXT_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Dataset validation failed! Missing columns: {missing}.")
        if df.empty:
            raise ValueError("Dataset validation failed! The catalog has no rows.")

        df = df.reset_index(drop=True).copy()
        total_rows = len(df)
        dropped = {}

        for col in TEXT_COLUMNS:
            df[col] = _clean_text(df[col])

        df = DataLoader._drop_rows(
            df, df["song_name"].isna() | df["artist"].isna(), dropped, "missing song name or artist"
        )
        valid_unique_tracks = int(_track_key(df).nunique()) if not df.empty else 0
        df = DataLoader._normalize_genres(df, on_unknown_genre, dropped)
        df = DataLoader._resolve_duplicates(df, dropped)
        df = df.reset_index(drop=True)

        DataLoader._log_cleaning(dropped, total_rows, len(df), valid_unique_tracks)
        if df.empty:
            raise ValueError(
                f"No valid tracks remain after cleaning the catalog. Dropped rows: {dropped}"
            )
        return df[["song_name", "artist", "genre"]]

    @staticmethod
    def load_audio_source(file_path: str) -> pd.DataFrame:
        """
        Load a catalog that supplies song identity and audio features, e.g. a
        Spotify-style dataset. Genre, if present in this file, is read but ignored:
        merge_catalogs() always takes genre from the identity source. Used as the
        audio side of merge_catalogs()/load_merged_catalog().
        """
        df = DataLoader._read_mapped_csv(file_path)

        required = ["song_name", "artist"] + AUDIO_FEATURES
        missing = [col for col in required if col not in df.columns]
        if missing:
            message = f"Dataset validation failed! Missing columns: {missing}."
            if all(col in missing for col in AUDIO_FEATURES):
                message += " None of the audio features were found in this file."
            raise ValueError(message)
        if df.empty:
            raise ValueError("Dataset validation failed! The catalog has no rows.")

        df = df.reset_index(drop=True).copy()
        total_rows = len(df)
        dropped = {}

        for col in ("song_name", "artist"):
            df[col] = _clean_text(df[col])
        for col in AUDIO_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if "tempo" in AUDIO_FEATURES:
            df.loc[df["tempo"] <= 0, "tempo"] = np.nan

        df = DataLoader._drop_rows(
            df, df["song_name"].isna() | df["artist"].isna(), dropped, "missing song name or artist"
        )
        df = DataLoader._drop_rows(
            df, df[AUDIO_FEATURES].isna().any(axis=1), dropped, "missing or invalid audio features"
        )
        valid_unique_tracks = int(_track_key(df).nunique()) if not df.empty else 0
        df = DataLoader._resolve_duplicates(df, dropped)
        df = df.reset_index(drop=True)

        DataLoader._log_cleaning(dropped, total_rows, len(df), valid_unique_tracks)
        if df.empty:
            raise ValueError(
                f"No valid tracks remain after cleaning the catalog. Dropped rows: {dropped}"
            )
        return df[["song_name", "artist"] + AUDIO_FEATURES]

    @staticmethod
    def merge_catalogs(
        identity_df: pd.DataFrame,
        audio_df: pd.DataFrame,
        fuzzy: bool = False,
        fuzzy_title_threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Inner-join an identity+genre catalog with an audio-features catalog on a
        case/space-insensitive (song_name, artist) key. song_name/artist/genre come
        from identity_df; audio columns come from audio_df. The result is the
        *intersection* of the two, not their combined size -- logs how many
        identity rows matched. Raises if nothing matched (mismatched title/artist
        formatting between sources -- "feat.", punctuation, casing -- is the usual cause).

        fuzzy: after the exact match, also try two passes blocked by primary artist
        (see config.ARTIST_SPLIT_PATTERN) -- same artist + exact title (catches
        multi-artist field differences), then same artist + fuzzy title above an
        acceptance threshold (catches remix/typo differences). A candidate with
        more than one equally-good match is skipped and logged, never guessed.
        Cost is close to O(unmatched rows), not O(n*m), but is still an extra pass
        over whatever remains unmatched after the exact key, so very low exact-match
        rates make it slower.

        fuzzy_title_threshold: the fuzzy-title acceptance cutoff. Left as None (the
        default), it's calibrated from this file pair's own score distribution
        instead of a fixed dial (see config.py section 11 / _auto_fuzzy_threshold);
        pass a float in (0, 1] to override with a fixed threshold, as before.
        """
        identity = identity_df.copy()
        audio = audio_df.copy()
        identity["_key"] = _track_key(identity)
        audio["_key"] = _track_key(audio)

        audio_lookup = audio.drop_duplicates("_key", keep="first").set_index("_key")
        matched_mask = identity["_key"].isin(audio_lookup.index)

        merged = identity.loc[matched_mask, ["song_name", "artist", "genre", "_key"]].join(
            audio_lookup[AUDIO_FEATURES], on="_key"
        )
        merged = merged.drop(columns="_key").reset_index(drop=True)
        exact_matched = len(merged)

        fuzzy_matched = 0
        if fuzzy:
            unmatched_identity = identity.loc[~matched_mask].drop(columns="_key")
            unmatched_audio = audio.loc[~audio["_key"].isin(set(identity.loc[matched_mask, "_key"]))].drop(
                columns="_key"
            )
            fuzzy_rows, ambiguous, fuzzy_info = DataLoader._fuzzy_match(
                unmatched_identity, unmatched_audio, fuzzy_title_threshold
            )
            fuzzy_matched = len(fuzzy_rows)
            if fuzzy_matched:
                merged = pd.concat([merged, fuzzy_rows], ignore_index=True)
            if ambiguous:
                logger.warning(
                    "Skipped %d fuzzy match candidate(s) with more than one equally good option.",
                    ambiguous,
                )
            if fuzzy_info.get("auto"):
                if fuzzy_info.get("accepted"):
                    logger.info(
                        "Auto-calibrated fuzzy title threshold: %.3f (gap of %.3f between %.3f "
                        "and %.3f, %d candidate score(s)).",
                        fuzzy_info["threshold_used"],
                        fuzzy_info["gap_size"],
                        fuzzy_info["gap_lo"],
                        fuzzy_info["gap_hi"],
                        fuzzy_info["n_samples"],
                    )
                else:
                    logger.info(
                        "Could not auto-calibrate a fuzzy title threshold (%s); using the "
                        "static default %.2f.",
                        fuzzy_info["reason"],
                        fuzzy_info["threshold_used"],
                    )

        total = len(identity)
        matched = len(merged)
        if fuzzy:
            logger.info(
                "Matched %d of %d identity-source tracks against the audio source "
                "(%d exact + %d fuzzy, %d unmatched).",
                matched,
                total,
                exact_matched,
                fuzzy_matched,
                total - matched,
            )
        else:
            logger.info(
                "Matched %d of %d identity-source tracks against the audio source (%d unmatched).",
                matched,
                total,
                total - matched,
            )
        if merged.empty:
            raise ValueError(
                "No tracks matched between the two sources by (song_name, artist). "
                "Check that titles/artists are spelled the same way in both files."
            )
        return merged

    @staticmethod
    def _fuzzy_match(
        identity_df: pd.DataFrame, audio_df: pd.DataFrame, title_threshold: Optional[float]
    ) -> Tuple[pd.DataFrame, int, dict]:
        """
        Match leftover (unmatched-by-exact-key) rows, blocked by primary artist:
        same artist + exact title (always accepted, no threshold involved), then
        same artist + fuzzy title above the resolved threshold. Returns
        (matched_rows_df, ambiguous_count, threshold_info); each audio row is used
        at most once. threshold_info always has a "threshold_used" key; see
        _auto_fuzzy_threshold for the rest when title_threshold is None.

        Two passes, so the threshold can be resolved from the real data before any
        row is consumed:
          1. collect every row's candidates (same primary artist); accept an exact
             title match immediately (no threshold needed), else record the best
             fuzzy ratio among its candidates for threshold calibration.
          2. resolve the threshold (given, or auto-calibrated from the scores just
             collected), then consume greedily in row order -- identical in spirit
             to a single-pass version, just with the threshold decided up front
             instead of fixed before the data was even seen.
        """
        empty = pd.DataFrame(columns=["song_name", "artist", "genre"] + AUDIO_FEATURES)
        if identity_df.empty or audio_df.empty:
            threshold = title_threshold if title_threshold is not None else FUZZY_TITLE_THRESHOLD
            return empty, 0, {"threshold_used": threshold, "auto": title_threshold is None}

        identity = identity_df.reset_index(drop=True)
        audio = audio_df.reset_index(drop=True)
        identity_artist = identity["artist"].map(_primary_artist_key)
        audio_artist = audio["artist"].map(_primary_artist_key)
        identity_title = identity["song_name"].map(_title_key)
        audio_title = audio["song_name"].map(_title_key)

        audio_by_artist: dict = {}
        for pos, key in enumerate(audio_artist):
            audio_by_artist.setdefault(key, []).append(pos)

        # Pass 1: exact-title matches need no threshold; everything else's ratios
        # are collected so the threshold can be calibrated from THIS data.
        exact_candidates: dict = {}
        fuzzy_candidates: dict = {}
        best_scores = []

        for pos in range(len(identity)):
            candidates = audio_by_artist.get(identity_artist.iat[pos], [])
            if not candidates:
                continue
            title = identity_title.iat[pos]
            exact = [i for i in candidates if audio_title.iat[i] == title]
            if exact:
                exact_candidates[pos] = exact
                continue
            ratios = sorted(
                ((i, difflib.SequenceMatcher(None, title, audio_title.iat[i]).ratio()) for i in candidates),
                key=lambda pair: pair[1],
                reverse=True,
            )
            fuzzy_candidates[pos] = ratios
            best_scores.append(ratios[0][1])

        if title_threshold is None:
            threshold, info = _auto_fuzzy_threshold(best_scores)
        else:
            threshold, info = float(title_threshold), {"auto": False}
        info["threshold_used"] = threshold

        # Pass 2: consume greedily in row order, threshold now resolved.
        matched_rows = []
        used_audio = set()
        ambiguous = 0

        for pos in range(len(identity)):
            if pos in exact_candidates:
                exact = [i for i in exact_candidates[pos] if i not in used_audio]
                if len(exact) == 1:
                    chosen = exact[0]
                elif len(exact) > 1:
                    ambiguous += 1
                    continue
                else:
                    continue  # every exact candidate was already claimed by an earlier row
            elif pos in fuzzy_candidates:
                available = [(i, r) for i, r in fuzzy_candidates[pos] if i not in used_audio]
                if not available or available[0][1] < threshold:
                    continue
                top_ratio = available[0][1]
                tied = [i for i, r in available if r == top_ratio]
                if len(tied) != 1:
                    ambiguous += 1
                    continue
                chosen = tied[0]
            else:
                continue

            row = {
                "song_name": identity.at[pos, "song_name"],
                "artist": identity.at[pos, "artist"],
                "genre": identity.at[pos, "genre"],
            }
            row.update({col: audio.at[chosen, col] for col in AUDIO_FEATURES})
            matched_rows.append(row)
            used_audio.add(chosen)

        result = pd.DataFrame(matched_rows, columns=["song_name", "artist", "genre"] + AUDIO_FEATURES)
        return result, ambiguous, info

    @staticmethod
    def load_merged_catalog(
        identity_path: str,
        audio_path: str,
        on_unknown_genre: str = UNKNOWN_GENRE_POLICY,
        fuzzy: bool = False,
        fuzzy_title_threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Load two CSVs -- one supplying identity+genre (e.g. a large lyrics dataset),
        one supplying audio features (e.g. a smaller Spotify-style dataset) -- and
        merge them by (song_name, artist). The result is capped at the audio
        source's size, and usually smaller, depending on how closely the two
        sources spell titles/artists the same way. See merge_catalogs() for `fuzzy`.
        """
        identity_df = DataLoader.load_identity_and_genre(identity_path, on_unknown_genre=on_unknown_genre)
        audio_df = DataLoader.load_audio_source(audio_path)
        merged = DataLoader.merge_catalogs(
            identity_df, audio_df, fuzzy=fuzzy, fuzzy_title_threshold=fuzzy_title_threshold
        )

        DataLoader.validate_catalog(merged)
        return DataLoader.clean_catalog(merged, on_unknown_genre=on_unknown_genre)

    # ---- shared building blocks ----

    @staticmethod
    def _read_mapped_csv(file_path: str) -> pd.DataFrame:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Catalog file not found: {path}. "
                "Add your dataset there or pass a different path."
            )
        # Read only recognized columns so big unused ones (e.g. lyrics) never load
        df = pd.read_csv(path, usecols=lambda name: _column_key(name) in _COLUMN_LOOKUP)
        return DataLoader.map_columns(df)

    @staticmethod
    def map_columns(df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename recognized column aliases (config.COLUMN_ALIASES) to canonical names.
        Unrecognized columns are left untouched. If two columns map to the same
        canonical field (e.g. both 'title' and 'song_name'), raise instead of guessing.
        """
        sources = {}
        for col in df.columns:
            target = _COLUMN_LOOKUP.get(_column_key(col))
            if target is not None:
                sources.setdefault(target, []).append(col)

        clashes = {target: cols for target, cols in sources.items() if len(cols) > 1}
        if clashes:
            raise ValueError(
                f"Several columns map to the same field: {clashes}. "
                "Remove the extras or edit COLUMN_ALIASES in config.py."
            )

        rename = {cols[0]: target for target, cols in sources.items() if cols[0] != target}
        return df.rename(columns=rename)

    @staticmethod
    def validate_catalog(df: pd.DataFrame) -> bool:
        """Check that every required column exists and that the catalog is not empty."""
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]

        if missing:
            message = f"Dataset validation failed! Missing columns: {missing}."
            if all(col in missing for col in AUDIO_FEATURES):
                message += (
                    " None of the audio features were found, so this catalog cannot drive "
                    "the audio block. Check COLUMN_ALIASES in config.py, use a dataset that "
                    "includes audio features, or merge with one via load_merged_catalog()."
                )
            raise ValueError(message)

        if df.empty:
            raise ValueError("Dataset validation failed! The catalog has no rows.")

        return True

    @staticmethod
    def normalize_genre(value) -> Optional[str]:
        """Map a raw genre label to one of GENRES, or None if it cannot be mapped."""
        if pd.isna(value):
            return None
        return _GENRE_LOOKUP.get(_genre_key(value))

    @staticmethod
    def clean_catalog(
        df: pd.DataFrame, on_unknown_genre: str = UNKNOWN_GENRE_POLICY
    ) -> pd.DataFrame:
        """
        Clean a validated catalog:
          - strip text fields; drop rows missing a title or artist
          - coerce audio columns to numbers; tempo <= 0 counts as invalid
          - drop rows with missing/invalid audio features
          - normalize genre labels onto GENRES (see on_unknown_genre policy)
          - drop duplicate tracks (case-insensitive title + artist)
        """
        _check_unknown_genre_policy(on_unknown_genre)

        df = df.reset_index(drop=True).copy()
        total_rows = len(df)
        dropped = {}

        # Text fields
        for col in TEXT_COLUMNS:
            df[col] = _clean_text(df[col])

        # Numeric fields (do this on the full frame before any row is dropped)
        for col in AUDIO_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
        if "tempo" in AUDIO_FEATURES:
            df.loc[df["tempo"] <= 0, "tempo"] = np.nan

        # Rows without an identity
        df = DataLoader._drop_rows(
            df,
            df["song_name"].isna() | df["artist"].isna(),
            dropped,
            "missing song name or artist",
        )

        # Rows with unusable audio features
        df = DataLoader._drop_rows(
            df,
            df[AUDIO_FEATURES].isna().any(axis=1),
            dropped,
            "missing or invalid audio features",
        )

        valid_unique_tracks = int(_track_key(df).nunique()) if not df.empty else 0

        # Genres
        df = DataLoader._normalize_genres(df, on_unknown_genre, dropped)

        # Duplicate tracks: deterministic duplicate resolution (Spec D4)
        df = DataLoader._resolve_duplicates(df, dropped)

        df = df.reset_index(drop=True)

        DataLoader._log_cleaning(dropped, total_rows, len(df), valid_unique_tracks)
        if df.empty:
            raise ValueError(
                "No valid tracks remain after cleaning the catalog. "
                f"Dropped rows: {dropped}"
            )

        return df

    @staticmethod
    def _normalize_genres(df: pd.DataFrame, on_unknown_genre: str, dropped: dict) -> pd.DataFrame:
        """Map df['genre'] onto GENRES, applying on_unknown_genre to whatever's left over."""
        _check_unknown_genre_policy(on_unknown_genre)

        mapped = df["genre"].map(DataLoader.normalize_genre)
        unmapped = mapped.isna()
        if unmapped.any():
            labels = (
                df.loc[unmapped, "genre"]
                .fillna("<missing>")
                .value_counts()
                .head(10)
                .to_dict()
            )
            if on_unknown_genre == "error":
                raise ValueError(
                    f"Genres outside the supported set {GENRES}: {labels}. "
                    "Add aliases in config.GENRE_ALIASES or use on_unknown_genre='drop'."
                )
            if on_unknown_genre == "drop":
                df = DataLoader._drop_rows(
                    df, unmapped, dropped, f"unsupported genre (top labels: {labels})"
                )
            else:
                logger.warning(
                    "Keeping %d tracks with unsupported genres (zero genre vector): %s",
                    int(unmapped.sum()),
                    labels,
                )
        return df.assign(genre=mapped.loc[df.index])

    @staticmethod
    def _resolve_duplicates(df: pd.DataFrame, dropped: dict) -> pd.DataFrame:
        """
        Deterministically resolve duplicate tracks on _track_key (Spec D4):
          1. Prefer rows with a canonical genre (genre in GENRES) over unmapped/missing.
          2. Majority rule: pick canonical genre with most duplicate rows for that track.
          3. Tie-breaking rule: fixed canonical order (Pop, Rock, Hip-Hop, Country, EDM, Jazz, Classical, R&B).
          4. Row tie-breaker: deterministic sort by song_name, artist, and audio features.
        """
        if len(df) <= 1:
            return df

        initial_len = len(df)
        canonical_idx = {g: i for i, g in enumerate(GENRES)}

        temp = df.copy()
        temp["_tk"] = _track_key(temp)

        has_genre = "genre" in temp.columns
        if has_genre:
            temp["_is_mapped"] = temp["genre"].map(lambda g: 1 if g in canonical_idx else 0)
            temp["_canon_idx"] = temp["genre"].map(lambda g: canonical_idx.get(g, 999))
            temp["_genre_freq"] = temp.groupby(["_tk", "genre"])["_is_mapped"].transform("size")
            temp.loc[temp["_is_mapped"] == 0, "_genre_freq"] = 0
        else:
            temp["_is_mapped"] = 0
            temp["_canon_idx"] = 999
            temp["_genre_freq"] = 0

        sort_cols = ["_tk", "_is_mapped", "_genre_freq", "_canon_idx", "song_name", "artist"]
        ascending_list = [True, False, False, True, True, True]

        for feat in AUDIO_FEATURES:
            if feat in temp.columns:
                sort_cols.append(feat)
                ascending_list.append(True)

        temp = temp.sort_values(by=sort_cols, ascending=ascending_list)
        deduped = temp.drop_duplicates(subset=["_tk"], keep="first")

        drop_count = initial_len - len(deduped)
        if drop_count:
            dropped["duplicate track"] = drop_count

        helper_cols = ["_tk", "_is_mapped", "_canon_idx", "_genre_freq"]
        return deduped.drop(columns=helper_cols).reset_index(drop=True)

    @staticmethod
    def _log_cleaning(
        dropped: dict, total_rows: int, kept_rows: int, valid_unique_tracks: int = 0
    ) -> None:
        for reason, count in dropped.items():
            logger.warning("Dropped %d row(s): %s", count, reason)
        logger.info("Catalog cleaned: %d of %d rows kept.", kept_rows, total_rows)

        # Funnel summary logging (Spec D5)
        raw_pct = (kept_rows / total_rows * 100.0) if total_rows > 0 else 0.0
        missing_id = dropped.get("missing song name or artist", 0)
        invalid_audio = dropped.get("missing or invalid audio features", 0)
        unmapped_genre = sum(v for k, v in dropped.items() if "unsupported genre" in k)
        dups_collapsed = dropped.get("duplicate track", 0)
        uniq_pct = (kept_rows / valid_unique_tracks * 100.0) if valid_unique_tracks > 0 else 0.0

        logger.info(
            "Catalog funnel: raw=%d, missing/invalid=%d, unmapped_genre=%d, duplicates_collapsed=%d, kept=%d "
            "(%.2f%% of raw, %.2f%% of unique valid tracks).",
            total_rows,
            missing_id + invalid_audio,
            unmapped_genre,
            dups_collapsed,
            kept_rows,
            raw_pct,
            uniq_pct,
        )

    @staticmethod
    def _drop_rows(df: pd.DataFrame, mask: pd.Series, dropped: dict, reason: str) -> pd.DataFrame:
        count = int(mask.sum())
        if count:
            dropped[reason] = count
            return df.loc[~mask]
        return df
