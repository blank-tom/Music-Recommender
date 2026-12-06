import difflib
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import NearestNeighbors

from src.config import DEFAULT_TOP_K, DEFAULT_WEIGHTS, GENRE_MIDPOINT_WEIGHT, KNN_METRIC
from src.features.vector_builder import VectorBuilder
from src.preprocessing import FeaturePipeline

RESULT_COLUMNS = [
    "Song Title",
    "Artist",
    "Genres",
    "Similarity Score",  # percent, float in [0, 100]
    "Cosine Distance",  # float in [0, 2]
]


class TrackNotFoundError(ValueError):
    """The requested song is not in the catalog."""

    def __init__(self, message: str, suggestions: Optional[List[str]] = None):
        super().__init__(message)
        self.suggestions = suggestions or []


class AmbiguousTrackError(ValueError):
    """More than one track matches the requested title."""

    def __init__(self, message: str, candidates: List[Tuple[str, str]]):
        super().__init__(message)
        self.candidates = candidates  # [(song_name, artist), ...]


class KNNMusicRecommender:
    def __init__(self, df: pd.DataFrame, genre_midpoint_weight: Optional[float] = None):
        """
        genre_midpoint_weight: the internal genre-block weight strictness=1 resolves
        to (see config section 4b). Defaults to the static config.GENRE_MIDPOINT_WEIGHT;
        pass a per-catalog calibrated value (evaluation.calibrate_genre_midpoint) for
        "1 = balanced" to actually mean the midpoint on THIS catalog. Can be changed
        after construction (a plain attribute) -- e.g. calibrate once the recommender
        already exists, then set it before the first strictness-based query.
        """
        # Positional row numbers double as row IDs into the feature matrix
        self.df = df.reset_index(drop=True).copy()

        # Initialize the preprocessing pipeline on the dataset
        self.pipeline = FeaturePipeline(self.df)

        self.genre_midpoint_weight = (
            genre_midpoint_weight if genre_midpoint_weight is not None else GENRE_MIDPOINT_WEIGHT
        )

        # Case-insensitive lookup keys
        self._title_keys = self.df["song_name"].astype(str).str.strip().str.lower()
        self._artist_keys = self.df["artist"].astype(str).str.strip().str.lower()

        # (weights, feature_matrix, fitted NearestNeighbors) for the last weights used
        self._index_cache = None

    # ---- track lookup -------------------------------------------------

    def find_tracks(self, song_title: str, artist: Optional[str] = None) -> np.ndarray:
        """Row positions of tracks matching the title (and artist, if given)."""
        mask = self._title_keys == str(song_title).strip().lower()
        if artist is not None:
            mask &= self._artist_keys == str(artist).strip().lower()
        return np.flatnonzero(mask.to_numpy())

    def suggest_titles(self, query: str, n: int = 5) -> List[str]:
        """Closest catalog titles to a (probably misspelled) query."""
        originals = {}
        for title in self.df["song_name"].astype(str):
            originals.setdefault(title.lower(), title)
        close = difflib.get_close_matches(
            str(query).strip().lower(), list(originals), n=n, cutoff=0.6
        )
        return [originals[c] for c in close]

    def resolve_track(self, song_title: str, artist: Optional[str] = None) -> int:
        """Return the row position of exactly one track, or raise a descriptive error."""
        matches = self.find_tracks(song_title, artist)

        if len(matches) == 0:
            target = f"'{song_title}'" + (f" by '{artist}'" if artist else "")
            suggestions = self.suggest_titles(song_title)
            message = f"Song {target} not found in catalog."
            if suggestions:
                message += " Did you mean: " + "; ".join(suggestions) + "?"
            raise TrackNotFoundError(message, suggestions)

        if len(matches) > 1:
            candidates = [
                (str(self.df.at[i, "song_name"]), str(self.df.at[i, "artist"]))
                for i in matches
            ]
            options = "; ".join(f"{title} - {name}" for title, name in candidates[:10])
            raise AmbiguousTrackError(
                f"{len(matches)} tracks match '{song_title}' ({options}). "
                "Specify the artist to choose one.",
                candidates,
            )

        return int(matches[0])

    # ---- search -------------------------------------------------------

    def _get_index(self, weights: Tuple[float, float]):
        """Build (or reuse) the feature matrix and NearestNeighbors index for these weights."""
        if self._index_cache is None or self._index_cache[0] != weights:
            matrix = self.pipeline.build_feature_matrix(*weights)
            knn = NearestNeighbors(metric=KNN_METRIC, algorithm="brute")
            knn.fit(matrix)
            self._index_cache = (weights, matrix, knn)
        return self._index_cache[1], self._index_cache[2]

    def get_feature_matrix(
        self,
        w_audio: float = DEFAULT_WEIGHTS["w_audio"],
        w_genre: float = DEFAULT_WEIGHTS["w_genre"],
    ) -> np.ndarray:
        """
        The weighted feature matrix for these weights (row i = catalog row i), cached.
        w_genre is the 0-2 genre strictness (see config section 4b); at exact matching
        (>= 2) the genre block is dropped, since the hard filter replaces it.
        """
        weights, _ = self._resolve_weights(w_audio, w_genre)
        matrix, _ = self._get_index(weights)
        return matrix

    def _resolve_weights(self, w_audio: float, w_genre: float) -> Tuple[Tuple[float, float], bool]:
        """User-facing (w_audio, genre strictness) -> ((audio, internal genre weight), exact)."""
        audio, genre_weight, exact = VectorBuilder.resolve_weights(
            w_audio, w_genre, midpoint_weight=self.genre_midpoint_weight
        )
        return (audio, genre_weight), exact

    def genre_match_rate_at_raw_weight(
        self, query_positions, raw_genre_weight: float, top_k: int
    ) -> Optional[float]:
        """
        Average genre-match rate over query_positions at a RAW (unresolved) internal
        genre weight, audio weight fixed at 1.0 -- bypasses strictness resolution
        entirely, so it works independent of self.genre_midpoint_weight. For
        evaluation.calibrate_genre_midpoint's use; not part of the public search API.
        None if every query returned zero results.
        """
        feature_matrix, knn = self._get_index((1.0, float(raw_genre_weight)))
        fractions = []
        for pos in query_positions:
            n_neighbors = min(top_k + 1, len(self.df))
            distances, indices = knn.kneighbors(
                feature_matrix[pos].reshape(1, -1), n_neighbors=n_neighbors
            )
            recs = self._rows_from_neighbors(distances[0], indices[0], top_k, exclude_idx=pos)
            if recs.empty:
                continue
            query_genre = self.df.at[pos, "genre"]
            fractions.append(float((recs["Genres"] == query_genre).mean()))
        return float(np.mean(fractions)) if fractions else None

    def _exact_genre_search(
        self,
        matrix: np.ndarray,
        query_vector: np.ndarray,
        genre: str,
        top_k: int,
        exclude_idx: Optional[int],
    ) -> pd.DataFrame:
        """
        Nearest neighbours among ONLY the catalog rows whose genre equals `genre`
        (exact genre matching). Fewer than top_k rows come back if the genre has fewer
        tracks -- exact means exact, so nothing from another genre is added to fill up.
        """
        same_genre = (self.df["genre"] == genre).to_numpy(dtype=bool, na_value=False)
        candidates = np.flatnonzero(same_genre)
        if exclude_idx is not None:
            candidates = candidates[candidates != exclude_idx]
        if candidates.size == 0:
            return pd.DataFrame([], columns=RESULT_COLUMNS)

        distances = cosine_distances(query_vector.reshape(1, -1), matrix[candidates])[0]
        order = np.argsort(distances, kind="stable")[:top_k]
        return self._rows_from_neighbors(distances[order], candidates[order], top_k, exclude_idx=None)

    @staticmethod
    def _require_genre(genre, what: str) -> str:
        if genre is None or pd.isna(genre):
            raise ValueError(
                f"Exact genre matching (genre weight 2) needs {what} to have a genre, but it "
                "doesn't. Lower the genre weight below 2 to search without one."
            )
        return str(genre)

    def recommend(
        self,
        song_title: str,
        top_k: int = DEFAULT_TOP_K,
        w_audio: float = DEFAULT_WEIGHTS["w_audio"],
        w_genre: float = DEFAULT_WEIGHTS["w_genre"],
        artist: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Nearest catalog tracks to a catalog track. w_genre is the 0-2 genre strictness
        (0 = ignore genre, 1 = balanced, >= 2 = exact genre matches only); see config
        section 4b.
        """
        top_k = int(top_k)
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if len(self.df) < 2:
            raise ValueError("The catalog needs at least two tracks to recommend.")

        weights, exact = self._resolve_weights(w_audio, w_genre)
        song_idx = self.resolve_track(song_title, artist)

        feature_matrix, knn = self._get_index(weights)

        if exact:
            genre = self._require_genre(self.df.at[song_idx, "genre"], "the query track")
            return self._exact_genre_search(
                feature_matrix, feature_matrix[song_idx], genre, top_k, exclude_idx=song_idx
            )

        # Ask for one extra neighbour in case the query track is among the results
        n_neighbors = min(top_k + 1, len(self.df))
        distances, indices = knn.kneighbors(
            feature_matrix[song_idx].reshape(1, -1), n_neighbors=n_neighbors
        )
        return self._rows_from_neighbors(distances[0], indices[0], top_k, exclude_idx=song_idx)

    def recommend_for_track(
        self,
        audio_values: dict,
        genre: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
        w_audio: float = DEFAULT_WEIGHTS["w_audio"],
        w_genre: float = DEFAULT_WEIGHTS["w_genre"],
    ) -> pd.DataFrame:
        """
        Nearest catalog tracks to a track that isn't (necessarily) in the catalog --
        e.g. a brand-new release you want recommendations for before it's added
        anywhere. audio_values/genre: see FeaturePipeline.transform_track. Unlike
        recommend(), there's no query row to exclude by ID, since the track may not
        be a catalog row at all; if it happens to coincide with one, that catalog
        row is returned like any other neighbour, not silently dropped.

        w_genre is the 0-2 genre strictness, as in recommend(). Exact matching (>= 2)
        needs `genre` to be given, since there is nothing to filter on otherwise.
        """
        top_k = int(top_k)
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if len(self.df) < 1:
            raise ValueError("The catalog needs at least one track to recommend.")

        weights, exact = self._resolve_weights(w_audio, w_genre)
        audio_scaled, genre_encoded = self.pipeline.transform_track(audio_values, genre)
        vector = VectorBuilder.build_matrix(audio_scaled, genre_encoded, *weights)

        feature_matrix, knn = self._get_index(weights)

        if exact:
            genre = self._require_genre(genre, "the query track")
            return self._exact_genre_search(feature_matrix, vector, genre, top_k, exclude_idx=None)

        n_neighbors = min(top_k, len(self.df))
        distances, indices = knn.kneighbors(vector.reshape(1, -1), n_neighbors=n_neighbors)
        return self._rows_from_neighbors(distances[0], indices[0], top_k, exclude_idx=None)

    def _rows_from_neighbors(
        self, distances: np.ndarray, indices: np.ndarray, top_k: int, exclude_idx: Optional[int]
    ) -> pd.DataFrame:
        rows = []
        for dist, idx in zip(distances, indices):
            # Exclude the query by row ID (position-based removal breaks on ties)
            if exclude_idx is not None and idx == exclude_idx:
                continue

            track = self.df.iloc[idx]
            distance = float(np.clip(dist, 0.0, 2.0))
            genre = track["genre"]

            rows.append(
                {
                    "Song Title": track["song_name"],
                    "Artist": track["artist"],
                    "Genres": genre if isinstance(genre, str) else "Unknown",
                    "Similarity Score": max(0.0, (1.0 - distance) * 100.0),
                    "Cosine Distance": distance,
                }
            )
            if len(rows) == top_k:
                break

        return pd.DataFrame(rows, columns=RESULT_COLUMNS)

    # Backward-compatible alias for the original method name
    recommended = recommend
