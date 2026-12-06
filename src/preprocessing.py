import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import AUDIO_FEATURES, GENRES, NORMALIZE_BLOCKS
from src.features.vector_builder import VectorBuilder

# Placeholder for tracks with no genre so the encoder emits an all-zero row
_UNKNOWN_GENRE = "__unknown__"


class FeaturePipeline:
    def __init__(self, df: pd.DataFrame, normalize_blocks: bool = NORMALIZE_BLOCKS):
        self.normalize_blocks = normalize_blocks

        # Standard scaler for continuous audio features
        self.scaler_audio = StandardScaler()

        # One-hot encoder over the fixed genre list (column count never shifts)
        self.encoder_genre = OneHotEncoder(
            categories=[GENRES], sparse_output=False, handle_unknown="ignore"
        )

        # Fit and transform baseline data upon initialization
        self._fit_transform(df)

    def _block_scale(self, block: np.ndarray) -> np.ndarray:
        """Give a standardized block an expected squared length of ~1 (see config)."""
        if self.normalize_blocks and block.shape[1] > 0:
            return block / np.sqrt(block.shape[1])
        return block

    def _fit_transform(self, df: pd.DataFrame):
        # Audio features must be complete and finite (DataLoader guarantees this)
        audio = df[AUDIO_FEATURES].to_numpy(dtype=float)
        if not np.isfinite(audio).all():
            raise ValueError(
                "Audio features contain missing or non-finite values. "
                "Load the catalog with DataLoader.load_csv_catalog()."
            )

        # Genres must already be canonical (or missing); DataLoader normalizes them
        genres = df["genre"]
        unknown = sorted(set(genres.dropna()) - set(GENRES))
        if unknown:
            raise ValueError(
                f"Genres outside the supported set {GENRES}: {unknown}. "
                "Load the catalog with DataLoader.load_csv_catalog()."
            )

        # Scale continuous audio features
        self.audio_scaled = self._block_scale(self.scaler_audio.fit_transform(audio))

        # One-hot encode genres (missing genre -> all-zero row)
        genre_input = genres.fillna(_UNKNOWN_GENRE).to_numpy().reshape(-1, 1)
        self.genre_encoded = self.encoder_genre.fit_transform(genre_input)

    def build_feature_matrix(self, w_audio: float = 1.0, w_genre: float = 1.0) -> np.ndarray:
        # Weighting and stacking live in one place: VectorBuilder
        return VectorBuilder.build_matrix(
            self.audio_scaled,
            self.genre_encoded,
            w_audio=w_audio,
            w_genre=w_genre,
        )

    def transform_track(self, audio_values: dict, genre=None):
        """
        Transform ONE track that is not necessarily in the catalog -- e.g. a brand
        new release -- into this pipeline's feature space, using the already-fitted
        scaler/encoder (.transform(), never .fit_transform(): this must not change
        what "similar" means for the catalog that's already indexed).

        audio_values: dict with every key in config.AUDIO_FEATURES, e.g.
        {"tempo": 128.0, "danceability": 0.7, "energy": 0.8, "acousticness": 0.1,
        "valence": 0.6}. genre: one of config.GENRES, or None for an all-zero
        genre vector (same behavior as a missing genre in the catalog).

        Returns (audio_scaled, genre_encoded), the same two block arrays
        build_feature_matrix() combines -- pass them to VectorBuilder.build_matrix
        with the same weights used elsewhere to compare against catalog rows.
        """
        missing = [f for f in AUDIO_FEATURES if f not in audio_values]
        if missing:
            raise ValueError(f"Missing audio feature(s): {missing}")

        values = np.array([[float(audio_values[f]) for f in AUDIO_FEATURES]])
        if not np.isfinite(values).all():
            raise ValueError("Audio feature values must be finite numbers.")
        audio_scaled = self._block_scale(self.scaler_audio.transform(values))

        if genre is not None and genre not in GENRES:
            raise ValueError(f"genre must be one of {GENRES} or None, got {genre!r}.")
        genre_input = np.array([[genre if genre is not None else _UNKNOWN_GENRE]])
        # Not passed through _block_scale: the catalog's genre block (in
        # _fit_transform) isn't scaled either, since a one-hot row already has
        # squared length 1 -- scaling only the query's genre vector here would
        # shrink it relative to every catalog row's genre block.
        genre_encoded = self.encoder_genre.transform(genre_input)

        return audio_scaled, genre_encoded
