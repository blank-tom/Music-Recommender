import math
from typing import Tuple

import numpy as np

from src.config import GENRE_MIDPOINT_WEIGHT, GENRE_STRICTNESS_EXACT


class VectorBuilder:
    @staticmethod
    def validate_weights(w_audio: float, w_genre: float) -> Tuple[float, float]:
        """Return the weights as floats, or raise ValueError if they are unusable."""
        weights = (float(w_audio), float(w_genre))

        if not all(np.isfinite(w) and w >= 0 for w in weights):
            raise ValueError("Weights must be finite, non-negative numbers.")
        if sum(weights) == 0:
            raise ValueError("At least one weight must be greater than zero.")

        return weights

    @staticmethod
    def resolve_genre_strictness(
        strictness: float, midpoint_weight: float = GENRE_MIDPOINT_WEIGHT
    ) -> Tuple[float, bool]:
        """
        Translate the user-facing genre strictness (0-2 scale, see config section 4b)
        into (internal genre-block weight, exact).

        0 -> (0.0, False): genre ignored. 0 < s < 2 -> the soft curve
        midpoint_weight * sqrt(s / (GENRE_STRICTNESS_EXACT - s)), increasing
        and hitting midpoint_weight at the midpoint (s = 1 on the default
        scale). s >= GENRE_STRICTNESS_EXACT -> (0.0, True): exact matching, which
        the recommender enforces as a hard candidate filter rather than a weight
        (so the genre block is dropped from the vector: the filter already
        guarantees every candidate shares the genre).

        midpoint_weight defaults to the static config.GENRE_MIDPOINT_WEIGHT, but
        callers with a per-catalog calibrated value (see evaluation.calibrate_genre_midpoint)
        should pass it explicitly -- a fixed constant tuned on one catalog's genre
        distribution does not transfer to another.
        """
        s = float(strictness)
        if not math.isfinite(s) or s < 0:
            raise ValueError("Weights must be finite, non-negative numbers.")
        if s >= GENRE_STRICTNESS_EXACT:
            return 0.0, True
        if s == 0:
            return 0.0, False
        return midpoint_weight * math.sqrt(s / (GENRE_STRICTNESS_EXACT - s)), False

    @staticmethod
    def resolve_weights(
        w_audio: float, w_genre: float, midpoint_weight: float = GENRE_MIDPOINT_WEIGHT
    ) -> Tuple[float, float, bool]:
        """
        Turn user-facing (w_audio, genre strictness) into (w_audio, internal genre
        weight, exact) ready for the feature matrix. Raises ValueError for unusable
        combinations, including exact matching with no audio weight (nothing would
        rank the tracks within the genre). midpoint_weight: see resolve_genre_strictness.
        """
        audio = float(w_audio)
        if not math.isfinite(audio) or audio < 0:
            raise ValueError("Weights must be finite, non-negative numbers.")

        genre_weight, exact = VectorBuilder.resolve_genre_strictness(w_genre, midpoint_weight)

        if exact and audio == 0:
            raise ValueError(
                "Exact genre matching (genre weight 2) still needs an audio weight above 0 "
                "to rank tracks within the genre."
            )
        if audio == 0 and genre_weight == 0:
            raise ValueError("At least one weight must be greater than zero.")

        return audio, genre_weight, exact

    @staticmethod
    def build_matrix(
        audio_scaled: np.ndarray,
        genre_encoded: np.ndarray,
        w_audio: float = 1.0,
        w_genre: float = 1.0,
    ) -> np.ndarray:
        # Ensure all feature blocks have matching row counts
        num_rows = audio_scaled.shape[0]
        if genre_encoded.shape[0] != num_rows:
            raise ValueError(
                f"Row dimension mismatch! Audio rows: {num_rows}, "
                f"Genre rows: {genre_encoded.shape[0]}"
            )

        w_audio, w_genre = VectorBuilder.validate_weights(w_audio, w_genre)

        # Apply dynamic weight multipliers to each sub-matrix
        weighted_audio = audio_scaled * w_audio
        weighted_genre = genre_encoded * w_genre

        # Horizontally stack feature sub-arrays into a single 2D matrix
        feature_matrix = np.hstack([weighted_audio, weighted_genre])

        return feature_matrix
