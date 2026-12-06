from typing import Optional

import pandas as pd

from src.config import DEFAULT_MAX_TRACKS_PER_ARTIST, DEFAULT_MIN_SIMILARITY_PCT


def _similarity_value(value) -> float:
    """Similarity as a float percent; also accepts strings like '85.3%'."""
    if isinstance(value, str):
        return float(value.strip().rstrip("%"))
    return float(value)


class RecommendationPostProcessor:
    @staticmethod
    def apply_business_rules(
        recommendation_df: pd.DataFrame,
        max_tracks_per_artist: Optional[int] = DEFAULT_MAX_TRACKS_PER_ARTIST,
        min_similarity_pct: float = DEFAULT_MIN_SIMILARITY_PCT,
    ) -> pd.DataFrame:
        """
        Filter ranked recommendations.
          - drops rows below min_similarity_pct
          - keeps at most max_tracks_per_artist rows per artist (case-insensitive);
            None disables the cap
        Row order and column dtypes are preserved; an empty result keeps its columns.
        """
        if max_tracks_per_artist is not None and max_tracks_per_artist < 1:
            raise ValueError("max_tracks_per_artist must be at least 1 (or None for no cap).")

        if recommendation_df.empty:
            return recommendation_df

        keep_positions = []
        artist_counts = {}

        for pos, (artist, similarity) in enumerate(
            zip(recommendation_df["Artist"], recommendation_df["Similarity Score"])
        ):
            # Similarity threshold filter
            if _similarity_value(similarity) < min_similarity_pct:
                continue

            # Artist diversity capping
            artist_key = str(artist).strip().lower()
            current_count = artist_counts.get(artist_key, 0)
            if max_tracks_per_artist is not None and current_count >= max_tracks_per_artist:
                continue

            # Accept row and update artist track tally
            keep_positions.append(pos)
            artist_counts[artist_key] = current_count + 1

        return recommendation_df.iloc[keep_positions].reset_index(drop=True)

    @staticmethod
    def format_for_display(recommendation_df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with similarity shown as '85.3%' and distance to 4 decimals."""
        display_df = recommendation_df.copy()
        if "Similarity Score" in display_df:
            display_df["Similarity Score"] = display_df["Similarity Score"].map(
                lambda v: f"{_similarity_value(v):.1f}%"
            )
        if "Cosine Distance" in display_df:
            display_df["Cosine Distance"] = display_df["Cosine Distance"].map(
                lambda v: f"{float(v):.4f}"
            )
        return display_df
