from typing import Optional

import pandas as pd

from src.config import (
    CANDIDATE_MULTIPLIER,
    DEFAULT_MAX_TRACKS_PER_ARTIST,
    DEFAULT_MIN_SIMILARITY_PCT,
    DEFAULT_TOP_K,
    DEFAULT_WEIGHTS,
)
from src.models.knn_recommender import KNNMusicRecommender
from src.postprocessing import RecommendationPostProcessor


def fetch_recommendations(
    recommender: KNNMusicRecommender,
    song_title: str,
    top_k: int = DEFAULT_TOP_K,
    w_audio: float = DEFAULT_WEIGHTS["w_audio"],
    w_genre: float = DEFAULT_WEIGHTS["w_genre"],
    artist: Optional[str] = None,
    max_tracks_per_artist: Optional[int] = DEFAULT_MAX_TRACKS_PER_ARTIST,
    min_similarity_pct: float = DEFAULT_MIN_SIMILARITY_PCT,
) -> pd.DataFrame:
    """
    Search neighbours, apply post-processing rules, and return up to top_k rows.

    Candidates are over-fetched (top_k * CANDIDATE_MULTIPLIER). If the rules
    filter out too many, the pool doubles until top_k rows survive or the whole
    catalog has been searched, so the artist cap never silently shortchanges
    the result.
    """
    top_k = int(top_k)
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    max_pool = len(recommender.df) - 1
    if max_pool < 1:
        raise ValueError("The catalog needs at least two tracks to recommend.")

    pool = min(max_pool, top_k * CANDIDATE_MULTIPLIER)

    while True:
        candidates = recommender.recommend(
            song_title,
            top_k=pool,
            w_audio=w_audio,
            w_genre=w_genre,
            artist=artist,
        )
        final = RecommendationPostProcessor.apply_business_rules(
            candidates,
            max_tracks_per_artist=max_tracks_per_artist,
            min_similarity_pct=min_similarity_pct,
        )

        if len(final) >= top_k or pool >= max_pool:
            return final.head(top_k).reset_index(drop=True)

        pool = min(max_pool, pool * 2)
