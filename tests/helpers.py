"""Synthetic catalogs for tests. No real dataset is required."""
import numpy as np
import pandas as pd

from src.config import AUDIO_FEATURES, GENRES

COLUMNS = ["song_name", "artist", "genre"] + AUDIO_FEATURES


def track(
    name,
    artist="Artist",
    genre="Pop",
    tempo=120.0,
    danceability=0.5,
    energy=0.5,
    acousticness=0.5,
    valence=0.5,
):
    return {
        "song_name": name,
        "artist": artist,
        "genre": genre,
        "tempo": tempo,
        "danceability": danceability,
        "energy": energy,
        "acousticness": acousticness,
        "valence": valence,
    }


def make_df(*tracks):
    return pd.DataFrame(list(tracks), columns=COLUMNS)


def random_catalog(n=30, seed=0, prefix="Song"):
    """n tracks, one artist each, genres cycling through GENRES, random features."""
    rng = np.random.default_rng(seed)
    rows = [
        track(
            f"{prefix} {i}",
            f"{prefix} Artist {i}",
            GENRES[i % len(GENRES)],
            tempo=float(rng.uniform(70, 180)),
            danceability=float(rng.uniform()),
            energy=float(rng.uniform()),
            acousticness=float(rng.uniform()),
            valence=float(rng.uniform()),
        )
        for i in range(n)
    ]
    return make_df(*rows)
