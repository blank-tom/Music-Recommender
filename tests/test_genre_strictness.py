import contextlib
import importlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from sklearn.metrics.pairwise import cosine_distances

from src.cache import CACHE_DIR_ENV_VAR
from src.config import GENRE_MIDPOINT_WEIGHT, GENRE_STRICTNESS_EXACT
from src.evaluation import evaluate
from src.features.vector_builder import VectorBuilder
from src.models.knn_recommender import RESULT_COLUMNS, KNNMusicRecommender
from src.pipeline import fetch_recommendations
from tests.helpers import make_df, random_catalog, track

ROOT = Path(__file__).resolve().parent.parent


def _mixed_genre_catalog(n_per_genre=40, genres=("Pop", "Rock", "Jazz"), seed=3):
    """Random audio, genres cycling, so audio and genre are independent of each other."""
    base = random_catalog(n_per_genre * len(genres), seed=seed)
    base["genre"] = [genres[i % len(genres)] for i in range(len(base))]
    return base


class ResolveStrictnessTests(unittest.TestCase):
    def test_zero_ignores_genre(self):
        self.assertEqual(VectorBuilder.resolve_genre_strictness(0), (0.0, False))

    def test_midpoint_matches_the_configured_weight(self):
        weight, exact = VectorBuilder.resolve_genre_strictness(GENRE_STRICTNESS_EXACT / 2)
        self.assertFalse(exact)
        self.assertAlmostEqual(weight, GENRE_MIDPOINT_WEIGHT)

    def test_default_scale_has_its_midpoint_at_one(self):
        weight, exact = VectorBuilder.resolve_genre_strictness(1.0)
        self.assertFalse(exact)
        self.assertAlmostEqual(weight, GENRE_MIDPOINT_WEIGHT)

    def test_two_and_above_are_exact(self):
        for value in (2, 2.0, 2.5, 100):
            with self.subTest(value=value):
                self.assertEqual(VectorBuilder.resolve_genre_strictness(value), (0.0, True))

    def test_soft_weight_strictly_increases_across_the_soft_range(self):
        values = [0.05, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 1.9, 1.99]
        weights = [VectorBuilder.resolve_genre_strictness(v)[0] for v in values]
        self.assertEqual(weights, sorted(weights))
        self.assertEqual(len(set(weights)), len(weights))
        self.assertTrue(all(w > 0 for w in weights))

    def test_just_below_two_is_soft_and_large(self):
        weight, exact = VectorBuilder.resolve_genre_strictness(1.999)
        self.assertFalse(exact)
        self.assertGreater(weight, 1.0)

    def test_invalid_values_are_rejected(self):
        for value in (-0.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    VectorBuilder.resolve_genre_strictness(value)

    def test_resolve_weights_rejects_exact_without_audio(self):
        with self.assertRaisesRegex(ValueError, "audio weight above 0"):
            VectorBuilder.resolve_weights(0, 2)

    def test_resolve_weights_rejects_all_zero(self):
        with self.assertRaisesRegex(ValueError, "At least one weight"):
            VectorBuilder.resolve_weights(0, 0)

    def test_resolve_weights_allows_genre_only_soft(self):
        audio, genre_weight, exact = VectorBuilder.resolve_weights(0, 1)
        self.assertEqual(audio, 0.0)
        self.assertGreater(genre_weight, 0.0)
        self.assertFalse(exact)

    def test_resolve_weights_rejects_bad_audio_weight(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    VectorBuilder.resolve_weights(value, 1)


class ExactGenreSearchTests(unittest.TestCase):
    def setUp(self):
        self.df = _mixed_genre_catalog()
        self.rec = KNNMusicRecommender(self.df)

    def test_every_result_shares_the_query_genre_for_every_query(self):
        for idx in range(0, len(self.df), 7):
            row = self.df.iloc[idx]
            with self.subTest(query=row["song_name"]):
                result = self.rec.recommend(row["song_name"], top_k=10, w_genre=2, artist=row["artist"])
                self.assertEqual(len(result), 10)
                self.assertEqual(set(result["Genres"]), {row["genre"]})

    def test_query_track_is_never_returned(self):
        row = self.df.iloc[5]
        result = self.rec.recommend(row["song_name"], top_k=200, w_genre=2, artist=row["artist"])
        self.assertNotIn(row["song_name"], set(result["Song Title"]))

    def test_ranking_within_the_genre_is_by_audio_distance(self):
        row = self.df.iloc[11]
        result = self.rec.recommend(row["song_name"], top_k=8, w_audio=1, w_genre=2, artist=row["artist"])

        matrix = self.rec.get_feature_matrix(1, 2)  # audio only at exact matching
        same = np.flatnonzero((self.df["genre"] == row["genre"]).to_numpy() & (self.df.index != 11))
        expected = same[np.argsort(cosine_distances(matrix[11].reshape(1, -1), matrix[same])[0], kind="stable")[:8]]
        self.assertEqual(list(result["Song Title"]), list(self.df.iloc[expected]["song_name"]))

    def test_scores_are_sorted_best_first(self):
        row = self.df.iloc[2]
        result = self.rec.recommend(row["song_name"], top_k=15, w_genre=2, artist=row["artist"])
        scores = list(result["Similarity Score"])
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_values_above_two_behave_exactly_like_two(self):
        row = self.df.iloc[9]
        at_two = self.rec.recommend(row["song_name"], top_k=10, w_genre=2, artist=row["artist"])
        at_five = self.rec.recommend(row["song_name"], top_k=10, w_genre=5, artist=row["artist"])
        self.assertEqual(list(at_two["Song Title"]), list(at_five["Song Title"]))

    def test_returns_fewer_rows_rather_than_filling_from_other_genres(self):
        rows = [track(f"Pop {i}", f"Pop Artist {i}", "Pop", tempo=100 + i) for i in range(3)]
        rows += [track(f"Rock {i}", f"Rock Artist {i}", "Rock", tempo=150 + i) for i in range(20)]
        rec = KNNMusicRecommender(make_df(*rows))
        result = rec.recommend("Pop 0", top_k=10, w_genre=2)
        self.assertEqual(len(result), 2)  # only the two other Pop tracks
        self.assertEqual(set(result["Genres"]), {"Pop"})

    def test_lone_track_in_its_genre_gives_an_empty_result_with_columns(self):
        rows = [track("Only Jazz", "Jazz Artist", "Jazz", tempo=90)]
        rows += [track(f"Rock {i}", f"Rock Artist {i}", "Rock", tempo=150 + i) for i in range(10)]
        rec = KNNMusicRecommender(make_df(*rows))
        result = rec.recommend("Only Jazz", top_k=5, w_genre=2)
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), RESULT_COLUMNS)

    def test_exact_matching_without_audio_weight_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "audio weight above 0"):
            self.rec.recommend("Song 0", top_k=3, w_audio=0, w_genre=2)

    def test_query_track_without_a_genre_is_an_error(self):
        rows = [track("No Genre", "Someone", None, tempo=100)]
        rows += [track(f"Pop {i}", f"Pop Artist {i}", "Pop", tempo=120 + i) for i in range(10)]
        rec = KNNMusicRecommender(make_df(*rows))
        with self.assertRaisesRegex(ValueError, "needs the query track to have a genre"):
            rec.recommend("No Genre", top_k=3, w_genre=2)
        # ...but anything below exact still works for a genre-less track
        self.assertEqual(len(rec.recommend("No Genre", top_k=3, w_genre=1.5)), 3)

    def test_exact_matching_composes_with_the_artist_cap_and_pool_expansion(self):
        rows = [track("Query", "Query Artist", "Pop", tempo=120.0)]
        rows += [track(f"Twin {i}", "Twin Artist", "Pop", tempo=120.0 + i * 0.01) for i in range(12)]
        rows += [track(f"Other {i}", f"Other Artist {i}", "Pop", tempo=100.0 + i * 5) for i in range(6)]
        rows += [track(f"Rock {i}", f"Rock Artist {i}", "Rock", tempo=120.0) for i in range(6)]
        rec = KNNMusicRecommender(make_df(*rows))
        result = fetch_recommendations(rec, "Query", top_k=5, w_genre=2, max_tracks_per_artist=1)
        self.assertEqual(len(result), 5)
        self.assertEqual(set(result["Genres"]), {"Pop"})
        self.assertEqual(result["Artist"].nunique(), 5)


class QueryTrackExactTests(unittest.TestCase):
    def setUp(self):
        self.rec = KNNMusicRecommender(_mixed_genre_catalog())
        self.audio = {"tempo": 120.0, "danceability": 0.5, "energy": 0.5, "acousticness": 0.5, "valence": 0.5}

    def test_exact_returns_only_the_given_genre(self):
        result = self.rec.recommend_for_track(self.audio, genre="Jazz", top_k=10, w_genre=2)
        self.assertEqual(len(result), 10)
        self.assertEqual(set(result["Genres"]), {"Jazz"})

    def test_exact_without_a_genre_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "needs the query track to have a genre"):
            self.rec.recommend_for_track(self.audio, genre=None, top_k=5, w_genre=2)

    def test_soft_settings_still_work_without_a_genre(self):
        result = self.rec.recommend_for_track(self.audio, genre=None, top_k=5, w_genre=1)
        self.assertEqual(len(result), 5)


class StrictnessScaleBehaviourTests(unittest.TestCase):
    """Behaviour of the whole scale on a catalog where audio and genre are independent."""

    @classmethod
    def setUpClass(cls):
        cls.df = _mixed_genre_catalog(n_per_genre=150, seed=11)
        cls.rec = KNNMusicRecommender(cls.df)

    def _rate(self, strictness):
        report = evaluate(
            self.rec, self.df, n_queries=120, top_k=8, random_state=2,
            w_audio=1.0, w_genre=strictness, max_tracks_per_artist=None,
        )
        return report["genre_match_rate"]

    def test_zero_is_near_chance_and_two_is_perfect(self):
        chance = 1 / 3  # three equally common genres, audio independent of genre
        zero, two = self._rate(0), self._rate(2)
        self.assertLess(abs(zero - chance), 0.12)
        self.assertEqual(two, 1.0)

    def test_more_strictness_never_lowers_the_same_genre_share_across_the_scale(self):
        rates = [self._rate(s) for s in (0, 1, 1.5, 1.95, 2)]
        for lower, higher in zip(rates, rates[1:]):
            self.assertLessEqual(lower, higher + 1e-9)
        self.assertLess(rates[0], rates[-1])

    def test_midpoint_sits_strictly_between_the_two_ends(self):
        zero, one, two = self._rate(0), self._rate(1), self._rate(2)
        self.assertLessEqual(zero, one)
        self.assertLess(one, two)


class DefaultsAndCliTests(unittest.TestCase):
    def test_default_genre_weight_is_the_midpoint(self):
        from src.config import DEFAULT_WEIGHTS

        self.assertEqual(DEFAULT_WEIGHTS["w_genre"], GENRE_STRICTNESS_EXACT / 2)

    def test_run_pipeline_with_exact_genre_returns_only_the_query_genre(self):
        with tempfile.TemporaryDirectory() as folder:
            csv = os.path.join(folder, "songs.csv")
            _mixed_genre_catalog().to_csv(csv, index=False)
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            main = importlib.import_module("main")
            with mock.patch.dict(os.environ, {CACHE_DIR_ENV_VAR: os.path.join(folder, "cache")}):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = main.run_recommender_pipeline(
                        csv, "Song 3", top_k=6, w_genre=2.0, max_tracks_per_artist=None
                    )
        query_genre = _mixed_genre_catalog().loc[lambda d: d["song_name"] == "Song 3", "genre"].iloc[0]
        self.assertEqual(len(result), 6)
        self.assertEqual(set(result["Genres"]), {query_genre})


if __name__ == "__main__":
    unittest.main()
