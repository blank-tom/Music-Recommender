import unittest

import numpy as np
import pandas as pd

from src.config import GENRES
from src.models.knn_recommender import RESULT_COLUMNS, KNNMusicRecommender
from src.pipeline import fetch_recommendations
from src.postprocessing import RecommendationPostProcessor
from tests.helpers import make_df, random_catalog, track


def _recs():
    rows = [
        ("S1", "Artist X", "Pop", 90.0, 0.10),
        ("S2", "artist x", "Pop", 80.0, 0.20),
        ("S3", "Artist Y", "Rock", 70.0, 0.30),
    ]
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


class PostProcessorTests(unittest.TestCase):
    def test_artist_cap_is_case_insensitive(self):
        out = RecommendationPostProcessor.apply_business_rules(_recs(), max_tracks_per_artist=1)
        self.assertEqual(list(out["Song Title"]), ["S1", "S3"])

    def test_no_cap_with_none(self):
        out = RecommendationPostProcessor.apply_business_rules(_recs(), max_tracks_per_artist=None)
        self.assertEqual(len(out), 3)

    def test_similarity_threshold(self):
        out = RecommendationPostProcessor.apply_business_rules(
            _recs(), max_tracks_per_artist=None, min_similarity_pct=75.0
        )
        self.assertEqual(list(out["Song Title"]), ["S1", "S2"])

    def test_empty_result_keeps_columns_and_dtypes(self):
        out = RecommendationPostProcessor.apply_business_rules(_recs(), min_similarity_pct=99.0)
        self.assertTrue(out.empty)
        self.assertEqual(list(out.columns), RESULT_COLUMNS)

    def test_numeric_dtype_is_preserved(self):
        out = RecommendationPostProcessor.apply_business_rules(_recs())
        self.assertTrue(pd.api.types.is_float_dtype(out["Similarity Score"]))

    def test_percent_strings_are_still_accepted(self):
        recs = _recs()
        recs["Similarity Score"] = ["90.0%", "80.0%", "70.0%"]
        out = RecommendationPostProcessor.apply_business_rules(
            recs, max_tracks_per_artist=None, min_similarity_pct=75.0
        )
        self.assertEqual(len(out), 2)

    def test_invalid_cap_rejected(self):
        with self.assertRaises(ValueError):
            RecommendationPostProcessor.apply_business_rules(_recs(), max_tracks_per_artist=0)

    def test_format_for_display(self):
        shown = RecommendationPostProcessor.format_for_display(_recs())
        self.assertEqual(shown.loc[0, "Similarity Score"], "90.0%")
        self.assertEqual(shown.loc[0, "Cosine Distance"], "0.1000")
        # original is untouched
        self.assertEqual(_recs().loc[0, "Similarity Score"], 90.0)


class FetchRecommendationsTests(unittest.TestCase):
    def _twin_heavy_catalog(self):
        """One query track, 10 near-identical tracks by ONE artist, 6 other artists."""
        rng = np.random.default_rng(1)
        rows = [track("Query", "Query Artist", "Pop", 120, 0.5, 0.5, 0.5, 0.5)]
        for i in range(10):
            rows.append(
                track(
                    f"Twin {i}", "Twin Artist", "Pop",
                    120 + rng.normal(0, 0.1), 0.5 + rng.normal(0, 0.001),
                    0.5 + rng.normal(0, 0.001), 0.5 + rng.normal(0, 0.001),
                    0.5 + rng.normal(0, 0.001),
                )
            )
        for j in range(6):
            rows.append(
                track(
                    f"Other {j}", f"Other Artist {j}", GENRES[j % len(GENRES)],
                    float(rng.uniform(70, 180)), float(rng.uniform()), float(rng.uniform()),
                    float(rng.uniform()), float(rng.uniform()),
                )
            )
        return make_df(*rows)

    def test_pool_expands_so_artist_cap_still_yields_top_k(self):
        rec = KNNMusicRecommender(self._twin_heavy_catalog())
        # Initial pool (3 * 3 = 9) is all "Twin Artist", so the cap leaves 1 row.
        result = fetch_recommendations(rec, "Query", top_k=3, max_tracks_per_artist=1)
        self.assertEqual(len(result), 3)
        self.assertEqual(result["Artist"].nunique(), 3)

    def test_returns_fewer_rows_when_catalog_cannot_satisfy_request(self):
        rec = KNNMusicRecommender(random_catalog(4))
        result = fetch_recommendations(rec, "Song 0", top_k=10)
        self.assertEqual(len(result), 3)

    def test_threshold_that_removes_everything_terminates(self):
        rec = KNNMusicRecommender(random_catalog(8))
        result = fetch_recommendations(rec, "Song 0", top_k=3, min_similarity_pct=101.0)
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), RESULT_COLUMNS)

    def test_artist_argument_is_forwarded(self):
        rows = [track("Home", "Alice", tempo=100.0), track("Home", "Bob", tempo=150.0)]
        rec = KNNMusicRecommender(make_df(*rows, *random_catalog(6, seed=2).to_dict("records")))
        result = fetch_recommendations(rec, "Home", top_k=2, artist="Alice")
        self.assertEqual(len(result), 2)

    def test_invalid_top_k(self):
        rec = KNNMusicRecommender(random_catalog(6))
        with self.assertRaises(ValueError):
            fetch_recommendations(rec, "Song 0", top_k=0)


if __name__ == "__main__":
    unittest.main()
