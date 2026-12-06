"""
Tests for src.evaluation.calibrate_genre_midpoint: the bisection search that finds,
per catalog, the internal genre weight that makes strictness=1 sit genuinely halfway
between "genre ignored" and "exact genre match" -- rather than the static
config.GENRE_MIDPOINT_WEIGHT, which was tuned on one specific catalog.
"""
import unittest
from unittest import mock

from src.config import GENRE_MIDPOINT_WEIGHT
from src.evaluation import calibrate_genre_midpoint, format_calibration
from src.models.knn_recommender import KNNMusicRecommender
from tests.helpers import make_df, random_catalog, track


def _mixed_genre_catalog(n_per_genre=60, genres=("Pop", "Rock", "Jazz"), seed=13):
    """Random audio, genres cycling independently of it -- baseline genre-match ~= 1/3."""
    base = random_catalog(n_per_genre * len(genres), seed=seed)
    base["genre"] = [genres[i % len(genres)] for i in range(len(base))]
    return base


def _one_genre_catalog(n=40, genre="Pop", seed=1):
    """Every track the same genre -- baseline genre-match is already 100% (degenerate)."""
    df = random_catalog(n, seed=seed)
    df["genre"] = genre
    return df


class CalibrateGenreMidpointTests(unittest.TestCase):
    def test_result_has_the_expected_shape(self):
        rec = KNNMusicRecommender(_mixed_genre_catalog())
        result = calibrate_genre_midpoint(rec, rec.df, n_queries=30, top_k=5)
        for key in ("genre_midpoint_weight", "baseline_rate", "target_rate", "achieved_rate", "iterations", "degenerate"):
            self.assertIn(key, result)
        self.assertFalse(result["degenerate"])
        self.assertGreater(result["genre_midpoint_weight"], 0)

    def test_achieved_rate_lands_near_the_true_midpoint(self):
        rec = KNNMusicRecommender(_mixed_genre_catalog())
        result = calibrate_genre_midpoint(
            rec, rec.df, n_queries=80, top_k=8, target_fraction=0.5, tolerance=0.02
        )
        expected_target = result["baseline_rate"] + 0.5 * (1.0 - result["baseline_rate"])
        self.assertAlmostEqual(result["target_rate"], expected_target, places=6)
        self.assertLessEqual(abs(result["achieved_rate"] - result["target_rate"]), 0.05)

    def test_baseline_is_near_chance_for_independent_genre_and_audio(self):
        rec = KNNMusicRecommender(_mixed_genre_catalog())
        result = calibrate_genre_midpoint(rec, rec.df, n_queries=100, top_k=8)
        self.assertLess(abs(result["baseline_rate"] - 1 / 3), 0.15)

    def test_different_target_fractions_move_the_calibrated_weight_monotonically(self):
        rec = KNNMusicRecommender(_mixed_genre_catalog())
        weights = [
            calibrate_genre_midpoint(rec, rec.df, n_queries=60, top_k=8, target_fraction=f)[
                "genre_midpoint_weight"
            ]
            for f in (0.25, 0.5, 0.75)
        ]
        self.assertEqual(weights, sorted(weights))

    def test_degenerate_catalog_falls_back_to_the_static_default(self):
        rec = KNNMusicRecommender(_one_genre_catalog())
        result = calibrate_genre_midpoint(rec, rec.df, n_queries=20, top_k=5)
        self.assertTrue(result["degenerate"])
        self.assertEqual(result["genre_midpoint_weight"], GENRE_MIDPOINT_WEIGHT)
        self.assertGreaterEqual(result["baseline_rate"], 0.98)

    def test_too_few_tracks_raises(self):
        rec = KNNMusicRecommender(make_df(track("A", "a"), track("B", "b")))
        with self.assertRaises(ValueError):
            calibrate_genre_midpoint(rec, rec.df, n_queries=1, top_k=1)

    def test_a_calibrated_weight_actually_changes_behaviour_vs_the_static_default(self):
        """The whole point: plugging the calibrated weight in as genre_midpoint_weight
        should move strictness=1's real genre-match rate toward the intended midpoint,
        compared to leaving the static default in place on a catalog it wasn't tuned for."""
        catalog = _mixed_genre_catalog(n_per_genre=80, seed=21)
        rec = KNNMusicRecommender(catalog)
        result = calibrate_genre_midpoint(rec, catalog, n_queries=100, top_k=8, target_fraction=0.5)

        with_static = KNNMusicRecommender(catalog, genre_midpoint_weight=GENRE_MIDPOINT_WEIGHT)
        with_calibrated = KNNMusicRecommender(catalog, genre_midpoint_weight=result["genre_midpoint_weight"])

        def rate_at_strictness_one(recommender):
            positions = list(range(0, len(catalog), 3))
            return recommender.genre_match_rate_at_raw_weight(
                positions, recommender._resolve_weights(1.0, 1.0)[0][1], top_k=8
            )

        target = result["baseline_rate"] + 0.5 * (1.0 - result["baseline_rate"])
        static_rate = rate_at_strictness_one(with_static)
        calibrated_rate = rate_at_strictness_one(with_calibrated)
        self.assertLess(abs(calibrated_rate - target), abs(static_rate - target) + 1e-9)

    def test_mid_loop_none_falls_back_gracefully_instead_of_returning_garbage(self):
        """Regression: a candidate weight producing no results mid-bisection used to
        `break` and return that arbitrary weight as if it were a real calibration
        result. It must fall back to the static default with degenerate=True instead."""
        rec = KNNMusicRecommender(_mixed_genre_catalog(n_per_genre=20))
        real_fn = rec.genre_match_rate_at_raw_weight
        call_count = {"n": 0}

        def flaky(query_positions, raw_genre_weight, top_k):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return real_fn(query_positions, raw_genre_weight, top_k)  # baseline: must succeed
            return None  # every candidate after that: simulate "no results"

        with mock.patch.object(rec, "genre_match_rate_at_raw_weight", side_effect=flaky):
            result = calibrate_genre_midpoint(rec, rec.df, n_queries=20, top_k=5)

        self.assertTrue(result["degenerate"])
        self.assertEqual(result["genre_midpoint_weight"], GENRE_MIDPOINT_WEIGHT)
        self.assertIsNone(result["achieved_rate"])
        self.assertGreaterEqual(result["iterations"], 1)

    def test_format_calibration_reads_sensibly_for_both_outcomes(self):
        normal = {
            "genre_midpoint_weight": 0.123,
            "baseline_rate": 0.3,
            "target_rate": 0.65,
            "achieved_rate": 0.64,
            "iterations": 5,
            "degenerate": False,
        }
        text = format_calibration(normal)
        self.assertIn("0.1230", text)
        self.assertIn("calibrated", text.lower())

        degenerate = {
            "genre_midpoint_weight": GENRE_MIDPOINT_WEIGHT,
            "baseline_rate": 1.0,
            "target_rate": 1.0,
            "achieved_rate": None,
            "iterations": 0,
            "degenerate": True,
        }
        text = format_calibration(degenerate)
        self.assertIn("static default", text.lower())
        self.assertNotIn("None", text)  # achieved_rate=None must render as text, not "None%"


class GenreCalibrationBoundExpansionTests(unittest.TestCase):
    """calibrate_genre_midpoint's weight_upper_bound is a static guess; these use a
    mocked, deterministic rate function so the expansion arithmetic is verified
    exactly, not just plausibly, on a real (slower, noisier) catalog."""

    @staticmethod
    def _fake_rate(baseline, needed_weight):
        def _fn(query_positions, raw_genre_weight, top_k):
            if raw_genre_weight <= 0:
                return baseline
            return baseline + (1 - baseline) * min(1.0, raw_genre_weight / needed_weight)

        return _fn

    def test_bound_expands_until_target_is_reachable_then_converges(self):
        rec = KNNMusicRecommender(_mixed_genre_catalog(n_per_genre=10))
        # target = 0.3 + 0.5*(1-0.3) = 0.65; true root of the fake rate at that
        # target is needed_weight * 0.5 = 3.0. weight_upper_bound=1.0 is
        # deliberately too low to reach 0.65 without expanding.
        with mock.patch.object(
            rec, "genre_match_rate_at_raw_weight", side_effect=self._fake_rate(0.3, 6.0)
        ):
            result = calibrate_genre_midpoint(
                rec, rec.df, n_queries=10, top_k=5, target_fraction=0.5, weight_upper_bound=1.0
            )
        self.assertFalse(result["degenerate"])
        self.assertAlmostEqual(result["genre_midpoint_weight"], 3.0, delta=0.1)
        self.assertAlmostEqual(result["achieved_rate"], 0.65, delta=0.02)

    def test_gives_up_after_max_expansions_and_reports_an_honest_shortfall(self):
        rec = KNNMusicRecommender(_mixed_genre_catalog(n_per_genre=10))
        # needed_weight=1000 is unreachable within 3 doublings of weight_upper_bound=1.0
        # (hi only reaches 8) -- must not crash, and must not claim success it didn't earn.
        with mock.patch.object(
            rec, "genre_match_rate_at_raw_weight", side_effect=self._fake_rate(0.3, 1000.0)
        ):
            with mock.patch("src.evaluation.GENRE_CALIBRATION_MAX_BOUND_EXPANSIONS", 3):
                result = calibrate_genre_midpoint(
                    rec, rec.df, n_queries=10, top_k=5, target_fraction=0.5,
                    weight_upper_bound=1.0, max_iters=10,
                )
        self.assertFalse(result["degenerate"])
        self.assertEqual(result["iterations"], 10)  # used the full search budget, didn't converge
        self.assertGreater(result["target_rate"] - result["achieved_rate"], 0.2)  # honest gap
        self.assertLessEqual(result["genre_midpoint_weight"], 8.0 + 1e-6)  # bounded, not unbounded growth


if __name__ == "__main__":
    unittest.main()
