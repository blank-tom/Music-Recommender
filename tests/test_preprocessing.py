import unittest

import numpy as np

from src.config import AUDIO_FEATURES, GENRES
from src.features.vector_builder import VectorBuilder
from src.preprocessing import FeaturePipeline
from tests.helpers import make_df, random_catalog, track

N_FEATURES = len(AUDIO_FEATURES) + len(GENRES)


class FeaturePipelineTests(unittest.TestCase):
    def test_matrix_shape(self):
        matrix = FeaturePipeline(random_catalog(20)).build_feature_matrix()
        self.assertEqual(matrix.shape, (20, N_FEATURES))

    def test_blocks_have_comparable_scale(self):
        pipe = FeaturePipeline(random_catalog(40))
        for block in (pipe.audio_scaled, pipe.genre_encoded):
            mean_squared_length = float((block**2).sum(axis=1).mean())
            self.assertAlmostEqual(mean_squared_length, 1.0, places=6)

    def test_block_normalization_can_be_disabled(self):
        pipe = FeaturePipeline(random_catalog(40), normalize_blocks=False)
        mean_squared_length = float((pipe.audio_scaled**2).sum(axis=1).mean())
        self.assertAlmostEqual(mean_squared_length, float(len(AUDIO_FEATURES)), places=6)

    def test_genre_columns_are_fixed_for_a_single_genre_subset(self):
        df = make_df(*[track(f"S{i}", f"A{i}", "Pop", tempo=100.0 + i) for i in range(6)])
        pipe = FeaturePipeline(df)
        self.assertEqual(pipe.genre_encoded.shape, (6, len(GENRES)))
        self.assertEqual(pipe.build_feature_matrix().shape[1], N_FEATURES)

    def test_missing_genre_gives_zero_genre_vector(self):
        df = make_df(track("A", "a", None, tempo=100.0), track("B", "b", "Pop", tempo=140.0))
        pipe = FeaturePipeline(df)
        self.assertEqual(float(pipe.genre_encoded[0].sum()), 0.0)
        self.assertEqual(float(pipe.genre_encoded[1].sum()), 1.0)

    def test_non_canonical_genre_is_rejected(self):
        df = make_df(track("A", "a", "pop"), track("B", "b", "Pop"))
        with self.assertRaisesRegex(ValueError, "outside the supported set"):
            FeaturePipeline(df)

    def test_missing_audio_values_are_rejected(self):
        df = make_df(track("A", "a", energy=float("nan")), track("B", "b"))
        with self.assertRaisesRegex(ValueError, "missing or non-finite"):
            FeaturePipeline(df)

    def test_rb_genre_is_canonical(self):
        # "R&B" was added to GENRES for the Genius dataset's "rb" tag.
        df = make_df(track("A", "a", "R&B", tempo=100.0), track("B", "b", "Pop", tempo=140.0))
        pipe = FeaturePipeline(df)
        self.assertEqual(pipe.genre_encoded.shape, (2, len(GENRES)))
        self.assertEqual(float(pipe.genre_encoded[0].sum()), 1.0)


class WeightTests(unittest.TestCase):
    def test_zero_weight_zeroes_its_block(self):
        matrix = FeaturePipeline(random_catalog(15)).build_feature_matrix(w_audio=0.0)
        self.assertTrue(np.all(matrix[:, : len(AUDIO_FEATURES)] == 0))
        self.assertTrue(np.any(matrix[:, len(AUDIO_FEATURES):] != 0))

    def test_weight_scales_its_block(self):
        pipe = FeaturePipeline(random_catalog(15))
        base = pipe.build_feature_matrix()
        boosted = pipe.build_feature_matrix(w_genre=3.0)
        genre_cols = slice(len(AUDIO_FEATURES), len(AUDIO_FEATURES) + len(GENRES))
        np.testing.assert_allclose(boosted[:, genre_cols], base[:, genre_cols] * 3.0)

    def test_invalid_weights_are_rejected(self):
        for weights in [(-1, 1), (0, 0), (float("nan"), 1), (float("inf"), 1)]:
            with self.assertRaises(ValueError, msg=str(weights)):
                VectorBuilder.validate_weights(*weights)

    def test_row_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Row dimension mismatch"):
            VectorBuilder.build_matrix(np.zeros((3, 5)), np.zeros((2, 7)))


class TransformTrackTests(unittest.TestCase):
    def test_matches_a_catalog_row_transformed_the_same_way(self):
        # transform_track on a track equal to an existing catalog row should give
        # (numerically) the same vector as that row already has in the pipeline.
        df = random_catalog(20)
        pipe = FeaturePipeline(df)
        row = df.iloc[3]
        audio_scaled, genre_encoded = pipe.transform_track(
            {f: row[f] for f in AUDIO_FEATURES}, genre=row["genre"]
        )
        np.testing.assert_allclose(audio_scaled[0], pipe.audio_scaled[3], atol=1e-8)
        np.testing.assert_allclose(genre_encoded[0], pipe.genre_encoded[3], atol=1e-8)

    def test_uses_transform_not_fit_so_catalog_scaling_is_unaffected(self):
        # An extreme outlier track must not shift what the catalog's own scaled
        # values mean (that would happen if this accidentally re-fit the scaler).
        df = random_catalog(20)
        pipe = FeaturePipeline(df)
        before = pipe.audio_scaled.copy()
        pipe.transform_track({f: 1e6 for f in AUDIO_FEATURES}, genre="Pop")
        np.testing.assert_allclose(pipe.audio_scaled, before)

    def test_missing_audio_feature_is_rejected(self):
        pipe = FeaturePipeline(random_catalog(10))
        values = {f: 0.5 for f in AUDIO_FEATURES}
        del values[AUDIO_FEATURES[0]]
        with self.assertRaisesRegex(ValueError, "Missing audio feature"):
            pipe.transform_track(values)

    def test_non_finite_audio_value_is_rejected(self):
        pipe = FeaturePipeline(random_catalog(10))
        values = {f: 0.5 for f in AUDIO_FEATURES}
        values[AUDIO_FEATURES[0]] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite numbers"):
            pipe.transform_track(values)

    def test_unsupported_genre_is_rejected(self):
        pipe = FeaturePipeline(random_catalog(10))
        with self.assertRaisesRegex(ValueError, "must be one of"):
            pipe.transform_track({f: 0.5 for f in AUDIO_FEATURES}, genre="Not A Genre")

    def test_none_genre_gives_zero_genre_vector(self):
        pipe = FeaturePipeline(random_catalog(10))
        _, genre_encoded = pipe.transform_track({f: 0.5 for f in AUDIO_FEATURES}, genre=None)
        self.assertEqual(float(genre_encoded.sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
