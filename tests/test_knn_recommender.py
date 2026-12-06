import unittest

from src.models.knn_recommender import (
    RESULT_COLUMNS,
    AmbiguousTrackError,
    KNNMusicRecommender,
    TrackNotFoundError,
)
from tests.helpers import make_df, random_catalog, track


def _with_fillers(rows, n=8, seed=1):
    """Custom rows plus random filler tracks (keeps feature variance non-degenerate)."""
    fillers = random_catalog(n, seed=seed, prefix="Filler")
    return make_df(*rows, *fillers.to_dict("records"))


class LookupTests(unittest.TestCase):
    def test_title_lookup_is_case_insensitive(self):
        rec = KNNMusicRecommender(random_catalog(10))
        result = rec.recommend("song 3", top_k=3)
        self.assertEqual(len(result), 3)
        self.assertNotIn("Song 3", set(result["Song Title"]))

    def test_unknown_title_suggests_close_matches(self):
        rec = KNNMusicRecommender(
            _with_fillers(
                [track("Blinding Lights", "The Weeknd"), track("Levitating", "Dua Lipa")]
            )
        )
        with self.assertRaises(TrackNotFoundError) as ctx:
            rec.recommend("Blinding Light")
        self.assertIn("Blinding Lights", ctx.exception.suggestions)
        self.assertIn("Did you mean", str(ctx.exception))

    def test_shared_title_is_ambiguous_until_artist_given(self):
        rec = KNNMusicRecommender(
            _with_fillers([track("Home", "Alice", tempo=100.0), track("Home", "Bob", tempo=150.0)])
        )
        with self.assertRaises(AmbiguousTrackError) as ctx:
            rec.recommend("Home")
        self.assertEqual(sorted(a for _, a in ctx.exception.candidates), ["Alice", "Bob"])

        result = rec.recommend("home", top_k=3, artist="bob")
        self.assertEqual(len(result), 3)

    def test_unknown_artist_for_known_title(self):
        rec = KNNMusicRecommender(random_catalog(6))
        with self.assertRaises(TrackNotFoundError):
            rec.recommend("Song 1", artist="Nobody")


class SearchTests(unittest.TestCase):
    def test_query_is_excluded_by_id_even_with_identical_vectors(self):
        # A and B have identical vectors, so both sit at distance 0 from either query.
        # Ties sort by row order, so querying B puts the twin (A) *before* the query in
        # the neighbour list: dropping "the first neighbour" would remove A and leave B.
        rows = [track("A", "a1", "Pop", 120, 0.5, 0.5, 0.5, 0.5),
                track("B", "a2", "Pop", 120, 0.5, 0.5, 0.5, 0.5)]
        rec = KNNMusicRecommender(_with_fillers(rows))

        for query, twin in (("A", "B"), ("B", "A")):
            with self.subTest(query=query):
                result = rec.recommend(query, top_k=3)
                self.assertEqual(len(result), 3)
                self.assertNotIn(query, set(result["Song Title"]))
                self.assertEqual(result.iloc[0]["Song Title"], twin)
                self.assertAlmostEqual(result.iloc[0]["Similarity Score"], 100.0, places=4)

    def test_output_columns_and_numeric_scores(self):
        result = KNNMusicRecommender(random_catalog(12)).recommend("Song 0", top_k=5)
        self.assertEqual(list(result.columns), RESULT_COLUMNS)
        self.assertTrue(result["Similarity Score"].map(lambda v: isinstance(v, float)).all())
        scores = list(result["Similarity Score"])
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0.0 <= s <= 100.0 for s in scores))

    def test_top_k_is_clamped_to_catalog_size(self):
        result = KNNMusicRecommender(random_catalog(6)).recommend("Song 0", top_k=50)
        self.assertEqual(len(result), 5)

    def test_invalid_top_k(self):
        rec = KNNMusicRecommender(random_catalog(6))
        with self.assertRaises(ValueError):
            rec.recommend("Song 0", top_k=0)

    def test_single_track_catalog_cannot_recommend(self):
        rec = KNNMusicRecommender(make_df(track("Only")))
        with self.assertRaisesRegex(ValueError, "at least two"):
            rec.recommend("Only")

    def test_invalid_weights_are_rejected(self):
        rec = KNNMusicRecommender(random_catalog(6))
        with self.assertRaises(ValueError):
            rec.recommend("Song 0", w_audio=0, w_genre=0)

    def test_genre_weight_changes_the_ranking(self):
        rows = [
            track("Q", "q", "Pop", 120, 0.60, 0.60, 0.50, 0.50),
            track("R", "r", "Rock", 121, 0.60, 0.60, 0.50, 0.50),  # same vibe, other genre
            track("P", "p", "Pop", 150, 0.30, 0.30, 0.50, 0.50),  # same genre, other vibe
        ]
        rec = KNNMusicRecommender(_with_fillers(rows, n=12, seed=3))

        by_audio = rec.recommend("Q", top_k=1, w_genre=0.0)
        self.assertEqual(by_audio.iloc[0]["Song Title"], "R")

        by_genre = rec.recommend("Q", top_k=1, w_genre=10.0)
        self.assertEqual(by_genre.iloc[0]["Genres"], "Pop")

    def test_repeat_queries_with_changing_weights_stay_consistent(self):
        rec = KNNMusicRecommender(random_catalog(15))
        first = rec.recommend("Song 2", top_k=4, w_audio=2.0)
        rec.recommend("Song 2", top_k=4, w_audio=0.5)  # rebuilds the cached index
        again = rec.recommend("Song 2", top_k=4, w_audio=2.0)
        self.assertEqual(list(first["Song Title"]), list(again["Song Title"]))

    def test_backward_compatible_alias(self):
        rec = KNNMusicRecommender(random_catalog(8))
        self.assertEqual(
            list(rec.recommended("Song 1", top_k=2)["Song Title"]),
            list(rec.recommend("Song 1", top_k=2)["Song Title"]),
        )


class RecommendForTrackTests(unittest.TestCase):
    def test_finds_neighbours_for_a_track_not_in_the_catalog(self):
        rec = KNNMusicRecommender(random_catalog(20))
        result = rec.recommend_for_track(
            {"tempo": 120.0, "danceability": 0.5, "energy": 0.5, "acousticness": 0.5, "valence": 0.5},
            genre="Pop",
            top_k=5,
        )
        self.assertEqual(len(result), 5)
        self.assertEqual(list(result.columns), RESULT_COLUMNS)

    def test_matches_recommend_when_track_equals_a_catalog_row(self):
        # Feeding recommend_for_track the exact same features as an existing catalog
        # row should rank the catalog identically to recommend() on that row -- except
        # the row itself isn't excluded here (it's not treated as "the query").
        rec = KNNMusicRecommender(random_catalog(20))
        row = rec.df.iloc[3]
        from_track = rec.recommend_for_track(
            {f: row[f] for f in ["tempo", "danceability", "energy", "acousticness", "valence"]},
            genre=row["genre"],
            top_k=6,
        )
        from_title = rec.recommend(row["song_name"], top_k=5)
        # from_track's top result should be the row itself (distance ~0), then the
        # same 5 neighbours recommend() finds, in the same order.
        self.assertEqual(from_track.iloc[0]["Song Title"], row["song_name"])
        self.assertEqual(list(from_track["Song Title"])[1:], list(from_title["Song Title"]))

    def test_does_not_require_two_tracks(self):
        # Unlike recommend(), a 1-track catalog is fine: nothing is excluded by ID.
        rec = KNNMusicRecommender(make_df(track("Only")))
        result = rec.recommend_for_track(
            {"tempo": 120.0, "danceability": 0.5, "energy": 0.5, "acousticness": 0.5, "valence": 0.5},
            top_k=5,
        )
        self.assertEqual(len(result), 1)

    def test_missing_feature_raises(self):
        rec = KNNMusicRecommender(random_catalog(10))
        with self.assertRaisesRegex(ValueError, "Missing audio feature"):
            rec.recommend_for_track({"tempo": 120.0}, top_k=3)

    def test_invalid_genre_raises(self):
        rec = KNNMusicRecommender(random_catalog(10))
        with self.assertRaisesRegex(ValueError, "must be one of"):
            rec.recommend_for_track(
                {"tempo": 120.0, "danceability": 0.5, "energy": 0.5, "acousticness": 0.5, "valence": 0.5},
                genre="Not A Genre",
            )

    def test_invalid_top_k(self):
        rec = KNNMusicRecommender(random_catalog(10))
        with self.assertRaises(ValueError):
            rec.recommend_for_track(
                {"tempo": 120.0, "danceability": 0.5, "energy": 0.5, "acousticness": 0.5, "valence": 0.5},
                top_k=0,
            )


if __name__ == "__main__":
    unittest.main()
