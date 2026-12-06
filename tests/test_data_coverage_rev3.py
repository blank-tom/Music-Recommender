import logging
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.cache import _fingerprint, cache_path
from src.config import AUDIO_FEATURES, GENRE_ALIASES, GENRES
from src.data_loader import DataLoader, _track_key
from tests.helpers import make_df, track


class DataCoverageRev3Tests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.old_cache_dir = os.environ.get("MUSIC_RECOMMENDER_CACHE_DIR")
        os.environ["MUSIC_RECOMMENDER_CACHE_DIR"] = self.temp_dir.name

    def tearDown(self):
        if self.old_cache_dir is not None:
            os.environ["MUSIC_RECOMMENDER_CACHE_DIR"] = self.old_cache_dir
        else:
            os.environ.pop("MUSIC_RECOMMENDER_CACHE_DIR", None)
        self.temp_dir.cleanup()

    def test_approved_subgenres_map_to_canonical_and_kept(self):
        df = make_df(
            track("Song 1", "Artist 1", "chicago-house"),
            track("Song 2", "Artist 2", "techno"),
            track("Song 3", "Artist 3", "alt-rock"),
            track("Song 4", "Artist 4", "heavy-metal"),
            track("Song 5", "Artist 5", "k-pop"),
            track("Song 6", "Artist 6", "pop-film"),
            track("Song 7", "Artist 7", "r-n-b"),
            track("Song 8", "Artist 8", "soul"),
            track("Song 9", "Artist 9", "bluegrass"),
            track("Song 10", "Artist 10", "opera"),
            track("Song 11", "Artist 11", "trip-hop"),
        )
        out = DataLoader.clean_catalog(df)
        expected = {
            "Song 1": "EDM",
            "Song 2": "EDM",
            "Song 3": "Rock",
            "Song 4": "Rock",
            "Song 5": "Pop",
            "Song 6": "Pop",
            "Song 7": "R&B",
            "Song 8": "R&B",
            "Song 9": "Country",
            "Song 10": "Classical",
            "Song 11": "Hip-Hop",
        }
        self.assertEqual(len(out), 11)
        self.assertEqual(dict(zip(out["song_name"], out["genre"])), expected)

    def test_unmappable_labels_are_dropped(self):
        df = make_df(
            track("Valid Pop", "A", "pop"),
            track("Comedy Track", "B", "comedy"),
            track("Study Sound", "C", "study"),
            track("Sleep Noise", "D", "sleep"),
        )
        out = DataLoader.clean_catalog(df, on_unknown_genre="drop")
        self.assertEqual(len(out), 1)
        self.assertEqual(list(out["song_name"]), ["Valid Pop"])

    def test_track_with_mappable_and_unmappable_duplicate_both_orders(self):
        # Order 1: mappable first, unmappable second
        df1 = make_df(
            track("Track A", "Artist X", "techno"),
            track("Track A", "Artist X", "study"),
        )
        out1 = DataLoader.clean_catalog(df1)
        self.assertEqual(len(out1), 1)
        self.assertEqual(out1.iloc[0]["genre"], "EDM")

        # Order 2: unmappable first, mappable second
        df2 = make_df(
            track("Track A", "Artist X", "study"),
            track("Track A", "Artist X", "techno"),
        )
        out2 = DataLoader.clean_catalog(df2)
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2.iloc[0]["genre"], "EDM")

    def test_duplicate_majority_rule(self):
        # 2 Rock rows vs 1 Pop row -> Rock wins
        df = make_df(
            track("Song Multi", "Artist M", "pop"),
            track("Song Multi", "Artist M", "alt-rock"),
            track("Song Multi", "Artist M", "grunge"),
        )
        out = DataLoader.clean_catalog(df)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["genre"], "Rock")

    def test_duplicate_tie_breaking_canonical_order(self):
        # 1 Pop vs 1 EDM -> Pop wins because Pop precedes EDM in GENRES
        df1 = make_df(
            track("Tie 1", "Artist T", "techno"),  # EDM
            track("Tie 1", "Artist T", "pop"),     # Pop
        )
        out1 = DataLoader.clean_catalog(df1)
        self.assertEqual(len(out1), 1)
        self.assertEqual(out1.iloc[0]["genre"], "Pop")

        # Reversed order in input
        df2 = make_df(
            track("Tie 1", "Artist T", "pop"),
            track("Tie 1", "Artist T", "techno"),
        )
        out2 = DataLoader.clean_catalog(df2)
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2.iloc[0]["genre"], "Pop")

        # 1 Jazz vs 1 R&B -> Jazz wins
        df3 = make_df(
            track("Tie 2", "Artist J", "r-n-b"),  # R&B
            track("Tie 2", "Artist J", "jazz"),   # Jazz
        )
        out3 = DataLoader.clean_catalog(df3)
        self.assertEqual(len(out3), 1)
        self.assertEqual(out3.iloc[0]["genre"], "Jazz")

    def test_shuffled_input_order_yields_identical_catalog(self):
        # Multi-track dataset with multiple duplicates, conflicts, and ties
        tracks = [
            track("Track 1", "Artist 1", "pop"),
            track("Track 1", "Artist 1", "techno"),
            track("Track 2", "Artist 2", "alt-rock"),
            track("Track 2", "Artist 2", "grunge"),
            track("Track 2", "Artist 2", "dance"),
            track("Track 3", "Artist 3", "r-n-b"),
            track("Track 3", "Artist 3", "study"),
            track("Track 4", "Artist 4", "bluegrass"),
            track("Track 5", "Artist 5", "opera"),
        ]
        df_orig = make_df(*tracks)
        out_orig = DataLoader.clean_catalog(df_orig)

        # Shuffle 5 times
        for seed in [1, 42, 99, 123, 777]:
            df_shuf = df_orig.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            out_shuf = DataLoader.clean_catalog(df_shuf)

            # Check identical track keys and genres
            self.assertEqual(
                dict(zip(_track_key(out_orig), out_orig["genre"])),
                dict(zip(_track_key(out_shuf), out_shuf["genre"])),
            )

    def test_fingerprint_changes_when_genre_aliases_change(self):
        fake_file = os.path.join(self.temp_dir.name, "catalog.csv")
        with open(fake_file, "w") as fh:
            fh.write("song_name,artist,genre,tempo,danceability,energy,acousticness,valence\n")
            fh.write("A,B,Pop,120,0.5,0.5,0.5,0.5\n")

        params = {"mode": "single", "on_unknown_genre": "drop"}
        fp1 = _fingerprint([fake_file], params)

        with patch.dict(GENRE_ALIASES, {"custom-subgenre": "Pop"}):
            fp2 = _fingerprint([fake_file], params)

        self.assertNotEqual(fp1, fp2)

    def test_funnel_summary_logging(self):
        # 6 rows:
        # - 1 missing artist
        # - 1 invalid tempo (<= 0)
        # - 1 unmapped genre ("comedy")
        # - 2 rows for "Track Dup" (one "pop", one "techno" -> 1 dup dropped)
        # - 1 unique track ("Track Solo", "pop")
        df = make_df(
            track("Missing Artist", None, "pop"),
            track("Bad Tempo", "A", "pop", tempo=-10.0),
            track("Joke", "B", "comedy"),
            track("Track Dup", "C", "pop"),
            track("Track Dup", "C", "techno"),
            track("Track Solo", "D", "pop"),
        )
        with self.assertLogs("src.data_loader", level="INFO") as log_cm:
            out = DataLoader.clean_catalog(df)

        self.assertEqual(len(out), 2)  # Track Dup and Track Solo
        # Check that funnel summary appears in logs
        funnel_logs = [m for m in log_cm.output if "Catalog funnel:" in m]
        self.assertTrue(len(funnel_logs) > 0)
        self.assertIn("raw=6", funnel_logs[0])
        self.assertIn("missing/invalid=2", funnel_logs[0])
        self.assertIn("unmapped_genre=1", funnel_logs[0])
        self.assertIn("duplicates_collapsed=1", funnel_logs[0])
        self.assertIn("kept=2", funnel_logs[0])


if __name__ == "__main__":
    unittest.main()
