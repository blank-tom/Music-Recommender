"""
Tests for the fuzzy-merge feature in src.data_loader (merge_catalogs(fuzzy=True),
_fuzzy_match, _auto_fuzzy_threshold, _primary_artist_key/_title_key) and its CLI
wiring in main.py (--fuzzy-merge/--fuzzy-threshold). Previously untested entirely;
the CLI tests specifically regression-test a real bug: --fuzzy-threshold used to
default to a concrete float (FUZZY_TITLE_THRESHOLD), so auto-calibration -- which
only triggers on fuzzy_title_threshold=None -- was unreachable from the CLI.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.config import AUDIO_FEATURES, AUTO_FUZZY_MIN_SAMPLES, FUZZY_TITLE_THRESHOLD
from src.data_loader import (
    DataLoader,
    _auto_fuzzy_threshold,
    _primary_artist_key,
    _title_key,
)

ROOT = Path(__file__).resolve().parent.parent
AUDIO_COLUMNS = ["song_name", "artist"] + AUDIO_FEATURES


def _audio_row(name, artist, tempo=120.0):
    return {"song_name": name, "artist": artist, "tempo": tempo,
            "danceability": 0.5, "energy": 0.5, "acousticness": 0.5, "valence": 0.5}


def _identity_df(*rows):
    return pd.DataFrame(list(rows), columns=["song_name", "artist", "genre"])


def _audio_df(*rows):
    return pd.DataFrame(list(rows), columns=AUDIO_COLUMNS)


class PrimaryArtistAndTitleKeyTests(unittest.TestCase):
    def test_primary_artist_strips_common_collaboration_separators(self):
        cases = [
            "Artist A;Featured Guest",
            "Artist A, Featured Guest",
            "Artist A & Featured Guest",
            "Artist A feat. Featured Guest",
            "Artist A ft. Featured Guest",
            "Artist A featuring Featured Guest",
            "Artist A x Featured Guest",
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(_primary_artist_key(case), "artist a")

    def test_primary_artist_is_case_and_space_insensitive(self):
        self.assertEqual(_primary_artist_key("  THE WEEKND  "), "the weeknd")

    def test_single_artist_is_unchanged(self):
        self.assertEqual(_primary_artist_key("Solo Artist"), "solo artist")

    def test_title_key_strips_and_lowers(self):
        self.assertEqual(_title_key("  Blinding Lights  "), "blinding lights")


class AutoFuzzyThresholdTests(unittest.TestCase):
    def test_clear_gap_is_found_at_its_midpoint(self):
        # genuine variants cluster high (~0.9), coincidental best-matches cluster low (~0.6)
        scores = [0.6, 0.61, 0.59, 0.62] + [0.9, 0.91, 0.89, 0.92] * 5
        threshold, info = _auto_fuzzy_threshold(scores, min_samples=5, min_gap=0.05)
        self.assertTrue(info["accepted"])
        self.assertTrue(0.62 < threshold < 0.89)

    def test_too_few_samples_falls_back(self):
        threshold, info = _auto_fuzzy_threshold([0.6, 0.9], min_samples=20, fallback=0.77)
        self.assertFalse(info["accepted"])
        self.assertEqual(threshold, 0.77)
        self.assertEqual(info["reason"], "too few candidate scores")

    def test_no_clear_gap_falls_back(self):
        # evenly spread, no dominant gap
        scores = [0.5 + i * 0.01 for i in range(30)]
        threshold, info = _auto_fuzzy_threshold(scores, min_samples=5, min_gap=0.05, fallback=0.77)
        self.assertFalse(info["accepted"])
        self.assertEqual(threshold, 0.77)
        self.assertEqual(info["reason"], "no clear separation")

    def test_scores_outside_search_range_are_ignored(self):
        # a stray near-0 and near-1 score shouldn't distort the gap search
        scores = [0.01, 0.99] + [0.6] * 15 + [0.9] * 15
        threshold, info = _auto_fuzzy_threshold(scores, search_range=(0.5, 0.97), min_samples=5, min_gap=0.05)
        self.assertTrue(info["accepted"])
        self.assertTrue(0.6 < threshold < 0.9)


class FuzzyMatchTests(unittest.TestCase):
    """merge_catalogs(fuzzy=True) / DataLoader._fuzzy_match, with a fixed threshold
    (auto-calibration is covered separately below -- these isolate the matching
    logic itself from the threshold-selection logic)."""

    def test_multi_artist_field_recovered_by_exact_title_pass(self):
        identity = _identity_df({"song_name": "Song", "artist": "Artist A", "genre": "Pop"})
        audio = _audio_df(_audio_row("Song", "Artist A;Featured Guest"))
        merged = DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=0.85)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged.iloc[0]["song_name"], "Song")

    def test_typo_recovered_above_threshold(self):
        identity = _identity_df({"song_name": "Blinding Lights", "artist": "The Weeknd", "genre": "Pop"})
        audio = _audio_df(_audio_row("Blindng Lights", "The Weeknd"))  # one letter dropped
        merged = DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=0.85)
        self.assertEqual(len(merged), 1)

    def test_below_threshold_is_not_matched(self):
        identity = _identity_df({"song_name": "Song Seven", "artist": "Artist A", "genre": "Pop"})
        audio = _audio_df(_audio_row("Song Seven (Extended Remix Version)", "Artist A"))
        with self.assertRaisesRegex(ValueError, "No tracks matched"):
            DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=0.85)

    def test_different_artist_is_never_matched_regardless_of_title_similarity(self):
        identity = _identity_df({"song_name": "Song", "artist": "Artist A", "genre": "Pop"})
        audio = _audio_df(_audio_row("Song", "Completely Different Artist"))
        with self.assertRaisesRegex(ValueError, "No tracks matched"):
            DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=0.5)

    def test_ambiguous_candidate_is_skipped_not_guessed(self):
        # two equally-good fuzzy candidates for the same primary artist -> skip, don't guess
        identity = _identity_df({"song_name": "Song", "artist": "Artist A", "genre": "Pop"})
        audio = _audio_df(
            _audio_row("Song X", "Artist A", tempo=100.0),
            _audio_row("Song Y", "Artist A", tempo=200.0),
        )
        with self.assertRaisesRegex(ValueError, "No tracks matched"):
            DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=0.3)

    def test_each_audio_row_is_used_at_most_once(self):
        # two identity rows could both fuzzy-match the SAME single audio row;
        # only one should actually claim it, the other stays unmatched
        identity = _identity_df(
            {"song_name": "Song", "artist": "Artist A", "genre": "Pop"},
            {"song_name": "Songg", "artist": "Artist A", "genre": "Rock"},
        )
        audio = _audio_df(_audio_row("Son", "Artist A"))
        merged = DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=0.5)
        self.assertEqual(len(merged), 1)

    def test_exact_match_is_tried_before_fuzzy_and_not_duplicated(self):
        identity = _identity_df({"song_name": "Song", "artist": "Artist A", "genre": "Pop"})
        audio = _audio_df(_audio_row("Song", "Artist A"))  # exact match available
        merged = DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=0.85)
        self.assertEqual(len(merged), 1)  # not matched twice (once exact, once fuzzy)

    def test_fuzzy_false_does_not_recover_anything_fuzzy_would(self):
        identity = _identity_df({"song_name": "Song", "artist": "Artist A", "genre": "Pop"})
        audio = _audio_df(_audio_row("Song", "Artist A;Featured Guest"))
        with self.assertRaisesRegex(ValueError, "No tracks matched"):
            DataLoader.merge_catalogs(identity, audio, fuzzy=False)


class AutoThresholdIntegrationTests(unittest.TestCase):
    """merge_catalogs(fuzzy=True, fuzzy_title_threshold=None) end-to-end: the
    threshold is calibrated from this file pair's own data, not fixed."""

    def _mixed_catalog(self, n_genuine=25, n_coincidental=25):
        """n_genuine rows with a realistic near-duplicate audio title (a single
        trailing character changed, like a small typo -- ratio ~0.9+, the kind of
        difference --fuzzy-merge's default threshold is meant to catch); n_coincidental
        rows with only an unrelated same-artist title (ratio far lower). Real variants
        should end up matched, coincidental ones should not.
        (Note: a remix/remaster-style SUFFIX, e.g. "(Remastered)", scores much lower
        under SequenceMatcher -- confirmed separately -- and needs a lowered threshold,
        not the default; that's intentionally not what's tested here.)
        """
        identity_rows, audio_rows = [], []
        for i in range(n_genuine):
            title = f"Real Song {i}"
            identity_rows.append({"song_name": title, "artist": f"Artist {i}", "genre": "Pop"})
            audio_rows.append(_audio_row(title[:-1] + "x", f"Artist {i}"))  # one trailing char changed
        for i in range(n_coincidental):
            identity_rows.append({"song_name": f"Unrelated {i}", "artist": f"Artist {i}00", "genre": "Pop"})
            audio_rows.append(_audio_row(f"Totally Different Track {i}", f"Artist {i}00"))
        return _identity_df(*identity_rows), _audio_df(*audio_rows)

    def test_auto_calibration_separates_genuine_from_coincidental_matches(self):
        identity, audio = self._mixed_catalog()
        merged = DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=None)
        matched_names = set(merged["song_name"])
        self.assertTrue(any(n.startswith("Real Song") for n in matched_names))
        self.assertFalse(any(n.startswith("Unrelated") for n in matched_names))

    def test_too_little_data_falls_back_to_the_static_default(self):
        # Fewer unmatched candidate rows than AUTO_FUZZY_MIN_SAMPLES -- must still
        # work (using the static fallback), not crash or refuse to merge.
        identity = _identity_df({"song_name": "Blindng Lights", "artist": "The Weeknd", "genre": "Pop"})
        audio = _audio_df(_audio_row("Blinding Lights", "The Weeknd"))
        self.assertLess(1, AUTO_FUZZY_MIN_SAMPLES)
        merged = DataLoader.merge_catalogs(identity, audio, fuzzy=True, fuzzy_title_threshold=None)
        self.assertEqual(len(merged), 1)  # ratio for a 1-letter typo clears the static 0.85 fallback too

    def test_load_merged_catalog_defaults_to_auto_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            identity_path = os.path.join(folder, "identity.csv")
            audio_path = os.path.join(folder, "audio.csv")
            identity, audio = self._mixed_catalog()
            identity.to_csv(identity_path, index=False)
            audio.to_csv(audio_path, index=False)
            out = DataLoader.load_merged_catalog(identity_path, audio_path, fuzzy=True)
        self.assertTrue(any(n.startswith("Real Song") for n in out["song_name"]))


class FuzzyMergeCliTests(unittest.TestCase):
    """Regression coverage for the CLI-wiring bug: --fuzzy-threshold used to
    default to a concrete float, making auto-calibration (fuzzy_title_threshold=
    None) unreachable from the command line regardless of what the DataLoader
    layer supported."""

    def setUp(self):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

    def test_fuzzy_threshold_defaults_to_none_in_parsed_args(self):
        import main

        args = main.build_parser().parse_args(["--song", "X", "--no_prompt"])
        self.assertIsNone(args.fuzzy_threshold)

    def test_explicit_fuzzy_threshold_overrides_the_default(self):
        import main

        args = main.build_parser().parse_args(
            ["--song", "X", "--no_prompt", "--fuzzy-threshold", "0.7"]
        )
        self.assertEqual(args.fuzzy_threshold, 0.7)

    def test_out_of_range_fuzzy_threshold_is_rejected(self):
        import main

        with self.assertRaises(SystemExit):
            main.build_parser().parse_args(
                ["--song", "X", "--no_prompt", "--fuzzy-threshold", "1.5"]
            )


class FuzzyMergeCliEndToEndTests(unittest.TestCase):
    """Real subprocess runs: confirms the fix actually reaches DataLoader, not
    just that argparse produces the right Namespace."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_dir = os.path.join(self._tmp.name, "cache")
        self.identity_path = os.path.join(self._tmp.name, "identity.csv")
        self.audio_path = os.path.join(self._tmp.name, "audio.csv")

        identity_rows, audio_rows = [], []
        for i in range(30):
            title = f"Real Song {i}"
            identity_rows.append({"song_name": title, "artist": f"Artist {i}", "genre": "Pop"})
            audio_rows.append(_audio_row(title[:-1] + "x", f"Artist {i}"))
        _identity_df(*identity_rows).to_csv(self.identity_path, index=False)
        _audio_df(*audio_rows).to_csv(self.audio_path, index=False)

    def _run(self, *args):
        env = {**os.environ, "MUSIC_RECOMMENDER_CACHE_DIR": self.cache_dir}
        return subprocess.run(
            [sys.executable, str(ROOT / "main.py"), *args],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
            stdin=subprocess.DEVNULL, timeout=120, env=env,
        )

    def test_omitting_fuzzy_threshold_triggers_auto_calibration(self):
        result = self._run(
            "--data", self.identity_path, "--audio-data", self.audio_path,
            "--fuzzy-merge", "--evaluate", "--eval-queries", "5", "--no-genre-calibration",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        combined = result.stdout + result.stderr
        self.assertIn("auto-calibrated from the data", combined)

    def test_explicit_fuzzy_threshold_is_used_as_a_fixed_value(self):
        result = self._run(
            "--data", self.identity_path, "--audio-data", self.audio_path,
            "--fuzzy-merge", "--fuzzy-threshold", str(FUZZY_TITLE_THRESHOLD),
            "--evaluate", "--eval-queries", "5", "--no-genre-calibration",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        combined = result.stdout + result.stderr
        self.assertIn(f"fixed at {FUZZY_TITLE_THRESHOLD}", combined)
        self.assertNotIn("auto-calibrated from the data", combined)


if __name__ == "__main__":
    unittest.main()
