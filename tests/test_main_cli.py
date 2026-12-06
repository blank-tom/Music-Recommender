import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.cache import CACHE_DIR_ENV_VAR
from src.models.knn_recommender import AmbiguousTrackError
from tests.helpers import make_df, random_catalog, track

ROOT = Path(__file__).resolve().parent.parent


class ImportTests(unittest.TestCase):
    def test_main_imports_and_defaults_resolve(self):
        # Regression: main.py used to raise KeyError('w_genre') at import time.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        module = importlib.import_module("main")
        self.assertEqual(set(module.DEFAULT_WEIGHTS), {"w_audio", "w_genre"})


class AmbiguityCallbackTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.csv = os.path.join(self._tmp.name, "songs.csv")
        rows = [track("Home", "Alice", tempo=100.0), track("Home", "Bob", tempo=150.0)]
        make_df(*rows, *random_catalog(8, seed=4).to_dict("records")).to_csv(self.csv, index=False)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        self.main = importlib.import_module("main")
        # Isolate the catalog cache to this test's tempdir; without this, every
        # run writes real .pkl files into the project's actual data/processed/.
        cache_dir = os.path.join(self._tmp.name, "cache")
        self._env_patcher = mock.patch.dict(os.environ, {CACHE_DIR_ENV_VAR: cache_dir})
        self._env_patcher.start()
        self.addCleanup(self._env_patcher.stop)

    def _run(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.main.run_recommender_pipeline(self.csv, "Home", top_k=2, **kwargs)

    def test_callback_choice_is_used_without_restarting(self):
        seen = []

        def pick_alice(candidates):
            seen.append(candidates)
            return "Alice"

        result = self._run(on_ambiguous=pick_alice)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(seen), 1)  # asked exactly once
        self.assertEqual(sorted(a for _, a in seen[0]), ["Alice", "Bob"])

    def test_cancelled_choice_raises(self):
        with self.assertRaises(AmbiguousTrackError):
            self._run(on_ambiguous=lambda candidates: None)

    def test_no_callback_raises(self):
        with self.assertRaises(AmbiguousTrackError):
            self._run()


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.csv = os.path.join(self._tmp.name, "songs.csv")
        random_catalog(20).to_csv(self.csv, index=False)
        # Isolate the catalog cache to this test's tempdir (see AmbiguityCallbackTests).
        self.cache_dir = os.path.join(self._tmp.name, "cache")

    def _run(self, *args):
        env = {**os.environ, CACHE_DIR_ENV_VAR: self.cache_dir}
        return subprocess.run(
            [sys.executable, str(ROOT / "main.py"), *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            stdin=subprocess.DEVNULL,
            timeout=120,
            env=env,
        )

    def test_successful_run(self):
        result = self._run("--song", "Song 3", "--data", self.csv, "--top_k", "3", "--no_prompt")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("FINAL RECOMMENDATIONS FOR: 'Song 3'", result.stdout)
        self.assertIn("%", result.stdout)

    def test_unknown_song_exits_with_error(self):
        result = self._run("--song", "Nope", "--data", self.csv, "--no_prompt")
        self.assertEqual(result.returncode, 1)
        self.assertIn("not found", result.stdout)

    def test_missing_data_file_exits_with_error(self):
        result = self._run("--song", "Song 3", "--data", self.csv + ".missing", "--no_prompt")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Catalog file not found", result.stdout)

    def test_ambiguous_title_needs_artist(self):
        path = os.path.join(self._tmp.name, "ambiguous.csv")
        rows = [track("Home", "Alice", tempo=100.0), track("Home", "Bob", tempo=150.0)]
        make_df(*rows, *random_catalog(8, seed=4).to_dict("records")).to_csv(path, index=False)

        failed = self._run("--song", "Home", "--data", path, "--no_prompt")
        self.assertEqual(failed.returncode, 1)
        self.assertIn("Specify the artist", failed.stdout)

        ok = self._run("--song", "Home", "--artist", "Alice", "--data", path, "--no_prompt")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

    def test_invalid_weight_flag_is_rejected_by_argparse(self):
        result = self._run("--song", "Song 3", "--data", self.csv, "--w_audio", "-1", "--no_prompt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--w_audio", result.stderr)

    def test_no_prompt_requires_song(self):
        result = self._run("--no_prompt", "--data", self.csv)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--song is required", result.stderr)

    def test_cache_is_written_and_reused_across_runs(self):
        first = self._run("--song", "Song 3", "--data", self.csv, "--no_prompt")
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertTrue(list(Path(self.cache_dir).glob("catalog_*.pkl")))

        second = self._run("--song", "Song 3", "--data", self.csv, "--no_prompt")
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertIn("Loaded cached catalog", second.stdout + second.stderr)

    def test_no_cache_flag_never_writes_cache_file(self):
        result = self._run("--song", "Song 3", "--data", self.csv, "--no_prompt", "--no-cache")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(Path(self.cache_dir).exists())

    def test_audio_data_flag_merges_two_files(self):
        identity_path = os.path.join(self._tmp.name, "identity.csv")
        audio_path = os.path.join(self._tmp.name, "audio.csv")
        import pandas as pd

        pd.DataFrame(
            {"song_name": ["Track 0", "Track 1", "Track 2"], "artist": ["A0", "A1", "A2"], "genre": ["Pop", "Rock", "Jazz"]}
        ).to_csv(identity_path, index=False)
        pd.DataFrame(
            {
                "song_name": ["Track 0", "Track 1", "Track 2"],
                "artist": ["A0", "A1", "A2"],
                "tempo": [120.0, 130.0, 140.0],
                "danceability": [0.5, 0.6, 0.7],
                "energy": [0.5, 0.6, 0.7],
                "acousticness": [0.5, 0.6, 0.7],
                "valence": [0.5, 0.6, 0.7],
            }
        ).to_csv(audio_path, index=False)

        result = self._run(
            "--song", "Track 0", "--data", identity_path, "--audio-data", audio_path, "--no_prompt"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Loading identity+genre from", result.stdout)
        self.assertIn("Loading audio features from", result.stdout)

    def test_clear_cache_removes_files_and_exits_before_loading_data(self):
        self._run("--song", "Song 3", "--data", self.csv, "--no_prompt")  # populate the cache
        # A normal run writes two cache files: the cleaned catalog AND the genre-midpoint
        # calibration result (see build_recommender) -- both are src.cache's responsibility.
        self.assertTrue(list(Path(self.cache_dir).glob("catalog_*.pkl")))
        self.assertTrue(list(Path(self.cache_dir).glob("genre_midpoint_*.pkl")))

        # --data points at a file that doesn't exist -- if --clear-cache tried to load
        # a catalog first, this would fail; it must exit before ever touching --data.
        result = self._run("--clear-cache", "--data", self.csv + ".does-not-exist")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Removed 2 cache file", result.stdout)
        self.assertFalse(list(Path(self.cache_dir).glob("catalog_*.pkl")))
        self.assertFalse(list(Path(self.cache_dir).glob("genre_midpoint_*.pkl")))

    def test_no_genre_calibration_flag_skips_the_calibration_cache_file(self):
        result = self._run(
            "--song", "Song 3", "--data", self.csv, "--no_prompt", "--no-genre-calibration"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(list(Path(self.cache_dir).glob("catalog_*.pkl")))
        self.assertFalse(list(Path(self.cache_dir).glob("genre_midpoint_*.pkl")))
        self.assertNotIn("Calibrating genre midpoint", result.stdout + result.stderr)

    def test_clear_cache_on_empty_cache_reports_zero(self):
        result = self._run("--clear-cache")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Removed 0 cache file", result.stdout)

    def test_list_cache_shows_populated_files(self):
        self._run("--song", "Song 3", "--data", self.csv, "--no_prompt")
        result = self._run("--list-cache")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("catalog_", result.stdout)
        self.assertIn("KB", result.stdout)

    def test_list_cache_on_empty_cache_says_so(self):
        result = self._run("--list-cache")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("No cache files found", result.stdout)

    def test_clear_cache_and_list_cache_together_is_rejected(self):
        result = self._run("--clear-cache", "--list-cache")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("can't be used together", result.stderr)

    def test_eval_sweep_prints_a_comparison_table(self):
        result = self._run(
            "--data", self.csv, "--eval-sweep", "1,1 0.2,2 2,0.2", "--eval-queries", "10", "--no-cache"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("WEIGHT COMPARISON", result.stdout)
        for pair in ("1.0", "0.2", "2.0"):
            self.assertIn(pair, result.stdout)

    def test_eval_sweep_rejects_malformed_pairs(self):
        result = self._run("--data", self.csv, "--eval-sweep", "not-a-pair", "--no-cache")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--eval-sweep", result.stderr)

    def test_eval_sweep_conflicts_with_query_track(self):
        result = self._run(
            "--data", self.csv, "--eval-sweep", "1,1", "--query-track",
            "--track-tempo", "120", "--track-danceability", "0.5", "--track-energy", "0.5",
            "--track-acousticness", "0.5", "--track-valence", "0.5", "--no-cache",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("can't be used together", result.stderr)

    def test_explicit_data_beats_resolver(self):
        result = self._run("--song", "Song 3", "--data", self.csv, "--no_prompt")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"Loading catalog from: {self.csv}", result.stdout)

    def test_explicit_nonexistent_data_beats_resolver(self):
        missing = os.path.join(self._tmp.name, "custom_missing.csv")
        result = self._run("--song", "Song 3", "--data", missing, "--no_prompt")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Catalog file not found", result.stdout)
        self.assertIn("custom_missing.csv", result.stdout)

    def test_clear_and_list_cache_work_with_no_catalog_present(self):
        empty_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(empty_tmp.cleanup)
        env = {**os.environ, CACHE_DIR_ENV_VAR: os.path.join(empty_tmp.name, "cache")}
        clear_res = subprocess.run(
            [sys.executable, str(ROOT / "main.py"), "--clear-cache"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            stdin=subprocess.DEVNULL,
            env=env,
        )
        self.assertEqual(clear_res.returncode, 0, clear_res.stdout + clear_res.stderr)
        list_res = subprocess.run(
            [sys.executable, str(ROOT / "main.py"), "--list-cache"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            stdin=subprocess.DEVNULL,
            env=env,
        )
        self.assertEqual(list_res.returncode, 0, list_res.stdout + list_res.stderr)

    def test_eof_error_from_input_gives_exit_1_and_short_message_no_traceback(self):
        result = self._run()
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            'No input available. Run with --song "<title>" --no_prompt for non-interactive use.',
            result.stdout,
        )
        self.assertNotIn("Traceback", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_eof_error_with_debug_shows_traceback(self):
        result = self._run("--debug")
        self.assertEqual(result.returncode, 1)
        output = result.stdout + result.stderr
        self.assertIn("Traceback", output)
        self.assertIn("EOFError", output)

    def test_keyboard_interrupt_in_process_gives_exit_130_and_cancelled(self):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import main as main_module

        with mock.patch("builtins.input", side_effect=KeyboardInterrupt):
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main_module.main([])
            self.assertEqual(code, 130)
            self.assertIn("Cancelled.", stdout.getvalue())
            self.assertNotIn("Traceback", stdout.getvalue())

    def test_debug_on_missing_file_run_prints_traceback(self):
        missing = os.path.join(self._tmp.name, "nonexistent.csv")
        result = self._run("--song", "Song 3", "--data", missing, "--no_prompt", "--debug")
        self.assertEqual(result.returncode, 1)
        output = result.stdout + result.stderr
        self.assertIn("Traceback", output)
        self.assertIn("FileNotFoundError", output)

    def test_missing_file_run_without_debug_has_no_traceback(self):
        missing = os.path.join(self._tmp.name, "nonexistent.csv")
        result = self._run("--song", "Song 3", "--data", missing, "--no_prompt")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Error: Catalog file not found", result.stdout)
        self.assertNotIn("Traceback", result.stdout)
        self.assertNotIn("Traceback", result.stderr)


class DefaultCatalogResolverTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from src.config import resolve_default_catalog_path

        self.resolve_default_catalog_path = resolve_default_catalog_path

    def test_resolver_picks_songs_csv_when_both_candidates_exist(self):
        (self.tmp_dir / "songs.csv").write_text("dummy", encoding="utf-8")
        (self.tmp_dir / "spotify-tracks-dataset-detailed.csv").write_text("dummy", encoding="utf-8")
        chosen = self.resolve_default_catalog_path(self.tmp_dir)
        self.assertEqual(chosen.name, "songs.csv")

    def test_resolver_falls_back_to_spotify_when_songs_csv_absent(self):
        (self.tmp_dir / "spotify-tracks-dataset-detailed.csv").write_text("dummy", encoding="utf-8")
        chosen = self.resolve_default_catalog_path(self.tmp_dir)
        self.assertEqual(chosen.name, "spotify-tracks-dataset-detailed.csv")

    def test_resolver_ignores_other_files(self):
        (self.tmp_dir / "ds2.csv").write_text("dummy", encoding="utf-8")
        (self.tmp_dir / "other.csv").write_text("dummy", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            self.resolve_default_catalog_path(self.tmp_dir)

    def test_resolver_error_message_lists_candidates_and_present_files(self):
        (self.tmp_dir / "ds2.csv").write_text("dummy", encoding="utf-8")
        with self.assertRaises(FileNotFoundError) as ctx:
            self.resolve_default_catalog_path(self.tmp_dir)
        msg = str(ctx.exception)
        self.assertIn("songs.csv", msg)
        self.assertIn("spotify-tracks-dataset-detailed.csv", msg)
        self.assertIn("ds2.csv", msg)
        self.assertIn("--data", msg)


if __name__ == "__main__":
    unittest.main()

