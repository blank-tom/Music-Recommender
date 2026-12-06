"""
Tests for src.cache's genre-midpoint calibration cache: calibration_path,
load_or_calibrate_genre_midpoint, and list_cache_files()/clear_cache()'s handling
of genre_midpoint_*.pkl alongside catalog_*.pkl. See test_cache.py for the
catalog-cache tests this deliberately mirrors.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.cache import (
    calibration_path,
    clear_cache,
    list_cache_files,
    load_or_build,
    load_or_calibrate_genre_midpoint,
)


class CalibrationCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_dir = Path(self._tmp.name) / "cache"
        self.source = Path(self._tmp.name) / "source.csv"
        self.source.write_text("song_name,artist\nA,a\n")
        self.calls = 0

    def _calibrate_fn(self, weight=0.5):
        def _fn():
            self.calls += 1
            return {"genre_midpoint_weight": weight, "degenerate": False}

        return _fn

    def test_first_call_calibrates_and_writes_cache(self):
        result = load_or_calibrate_genre_midpoint(
            [str(self.source)], {"p": 1}, self._calibrate_fn(), cache_dir=self.cache_dir
        )
        self.assertEqual(self.calls, 1)
        self.assertEqual(result["genre_midpoint_weight"], 0.5)
        files = list(self.cache_dir.glob("genre_midpoint_*.pkl"))
        self.assertEqual(len(files), 1)

    def test_second_call_hits_cache_without_recalibrating(self):
        load_or_calibrate_genre_midpoint(
            [str(self.source)], {"p": 1}, self._calibrate_fn(0.1), cache_dir=self.cache_dir
        )
        result = load_or_calibrate_genre_midpoint(
            [str(self.source)], {"p": 1}, self._calibrate_fn(0.9), cache_dir=self.cache_dir
        )
        self.assertEqual(self.calls, 1)  # second calibrate_fn never ran
        self.assertEqual(result["genre_midpoint_weight"], 0.1)  # cached value, not the new one

    def test_different_params_are_a_cache_miss(self):
        load_or_calibrate_genre_midpoint(
            [str(self.source)], {"p": 1}, self._calibrate_fn(0.1), cache_dir=self.cache_dir
        )
        result = load_or_calibrate_genre_midpoint(
            [str(self.source)], {"p": 2}, self._calibrate_fn(0.9), cache_dir=self.cache_dir
        )
        self.assertEqual(self.calls, 2)
        self.assertEqual(result["genre_midpoint_weight"], 0.9)

    def test_catalog_cache_and_calibration_cache_are_independent(self):
        """A catalog-cache miss/hit must not affect the calibration cache, and vice versa."""
        import pandas as pd

        catalog_calls = []
        load_or_build(
            [str(self.source)], {"p": 1},
            lambda: (catalog_calls.append(1), pd.DataFrame({"c": [1]}))[1],
            cache_dir=self.cache_dir,
        )
        load_or_calibrate_genre_midpoint(
            [str(self.source)], {"p": 1}, self._calibrate_fn(0.3), cache_dir=self.cache_dir
        )
        self.assertEqual(len(catalog_calls), 1)
        self.assertEqual(self.calls, 1)

        # Re-running both with the SAME params must hit both caches independently.
        load_or_build(
            [str(self.source)], {"p": 1},
            lambda: (catalog_calls.append(1), pd.DataFrame({"c": [1]}))[1],
            cache_dir=self.cache_dir,
        )
        load_or_calibrate_genre_midpoint(
            [str(self.source)], {"p": 1}, self._calibrate_fn(0.9), cache_dir=self.cache_dir
        )
        self.assertEqual(len(catalog_calls), 1)  # still cached
        self.assertEqual(self.calls, 1)  # still cached

    def test_force_rebuild_always_calibrates_and_overwrites(self):
        load_or_calibrate_genre_midpoint(
            [str(self.source)], {}, self._calibrate_fn(0.1), cache_dir=self.cache_dir
        )
        result = load_or_calibrate_genre_midpoint(
            [str(self.source)], {}, self._calibrate_fn(0.2), cache_dir=self.cache_dir, force_rebuild=True
        )
        self.assertEqual(self.calls, 2)
        self.assertEqual(result["genre_midpoint_weight"], 0.2)
        again = load_or_calibrate_genre_midpoint(
            [str(self.source)], {}, self._calibrate_fn(0.3), cache_dir=self.cache_dir
        )
        self.assertEqual(self.calls, 2)  # third calibrate_fn never ran; 0.2 was cached
        self.assertEqual(again["genre_midpoint_weight"], 0.2)

    def test_use_cache_false_never_reads_or_writes(self):
        load_or_calibrate_genre_midpoint(
            [str(self.source)], {}, self._calibrate_fn(0.1), cache_dir=self.cache_dir, use_cache=False
        )
        self.assertFalse(self.cache_dir.exists())
        result = load_or_calibrate_genre_midpoint(
            [str(self.source)], {}, self._calibrate_fn(0.2), cache_dir=self.cache_dir, use_cache=False
        )
        self.assertEqual(self.calls, 2)
        self.assertEqual(result["genre_midpoint_weight"], 0.2)

    def test_corrupt_cache_file_falls_back_to_recalibrating(self):
        path = calibration_path([str(self.source)], {}, self.cache_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a valid pickle")
        result = load_or_calibrate_genre_midpoint(
            [str(self.source)], {}, self._calibrate_fn(0.7), cache_dir=self.cache_dir
        )
        self.assertEqual(self.calls, 1)
        self.assertEqual(result["genre_midpoint_weight"], 0.7)

    def test_missing_key_in_cache_file_falls_back_to_recalibrating(self):
        import pickle

        path = calibration_path([str(self.source)], {}, self.cache_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"not": "a calibration result"}, f)
        result = load_or_calibrate_genre_midpoint(
            [str(self.source)], {}, self._calibrate_fn(0.7), cache_dir=self.cache_dir
        )
        self.assertEqual(self.calls, 1)
        self.assertEqual(result["genre_midpoint_weight"], 0.7)

    def test_missing_source_file_raises_before_calibrating(self):
        missing = Path(self._tmp.name) / "does_not_exist.csv"
        with self.assertRaisesRegex(FileNotFoundError, "Catalog file not found"):
            load_or_calibrate_genre_midpoint(
                [str(missing)], {}, self._calibrate_fn(), cache_dir=self.cache_dir
            )
        self.assertEqual(self.calls, 0)  # never even tried to calibrate

    def test_calibration_path_differs_from_catalog_cache_path_for_the_same_source(self):
        from src.cache import cache_path

        catalog = cache_path([str(self.source)], {}, self.cache_dir)
        calibration = calibration_path([str(self.source)], {}, self.cache_dir)
        self.assertNotEqual(catalog, calibration)
        self.assertTrue(catalog.name.startswith("catalog_"))
        self.assertTrue(calibration.name.startswith("genre_midpoint_"))

    def test_env_var_override_is_used_when_cache_dir_not_passed(self):
        env_dir = Path(self._tmp.name) / "env_cache"
        with mock.patch.dict(os.environ, {"MUSIC_RECOMMENDER_CACHE_DIR": str(env_dir)}):
            load_or_calibrate_genre_midpoint([str(self.source)], {}, self._calibrate_fn())
        self.assertTrue(list(env_dir.glob("genre_midpoint_*.pkl")))


class ListAndClearBothCacheKindsTests(unittest.TestCase):
    """list_cache_files()/clear_cache() must handle catalog_*.pkl and genre_midpoint_*.pkl together."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_dir = Path(self._tmp.name) / "cache"
        self.source = Path(self._tmp.name) / "source.csv"
        self.source.write_text("song_name,artist\nA,a\n")

    def _populate_catalog(self, n=1, start=0):
        import pandas as pd

        for i in range(start, start + n):
            load_or_build(
                [str(self.source)], {"p": i}, lambda i=i: pd.DataFrame({"col": [i]}), cache_dir=self.cache_dir
            )

    def _populate_calibration(self, n=1, start=0):
        for i in range(start, start + n):
            load_or_calibrate_genre_midpoint(
                [str(self.source)],
                {"p": i},
                lambda i=i: {"genre_midpoint_weight": float(i), "degenerate": False},
                cache_dir=self.cache_dir,
            )

    def test_list_includes_both_kinds_together(self):
        self._populate_catalog(2, start=0)
        self._populate_calibration(3, start=0)
        files = list_cache_files(self.cache_dir)
        self.assertEqual(len(files), 5)
        self.assertEqual(sum(f.name.startswith("catalog_") for f in files), 2)
        self.assertEqual(sum(f.name.startswith("genre_midpoint_") for f in files), 3)

    def test_list_is_sorted_across_both_kinds(self):
        self._populate_catalog(2, start=0)
        self._populate_calibration(2, start=0)
        files = list_cache_files(self.cache_dir)
        self.assertEqual(files, sorted(files))

    def test_clear_removes_both_kinds_and_counts_correctly(self):
        self._populate_catalog(2, start=0)
        self._populate_calibration(3, start=0)
        removed = clear_cache(self.cache_dir)
        self.assertEqual(removed, 5)
        self.assertEqual(list_cache_files(self.cache_dir), [])

    def test_clear_does_not_remove_unrelated_files(self):
        self._populate_catalog(1)
        self._populate_calibration(1)
        (self.cache_dir / "notes.txt").write_text("keep me")
        removed = clear_cache(self.cache_dir)
        self.assertEqual(removed, 2)
        self.assertTrue((self.cache_dir / "notes.txt").is_file())

    def test_only_calibration_files_present_still_lists_and_clears_correctly(self):
        self._populate_calibration(3)
        self.assertEqual(len(list_cache_files(self.cache_dir)), 3)
        self.assertEqual(clear_cache(self.cache_dir), 3)

    def test_stale_tmp_files_from_an_interrupted_write_are_not_counted(self):
        """catalog_*.pkl.tmp / genre_midpoint_*.pkl.tmp are write-in-progress files
        (see load_or_build/load_or_calibrate_genre_midpoint's atomic rename), not
        finished cache entries -- list/clear must ignore them."""
        self._populate_catalog(1)
        self._populate_calibration(1)
        (self.cache_dir / "catalog_deadbeef.pkl.tmp").write_bytes(b"partial")
        (self.cache_dir / "genre_midpoint_deadbeef.pkl.tmp").write_bytes(b"partial")
        self.assertEqual(len(list_cache_files(self.cache_dir)), 2)
        self.assertEqual(clear_cache(self.cache_dir), 2)
        # the stale .tmp files are untouched by clear_cache, since they were never counted
        self.assertTrue((self.cache_dir / "catalog_deadbeef.pkl.tmp").exists())
        self.assertTrue((self.cache_dir / "genre_midpoint_deadbeef.pkl.tmp").exists())


if __name__ == "__main__":
    unittest.main()
