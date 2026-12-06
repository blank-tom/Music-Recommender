"""
Tests for src.cache's automatic eviction (_evict_if_over_budget, triggered after
every successful cache write): when the cache directory's total size exceeds
config.CACHE_MAX_TOTAL_SIZE_MB, the oldest files (by mtime, across both
catalog_*.pkl and genre_midpoint_*.pkl) are deleted until it's back under budget.
"""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.cache import (
    cache_path,
    calibration_path,
    list_cache_files,
    load_or_build,
    load_or_calibrate_genre_midpoint,
)


# 1 MB payload so a handful of files cross a small test budget predictably,
# without the test depending on pickle's exact per-row overhead.
_PAYLOAD = "x" * (1024 * 1024)


def _big_catalog_df(tag: str) -> pd.DataFrame:
    return pd.DataFrame({"col": [tag, _PAYLOAD]})


class EvictionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_dir = Path(self._tmp.name) / "cache"
        self._sources = []  # keep every source file alive for the whole test

    def _source(self, i: int) -> str:
        path = Path(self._tmp.name) / f"source{i}.csv"
        path.write_text(f"song_name,artist\nA{i},a{i}\n")
        self._sources.append(path)
        return str(path)

    def _write_catalog(self, i: int):
        self._write_catalog_for(self._source(i), str(i))

    def _write_catalog_for(self, source_path: str, tag: str):
        load_or_build([source_path], {}, lambda: _big_catalog_df(tag), cache_dir=self.cache_dir)
        time.sleep(0.01)  # distinct, strictly increasing mtimes across writes

    def _total_size(self) -> int:
        return sum(f.stat().st_size for f in list_cache_files(self.cache_dir))

    def test_under_budget_nothing_is_evicted(self):
        with mock.patch("src.cache.CACHE_MAX_TOTAL_SIZE_MB", 100):
            for i in range(3):
                self._write_catalog(i)
        self.assertEqual(len(list_cache_files(self.cache_dir)), 3)

    def test_over_budget_evicts_oldest_first(self):
        sources = [self._source(i) for i in range(5)]
        # Budget must fit (just-written + exactly one older candidate) but not more,
        # so which one survives actually depends on eviction order, not just on
        # "evict everything except the newest write" either way.
        with mock.patch("src.cache.CACHE_MAX_TOTAL_SIZE_MB", 2.3):
            for i, src in enumerate(sources):
                self._write_catalog_for(src, str(i))
        remaining = list_cache_files(self.cache_dir)
        self.assertEqual(len(remaining), 2)
        self.assertLessEqual(self._total_size(), int(2.3 * 1024 * 1024) + 4096)
        # the just-written file survives, and the SURVIVING older file must be the
        # most-recently-written of the candidates (#3) -- oldest-first eviction
        # removes #0, #1, #2 before touching #3; newest-first would keep #0 instead
        self.assertIn(cache_path([sources[-1]], {}, self.cache_dir), remaining)
        self.assertIn(cache_path([sources[3]], {}, self.cache_dir), remaining)
        self.assertNotIn(cache_path([sources[0]], {}, self.cache_dir), remaining)
        self.assertNotIn(cache_path([sources[1]], {}, self.cache_dir), remaining)
        self.assertNotIn(cache_path([sources[2]], {}, self.cache_dir), remaining)

    def test_the_just_written_file_is_never_evicted_by_its_own_write(self):
        with mock.patch("src.cache.CACHE_MAX_TOTAL_SIZE_MB", 1):  # smaller than a single file
            self._write_catalog(0)
        files = list_cache_files(self.cache_dir)
        self.assertEqual(len(files), 1)  # survives despite exceeding the budget alone

    def test_zero_budget_disables_eviction(self):
        with mock.patch("src.cache.CACHE_MAX_TOTAL_SIZE_MB", 0):
            for i in range(5):
                self._write_catalog(i)
        self.assertEqual(len(list_cache_files(self.cache_dir)), 5)

    def test_negative_budget_also_disables_eviction(self):
        with mock.patch("src.cache.CACHE_MAX_TOTAL_SIZE_MB", -1):
            for i in range(3):
                self._write_catalog(i)
        self.assertEqual(len(list_cache_files(self.cache_dir)), 3)

    def test_eviction_considers_both_catalog_and_calibration_files_together(self):
        # Budget fits (just-written + exactly one older candidate) but not all three,
        # so which older file survives actually depends on eviction order.
        with mock.patch("src.cache.CACHE_MAX_TOTAL_SIZE_MB", 2.5):
            src0 = self._source(0)
            self._write_catalog_for(src0, "0")  # ~1MB, oldest
            time.sleep(0.01)
            src1 = self._source(1)
            load_or_calibrate_genre_midpoint(
                [src1], {},
                lambda: {"genre_midpoint_weight": 0.1, "_pad": _PAYLOAD},
                cache_dir=self.cache_dir,
            )  # ~1MB, middle
            time.sleep(0.01)
            src2 = self._source(2)
            self._write_catalog_for(src2, "2")  # ~1MB, newest -- pushes total over the 2.5MB budget
        remaining = list_cache_files(self.cache_dir)
        self.assertEqual(len(remaining), 2)
        self.assertLessEqual(self._total_size(), int(2.5 * 1024 * 1024) + 4096)
        # deterministic paths, not content-sniffing: the just-written catalog (2)
        # and the middle calibration file (1) must survive; the oldest (catalog 0)
        # must be evicted first, regardless of which kind of file it is
        self.assertIn(cache_path([src2], {}, self.cache_dir), remaining)
        self.assertIn(calibration_path([src1], {}, self.cache_dir), remaining)
        self.assertNotIn(cache_path([src0], {}, self.cache_dir), remaining)

    def test_a_write_failure_during_eviction_does_not_undo_the_write_itself(self):
        """Eviction is best-effort housekeeping; it must never make a successful
        cache write look like it failed."""
        with mock.patch("src.cache.CACHE_MAX_TOTAL_SIZE_MB", 1):
            with mock.patch("src.cache._evict_if_over_budget", side_effect=RuntimeError("boom")):
                df = load_or_build(
                    [self._source(0)], {}, lambda: _big_catalog_df("0"), cache_dir=self.cache_dir
                )
        self.assertEqual(len(df), 2)
        self.assertEqual(len(list_cache_files(self.cache_dir)), 1)  # write still succeeded

    def test_env_var_cache_dir_is_respected_by_eviction(self):
        env_dir = Path(self._tmp.name) / "env_cache"
        with mock.patch.dict(os.environ, {"MUSIC_RECOMMENDER_CACHE_DIR": str(env_dir)}):
            with mock.patch("src.cache.CACHE_MAX_TOTAL_SIZE_MB", 2):
                for i in range(5):
                    load_or_build([self._source(i)], {}, lambda i=i: _big_catalog_df(str(i)))
                    time.sleep(0.01)
        files = list(env_dir.glob("catalog_*.pkl"))
        self.assertGreater(len(files), 0)
        self.assertLess(len(files), 5)


if __name__ == "__main__":
    unittest.main()
