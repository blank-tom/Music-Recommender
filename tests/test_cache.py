import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.cache import cache_path, clear_cache, list_cache_files, load_or_build


class CacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_dir = Path(self._tmp.name) / "cache"
        self.source = Path(self._tmp.name) / "source.csv"
        self.source.write_text("song_name,artist\nA,a\n")
        self.calls = 0

    def _build_fn(self, value="built"):
        def _fn():
            self.calls += 1
            return pd.DataFrame({"col": [value]})

        return _fn

    def test_first_call_builds_and_writes_cache(self):
        out = load_or_build([str(self.source)], {"p": 1}, self._build_fn(), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 1)
        self.assertEqual(list(out["col"]), ["built"])
        files = list(self.cache_dir.glob("catalog_*.pkl"))
        self.assertEqual(len(files), 1)

    def test_second_call_hits_cache_without_rebuilding(self):
        load_or_build([str(self.source)], {"p": 1}, self._build_fn("first"), cache_dir=self.cache_dir)
        out = load_or_build([str(self.source)], {"p": 1}, self._build_fn("second"), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 1)  # second build_fn never ran
        self.assertEqual(list(out["col"]), ["first"])  # cached value, not the new one

    def test_different_params_are_a_cache_miss(self):
        load_or_build([str(self.source)], {"p": 1}, self._build_fn("a"), cache_dir=self.cache_dir)
        out = load_or_build([str(self.source)], {"p": 2}, self._build_fn("b"), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 2)
        self.assertEqual(list(out["col"]), ["b"])

    def test_changed_file_size_is_a_cache_miss(self):
        load_or_build([str(self.source)], {}, self._build_fn("a"), cache_dir=self.cache_dir)
        self.source.write_text("song_name,artist\nA,a\nB,b\n")  # different size
        out = load_or_build([str(self.source)], {}, self._build_fn("b"), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 2)
        self.assertEqual(list(out["col"]), ["b"])

    def test_changed_mtime_same_size_and_content_is_a_cache_miss(self):
        load_or_build([str(self.source)], {}, self._build_fn("a"), cache_dir=self.cache_dir)
        future = time.time() + 5
        os.utime(self.source, (future, future))  # identical bytes, different mtime only
        out = load_or_build([str(self.source)], {}, self._build_fn("b"), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 2)
        self.assertEqual(list(out["col"]), ["b"])

    def test_config_change_invalidates_cache(self):
        load_or_build([str(self.source)], {}, self._build_fn("a"), cache_dir=self.cache_dir)
        with mock.patch("src.cache.GENRES", ["Totally", "Different"]):
            out = load_or_build([str(self.source)], {}, self._build_fn("b"), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 2)
        self.assertEqual(list(out["col"]), ["b"])

    def test_force_rebuild_always_calls_build_fn_and_overwrites(self):
        load_or_build([str(self.source)], {}, self._build_fn("a"), cache_dir=self.cache_dir)
        out = load_or_build(
            [str(self.source)], {}, self._build_fn("b"), cache_dir=self.cache_dir, force_rebuild=True
        )
        self.assertEqual(self.calls, 2)
        self.assertEqual(list(out["col"]), ["b"])
        # and the cache file now reflects the rebuilt value
        again = load_or_build([str(self.source)], {}, self._build_fn("c"), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 2)  # third build_fn never ran; "b" was cached
        self.assertEqual(list(again["col"]), ["b"])

    def test_use_cache_false_never_reads_or_writes(self):
        load_or_build([str(self.source)], {}, self._build_fn("a"), cache_dir=self.cache_dir, use_cache=False)
        self.assertFalse(self.cache_dir.exists())
        out = load_or_build([str(self.source)], {}, self._build_fn("b"), cache_dir=self.cache_dir, use_cache=False)
        self.assertEqual(self.calls, 2)
        self.assertEqual(list(out["col"]), ["b"])

    def test_corrupt_cache_file_falls_back_to_rebuild(self):
        path = cache_path([str(self.source)], {}, self.cache_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a valid pickle")
        out = load_or_build([str(self.source)], {}, self._build_fn("rebuilt"), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 1)
        self.assertEqual(list(out["col"]), ["rebuilt"])

    def test_wrong_type_in_cache_file_falls_back_to_rebuild(self):
        import pickle

        path = cache_path([str(self.source)], {}, self.cache_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"not": "a dataframe"}, f)
        out = load_or_build([str(self.source)], {}, self._build_fn("rebuilt"), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 1)
        self.assertEqual(list(out["col"]), ["rebuilt"])

    def test_missing_source_file_raises_file_not_found_before_building(self):
        missing = Path(self._tmp.name) / "does_not_exist.csv"
        with self.assertRaisesRegex(FileNotFoundError, "Catalog file not found"):
            load_or_build([str(missing)], {}, self._build_fn(), cache_dir=self.cache_dir)
        self.assertEqual(self.calls, 0)  # never even tried to build

    def test_two_source_files_both_count_toward_the_fingerprint(self):
        second_source = Path(self._tmp.name) / "second.csv"
        second_source.write_text("x\n")
        load_or_build([str(self.source), str(second_source)], {}, self._build_fn("a"), cache_dir=self.cache_dir)
        second_source.write_text("x\ny\n")  # only the second file changes
        out = load_or_build(
            [str(self.source), str(second_source)], {}, self._build_fn("b"), cache_dir=self.cache_dir
        )
        self.assertEqual(self.calls, 2)
        self.assertEqual(list(out["col"]), ["b"])

    def test_env_var_override_is_used_when_cache_dir_not_passed(self):
        env_dir = Path(self._tmp.name) / "env_cache"
        with mock.patch.dict(os.environ, {"MUSIC_RECOMMENDER_CACHE_DIR": str(env_dir)}):
            load_or_build([str(self.source)], {}, self._build_fn("a"))
        self.assertTrue(list(env_dir.glob("catalog_*.pkl")))

    def test_explicit_cache_dir_wins_over_env_var(self):
        env_dir = Path(self._tmp.name) / "env_cache_unused"
        with mock.patch.dict(os.environ, {"MUSIC_RECOMMENDER_CACHE_DIR": str(env_dir)}):
            load_or_build([str(self.source)], {}, self._build_fn("a"), cache_dir=self.cache_dir)
        self.assertFalse(env_dir.exists())
        self.assertTrue(list(self.cache_dir.glob("catalog_*.pkl")))


class ListAndClearCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_dir = Path(self._tmp.name) / "cache"
        self.source = Path(self._tmp.name) / "source.csv"
        self.source.write_text("song_name,artist\nA,a\n")

    def _populate(self, n=3):
        for i in range(n):
            load_or_build(
                [str(self.source)], {"p": i}, lambda i=i: pd.DataFrame({"col": [i]}), cache_dir=self.cache_dir
            )

    def test_list_cache_files_empty_when_directory_missing(self):
        self.assertEqual(list_cache_files(self.cache_dir), [])

    def test_list_cache_files_returns_every_file_sorted(self):
        self._populate(3)
        files = list_cache_files(self.cache_dir)
        self.assertEqual(len(files), 3)
        self.assertEqual(files, sorted(files))
        self.assertTrue(all(f.name.startswith("catalog_") for f in files))

    def test_list_cache_files_ignores_unrelated_files(self):
        self._populate(1)
        (self.cache_dir / "not_a_cache_file.txt").write_text("hello")
        files = list_cache_files(self.cache_dir)
        self.assertEqual(len(files), 1)

    def test_clear_cache_removes_every_file_and_reports_the_count(self):
        self._populate(4)
        removed = clear_cache(self.cache_dir)
        self.assertEqual(removed, 4)
        self.assertEqual(list_cache_files(self.cache_dir), [])

    def test_clear_cache_on_empty_or_missing_directory_removes_nothing(self):
        self.assertEqual(clear_cache(self.cache_dir), 0)  # directory doesn't exist yet
        self.cache_dir.mkdir(parents=True)
        self.assertEqual(clear_cache(self.cache_dir), 0)  # exists but empty

    def test_clear_cache_then_next_load_is_a_fresh_build(self):
        self._populate(1)
        clear_cache(self.cache_dir)
        calls = []
        load_or_build(
            [str(self.source)], {"p": 0}, lambda: calls.append(1) or pd.DataFrame({"col": [0]}),
            cache_dir=self.cache_dir,
        )
        self.assertEqual(len(calls), 1)  # rebuilt, not silently "still cached" somehow

    def test_list_and_clear_respect_env_var_override(self):
        with mock.patch.dict(os.environ, {"MUSIC_RECOMMENDER_CACHE_DIR": str(self.cache_dir)}):
            self._populate_default_dir()
            self.assertEqual(len(list_cache_files()), 1)
            self.assertEqual(clear_cache(), 1)
            self.assertEqual(list_cache_files(), [])

    def _populate_default_dir(self):
        load_or_build([str(self.source)], {}, lambda: pd.DataFrame({"col": [0]}))


if __name__ == "__main__":
    unittest.main()
