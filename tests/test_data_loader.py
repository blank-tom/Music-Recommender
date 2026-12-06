import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.data_loader import DataLoader
from src.config import AUDIO_FEATURES as AUDIO_FEATURES_FOR_TEST
from tests.helpers import make_df, random_catalog, track


class ValidateCatalogTests(unittest.TestCase):
    def test_missing_columns_raise_value_error(self):
        df = random_catalog(5).drop(columns=["artist"])
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            DataLoader.validate_catalog(df)

    def test_empty_catalog_raises(self):
        with self.assertRaisesRegex(ValueError, "no rows"):
            DataLoader.validate_catalog(random_catalog(5).iloc[0:0])

    def test_valid_catalog_passes(self):
        self.assertTrue(DataLoader.validate_catalog(random_catalog(5)))


class CleanCatalogTests(unittest.TestCase):
    def test_genre_labels_are_normalized(self):
        df = make_df(
            track("A", "a", "hip hop"),
            track("B", "b", "Hip-Hop"),
            track("C", "c", "RAP"),
            track("D", "d", " pop "),
            track("E", "e", "Electronic"),
        )
        out = DataLoader.clean_catalog(df)
        self.assertEqual(list(out["genre"]), ["Hip-Hop", "Hip-Hop", "Hip-Hop", "Pop", "EDM"])

    def test_unknown_genre_policies(self):
        df = make_df(track("A", "a", "Pop"), track("B", "b", "Polka"), track("C", "c", None))

        dropped = DataLoader.clean_catalog(df, on_unknown_genre="drop")
        self.assertEqual(list(dropped["song_name"]), ["A"])

        with self.assertRaisesRegex(ValueError, "outside the supported set"):
            DataLoader.clean_catalog(df, on_unknown_genre="error")

        kept = DataLoader.clean_catalog(df, on_unknown_genre="keep")
        self.assertEqual(len(kept), 3)
        self.assertEqual(int(kept["genre"].isna().sum()), 2)

        with self.assertRaises(ValueError):
            DataLoader.clean_catalog(df, on_unknown_genre="nonsense")

    def test_duplicates_are_case_and_space_insensitive(self):
        df = make_df(
            track("Song", "Artist"),
            track("song ", " ARTIST"),
            track("Song", "Other Artist"),
        )
        out = DataLoader.clean_catalog(df)
        self.assertEqual(len(out), 2)

    def test_invalid_audio_rows_are_dropped(self):
        df = make_df(
            track("zero tempo", "a", tempo=0.0),
            track("nan energy", "b", energy=float("nan")),
            track("text value", "c", danceability="oops"),
            track("good", "d"),
        )
        out = DataLoader.clean_catalog(df)
        self.assertEqual(list(out["song_name"]), ["good"])

    def test_rb_and_rap_tags_map_correctly_misc_does_not(self):
        # The Genius/5M-Lyrics dataset's tag values: pop, rock, rb, rap, country, misc.
        df = make_df(
            track("A", "a", "rb"),
            track("B", "b", "rap"),
            track("C", "c", "misc"),
        )
        out = DataLoader.clean_catalog(df, on_unknown_genre="drop")
        self.assertEqual(dict(zip(out["song_name"], out["genre"])), {"A": "R&B", "B": "Hip-Hop"})

    def test_rows_without_title_or_artist_are_dropped(self):
        df = make_df(track("", "a"), track("B", None), track("C", "c"))
        out = DataLoader.clean_catalog(df)
        self.assertEqual(list(out["song_name"]), ["C"])

    def test_index_is_reset(self):
        df = make_df(track("A", "a", "Polka"), track("B", "b"), track("C", "c"))
        out = DataLoader.clean_catalog(df)
        self.assertEqual(list(out.index), [0, 1])

    def test_nothing_valid_raises(self):
        with self.assertRaisesRegex(ValueError, "No valid tracks"):
            DataLoader.clean_catalog(make_df(track("A", "a", tempo=0.0)))


class ColumnMappingTests(unittest.TestCase):
    def test_genius_style_columns_are_mapped(self):
        # title -> song_name, tag -> genre, artist already matches; extra columns
        # (lyrics, views, id, ...) are simply ignored, not errors.
        df = random_catalog(5).rename(columns={"song_name": "title", "genre": "tag"})
        df["lyrics"] = "some lyric text"
        df["views"] = 100
        mapped = DataLoader.map_columns(df)
        self.assertIn("song_name", mapped.columns)
        self.assertIn("genre", mapped.columns)
        self.assertNotIn("title", mapped.columns)
        self.assertNotIn("tag", mapped.columns)
        # unrecognized columns pass through untouched
        self.assertIn("lyrics", mapped.columns)

    def test_column_name_matching_is_case_and_separator_insensitive(self):
        df = random_catalog(3).rename(columns={"song_name": "Track Name", "genre": "TRACK-genre"})
        mapped = DataLoader.map_columns(df)
        self.assertIn("song_name", mapped.columns)
        self.assertIn("genre", mapped.columns)

    def test_conflicting_aliases_raise_instead_of_guessing(self):
        # Both 'title' and 'song' map to song_name: ambiguous, must not silently pick one.
        df = random_catalog(3).rename(columns={"genre": "title"})
        df["song"] = df["song_name"]
        with self.assertRaisesRegex(ValueError, "map to the same field"):
            DataLoader.map_columns(df)

    def test_load_csv_catalog_applies_column_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "genius_style.csv")
            df = random_catalog(8).rename(columns={"song_name": "title", "genre": "tag"})
            df["lyrics"] = "la la la"
            df.to_csv(path, index=False)
            out = DataLoader.load_csv_catalog(path)
        self.assertEqual(len(out), 8)
        self.assertIn("song_name", out.columns)

    def test_dataset_with_no_audio_columns_gives_a_specific_message(self):
        # e.g. a lyrics-only dataset (title, tag, artist, lyrics -- no audio features).
        df = pd.DataFrame({"title": ["A"], "tag": ["pop"], "artist": ["x"]})
        mapped = DataLoader.map_columns(df)
        with self.assertRaisesRegex(ValueError, "cannot drive the audio block"):
            DataLoader.validate_catalog(mapped)


class TwoDatasetMergeTests(unittest.TestCase):
    """identity source: song_name/artist/genre only. audio source: song_name/artist + audio."""

    def _identity_df(self):
        # Deliberately different casing/spacing from the audio side to exercise the
        # case/space-insensitive join key.
        return pd.DataFrame(
            {
                "song_name": ["  Song A ", "Song B", "Song C", "Only In Identity"],
                "artist": ["ARTIST a", "Artist B", "Artist C", "Nobody"],
                "genre": ["pop", "rock", "Polka", "pop"],  # 'Polka' -> unsupported, dropped
            }
        )

    def _audio_df(self):
        return pd.DataFrame(
            {
                "song_name": ["song a", "song b", "Only In Audio"],
                "artist": ["artist A", "artist b", "Someone"],
                "tempo": [120.0, 130.0, 140.0],
                "danceability": [0.5, 0.6, 0.7],
                "energy": [0.5, 0.6, 0.7],
                "acousticness": [0.5, 0.6, 0.7],
                "valence": [0.5, 0.6, 0.7],
            }
        )

    def test_load_identity_and_genre_ignores_missing_audio_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "identity.csv")
            self._identity_df().to_csv(path, index=False)
            out = DataLoader.load_identity_and_genre(path, on_unknown_genre="drop")
        self.assertEqual(list(out.columns), ["song_name", "artist", "genre"])
        self.assertEqual(len(out), 3)  # the Polka row is dropped

    def test_load_identity_and_genre_still_requires_identity_columns(self):
        df = self._identity_df().drop(columns=["artist"])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "identity.csv")
            df.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                DataLoader.load_identity_and_genre(path)

    def test_load_audio_source_does_not_require_genre(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "audio.csv")
            self._audio_df().to_csv(path, index=False)
            out = DataLoader.load_audio_source(path)
        self.assertEqual(len(out), 3)
        self.assertNotIn("genre", out.columns)

    def test_load_audio_source_ignores_a_genre_column_if_present(self):
        df = self._audio_df()
        df["genre"] = "whatever"
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "audio.csv")
            df.to_csv(path, index=False)
            out = DataLoader.load_audio_source(path)
        self.assertNotIn("genre", out.columns)

    def test_load_audio_source_still_requires_audio_columns(self):
        df = self._audio_df().drop(columns=["tempo", "danceability", "energy", "acousticness", "valence"])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "audio.csv")
            df.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "cannot drive the audio block|None of the audio"):
                DataLoader.load_audio_source(path)

    def test_merge_is_case_and_space_insensitive_inner_join(self):
        identity = DataLoader._normalize_genres(self._identity_df().copy(), "keep", {})
        merged = DataLoader.merge_catalogs(identity, self._audio_df())
        # 'Song C' and 'Only In Identity' have no audio match; 'Only In Audio' has no identity match
        self.assertEqual(sorted(merged["song_name"].str.strip()), ["Song A", "Song B"])
        self.assertEqual(list(merged.columns), ["song_name", "artist", "genre"] + AUDIO_FEATURES_FOR_TEST)

    def test_merge_raises_when_nothing_matches(self):
        audio_no_overlap = self._audio_df().assign(song_name=["Zzz", "Yyy", "Xxx"])
        with self.assertRaisesRegex(ValueError, "No tracks matched"):
            DataLoader.merge_catalogs(self._identity_df(), audio_no_overlap)

    def test_load_merged_catalog_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            identity_path = os.path.join(folder, "identity.csv")
            audio_path = os.path.join(folder, "audio.csv")
            self._identity_df().to_csv(identity_path, index=False)
            self._audio_df().to_csv(audio_path, index=False)
            out = DataLoader.load_merged_catalog(identity_path, audio_path)
        # Only Song A / Song B matched by (song_name, artist); Song C's genre was
        # unsupported anyway, Only-In-* rows never had a match.
        self.assertEqual(sorted(out["song_name"]), ["Song A", "Song B"])
        self.assertEqual(list(out["genre"]), ["Pop", "Rock"])
        for col in AUDIO_FEATURES_FOR_TEST:
            self.assertIn(col, out.columns)


class LoadCsvTests(unittest.TestCase):
    def test_missing_file_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            DataLoader.load_csv_catalog(os.path.join(tempfile.gettempdir(), "no_such_songs.csv"))

    def test_round_trip_through_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "songs.csv")
            random_catalog(10).to_csv(path, index=False)
            out = DataLoader.load_csv_catalog(path)
        self.assertEqual(len(out), 10)

    def test_csv_missing_column_is_a_validation_error_not_keyerror(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "songs.csv")
            random_catalog(5).drop(columns=["artist"]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                DataLoader.load_csv_catalog(path)


if __name__ == "__main__":
    unittest.main()
