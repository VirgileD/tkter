"""Tests for meeting_transcriber.profiles"""
import json

import numpy as np
import pytest

from meeting_transcriber import profiles


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_profile(name="Alice", dim=4, sample_count=1):
    return {
        "name": name,
        "embedding": np.ones(dim, dtype=np.float32),
        "sample_count": sample_count,
    }


def _write_profile_json(directory, name, embedding_list, sample_count=1):
    safe = name.lower().replace(" ", "_")
    safe = "".join(c for c in safe if c.isalnum() or c == "_")
    path = directory / f"{safe}.json"
    path.write_text(
        json.dumps({"name": name, "embedding": embedding_list, "sample_count": sample_count}),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# load_all()
# ---------------------------------------------------------------------------

class TestLoadAll:
    def test_empty_dir_returns_empty_list(self, tmp_path):
        assert profiles.load_all(tmp_path) == []

    def test_single_profile_loaded(self, tmp_path):
        _write_profile_json(tmp_path, "Alice", [0.1, 0.2, 0.3])
        result = profiles.load_all(tmp_path)

        assert len(result) == 1
        assert result[0]["name"] == "Alice"
        assert isinstance(result[0]["embedding"], np.ndarray)
        assert result[0]["sample_count"] == 1

    def test_embedding_converted_to_ndarray(self, tmp_path):
        _write_profile_json(tmp_path, "Bob", [1.0, 0.0, -1.0])
        result = profiles.load_all(tmp_path)

        assert result[0]["embedding"].dtype == np.float32
        np.testing.assert_array_equal(result[0]["embedding"], [1.0, 0.0, -1.0])

    def test_multiple_profiles_all_loaded(self, tmp_path):
        _write_profile_json(tmp_path, "Alice", [1.0])
        _write_profile_json(tmp_path, "Bob", [2.0])
        _write_profile_json(tmp_path, "Carol", [3.0])

        result = profiles.load_all(tmp_path)

        names = {p["name"] for p in result}
        assert names == {"Alice", "Bob", "Carol"}


# ---------------------------------------------------------------------------
# save()
# ---------------------------------------------------------------------------

class TestSave:
    def test_save_creates_file(self, tmp_path):
        profiles.save(_make_profile("Alice"), tmp_path)
        assert (tmp_path / "alice.json").exists()

    def test_save_filename_space_to_underscore(self, tmp_path):
        profiles.save(_make_profile("Alice Smith"), tmp_path)
        assert (tmp_path / "alice_smith.json").exists()

    def test_save_filename_special_chars_stripped(self, tmp_path):
        # Characters outside [a-z0-9_] should be dropped
        profiles.save(_make_profile("Ève O'Brien"), tmp_path)
        files = list(tmp_path.glob("*.json"))
        assert len(files) == 1
        # File must exist and be valid JSON
        data = json.loads(files[0].read_text())
        assert data["name"] == "Ève O'Brien"

    def test_save_embedding_serialised_as_list(self, tmp_path):
        profiles.save(_make_profile("Alice"), tmp_path)
        data = json.loads((tmp_path / "alice.json").read_text())
        assert isinstance(data["embedding"], list)

    def test_save_overwrites_existing(self, tmp_path):
        profiles.save(_make_profile("Alice", sample_count=1), tmp_path)
        profiles.save(_make_profile("Alice", sample_count=5), tmp_path)

        data = json.loads((tmp_path / "alice.json").read_text())
        assert data["sample_count"] == 5

    def test_save_and_load_round_trip(self, tmp_path):
        original = _make_profile("Alice", dim=8, sample_count=3)
        profiles.save(original, tmp_path)
        loaded = profiles.load_all(tmp_path)

        assert len(loaded) == 1
        assert loaded[0]["name"] == "Alice"
        assert loaded[0]["sample_count"] == 3
        np.testing.assert_array_almost_equal(loaded[0]["embedding"], original["embedding"])


# ---------------------------------------------------------------------------
# update_embedding()
# ---------------------------------------------------------------------------

class TestUpdateEmbedding:
    def test_running_mean_with_identical_vectors(self):
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        profile = {"name": "Alice", "embedding": v.copy(), "sample_count": 1}
        updated = profiles.update_embedding(profile, v.copy())

        np.testing.assert_array_almost_equal(updated["embedding"], v)

    def test_running_mean_correct_value(self):
        # After 1 sample of [2, 0], adding [0, 2] should give [1, 1]
        old = np.array([2.0, 0.0], dtype=np.float32)
        new = np.array([0.0, 2.0], dtype=np.float32)
        profile = {"name": "Alice", "embedding": old, "sample_count": 1}
        updated = profiles.update_embedding(profile, new)

        np.testing.assert_array_almost_equal(updated["embedding"], [1.0, 1.0])

    def test_sample_count_incremented(self):
        profile = _make_profile("Alice", sample_count=3)
        updated = profiles.update_embedding(profile, np.zeros(4, dtype=np.float32))
        assert updated["sample_count"] == 4

    def test_original_profile_not_mutated(self):
        profile = _make_profile("Alice", sample_count=1)
        original_emb = profile["embedding"].copy()
        profiles.update_embedding(profile, np.ones(4, dtype=np.float32) * 99)

        # Original embedding and count must be unchanged
        np.testing.assert_array_equal(profile["embedding"], original_emb)
        assert profile["sample_count"] == 1
