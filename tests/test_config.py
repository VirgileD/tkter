"""Tests for meeting_transcriber.config"""
import json

import pytest

import meeting_transcriber.config as config_mod
from meeting_transcriber.config import DEFAULTS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_config(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _valid_data():
    return {"watch_path": "/mnt/c/Meetings", "hf_token": "hf_abc123"}


# ---------------------------------------------------------------------------
# load()
# ---------------------------------------------------------------------------

class TestLoad:
    def test_load_valid(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        _write_config(cfg_file, _valid_data())
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        result = config_mod.load()

        assert result["watch_path"] == "/mnt/c/Meetings"
        assert result["hf_token"] == "hf_abc123"

    def test_load_missing_file_raises(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        with pytest.raises(FileNotFoundError, match="setup.sh"):
            config_mod.load()

    def test_load_missing_watch_path_raises(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        _write_config(cfg_file, {"hf_token": "hf_abc123"})
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        with pytest.raises(ValueError, match="watch_path"):
            config_mod.load()

    def test_load_empty_watch_path_raises(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        _write_config(cfg_file, {"watch_path": "", "hf_token": "hf_abc123"})
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        with pytest.raises(ValueError, match="watch_path"):
            config_mod.load()

    def test_load_missing_hf_token_raises(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        _write_config(cfg_file, {"watch_path": "/mnt/c/Meetings"})
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        with pytest.raises(ValueError, match="hf_token"):
            config_mod.load()

    def test_load_merges_defaults(self, tmp_path, monkeypatch):
        """On-disk config with only required keys should still carry all defaults."""
        cfg_file = tmp_path / "config.json"
        _write_config(cfg_file, _valid_data())
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        result = config_mod.load()

        for key, value in DEFAULTS.items():
            if key not in ("watch_path", "hf_token"):
                assert result[key] == value, f"Default for '{key}' not merged"

    def test_load_on_disk_overrides_defaults(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        data = {**_valid_data(), "model": "small", "poll_interval": 30}
        _write_config(cfg_file, data)
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        result = config_mod.load()

        assert result["model"] == "small"
        assert result["poll_interval"] == 30


# ---------------------------------------------------------------------------
# save()
# ---------------------------------------------------------------------------

class TestSave:
    def test_save_creates_file(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        config_mod.save({"watch_path": "/mnt/c/x", "hf_token": "hf_t"})

        assert cfg_file.exists()

    def test_save_round_trip(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        original = {**DEFAULTS, "watch_path": "/mnt/c/x", "hf_token": "hf_t"}
        config_mod.save(original)
        loaded = config_mod.load()

        # Compare every key (language may be None → None is fine in both)
        for key in original:
            assert loaded[key] == original[key], f"Mismatch on key '{key}'"

    def test_save_creates_missing_dir(self, tmp_path, monkeypatch):
        nested = tmp_path / "deep" / "nested"
        cfg_file = nested / "config.json"
        monkeypatch.setattr(config_mod, "CONFIG_FILE", cfg_file)
        monkeypatch.setattr(config_mod, "CONFIG_DIR", nested)

        config_mod.save({"watch_path": "/mnt/c/x", "hf_token": "hf_t"})

        assert cfg_file.exists()


# ---------------------------------------------------------------------------
# profiles_dir()
# ---------------------------------------------------------------------------

class TestProfilesDir:
    def test_profiles_dir_is_created(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        p = config_mod.profiles_dir()

        assert p.is_dir()
        assert p == tmp_path / "profiles"

    def test_profiles_dir_idempotent(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)

        p1 = config_mod.profiles_dir()
        p2 = config_mod.profiles_dir()

        assert p1 == p2
