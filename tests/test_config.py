import json
import pytest
from renderer.config_loader import load_config, ConfigError


def test_load_valid_config(tmp_path):
    cfg = {"width": 1920, "height": 1080, "fps": 24, "duration_seconds": 5}
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    loaded = load_config(str(p))
    assert loaded["width"] == 1920


def test_missing_required_key_raises(tmp_path):
    cfg = {"width": 1920}  # missing height, fps, duration_seconds
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ConfigError):
        load_config(str(p))


def test_nonexistent_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.json")


def test_all_required_keys_present(tmp_path):
    cfg = {"width": 3840, "height": 2160, "fps": 24, "duration_seconds": 12}
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    loaded = load_config(str(p))
    assert loaded["fps"] == 24
    assert loaded["duration_seconds"] == 12
