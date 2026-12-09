"""Unit tests: status judgement and configuration validation (no models)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from inspection_system.config import load_config, Config, Point, ConfigError
from inspection_system.pipeline import judge_status

CFG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"

def test_config_loads_three_points():
    cfg = load_config(CFG_PATH)
    assert [p.id for p in cfg.points] == ["POINT-A", "POINT-B", "POINT-C"]

def test_duplicate_point_ids_rejected():
    cfg = load_config(CFG_PATH)
    cfg.points = [Point("X", "a.png", "a.wav"), Point("X", "b.png", "b.wav")]
    with pytest.raises(ConfigError):
        cfg.validate()

def test_status_attention_on_vibration():
    assert judge_status("Compressor has abnormal vibration today.") == "attention"

def test_status_normal():
    assert judge_status("Pump inspection complete. Bearing temperature is normal.") == "normal"

def test_status_empty_transcript_is_normal():
    assert judge_status("") == "normal"
