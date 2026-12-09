"""Unit tests: fusion rules and field validation (no models involved)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nameplate_system.config import load_config
from nameplate_system.fusion import fuse, validate_fields

CFG = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
GOOD = {"model": "CPX-4500", "serial": "SN2024-0871", "voltage": "380V", "power": "45kW"}

def test_full_agreement():
    r = fuse(dict(GOOD), dict(GOOD), CFG)
    assert r["status"] == "agreed" and r["agreed_fields"] == 4 and not r["needs_review"]

def test_one_disagreement_goes_to_review():
    vlm = dict(GOOD, power="46kW")
    r = fuse(dict(GOOD), vlm, CFG)
    assert r["agreed_fields"] == 3 and r["status"] == "agreed"  # threshold is 3

def test_two_disagreements_need_review():
    vlm = dict(GOOD, power="46kW", voltage="400V")
    r = fuse(dict(GOOD), vlm, CFG)
    assert r["status"] == "review" and r["needs_review"]

def test_missing_route_values():
    r = fuse(dict(GOOD), {}, CFG)
    assert r["fields"] == GOOD and r["status"] == "review"

def test_format_validation():
    bad = dict(GOOD, serial="2024-0871", voltage="380", power="45")
    v = validate_fields(bad, CFG)
    assert v == {"model": True, "serial": False, "voltage": False, "power": False}
