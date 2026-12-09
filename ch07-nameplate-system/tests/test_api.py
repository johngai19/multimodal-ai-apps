"""Integration test: the HTTP service in OCR-only mode (fast, no GPU model).

Run: python -m pytest tests/ -q   (from this chapter directory)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from fastapi.testclient import TestClient
from nameplate_system.service import create_app

ASSETS = Path(__file__).resolve().parents[2] / "assets"

def _client(tmp_path):
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    cfg["extraction"]["vlm_enabled"] = False
    cfg["storage"]["sqlite_path"] = str(tmp_path / "test.db")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return TestClient(create_app(str(p)))

def test_health(tmp_path):
    r = _client(tmp_path).get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

def test_extract_nameplate_ocr_only(tmp_path):
    img = (ASSETS / "nameplate_DEV-001.png").read_bytes()
    r = _client(tmp_path).post("/extract", files={"file": ("nameplate_DEV-001.png", img, "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["ocr_fields"]["serial"] == "SN2024-0871"
    assert body["record_id"] >= 1

def test_empty_upload_rejected(tmp_path):
    r = _client(tmp_path).post("/extract", files={"file": ("x.png", b"", "image/png")})
    assert r.status_code == 400
