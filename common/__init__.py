"""Shared helpers: paths, ground-truth devices, font lookup."""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
RESULTS = ROOT / "runs" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

DEVICES = [
    {"id": "DEV-001", "name": "Centrifugal Pump", "model": "CPX-4500", "serial": "SN2024-0871",
     "voltage": "380V", "power": "45kW", "flow": "120 m3/h", "year": "2023"},
    {"id": "DEV-002", "name": "Air Compressor", "model": "AC-220T", "serial": "SN2023-4410",
     "voltage": "400V", "power": "22kW", "flow": "3.2 m3/min", "year": "2022"},
    {"id": "DEV-003", "name": "Cooling Tower Fan", "model": "CTF-880", "serial": "SN2024-1029",
     "voltage": "380V", "power": "11kW", "flow": "8500 m3/h", "year": "2024"},
    {"id": "DEV-004", "name": "Hydraulic Press", "model": "HP-1600", "serial": "SN2022-7735",
     "voltage": "400V", "power": "30kW", "flow": "N/A", "year": "2021"},
    {"id": "DEV-005", "name": "Conveyor Motor", "model": "CM-75B", "serial": "SN2024-2093",
     "voltage": "220V", "power": "7.5kW", "flow": "N/A", "year": "2023"},
    {"id": "DEV-006", "name": "Boiler Feed Pump", "model": "BFP-320", "serial": "SN2023-5562",
     "voltage": "380V", "power": "55kW", "flow": "95 m3/h", "year": "2022"},
]

INSPECTION_LINES_EN = [
    "Pump CPX-4500 inspection complete. Bearing temperature is normal, no leakage found.",
    "Compressor AC-220T has abnormal vibration. Recommend replacing the coupling this week.",
    "Cooling tower fan CTF-880 is running normally. Belt tension needs adjustment.",
]
INSPECTION_LINES_ZH = [
    "锅炉给水泵检查完成，压力正常，无泄漏。",
    "输送带电机有异响，建议更换轴承。",
]

def find_font(cjk=False):
    import glob
    pats = (["/usr/share/fonts/**/NotoSansCJK*.ttc", "/usr/share/fonts/**/NotoSansSC*.otf",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"] if cjk else []) + \
           ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in pats:
        g = glob.glob(p, recursive=True)
        if g: return g[0]
    return None

def save_result(chapter, name, obj):
    p = RESULTS / f"{chapter}-{name}.json"
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {p}")
    return p
