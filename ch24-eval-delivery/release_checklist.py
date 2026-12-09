"""Chapter 24 (new numbering) - release checklist, executed as a script.

Each check is a real test against the workspace: result files exist and
parse, headline metrics meet their gates, service packages import, test
suites are present, and no credential-shaped strings appear in the code
tree. The checklist itself is the deliverable: it prints PASS/FAIL per
item and exits non-zero when a gate fails.

Run: python ch24-eval-delivery/release_checklist.py
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, RESULTS, save_result

CHECKS = []

def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco

def load(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

@check("core result files present and parseable")
def _():
    need = ["ch02-vlm_nameplate.json", "ch04-ocr_raw.json", "ch07-asr.json",
            "ch12-metrics.json", "ch16-record.json"]
    return all(load(n) is not None for n in need), f"{len(need)} files"

@check("VLM field accuracy gate (>= 0.95 on the demo set)")
def _():
    m = load("ch12-metrics.json") or {}
    acc = (m.get("vlm_fields") or {}).get("accuracy")
    return (acc is not None and acc >= 0.95), f"accuracy={acc}"

@check("OCR character accuracy gate (>= 0.95 on the demo set)")
def _():
    m = load("ch12-metrics.json") or {}
    acc = (m.get("ocr") or {}).get("char_accuracy_mean")
    return (acc is not None and acc >= 0.95), f"accuracy={acc}"

@check("batch inference round recorded")
def _():
    b = load("ch03-batch-batch_inference.json")
    return b is not None, (b or {}).get("summary", {})

@check("production case packages importable")
def _():
    sys.path.insert(0, str(ROOT / "ch07-nameplate-system"))
    sys.path.insert(0, str(ROOT / "ch23-inspection-system"))
    import nameplate_system.fusion  # noqa: F401
    import inspection_system.pipeline  # noqa: F401
    return True, "both packages import"

@check("test suites present for both production cases")
def _():
    t1 = list((ROOT / "ch07-nameplate-system" / "tests").glob("test_*.py"))
    t2 = list((ROOT / "ch23-inspection-system" / "tests").glob("test_*.py"))
    return len(t1) >= 2 and len(t2) >= 1, f"case1={len(t1)} case2={len(t2)}"

@check("no credential-shaped strings in the code tree")
def _():
    pat = re.compile(r"(sk-[A-Za-z0-9]{20,}|api[_-]?key\s*=\s*['\"][^'\"]{8,}['\"])", re.I)
    hits = []
    for p in ROOT.rglob("*.py"):
        if "runs" in p.parts:
            continue
        if pat.search(p.read_text(encoding="utf-8", errors="ignore")):
            hits.append(str(p.relative_to(ROOT)))
    return not hits, f"hits={hits}"

@check("dataset snapshot exists (Chapter 22)")
def _():
    snaps = list((RESULTS / "ch22-dataset" / "snapshots").glob("*.json"))
    return len(snaps) >= 1, f"snapshots={len(snaps)}"

def main():
    results = []
    for name, fn in CHECKS:
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"exception: {e}"
        results.append({"check": name, "pass": bool(ok), "detail": str(detail)[:300]})
        print(("PASS" if ok else "FAIL"), "-", name, "|", str(detail)[:120])
    n_pass = sum(r["pass"] for r in results)
    print(f"release checklist: {n_pass}/{len(results)} passed")
    save_result("ch24-eval-delivery", "release_checklist",
                {"passed": n_pass, "total": len(results), "checks": results})
    return 0 if n_pass == len(results) else 1

if __name__ == "__main__":
    raise SystemExit(main())
