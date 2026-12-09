"""Chapter 4 - OCR with PaddleOCR on the same images the VLM read in ch02.

Saves the raw recognised text per image (no accuracy judgement here; ch12
computes character-level accuracy against ground truth).

Run: python ch04/ocr_nameplates.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, DEVICES, save_result

def main():
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(lang="en", use_angle_cls=False, show_log=False) \
        if _legacy_sig() else PaddleOCR(lang="en")
    targets = [f"nameplate_{d['id']}.png" for d in DEVICES] + ["doc_summary.png", "ui_console.png"]
    results = []
    for fname in targets:
        t0 = time.time()
        lines = run_ocr(ocr, str(ASSETS / fname))
        results.append({"image": fname, "lines": lines, "text": " ".join(lines),
                        "seconds": round(time.time() - t0, 2)})
        print(fname, "->", results[-1]["text"][:120])
    save_result("ch04", "ocr_raw", {"engine": "paddleocr", "results": results})
    print("ch04 done")

def _legacy_sig():
    return False

def run_ocr(ocr, path):
    lines = []
    try:  # paddleocr 3.x predict API
        for res in ocr.predict(path):
            texts = res.get("rec_texts") if isinstance(res, dict) else getattr(res, "rec_texts", None)
            if texts: lines.extend(texts)
        if lines: return lines
    except Exception as e:
        print("predict API failed, falling back:", e)
    out = ocr.ocr(path)  # 2.x style
    if out and out[0]:
        for item in out[0]:
            lines.append(item[1][0])
    return lines

if __name__ == "__main__":
    main()
