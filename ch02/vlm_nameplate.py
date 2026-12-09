"""Chapter 2 - VLM image QA and description on nameplate images.

Two prompt styles per image: free description, and a JSON-constrained
extraction (fields must match the ground-truth schema). Raw answers are saved
for the ch12 field-accuracy evaluation.

Run: python ch02/vlm_nameplate.py [num_images]
"""
import json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, DEVICES, save_result
from common.vlm import ask, MODEL_ID

def extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except json.JSONDecodeError: return None

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(DEVICES)
    results = []
    for dev in DEVICES[:n]:
        img = ASSETS / f"nameplate_{dev['id']}.png"
        t0 = time.time()
        desc = ask(img, "Describe this equipment nameplate in one or two sentences.")
        t1 = time.time()
        raw = ask(img, 'Read the nameplate and output ONLY a JSON object with keys '
                       '"model", "serial", "voltage", "power". No other text.')
        dt = time.time() - t1
        parsed = extract_json(raw)
        results.append({"device": dev["id"], "description": desc, "raw_json_answer": raw,
                        "parsed": parsed, "desc_seconds": round(t1 - t0, 2),
                        "extract_seconds": round(dt, 2)})
        print(dev["id"], "parsed:", parsed)
    save_result("ch02", "vlm_nameplate", {"model": MODEL_ID, "results": results})
    ok = sum(1 for r in results if r["parsed"])
    print(f"ch02 done: {ok}/{len(results)} answers parsed as JSON")

if __name__ == "__main__":
    main()
