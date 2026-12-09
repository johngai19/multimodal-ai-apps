"""Chapter 12 - multimodal evaluation summary.

Aggregates the raw outputs of ch02 (VLM), ch04 (OCR), ch06 (retrieval) and
ch07 (ASR) into one metrics file:
  OCR  : character accuracy = 1 - CER against the nameplate field text
  ASR  : CER (zh) / WER (en), raw vs domain post-processed
  CLIP : recall@k (loaded from ch06 results)
  VLM  : per-field exact-match accuracy on nameplate JSON extraction

Run after ch02/ch04/ch06/ch07:  python ch12/evaluate.py
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, RESULTS, save_result

def edit_distance(a, b):
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return dp[n]

def cer(ref, hyp):
    ref = re.sub(r"\s+", "", ref); hyp = re.sub(r"\s+", "", hyp)
    return edit_distance(ref, hyp) / max(len(ref), 1)

def wer(ref, hyp):
    r, h = ref.lower().split(), hyp.lower().split()
    return edit_distance(r, h) / max(len(r), 1)

def load(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

def main():
    gt = json.loads((ASSETS / "ground_truth.json").read_text(encoding="utf-8"))
    metrics = {}
    ocr = load("ch04-ocr_raw.json")
    if ocr:
        per = []
        for r in ocr["results"]:
            dev_id = r["image"].replace("nameplate_", "").replace(".png", "")
            if dev_id in gt["devices"]:
                d = gt["devices"][dev_id]
                ref = (f"{d['name'].upper()} Model: {d['model']} Serial No: {d['serial']} "
                       f"Voltage: {d['voltage']} Power: {d['power']} Flow: {d['flow']} "
                       f"Year: {d['year']} INSPECTION PLATE - KEEP CLEAN")
                per.append({"device": dev_id, "cer": round(cer(ref, r["text"]), 4)})
        metrics["ocr"] = {"per_device": per,
                          "char_accuracy_mean": round(1 - sum(p["cer"] for p in per) / len(per), 4) if per else None}
    asr = load("ch07-asr.json")
    if asr:
        rows = []
        for r in asr["results"]:
            f = cer if r["lang"] == "zh" else wer
            rows.append({"file": r["file"], "metric": "CER" if r["lang"] == "zh" else "WER",
                         "raw": round(f(r["reference"], r["hypothesis_raw"]), 4),
                         "post_processed": round(f(r["reference"], r["hypothesis_post"]), 4)})
        metrics["asr"] = {"per_file": rows}
    clip = load("ch06-clip_retrieval.json")
    if clip:
        metrics["retrieval"] = {"image_to_text": clip["image_to_text"], "text_to_image": clip["text_to_image"]}
    vlm = load("ch02-vlm_nameplate.json")
    if vlm:
        fields = ["model", "serial", "voltage", "power"]
        tot, hit = 0, 0; per = []
        gtmap = {d["id"]: d for d in gt["devices"].values()}
        for r in vlm["results"]:
            d = gtmap[r["device"]]; parsed = r.get("parsed") or {}
            row = {}
            for f in fields:
                tot += 1
                ok = str(parsed.get(f, "")).replace(" ", "") == str(d[f]).replace(" ", "")
                hit += ok; row[f] = ok
            per.append({"device": r["device"], "fields": row})
        metrics["vlm_fields"] = {"per_device": per, "accuracy": round(hit / tot, 4) if tot else None}
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    save_result("ch12", "metrics", metrics)
    print("ch12 done")

if __name__ == "__main__":
    main()
