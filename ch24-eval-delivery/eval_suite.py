"""Chapter 24 (new numbering) - the book-wide evaluation suite.

Reads every chapter's result JSON from runs/results/ and assembles one
scorecard: VLM field accuracy (main round + batch round), OCR accuracy,
ASR error rates, retrieval recall, latency and throughput figures, plus
the blocked/pending status of the supplementary rounds. Output is a JSON
scorecard and a Markdown summary a release reviewer can read directly.

Run: python ch24-eval-delivery/eval_suite.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, save_result

def load(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

def main():
    card = {"chapters": {}, "blocked": []}
    m = load("ch12-metrics.json")
    if m:
        card["chapters"]["evaluation_baseline"] = {
            "ocr_char_accuracy": (m.get("ocr") or {}).get("char_accuracy_mean"),
            "vlm_field_accuracy": (m.get("vlm_fields") or {}).get("accuracy"),
            "retrieval_image_to_text": (m.get("retrieval") or {}).get("image_to_text"),
            "asr_files": len((m.get("asr") or {}).get("per_file", []))}
    b = load("ch03-batch-batch_inference.json")
    if b:
        card["chapters"]["ch03_batch"] = b["summary"]
    lat = load("ch14-latency.json")
    if lat:
        card["chapters"]["ch20_latency"] = lat
    q = load("ch13-quant_compare.json")
    if q:
        card["chapters"]["ch19_quantisation"] = q
    d = load("ch22-data-mgmt-data_tools.json")
    if d:
        card["chapters"]["ch22_data"] = d
    for name, label in [("ch10-asr-adapt-adaptation.json", "ch10 ASR adaptation"),
                        ("ch12-voice-loop-voice_qa.json", "ch12 voice loop"),
                        ("ch14-controlnet-controlnet.json", "ch14 ControlNet")]:
        r = load(name)
        if r and str(r.get("status", "")).startswith("blocked"):
            card["blocked"].append({"item": label, "status": r["status"],
                                    "missing": r.get("missing") or r.get("model")})
        elif r:
            card["chapters"][label] = r
    lines = ["# Evaluation scorecard", ""]
    for k, v in card["chapters"].items():
        lines.append(f"## {k}")
        lines.append("```json")
        lines.append(json.dumps(v, ensure_ascii=False, indent=2)[:2000])
        lines.append("```")
    if card["blocked"]:
        lines.append("## Blocked items")
        for bitem in card["blocked"]:
            lines.append(f"- {bitem['item']}: {bitem['status']} (missing: {bitem['missing']})")
    md = "\n".join(lines) + "\n"
    out = RESULTS / "ch24-scorecard.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    save_result("ch24-eval-delivery", "scorecard", card)
    print("ch24 eval suite done")

if __name__ == "__main__":
    main()
