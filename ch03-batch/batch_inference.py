"""Chapter 3 (new numbering) - batch VLM inference with structured output.

Runs the nameplate/document/UI image set as one batch job against a hosted
vision-language model (OpenRouter, default qwen/qwen3-vl-30b-a3b-instruct).
No local model is loaded: the local VLM cache was cleared, and this chapter
was re-routed to the API route by the emergency order of 2026-12-07 09:03.

  * every answer must validate against a JSON Schema (jsonschema);
  * a failed parse or schema violation triggers a repair retry that feeds
    the validation error back to the model (up to MAX_RETRIES times);
  * the job records per-item latency, attempt counts, field accuracy
    against ground truth, overall success rate and throughput.

Run: python ch03-batch/batch_inference.py
"""
import json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, DEVICES, save_result

NAMEPLATE_SCHEMA = {
    "type": "object",
    "properties": {
        "model": {"type": "string", "minLength": 1},
        "serial": {"type": "string", "pattern": r"^SN\d{4}-\d{4}$"},
        "voltage": {"type": "string", "pattern": r"^\d{3}V$"},
        "power": {"type": "string", "pattern": r"^\d+(\.\d+)?kW$"},
    },
    "required": ["model", "serial", "voltage", "power"],
    "additionalProperties": False,
}
MAX_RETRIES = 2
PROMPT = ('Read the nameplate and output ONLY a JSON object with keys '
          '"model", "serial", "voltage", "power". No other text.')

def extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

def validate(obj):
    from jsonschema import validate, ValidationError
    if obj is None:
        return "no JSON object found in answer"
    try:
        validate(obj, NAMEPLATE_SCHEMA)
        return None
    except ValidationError as e:
        return f"schema: {e.message} at {'/'.join(str(p) for p in e.absolute_path)}"

def run_one(ask, img, prompt=PROMPT):
    """One item with repair retries. Returns (obj, attempts, errors)."""
    errors = []
    current = prompt
    for attempt in range(1, MAX_RETRIES + 2):
        raw = ask(img, current)
        obj = extract_json(raw)
        err = validate(obj)
        if err is None:
            return obj, attempt, errors
        errors.append(err)
        current = (prompt + f"\nYour previous answer was invalid: {err}. "
                           "Output ONLY the corrected JSON object.")
    return None, MAX_RETRIES + 1, errors

def main():
    from common.api_routes import ask_vlm_api as ask, VLM_API_MODEL as MODEL_ID
    targets = [(f"nameplate_{d['id']}.png", d) for d in DEVICES]
    targets += [("doc_summary.png", None), ("ui_console.png", None)]
    results, t_start = [], time.time()
    for fname, dev in targets:
        t0 = time.time()
        if dev is not None:
            obj, attempts, errors = run_one(ask, ASSETS / fname)
            gt = {k: dev[k] for k in ("model", "serial", "voltage", "power")}
            field_ok = ({k: str(obj.get(k, "")).replace(" ", "") == str(gt[k]).replace(" ", "")
                         for k in gt} if obj else {k: False for k in gt})
        else:  # free-form documents: schema run not applicable, plain description
            raw = ask(ASSETS / fname, "Describe the key information in this image briefly.")
            obj, attempts, errors, field_ok = {"description": raw}, 1, [], None
        dt = time.time() - t0
        results.append({"image": fname, "parsed": obj, "attempts": attempts,
                        "validation_errors": errors, "field_ok": field_ok,
                        "seconds": round(dt, 2)})
        print(fname, "attempts:", attempts, "ok:", obj is not None, f"{dt:.1f}s")
    total_s = time.time() - t_start
    plates = [r for r in results if r["field_ok"] is not None]
    n_fields = sum(len(r["field_ok"]) for r in plates)
    n_hit = sum(sum(r["field_ok"].values()) for r in plates)
    summary = {
        "model": MODEL_ID, "route": "openrouter", "items": len(results),
        "schema_success": sum(1 for r in results if r["parsed"] is not None),
        "schema_success_rate": round(sum(1 for r in results if r["parsed"] is not None) / len(results), 4),
        "items_needing_retry": sum(1 for r in results if r["attempts"] > 1),
        "total_attempts": sum(r["attempts"] for r in results),
        "field_accuracy": round(n_hit / n_fields, 4) if n_fields else None,
        "total_seconds": round(total_s, 1),
        "mean_seconds_per_item": round(total_s / len(results), 2),
        "throughput_items_per_min": round(60 * len(results) / total_s, 2),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    save_result("ch03-batch", "batch_inference", {"summary": summary, "results": results})
    print("ch03-batch done")

if __name__ == "__main__":
    main()
