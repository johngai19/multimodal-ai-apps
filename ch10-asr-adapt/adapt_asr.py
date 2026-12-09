"""Chapter 10 (new numbering) - ASR domain adaptation, measured.

Three conditions on the same domain utterances (the inspection speech
assets, whose reference texts are known exactly):

  A baseline : gateway STT (model `whisper`), no prompt bias, no correction
  B biased   : + the domain vocabulary passed as the transcription prompt
               (the hosted STT route has no hotwords parameter; the prompt
               is the only bias the API offers, and whether it takes effect
               is measured, not assumed)
  C adapted  : B + vocabulary post-correction (model-code normalisation)

Metric: CER for Chinese, WER for English, per utterance and averaged.

Re-routed by the 2026-12-07 09:03 emergency order: the local faster-whisper
cache was cleared, so transcription runs through the fleet gateway. No
local model is loaded and nothing is downloaded.

Run: LITELLM_BASE=... LITELLM_TOKEN=... python ch10-asr-adapt/adapt_asr.py
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, RESULTS, save_result
from common.api_routes import gateway_stt, ApiRouteError

DOMAIN_VOCAB = ["CPX-4500", "AC-220T", "CTF-880", "BFP-320",
                "bearing", "coupling", "vibration", "leakage",
                "给水泵", "输送带电机", "轴承", "异响"]
DOMAIN_PROMPT = "Inspection record. CPX-4500 AC-220T CTF-880 bearing coupling vibration leakage."
FIXES = [(r"CPX[\s-]?4500", "CPX-4500"), (r"AC[\s-]?220T", "AC-220T"),
         (r"CTF[\s-]?880", "CTF-880"), (r"bareing|baring", "bearing"),
         (r"cupling", "coupling"), (r"及水泵", "给水泵")]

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
    r = ref.lower().split(); h = hyp.lower().split()
    return edit_distance(r, h) / max(len(r), 1)

def post_correct(text):
    out = text
    for pat, rep in FIXES:
        out = re.sub(pat, rep, out, flags=re.I)
    return out

def main():
    meta = json.loads((RESULTS / "ch07-speech_assets.json").read_text(encoding="utf-8"))
    rows = []
    try:
        for item in meta["files"]:
            path = str(ASSETS / item["file"])
            metric = cer if item["lang"] == "zh" else wer
            out = {"file": item["file"], "lang": item["lang"], "reference": item["text"]}
            out["baseline"], _ = gateway_stt(path, language=item["lang"])
            out["biased"], _ = gateway_stt(path, language=item["lang"], prompt=DOMAIN_PROMPT)
            out["adapted"] = post_correct(out["biased"])
            for k in ("baseline", "biased", "adapted"):
                out[f"{k}_err"] = round(metric(item["text"], out[k]), 4)
            rows.append(out)
            print(item["file"], {k: out[f"{k}_err"] for k in ("baseline", "biased", "adapted")})
    except ApiRouteError as e:
        print(f"BLOCKED: gateway STT route failed: {e}")
        save_result("ch10-asr-adapt", "adaptation",
                    {"status": "blocked_gateway_stt_failed", "error": str(e)[:200]})
        return 2
    avg = {k: round(sum(r[f"{k}_err"] for r in rows) / len(rows), 4)
           for k in ("baseline", "biased", "adapted")}
    print("averages:", avg)
    save_result("ch10-asr-adapt", "adaptation",
                {"model": "gateway whisper (STT)", "route": "fleet-gateway",
                 "averages": avg, "results": rows})
    print("ch10-asr-adapt done")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
