"""Chapter 7 - ASR with faster-whisper, plus a domain-vocabulary post-process.

Baseline: plain transcription. Post-processed: a small replacement table for
device model codes and domain terms that the raw model commonly mishears.
Both versions are saved; ch12 computes CER/WER against the TTS source text.

Run: python ch07/asr_whisper.py [model_size] [compute_type]
"""
import json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, RESULTS, save_result

DOMAIN_FIXES = [  # (pattern, replacement) - learned from the baseline errors
    (r"CPX[\s-]?4500", "CPX-4500"), (r"AC[\s-]?220T", "AC-220T"), (r"CTF[\s-]?880", "CTF-880"),
    (r"bareing|baring", "bearing"), (r"cupling", "coupling"),
]

def post_process(text):
    out = text
    for pat, rep in DOMAIN_FIXES:
        out = re.sub(pat, rep, out, flags=re.I)
    return out

def main():
    model_size = sys.argv[1] if len(sys.argv) > 1 else "large-v3"
    compute = sys.argv[2] if len(sys.argv) > 2 else "int8"
    from faster_whisper import WhisperModel
    t0 = time.time()
    model = WhisperModel(model_size, device="cuda", compute_type=compute)
    load_s = time.time() - t0
    meta = json.loads((RESULTS / "ch07-speech_assets.json").read_text(encoding="utf-8"))
    results = []
    for item in meta["files"]:
        t0 = time.time()
        segments, info = model.transcribe(str(ASSETS / item["file"]),
                                          language=item["lang"], beam_size=5,
                                          initial_prompt="CPX-4500 AC-220T CTF-880 bearing coupling")
        text = "".join(s.text for s in segments).strip()
        results.append({"file": item["file"], "lang": item["lang"], "reference": item["text"],
                        "hypothesis_raw": text, "hypothesis_post": post_process(text),
                        "audio_seconds": item["seconds"], "asr_seconds": round(time.time() - t0, 2)})
        print(item["file"], "->", text)
    save_result("ch07", "asr", {"model": f"faster-whisper {model_size}", "compute_type": compute,
                                "load_seconds": round(load_s, 2), "results": results})
    print("ch07 done")

if __name__ == "__main__":
    main()
