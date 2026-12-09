"""Chapter 13 - deployment: quantization and batching comparisons.

Part A: faster-whisper large-v3 int8 vs fp16 on one EN + one ZH sample
(transcribe time; GPU memory sampled from torch after load where applicable -
ctranslate2 manages its own allocations, so wall time + nvidia-smi peak via
torch are reported as measured, model load time included separately).
Part B: VLM 4-bit vs bf16 on one nameplate question (load time, peak GPU
memory, answer latency). Each configuration runs in a subprocess so memory
measurements are clean.

Run: python ch13/quant_compare.py [--part vlm|whisper]
"""
import json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

WHISPER_SNIPPET = r"""
import json, sys, time, torch
from faster_whisper import WhisperModel
compute, files = sys.argv[1], sys.argv[2:]
t0=time.time(); m = WhisperModel("large-v3", device="cuda", compute_type=compute); load=time.time()-t0
rows=[]
for f in files:
    t0=time.time(); segs,info = m.transcribe(f, beam_size=5); txt="".join(s.text for s in segs).strip()
    rows.append({"file": f.split("/")[-1], "seconds": round(time.time()-t0,2), "text": txt})
print("RESULT_JSON:" + json.dumps({"compute_type": compute, "load_s": round(load,2), "rows": rows}))
"""

VLM_SNIPPET = r"""
import json, os, sys, time, torch
os.environ["VLM_QUANT"] = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from common.vlm import load_vlm, ask
from common import ASSETS
t0=time.time(); load_vlm(); load=time.time()-t0
torch.cuda.reset_peak_memory_stats()
t0=time.time(); ans = ask(ASSETS / "nameplate_DEV-001.png", "What is the model and serial number on this nameplate? Answer briefly.")
print("RESULT_JSON:" + json.dumps({"quant": sys.argv[1], "load_s": round(load,1),
      "answer_s": round(time.time()-t0,2), "peak_gpu_gb": round(torch.cuda.max_memory_allocated()/1e9,2), "answer": ans}))
"""

def run_snippet(code, args):
    p = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=1200)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError(f"snippet failed rc={p.returncode}\n{p.stdout[-800:]}\n{p.stderr[-800:]}")

def main():
    part = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--part" else "all"
    out = {}
    if part in ("all", "whisper"):
        files = [str(ASSETS / "speech_en_0.wav"), str(ASSETS / "speech_zh_0.wav")]
        # ctranslate2 names the half-precision compute type "float16" ("fp16"
        # is rejected); int8 is the other tier compared here.
        out["whisper"] = [run_snippet(WHISPER_SNIPPET, [c, *files]) for c in ("int8", "float16")]
    if part in ("all", "vlm"):
        root = str(Path(__file__).resolve().parents[1])
        out["vlm"] = [run_snippet(VLM_SNIPPET, [q, root]) for q in ("4bit", "none")]
    print(json.dumps(out, ensure_ascii=False, indent=2))
    save_result("ch13", "quant_compare", out)
    print("ch13 done")

if __name__ == "__main__":
    main()
