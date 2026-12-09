"""Chapter 3 - document and UI understanding with the VLM.

Extracts a structured table from a rendered report document and key fields
from a dark UI screenshot. Raw answers saved for inspection.

Run: python ch03/vlm_documents.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result
from common.vlm import ask, MODEL_ID

TASKS = [
    ("doc_summary.png",
     'Extract the inspection table as a JSON list. Each item: '
     '{"device": ..., "model": ..., "status": ..., "action": ...}. Output ONLY JSON.'),
    ("doc_summary.png",
     "What does the Notes section say about the compressor? Answer in one sentence."),
    ("ui_console.png",
     'Read this console screenshot and output ONLY a JSON object with keys '
     '"device", "status", "temp_c", "alerts" (alerts is a list of strings).'),
]

def main():
    out = []
    for fname, prompt in TASKS:
        t0 = time.time()
        ans = ask(ASSETS / fname, prompt, max_new_tokens=400)
        out.append({"image": fname, "prompt": prompt, "answer": ans,
                    "seconds": round(time.time() - t0, 2)})
        print(f"--- {fname}\n{ans}")
    save_result("ch03", "vlm_documents", {"model": MODEL_ID, "results": out})
    print("ch03 done")

if __name__ == "__main__":
    main()
