"""Chapter 2 (cloud comparison) - the same nameplate questions via OpenRouter.

The local VLM tier is the book's main line; this script is the cloud control:
identical images and prompts, sent to a multimodal model on OpenRouter.
The API key comes from the OPENROUTER_API_KEY environment variable only.

Run: OPENROUTER_API_KEY=... python ch02/cloud_compare_openrouter.py
"""
import base64, json, os, sys, time
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, DEVICES, save_result

MODEL = os.environ.get("OPENROUTER_MODEL", "qwen/qwen3-vl-30b-a3b-instruct")
API = "https://openrouter.ai/api/v1/chat/completions"

def ask_cloud(image_path, prompt, key):
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    r = requests.post(API, headers={"Authorization": f"Bearer {key}"}, timeout=180, json={
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt}]}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()

def main():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY not set - skipping cloud comparison")
        return
    results = []
    for dev in DEVICES[:3]:
        img = ASSETS / f"nameplate_{dev['id']}.png"
        t0 = time.time()
        ans = ask_cloud(img, 'Read the nameplate and output ONLY a JSON object with keys '
                             '"model", "serial", "voltage", "power". No other text.', key)
        results.append({"device": dev["id"], "answer": ans, "seconds": round(time.time() - t0, 2)})
        print(dev["id"], "->", ans)
    save_result("ch02", "cloud_openrouter", {"provider": "OpenRouter", "model": MODEL, "results": results})
    print("cloud comparison done")

if __name__ == "__main__":
    main()
