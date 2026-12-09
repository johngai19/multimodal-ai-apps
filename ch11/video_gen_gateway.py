"""Chapter 11a - text/image-to-video through a video generation gateway.

The generation model itself is far too large to download for a book example,
so this chapter calls a hosted video-generation endpoint instead: submit a
job (text prompt + first frame), poll its status, download the artifact.
The endpoint shape follows the OpenAI-style video generation mapping used by
compatible gateways: POST /v2/video_generation, then
GET /v2/query/video_generation/{task_id}.

Configuration is environment-only:
  VIDEO_API_BASE   e.g. https://your-gateway.example
  VIDEO_API_TOKEN  bearer token
  VIDEO_MODEL      a t2v/i2v model id offered by the endpoint

Run: python ch11/video_gen_gateway.py [first_frame.png]
"""
import base64, json, os, sys, time
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

BASE = os.environ.get("VIDEO_API_BASE", "")
TOKEN = os.environ.get("VIDEO_API_TOKEN", "")
MODEL = os.environ.get("VIDEO_MODEL", "local-h3-n4900")

def main():
    if not BASE or not TOKEN:
        print("VIDEO_API_BASE / VIDEO_API_TOKEN not set - skipping gateway video run")
        return
    frame = Path(sys.argv[1]) if len(sys.argv) > 1 else ASSETS / "panel_1.png"
    b64 = base64.b64encode(frame.read_bytes()).decode()
    headers = {"Authorization": f"Bearer {TOKEN}", "Idempotency-Key": f"book5-ch11-{int(time.time())}",
               "Content-Type": "application/json", "User-Agent": "multimodal-book/1.0"}
    body = {"model": MODEL, "content": [
        {"type": "text", "text": "A slow camera push-in on an industrial control panel; "
                                 "the gauge needle trembles slightly, the warning light blinks."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}, "role": "first_frame"}]}
    t0 = time.time()
    r = requests.post(f"{BASE}/v2/video_generation", headers=headers, json=body, timeout=300)
    r.raise_for_status()
    task = r.json()
    task_id = task.get("id") or task.get("task_id") or (task.get("task") or {}).get("id")
    print("submitted task:", task_id, "submit_s:", round(time.time() - t0, 1))
    status, result = "", {}
    while time.time() - t0 < 1500:
        time.sleep(20)
        q = requests.get(f"{BASE}/v2/query/video_generation/{task_id}", headers=headers, timeout=60)
        q.raise_for_status()
        payload = q.json()
        result = payload.get("task") or payload
        status = result.get("status", "")
        print(f"[{round(time.time()-t0)}s] status={status}")
        if status.lower() in ("succeeded", "success", "completed", "done"):
            break
        if status.lower() in ("failed", "error", "cancelled"):
            raise RuntimeError(f"video task failed: {json.dumps(payload)[:500]}")
    out = {"model": MODEL, "task_id": task_id, "status": status,
           "total_s": round(time.time() - t0, 1), "first_frame": frame.name,
           "result": result}
    print(json.dumps(out, ensure_ascii=False)[:800])
    save_result("ch11", "video_gateway", out)
    print("ch11a done")

if __name__ == "__main__":
    main()
