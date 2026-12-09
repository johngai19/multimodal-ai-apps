"""Chapter 10 - video understanding: build a synthetic clip, sample frames,
describe each with the VLM, and aggregate a video summary.

The clip is assembled from panel stills with burned-in captions (opencv), then
sampled at a fixed interval - the frame-sampling strategy is the chapter's
subject; the summary is a deterministic aggregation of per-frame descriptions.

Run: python ch10/video_understanding.py
"""
import json, sys, time
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result
from common.vlm import ask, MODEL_ID

FPS, SECONDS_PER_FRAME = 10, 3

def build_video(path):
    frames = []
    for key, caption in [("panel_1", "Panel overview: gauges and valve"),
                         ("panel_2", "Pump station: motor running"),
                         ("panel_3", "Boiler room: warning light on")]:
        img = cv2.imread(str(ASSETS / f"{key}.png"))
        cv2.putText(img, caption, (20, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        frames.append(img)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for img in frames:
        for _ in range(FPS * SECONDS_PER_FRAME):
            vw.write(img)
    vw.release()
    return path

def sample_frames(path, every_s=3):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    out = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if idx % int(fps * every_s) == 0:
            p = ASSETS / f"video_frame_{len(out)}.png"
            cv2.imwrite(str(p), frame); out.append(p)
        idx += 1
    cap.release()
    return out, total, fps

def main():
    video = build_video(ASSETS / "inspection_clip.mp4")
    frames, total, fps = sample_frames(video)
    print(f"video: {total} frames @ {fps} fps, sampled {len(frames)}")
    descs = []
    for f in frames:
        t0 = time.time()
        d = ask(f, "Describe what this inspection video frame shows, including any on-screen caption text, in one sentence.")
        descs.append({"frame": f.name, "description": d, "seconds": round(time.time() - t0, 2)})
        print(f.name, "->", d)
    summary = " | ".join(d["description"] for d in descs)
    out = {"model": MODEL_ID, "video": video.name, "total_frames": total, "fps": fps,
           "sampled_frames": descs, "summary": summary}
    save_result("ch10", "video_understanding", out)
    print("ch10 done")

if __name__ == "__main__":
    main()
