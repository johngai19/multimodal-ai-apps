"""Chapter 5 - object detection on synthetic inspection scenes.

Uses a pretrained YOLO model (COCO weights) as-is: the lesson is where a
detector sits in the system and what its raw output looks like, not training.
Synthetic panel images contain drawn components; COCO classes will only fire
on the few shapes that resemble real objects, which is itself recorded.

Run: python ch05/detect_panels.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

def main():
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    results = []
    for key in ["panel_1", "panel_2", "panel_3"]:
        img = ASSETS / f"{key}.png"
        t0 = time.time()
        pred = model.predict(str(img), verbose=False)[0]
        dets = [{"class": model.names[int(b.cls)], "conf": round(float(b.conf), 3),
                 "box": [round(float(v), 1) for v in b.xyxy[0]]} for b in pred.boxes]
        results.append({"image": img.name, "detections": dets,
                        "seconds": round(time.time() - t0, 2)})
        print(key, dets)
    save_result("ch05", "detections", {"model": "yolov8n.pt (COCO pretrained)", "results": results})
    print("ch05 done")

if __name__ == "__main__":
    main()
