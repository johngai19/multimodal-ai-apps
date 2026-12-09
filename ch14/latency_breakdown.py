"""Chapter 14 - per-stage latency measurement of the inspection pipeline.

Times each stage of the ch16 pipeline on one real input set (image + voice):
image decode, OCR, VLM extraction, CLIP embedding, ASR, report rendering.
Outputs one JSON of stage timings; cost interpretation is left to the text.

Run: python ch14/latency_breakdown.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

def timed(name, fn, stages):
    t0 = time.time(); r = fn(); stages[name] = round(time.time() - t0, 3)
    print(f"{name}: {stages[name]}s")
    return r

def main():
    stages = {}
    from PIL import Image
    img = timed("image_decode", lambda: Image.open(ASSETS / "nameplate_DEV-001.png").convert("RGB"), stages)
    def clip_stage():
        import torch, open_clip
        m, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        with torch.no_grad(): m.encode_image(pre(img).unsqueeze(0))
    timed("clip_embed_image", clip_stage, stages)
    def ocr_stage():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch04"))
        from ocr_nameplates import run_ocr
        from paddleocr import PaddleOCR
        run_ocr(PaddleOCR(lang="en"), str(ASSETS / "nameplate_DEV-001.png"))
    timed("ocr_full_image", ocr_stage, stages)
    def asr_stage():
        from faster_whisper import WhisperModel
        m = WhisperModel("large-v3", device="cuda", compute_type="int8")
        segs, _ = m.transcribe(str(ASSETS / "speech_en_0.wav"), language="en")
        "".join(s.text for s in segs)
    timed("asr_incl_load", asr_stage, stages)
    def vlm_stage():
        from common.vlm import ask
        return ask(ASSETS / "nameplate_DEV-001.png", "Give the model number only.")
    timed("vlm_incl_load_first_call", vlm_stage, stages)
    stages["total_measured_s"] = round(sum(stages.values()), 3)
    save_result("ch14", "latency", stages)
    print("ch14 done")

if __name__ == "__main__":
    main()
