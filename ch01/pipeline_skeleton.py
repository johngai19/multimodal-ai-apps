"""Chapter 1 - pipeline skeleton.

Three input adapters (image / audio / text) feed one report builder. In this
chapter every adapter is a placeholder that returns a fixed-shape dict; later
chapters replace them one by one (OCR+VLM in ch16, ASR in ch07). The point of
the skeleton: the report schema and the data flow run end to end today.

Run: python ch01/pipeline_skeleton.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

def image_adapter(path):
    return {"source": str(path), "kind": "nameplate",
            "fields": {"model": "<placeholder>", "serial": "<placeholder>"}}

def audio_adapter(path):
    return {"source": str(path), "kind": "voice_note", "transcript": "<placeholder transcript>"}

def text_adapter(text):
    return {"kind": "operator_note", "text": text}

def build_report(image_info, audio_info, note):
    return {
        "report_type": "equipment_inspection",
        "device": image_info["fields"],
        "voice_conclusion": audio_info["transcript"],
        "operator_note": note["text"],
        "status": "draft",
        "attachments": [image_info["source"], audio_info["source"]],
    }

def main():
    report = build_report(
        image_adapter(ASSETS / "nameplate_DEV-001.png"),
        audio_adapter(ASSETS / "speech_en_0.wav"),
        text_adapter("Bearing temperature checked on site."),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    save_result("ch01", "report", report)
    assert report["device"] and report["attachments"], "skeleton must produce a full report dict"
    print("ch01 OK: skeleton pipeline produced a report JSON")

if __name__ == "__main__":
    main()
