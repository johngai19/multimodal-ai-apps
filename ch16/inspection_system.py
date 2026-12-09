"""Chapter 16 - the complete inspection system, end to end in one command.

photo (PaddleOCR + VLM cross-check) + voice note (faster-whisper ASR)
  -> structured inspection record (JSON)
  -> illustrated report (Markdown + rendered PNG card)

Run: python ch16/inspection_system.py [image] [audio]
Defaults: nameplate_DEV-002.png + speech_en_1.wav (the abnormal-vibration case).
"""
import json, re, sys
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, RESULTS, find_font, save_result
from PIL import ImageFont

def ocr_fields(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch04"))
    from ocr_nameplates import run_ocr
    from paddleocr import PaddleOCR
    text = " ".join(run_ocr(PaddleOCR(lang="en"), str(path)))
    fields = {}
    for key, pat in [("model", r"Model[:\s]*([A-Z]{2,}-?\d+[A-Z]?)"),
                     ("serial", r"(SN\d{4}-\d{4})"),
                     ("voltage", r"(\d{3}V)"), ("power", r"(\d+(?:\.\d+)?kW)")]:
        m = re.search(pat, text)
        fields[key] = m.group(1) if m else None
    return fields, text

def vlm_fields(path):
    from common.vlm import ask
    raw = ask(path, 'Read the nameplate and output ONLY a JSON object with keys '
                    '"model", "serial", "voltage", "power". No other text.')
    m = re.search(r"\{.*\}", raw, re.S)
    try: return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError: return {}

def transcribe(path):
    from faster_whisper import WhisperModel
    model = WhisperModel("large-v3", device="cuda", compute_type="int8")
    segs, info = model.transcribe(str(path), beam_size=5)
    return "".join(s.text for s in segs).strip(), info.language

def _wrap(draw, font, text, max_w):
    """Word-wrap by measured pixel width; a fixed character count is not
    enough (42 chars at 30pt still overflowed the 900px card)."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines

def render_card(record, img_path, out_path):
    plate = Image.open(img_path).convert("RGB")
    card = Image.new("RGB", (900, 900), "white")
    card.paste(plate, (0, 0))
    d = ImageDraw.Draw(card)
    try: f = ImageFont.truetype(find_font(), 30)
    except Exception: f = ImageFont.load_default()
    max_w = 900 - 2 * 30
    lines = [f"Model: {record['device'].get('model')}   Serial: {record['device'].get('serial')}",
             f"Voltage: {record['device'].get('voltage')}   Power: {record['device'].get('power')}"]
    lines += _wrap(d, f, f"Conclusion: {record['voice_conclusion']}", max_w)
    lines.append(f"Status: {record['status']}")
    y = 590
    for line in lines:
        assert d.textlength(line, font=f) <= max_w, f"card line overflows: {line}"
        d.text((30, y), line, font=f, fill="#111"); y += 55
    card.save(out_path)

def main():
    img = Path(sys.argv[1]) if len(sys.argv) > 1 else ASSETS / "nameplate_DEV-002.png"
    audio = Path(sys.argv[2]) if len(sys.argv) > 2 else ASSETS / "speech_en_1.wav"
    ocr_f, ocr_text = ocr_fields(img)
    vlm_f = vlm_fields(img)
    merged = {k: (vlm_f.get(k) or ocr_f.get(k)) for k in ("model", "serial", "voltage", "power")}
    agree = {k: (str(ocr_f.get(k)).replace(" ", "") == str(vlm_f.get(k)).replace(" ", ""))
             for k in merged}
    transcript, lang = transcribe(audio)
    status = "attention" if any(w in transcript.lower() for w in
                                 ("abnormal", "replace", "warning", "异响", "更换")) else "normal"
    record = {"device": merged, "ocr_fields": ocr_f, "vlm_fields": vlm_f,
              "field_agreement": agree, "voice_conclusion": transcript,
              "voice_language": lang, "status": status,
              "photo": img.name, "audio": audio.name}
    outdir = RESULTS / "ch16_report"; outdir.mkdir(exist_ok=True)
    (outdir / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    md = (f"# Inspection Report\n\n![nameplate](../assets/{img.name})\n\n"
          f"| Field | Value |\n|---|---|\n" +
          "".join(f"| {k} | {v} |\n" for k, v in merged.items()) +
          f"\n**Voice conclusion ({lang})**: {transcript}\n\n**Status**: {status}\n")
    (outdir / "report.md").write_text(md, encoding="utf-8")
    render_card(record, img, outdir / "report_card.png")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    save_result("ch16", "record", record)
    print("ch16 done: report at", outdir)

if __name__ == "__main__":
    main()
