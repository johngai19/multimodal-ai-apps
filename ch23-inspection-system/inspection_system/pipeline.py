"""Per-point pipeline: photo (OCR + VLM dual route) + voice note (ASR)
-> structured record -> Markdown report + PNG report card.

Every stage failure is captured on the record (stage_status) instead of
aborting the run: a point with a failed voice stage still produces its
photo-based report, with the gap visible to the operator.
"""
import json, logging, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # book code/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ch07-nameplate-system"))
from nameplate_system.extractors import OcrExtractor, VlmExtractor, ExtractorError
from nameplate_system.fusion import fuse
from nameplate_system.config import load_config as _load_np_cfg

log = logging.getLogger("inspection_system.pipeline")
ALERT_WORDS = ("abnormal", "vibration", "异响", "异常")

_np_cfg = None
def _fusion_cfg():
    global _np_cfg
    if _np_cfg is None:
        _np_cfg = _load_np_cfg(Path(__file__).resolve().parents[2]
                               / "ch07-nameplate-system" / "config.yaml")
    return _np_cfg

class AsrStage:
    """Gateway STT stage (no local model load).

    Re-routed by the 2026-12-07 09:03 emergency order after the local
    faster-whisper cache was cleared: transcription goes through the fleet
    gateway (model `whisper`, domain vocabulary as the prompt).
    """
    def __init__(self, cfg):
        self._cfg = cfg

    def transcribe(self, audio_path):
        from common.api_routes import gateway_stt
        return gateway_stt(str(audio_path), prompt=self._cfg.asr_initial_prompt)

def judge_status(transcript):
    t = (transcript or "").lower()
    if any(w in t for w in ALERT_WORDS):
        return "attention"
    return "normal"

def inspect_point(cfg, point, assets_dir, asr_stage):
    rec = {"point_id": point.id, "photo": point.device_image,
           "voice_note": point.voice_note, "stage_status": {}}
    t0 = time.time()
    ocr_f, vlm_f = {}, {}
    try:
        ocr_f, _ = OcrExtractor().extract(assets_dir / point.device_image)
        rec["stage_status"]["ocr"] = "ok"
    except ExtractorError as e:
        rec["stage_status"]["ocr"] = f"failed: {e}"
    try:
        vlm_f, _ = VlmExtractor().extract(assets_dir / point.device_image)
        rec["stage_status"]["vlm"] = "ok"
    except ExtractorError as e:
        rec["stage_status"]["vlm"] = f"failed: {e}"
    fused = fuse(ocr_f, vlm_f, _fusion_cfg())
    rec["device"] = fused["fields"]
    rec["field_agreement"] = fused["agreement"]
    rec["extraction_status"] = fused["status"]
    try:
        transcript, lang = asr_stage.transcribe(assets_dir / point.voice_note)
        rec["voice_conclusion"] = transcript
        rec["voice_language"] = lang
        rec["stage_status"]["asr"] = "ok"
    except Exception as e:
        rec["voice_conclusion"] = None
        rec["voice_language"] = None
        rec["stage_status"]["asr"] = f"blocked: {e}"
        log.warning("point %s ASR stage blocked: %s", point.id, e)
    rec["status"] = judge_status(rec["voice_conclusion"]) if rec["voice_conclusion"] else "unknown"
    rec["seconds"] = round(time.time() - t0, 2)
    log.info("point %s done status=%s extraction=%s seconds=%.1f",
             point.id, rec["status"], rec["extraction_status"], rec["seconds"])
    return rec

def render_report(rec, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    md = (f"# Inspection Report - {rec['point_id']}\n\n"
          f"| Field | Value |\n|---|---|\n" +
          "".join(f"| {k} | {v} |\n" for k, v in rec["device"].items()) +
          f"\n**Voice conclusion**: {rec['voice_conclusion']}\n\n"
          f"**Status**: {rec['status']}\n")
    p = out_dir / f"report_{rec['point_id']}.md"
    p.write_text(md, encoding="utf-8")
    return p
