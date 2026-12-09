"""Two extraction routes: PaddleOCR (deterministic text) and VLM (semantic).

Each extractor returns (fields_dict, raw_text). Failures raise ExtractorError
so the service layer can degrade to the surviving route instead of crashing.
"""
import json, re, sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]  # book code/ directory
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

class ExtractorError(RuntimeError):
    pass

FIELD_PATTERNS = [("model", r"Model[:\s]*([A-Z]{2,}-?\d+[A-Z]?)"),
                  ("serial", r"(SN\d{4}-\d{4})"),
                  ("voltage", r"(\d{3}V)"), ("power", r"(\d+(?:\.\d+)?kW)")]

class OcrExtractor:
    def __init__(self):
        self._ocr = None

    def _engine(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
                self._ocr = PaddleOCR(lang="en")
            except Exception as e:
                raise ExtractorError(f"OCR engine init failed: {e}") from e
        return self._ocr

    def extract(self, image_path):
        sys.path.insert(0, str(CODE_ROOT / "ch04"))
        from ocr_nameplates import run_ocr
        try:
            text = " ".join(run_ocr(self._engine(), str(image_path)))
        except ExtractorError:
            raise
        except Exception as e:
            raise ExtractorError(f"OCR failed: {e}") from e
        fields = {}
        for key, pat in FIELD_PATTERNS:
            m = re.search(pat, text)
            fields[key] = m.group(1) if m else None
        return fields, text

class VlmExtractor:
    """Vision-language route via the hosted VLM API (no local model load).

    Re-routed by the 2026-12-07 09:03 emergency order after the local VLM
    cache was cleared: calls go to OpenRouter (key from OPENROUTER_API_KEY).
    """

    def extract(self, image_path):
        try:
            from common.api_routes import ask_vlm_api as ask
            raw = ask(image_path, 'Read the nameplate and output ONLY a JSON object with keys '
                                  '"model", "serial", "voltage", "power". No other text.')
        except Exception as e:
            raise ExtractorError(f"VLM failed: {e}") from e
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            return (json.loads(m.group(0)) if m else {}), raw
        except json.JSONDecodeError:
            return {}, raw
