"""HTTP service (FastAPI): POST /extract with an image file, GET /health.

Error contract: extractor failures degrade to the surviving route and are
reported in the response's `route_errors`; only a total failure (both routes
down, or an unreadable upload) returns HTTP 502/400.
"""
import logging, tempfile, time
from pathlib import Path
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from .config import load_config
from .extractors import OcrExtractor, VlmExtractor, ExtractorError
from .fusion import fuse
from .logging_setup import setup_logging, new_request_id
from .store import Store

log = logging.getLogger("nameplate_system.service")

def create_app(config_path):
    cfg = load_config(config_path)
    setup_logging(cfg.log_level)
    store = Store(cfg.sqlite_path)
    ocr, vlm = OcrExtractor(), VlmExtractor()
    app = FastAPI(title=cfg.service_name)

    @app.get("/health")
    def health():
        return {"service": cfg.service_name, "status": "ok",
                "vlm_enabled": cfg.extraction.vlm_enabled, "records": store.count()}

    @app.post("/extract")
    async def extract(file: UploadFile = File(...)):
        rid = new_request_id()
        t0 = time.time()
        data = await file.read()
        if not data:
            return JSONResponse({"error": "empty upload", "request_id": rid}, status_code=400)
        suffix = Path(file.filename or "img.png").suffix or ".png"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data); tmp_path = tmp.name
        ocr_f, vlm_f, errors = {}, {}, {}
        try:
            ocr_f, _ = ocr.extract(tmp_path)
        except ExtractorError as e:
            errors["ocr"] = str(e); log.warning("ocr route failed: %s", e)
        if cfg.extraction.vlm_enabled:
            try:
                vlm_f, _ = vlm.extract(tmp_path)
            except ExtractorError as e:
                errors["vlm"] = str(e); log.warning("vlm route failed: %s", e)
        if not ocr_f and not vlm_f:
            log.error("both routes failed for %s", file.filename)
            return JSONResponse({"error": "all extraction routes failed",
                                 "route_errors": errors, "request_id": rid}, status_code=502)
        record = fuse(ocr_f, vlm_f, cfg)
        record_id = store.save(file.filename or "upload", record)
        out = {"request_id": rid, "record_id": record_id, **record,
               "ocr_fields": ocr_f, "vlm_fields": vlm_f, "route_errors": errors,
               "seconds": round(time.time() - t0, 2)}
        log.info("extract done image=%s status=%s seconds=%.2f",
                 file.filename, record["status"], out["seconds"])
        return out

    return app
