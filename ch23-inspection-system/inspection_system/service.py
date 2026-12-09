"""HTTP service (FastAPI): run one point's inspection, list records."""
import logging
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from .config import load_config
from .logging_setup import setup_logging
from .pipeline import AsrStage, inspect_point, render_report
from .store import Store

log = logging.getLogger("inspection_system.service")

def create_app(config_path, assets_dir):
    cfg = load_config(config_path)
    setup_logging(cfg.log_level)
    store = Store(cfg.sqlite_path)
    asr = AsrStage(cfg)
    points = {p.id: p for p in cfg.points}
    app = FastAPI(title=cfg.service_name)

    @app.get("/health")
    def health():
        return {"service": cfg.service_name, "status": "ok",
                "points": sorted(points), "records": store.count()}

    @app.post("/inspect/{point_id}")
    def inspect(point_id: str):
        point = points.get(point_id)
        if point is None:
            return JSONResponse({"error": f"unknown point {point_id}"}, status_code=404)
        rec = inspect_point(cfg, point, Path(assets_dir), asr)
        rec["record_id"] = store.save(rec)
        render_report(rec, Path(cfg.report_dir))
        return rec

    return app
