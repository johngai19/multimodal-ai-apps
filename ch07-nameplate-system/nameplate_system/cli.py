"""CLI entry points: `serve` runs the HTTP service, `extract` runs one
image through the same pipeline in-process (used by the end-to-end check).

Run from this chapter directory:
  python -m nameplate_system.cli serve   --config config.yaml
  python -m nameplate_system.cli extract --config config.yaml --image <png> [--no-store]
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nameplate_system.config import load_config
from nameplate_system.extractors import OcrExtractor, VlmExtractor, ExtractorError
from nameplate_system.fusion import fuse
from nameplate_system.logging_setup import setup_logging, new_request_id
from nameplate_system.store import Store

def cmd_extract(args):
    cfg = load_config(args.config)
    log = setup_logging(cfg.log_level)
    new_request_id()
    ocr_f, vlm_f, errors = {}, {}, {}
    try:
        ocr_f, ocr_text = OcrExtractor().extract(args.image)
        log.info("ocr text: %s", ocr_text[:120])
    except ExtractorError as e:
        errors["ocr"] = str(e)
    if cfg.extraction.vlm_enabled and not args.ocr_only:
        try:
            vlm_f, _ = VlmExtractor().extract(args.image)
        except ExtractorError as e:
            errors["vlm"] = str(e)
    if not ocr_f and not vlm_f:
        print(json.dumps({"error": "all routes failed", "route_errors": errors}))
        return 2
    record = fuse(ocr_f, vlm_f, cfg)
    out = {**record, "ocr_fields": ocr_f, "vlm_fields": vlm_f, "route_errors": errors}
    if not args.no_store:
        out["record_id"] = Store(cfg.sqlite_path).save(Path(args.image).name, record)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0

def cmd_serve(args):
    import uvicorn
    from nameplate_system.service import create_app
    cfg = load_config(args.config)
    uvicorn.run(create_app(args.config), host=cfg.host, port=cfg.port)

def main():
    p = argparse.ArgumentParser(prog="nameplate_system")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "extract"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default="config.yaml")
        if name == "extract":
            sp.add_argument("--image", required=True)
            sp.add_argument("--ocr-only", action="store_true")
            sp.add_argument("--no-store", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    rc = cmd_serve(args) if args.cmd == "serve" else cmd_extract(args)
    print(f"[cli] elapsed {time.time()-t0:.1f}s", file=sys.stderr)
    return rc

if __name__ == "__main__":
    raise SystemExit(main())
