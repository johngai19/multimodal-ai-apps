"""CLI: `run-all` executes every configured point end to end and writes
reports + a run summary; `serve` starts the HTTP service.

Run from this chapter directory:
  python -m inspection_system.cli run-all --config config.yaml --assets ../assets
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection_system.config import load_config
from inspection_system.logging_setup import setup_logging
from inspection_system.pipeline import AsrStage, inspect_point, render_report
from inspection_system.store import Store

def cmd_run_all(args):
    cfg = load_config(args.config)
    log = setup_logging(cfg.log_level)
    assets = Path(args.assets)
    store = Store(cfg.sqlite_path)
    asr = AsrStage(cfg)
    records = []
    for point in cfg.points:
        rec = inspect_point(cfg, point, assets, asr)
        rec["record_id"] = store.save(rec)
        render_report(rec, Path(cfg.report_dir))
        records.append(rec)
    summary = {"points": len(records),
               "extraction_agreed": sum(1 for r in records if r["extraction_status"] == "agreed"),
               "asr_ok": sum(1 for r in records if r["stage_status"].get("asr") == "ok"),
               "attention": sum(1 for r in records if r["status"] == "attention"),
               "records": [{k: r[k] for k in ("point_id", "device", "status",
                                               "extraction_status", "stage_status", "seconds")}
                            for r in records]}
    out = Path(cfg.report_dir) / "run_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    log.info("run-all complete: %s", {k: summary[k] for k in ("points", "asr_ok", "attention")})
    return 0

def cmd_serve(args):
    import uvicorn
    from inspection_system.service import create_app
    cfg = load_config(args.config)
    uvicorn.run(create_app(args.config, args.assets), host=cfg.host, port=cfg.port)

def main():
    p = argparse.ArgumentParser(prog="inspection_system")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run-all", "serve"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default="config.yaml")
        sp.add_argument("--assets", default="../assets")
    args = p.parse_args()
    t0 = time.time()
    rc = cmd_run_all(args) if args.cmd == "run-all" else cmd_serve(args)
    print(f"[cli] elapsed {time.time()-t0:.1f}s", file=sys.stderr)
    return rc

if __name__ == "__main__":
    raise SystemExit(main())
