# Chapter 23 capstone — multi-point inspection system

End-to-end assembly of the book's pipeline: for each configured inspection
point, a nameplate photo is read by the dual OCR + VLM routes (Chapter 7
service components), a voice note is transcribed by the ASR stage, a
structured record is stored in SQLite, and a Markdown report is rendered.

Production shape: YAML configuration with validation, structured JSON
logging, per-stage failure capture on the record (a failed stage degrades
the record instead of aborting the run), FastAPI service plus a batch CLI,
and unit tests.

Batch run: `python -m inspection_system.cli run-all --config config.yaml --assets ../assets`
Serve: `python -m inspection_system.cli serve --config config.yaml --assets ../assets`
(`GET /health`, `POST /inspect/{point_id}`)
Tests: `python -m pytest tests/ -q`
