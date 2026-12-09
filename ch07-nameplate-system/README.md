# Chapter 7 case study — nameplate recognition service

Production-shaped service that recognises equipment nameplates with two
routes (PaddleOCR + a vision-language model), fuses and validates the
fields, stores records in SQLite, and serves an HTTP API.

Layout: `config.yaml` (all environment-specific values), `nameplate_system/`
(config loading with validation, structured JSON logging, extractors with
typed errors, fusion rules, SQLite store, FastAPI service, CLI), `tests/`
(unit tests for fusion/validation, API integration tests in OCR-only mode).

Run the tests: `python -m pytest tests/ -q`
Run end to end: `python -m nameplate_system.cli extract --config config.yaml --image <nameplate.png>`
Serve: `python -m nameplate_system.cli serve --config config.yaml`, then
`POST /extract` with a multipart `file` field; `GET /health` for status.
