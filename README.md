# Multimodal AI Applications — companion code

Companion code for 《多模态 AI 应用开发》 (Multimodal AI Application
Development). One running example throughout: a multimodal equipment
inspection system — photograph a nameplate, dictate the conclusion, get an
illustrated inspection report.

## Layout

| Directory | Chapter | What it runs |
|---|---|---|
| `assets/` | — | Synthetic asset generator (nameplates, documents, UI screens, panel scenes) + ground truth |
| `ch01/` | 1 | Pipeline skeleton: image + audio + text adapters → report JSON (placeholders) |
| `ch02/` | 2 | VLM (Qwen3-VL) nameplate QA + JSON-constrained extraction |
| `ch03/` | 3 | VLM document table extraction + UI screenshot reading |
| `ch04/` | 4 | PaddleOCR on the same images as ch02 |
| `ch05/` | 5 | Object detection (YOLO, pretrained) on synthetic panel scenes |
| `ch06/` | 6 | CLIP image–text retrieval, recall@k both directions |
| `ch07/` | 7 | Kokoro TTS speech assets + faster-whisper ASR + domain post-processing |
| `ch08/` | 8 | Kokoro streaming TTS latency breakdown |
| `ch09/` | 9 | diffusers text-to-image + image-to-image |
| `ch10/` | 10 | Video frame sampling + VLM per-frame description + summary |
| `ch11/` | 11 | Hosted text-to-video gateway attempt + moviepy editing pipeline |
| `ch12/` | 12 | Evaluation: OCR char accuracy, ASR CER/WER, retrieval recall, VLM field accuracy |
| `ch13/` | 13 | Hosted image API client (`image_client.py`): submit / poll / download / SHA-256 verify for text-to-image and instruction edits (Qwen-Image-2.1 via `IMAGE_API_*` env vars); legacy `quant_compare.py` kept for the quantisation chapter |
| `ch14/` | 14 | Controllable generation (`controllable.py`): local Canny edge extraction + hosted edits steered by `denoise`, batch state edits; legacy `latency_breakdown.py` kept for the latency chapter |
| `ch15/` | 15 | Safety: image-borne prompt injection, text screening, CLIP zero-shot risk classes |
| `ch16/` | 16 | Complete system: photo (OCR+VLM) + voice (ASR) → record → illustrated report |
| `runs/` | — | Run logs (`chNN-*.log`) and result JSON files (`runs/results/`) |

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python assets/gen_assets.py        # generate the synthetic test assets
bash run_all.sh                    # run every chapter, logs land in runs/
```

A CUDA GPU with ~12 GB VRAM is the reference local tier. The VLM defaults to
`Qwen/Qwen3-VL-4B-Instruct` loaded in 4-bit (`VLM_MODEL`, `VLM_QUANT` env
vars override). Cloud multimodal comparison in the book goes through
OpenRouter; set `OPENROUTER_API_KEY` in the environment if you adapt the VLM
scripts to the API — no key is ever stored in this repository.

Speech assets are synthesised locally with Kokoro (`ch07/make_speech.py`), so
the ASR chapter needs no external audio files.

Chapters 13-14 generate images through a hosted API instead of a local
model: set `IMAGE_API_BASE`, `IMAGE_API_TOKEN`, `IMAGE_API_NODE` and
optionally `IMAGE_MODEL` (default `Qwen/Qwen-Image-2.1`) in the
environment - the Colab notebooks `runs-colab/ch13-image-gen.ipynb` and
`runs-colab/ch14-controllable-gen.ipynb` run on a CPU runtime, and no
endpoint or token is stored in this repository.
