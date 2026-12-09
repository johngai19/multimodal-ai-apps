#!/bin/bash
# Run every chapter in order; each chapter logs to runs/chNN-*.log and the
# runner never stops on a single chapter's failure - failures are recorded.
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p runs/results
run() { local log=$1; shift; echo "=== $log ==="; "$@" > "runs/$log" 2>&1; echo "exit=$? -> runs/$log"; }
run ch00-assets.log   $PY assets/gen_assets.py
run ch01.log          $PY ch01/pipeline_skeleton.py
run ch07-speech.log   $PY ch07/make_speech.py
run ch02.log          $PY ch02/vlm_nameplate.py
run ch03.log          $PY ch03/vlm_documents.py
run ch04.log          $PY ch04/ocr_nameplates.py
run ch05.log          $PY ch05/detect_panels.py
run ch06.log          $PY ch06/clip_retrieval.py
run ch07.log          $PY ch07/asr_whisper.py
run ch08.log          $PY ch08/tts_latency.py
run ch09.log          $PY ch09/image_gen.py
run ch10.log          $PY ch10/video_understanding.py
run ch11-gateway.log  $PY ch11/video_gen_gateway.py
run ch11.log          $PY ch11/video_edit_moviepy.py
run ch15.log          $PY ch15/safety_checks.py
run ch16.log          $PY ch16/inspection_system.py
run ch12.log          $PY ch12/evaluate.py
run ch13.log          $PY ch13/quant_compare.py
run ch14.log          $PY ch14/latency_breakdown.py
echo "ALL CHAPTERS ATTEMPTED"
