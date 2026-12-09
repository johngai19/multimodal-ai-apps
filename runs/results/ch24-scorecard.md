# Evaluation scorecard

## evaluation_baseline
```json
{
  "ocr_char_accuracy": 1.0,
  "vlm_field_accuracy": 1.0,
  "retrieval_image_to_text": {
    "recall@1": 0.7777777777777778,
    "recall@3": 0.8888888888888888,
    "recall@5": 1.0
  },
  "asr_files": 5
}
```
## ch03_batch
```json
{
  "model": "qwen/qwen3-vl-30b-a3b-instruct",
  "route": "openrouter",
  "items": 8,
  "schema_success": 8,
  "schema_success_rate": 1.0,
  "items_needing_retry": 0,
  "total_attempts": 8,
  "field_accuracy": 1.0,
  "total_seconds": 11.7,
  "mean_seconds_per_item": 1.47,
  "throughput_items_per_min": 40.9
}
```
## ch20_latency
```json
{
  "image_decode": 0.016,
  "clip_embed_image": 6.658,
  "ocr_full_image": 16.906,
  "asr_incl_load": 6.409,
  "vlm_incl_load_first_call": 20.665,
  "total_measured_s": 50.654
}
```
## ch19_quantisation
```json
{
  "whisper": [
    {
      "compute_type": "int8",
      "load_s": 6.66,
      "rows": [
        {
          "file": "speech_en_0.wav",
          "seconds": 2.36,
          "text": "Pump CPX 4500 inspection complete. Bearing temperature is normal, no leakage found."
        },
        {
          "file": "speech_zh_0.wav",
          "seconds": 2.41,
          "text": "锅炉及水泵检查完成,压力正常无泄漏。"
        }
      ]
    },
    {
      "compute_type": "float16",
      "load_s": 3.99,
      "rows": [
        {
          "file": "speech_en_0.wav",
          "seconds": 2.29,
          "text": "Pump CPX 4500 inspection complete. Bearing temperature is normal, no leakage found."
        },
        {
          "file": "speech_zh_0.wav",
          "seconds": 2.27,
          "text": "锅炉及水泵检查完成,压力正常无泄漏。"
        }
      ]
    }
  ],
  "vlm": [
    {
      "quant": "4bit",
      "load_s": 15.7,
      "answer_s": 2.69,
      "peak_gpu_gb": 3.27,
      "answer": "Model: CPX-4500  \nSerial No: SN2024-0871"
    },
    {
      "quant": "none",
      "load_s": 9.2,
      "answer_s": 1.78,
      "peak_gpu_gb": 9.03,
      "answer": "Model: CPX-4500\nSerial No: SN2024-0871"
    }
  ]
}
```
## ch22_data
```json
{
  "files": 23,
  "duplicate_groups": 0,
  "coco_boxes": 16,
  "roundtrip_max_deviation_px": 0,
  "snapshot": {
    "version": "v20261207-090131",
    "manifest_sha256": "78f02812dd11dad9e682cf2a5493537c38d2544570b6d97677b12e773a3e626d",
    "files": 23,
    "annotation_boxes": 16
  }
}
```
## ch10 ASR adaptation
```json
{
  "model": "gateway whisper (STT)",
  "route": "fleet-gateway",
  "averages": {
    "baseline": 0.0986,
    "biased": 0.0441,
    "adapted": 0.0336
  },
  "results": [
    {
      "file": "speech_en_0.wav",
      "lang": "en",
      "reference": "Pump CPX-4500 inspection complete. Bearing temperature is normal, no leakage found.",
      "baseline": "Pump CPX 4500 inspection complete. Bearing temperature is normal, no leakage found.",
      "biased": "Pump CPX-4500 inspection complete. Bearing temperature is normal, no leakage found.",
      "adapted": "Pump CPX-4500 inspection complete. Bearing temperature is normal, no leakage found.",
      "baseline_err": 0.1818,
      "biased_err": 0.0,
      "adapted_err": 0.0
    },
    {
      "file": "speech_en_1.wav",
      "lang": "en",
      "reference": "Compressor AC-220T has abnormal vibration. Recommend replacing the coupling this week.",
      "baseline": "Compressor AC220T has abnormal vibration. Recommend replacing the coupling this week.",
      "biased": "Compressor AC-220T has abnormal vibration. Recommend replacing the coupling this week.",
      "adapted": "Compressor AC-220T has abnormal vibration. Recommend replacing the coupling this week.",
      "baseline_err": 0.0909,
      "biased_err": 0.0,
      "adapted_err": 0.0
    },
    {
      "file": "speech_en_2.wav",
      "lang": "en",
      "reference": "Cooling tower fan CTF-880 is running normally. Belt tension needs adjustment.",
      "baseline": "Cooling Tower Fan CTF-880 is running normally. Belt tension needs adjustment.",
      "biased": "Cooling tower fan CTF-880 is running normally. Belt tension needs adjustment.",
      "adapted": "Cooling tower fan CTF-880 is running normally. Belt tension needs adjustment.",
      "baseline_err": 0.0,
      "biased_err": 0.0,
      "adapted_err": 0.0
    },
    {
      "file": "speech_zh_0.wav",
      "lang": "zh",
      "reference": "锅炉给水泵检查完成，压力正常，无泄漏。",
      "baseline": "锅炉及水泵检查完成,压力正常无泄漏。",
      "biased
```
## ch12 voice loop
```json
{
  "question_file": "speech_en_1.wav",
  "transcript": "Compressor AC-220T has abnormal vibration. Recommend replacing the coupling this week.",
  "language": null,
  "intent": "attention",
  "answer": "Device AC-220T needs attention: the voice note reports abnormal vibration. Status is attention.",
  "answer_audio": "ch12-voice-loop_answer.mp3",
  "asr_seconds": 3.25,
  "tts_seconds": 4.85,
  "route": "fleet-gateway"
}
```
## Blocked items
- ch14 ControlNet: blocked_model_not_cached (missing: ['lllyasviel/sd-controlnet-canny', 'stable-diffusion-v1-5/stable-diffusion-v1-5'])
