"""API routes for the supplementary round (no local model loading).

After the local model caches were cleared, every model call in this book
goes through a hosted API instead of a local load:

  * vision-language: OpenRouter chat completions
      (model id from VLM_API_MODEL, default qwen/qwen3-vl-30b-a3b-instruct;
       key from OPENROUTER_API_KEY only, never from a file)
  * speech-to-text / text-to-speech: the fleet gateway
      (base from LITELLM_BASE, token from LITELLM_TOKEN;
       models whisper and tts-hd)

No function here ever downloads a model. A missing key raises
ApiRouteError instead of falling back to a local load.
"""
import base64, json, os
from pathlib import Path

import requests

VLM_API_MODEL = os.environ.get("VLM_API_MODEL", "qwen/qwen3-vl-30b-a3b-instruct")
OPENROUTER_API = "https://openrouter.ai/api/v1/chat/completions"

class ApiRouteError(RuntimeError):
    pass

def _openrouter_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ApiRouteError("OPENROUTER_API_KEY is not set")
    return key

def ask_vlm_api(image_path, prompt, max_tokens=512, timeout=180):
    """One image question via OpenRouter; returns the model's text reply."""
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    try:
        r = requests.post(OPENROUTER_API, timeout=timeout, headers={
            "Authorization": f"Bearer {_openrouter_key()}",
            "Content-Type": "application/json"}, json={
            "model": VLM_API_MODEL,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt}]}],
            "max_tokens": max_tokens, "temperature": 0})
        r.raise_for_status()
    except requests.RequestException as e:
        raise ApiRouteError(f"VLM API call failed: {e}") from e
    try:
        return r.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError) as e:
        raise ApiRouteError(f"unexpected VLM API response: {r.text[:300]}") from e

def _gateway():
    base = os.environ.get("LITELLM_BASE", "").rstrip("/")
    token = os.environ.get("LITELLM_TOKEN")
    if not base or not token:
        raise ApiRouteError("LITELLM_BASE / LITELLM_TOKEN is not set")
    return base, token

def gateway_stt(audio_path, language=None, prompt=None, timeout=180):
    """Speech-to-text via the gateway (model `whisper`). Returns (text, language)."""
    base, token = _gateway()
    data = {"model": "whisper"}
    if language:
        data["language"] = language
    if prompt:
        data["prompt"] = prompt
    try:
        with open(audio_path, "rb") as fh:
            files = {"file": (Path(audio_path).name, fh, "audio/wav")}
            r = requests.post(f"{base}/v1/audio/transcriptions", timeout=timeout,
                              headers={"Authorization": f"Bearer {token}"},
                              files=files, data=data)
        r.raise_for_status()
    except requests.RequestException as e:
        raise ApiRouteError(f"gateway STT call failed: {e}") from e
    body = r.json()
    return body.get("text", "").strip(), body.get("language")

def gateway_tts(text, out_path, voice="alloy", timeout=180):
    """Text-to-speech via the gateway (model `tts-hd`). Saves audio, returns path."""
    base, token = _gateway()
    try:
        r = requests.post(f"{base}/v1/audio/speech", timeout=timeout,
                          headers={"Authorization": f"Bearer {token}"},
                          json={"model": "tts-hd", "input": text, "voice": voice})
        r.raise_for_status()
    except requests.RequestException as e:
        raise ApiRouteError(f"gateway TTS call failed: {e}") from e
    Path(out_path).write_bytes(r.content)
    return str(out_path)
