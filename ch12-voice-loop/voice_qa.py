"""Chapter 12 (new numbering) - voice Q&A loop: ASR -> understanding -> TTS.

One full interaction:
  1. a spoken inspection question (WAV) is transcribed by the gateway STT
     (model `whisper`) with the domain prompt from Chapter 10;
  2. a small understanding stage maps the transcript to an intent and
     composes the answer from the latest inspection record (JSON);
  3. the gateway TTS (model `tts-hd`) synthesises the answer; the reply
     audio and a transcript of the whole exchange are saved.

Re-routed by the 2026-12-07 09:03 emergency order: the local faster-whisper
and Kokoro caches were cleared, so both speech stages run through the fleet
gateway. No local model is loaded and nothing is downloaded.

Run: LITELLM_BASE=... LITELLM_TOKEN=... python ch12-voice-loop/voice_qa.py [question.wav]
Default question: assets/speech_en_1.wav (the abnormal-vibration report).
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, RESULTS, save_result
from common.api_routes import gateway_stt, gateway_tts, ApiRouteError

def understand(transcript, record):
    """Intent rules over the transcript; answer composed from the record."""
    t = transcript.lower()
    device = record["device"]
    if any(w in t for w in ("vibration", "abnormal", "异响")):
        return ("attention",
                f"Device {device.get('model')} needs attention: the voice note "
                f"reports abnormal vibration. Status is {record['status']}.")
    if any(w in t for w in ("status", "condition", "状态")):
        return ("status", f"Device {device.get('model')}, serial {device.get('serial')}, "
                          f"is marked {record['status']}.")
    return ("summary", f"Latest record: {device.get('model')} "
                       f"({device.get('voltage')}, {device.get('power')}), "
                       f"status {record['status']}. Note: {record['voice_conclusion']}")

def main():
    question = Path(sys.argv[1]) if len(sys.argv) > 1 else ASSETS / "speech_en_1.wav"
    record = json.loads((RESULTS / "ch16-record.json").read_text(encoding="utf-8"))
    try:
        t0 = time.time()
        transcript, lang = gateway_stt(
            str(question), prompt="CPX-4500 AC-220T CTF-880 bearing coupling vibration")
        t_asr = time.time() - t0
        intent, answer = understand(transcript, record)
        t1 = time.time()
        out_audio = RESULTS / "ch12-voice-loop_answer.mp3"
        gateway_tts(answer, out_audio)
        t_tts = time.time() - t1
    except ApiRouteError as e:
        print(f"BLOCKED: gateway speech route failed: {e}")
        save_result("ch12-voice-loop", "voice_qa",
                    {"status": "blocked_gateway_failed", "error": str(e)[:200]})
        return 2
    result = {"question_file": question.name, "transcript": transcript,
              "language": lang, "intent": intent, "answer": answer,
              "answer_audio": out_audio.name, "asr_seconds": round(t_asr, 2),
              "tts_seconds": round(t_tts, 2), "route": "fleet-gateway"}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    save_result("ch12-voice-loop", "voice_qa", result)
    print("ch12-voice-loop done")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
