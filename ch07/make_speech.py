"""Chapter 7 (asset step) - synthesise inspection speech with Kokoro TTS.

Produces the EN/ZH wav files that ch07 ASR transcribes and ch08 measures.
Kokoro lang codes: 'a' American English, 'z' Mandarin (misaki zh phonemiser).

Run: python ch07/make_speech.py
"""
import sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, INSPECTION_LINES_EN, INSPECTION_LINES_ZH, save_result

SR = 24000

def synth(pipeline, text):
    chunks = [audio for _, _, audio in pipeline(text, voice=VOICE)]
    return np.concatenate(chunks) if chunks else np.zeros(SR, dtype=np.float32)

VOICE = "af_heart"

def main():
    from kokoro import KPipeline
    meta = []
    en = KPipeline(lang_code="a")
    for i, line in enumerate(INSPECTION_LINES_EN):
        audio = synth(en, line)
        p = ASSETS / f"speech_en_{i}.wav"
        sf.write(p, audio, SR)
        meta.append({"file": p.name, "lang": "en", "text": line, "seconds": round(len(audio) / SR, 2)})
        print(p.name, meta[-1]["seconds"], "s")
    try:
        zh = KPipeline(lang_code="z")
        globals()["VOICE"] = "zf_xiaoxiao"
        for i, line in enumerate(INSPECTION_LINES_ZH):
            audio = synth(zh, line)
            p = ASSETS / f"speech_zh_{i}.wav"
            sf.write(p, audio, SR)
            meta.append({"file": p.name, "lang": "zh", "text": line, "seconds": round(len(audio) / SR, 2)})
            print(p.name, meta[-1]["seconds"], "s")
    except Exception as e:
        print("ZH synthesis failed:", repr(e))
    save_result("ch07", "speech_assets", {"engine": "kokoro", "sample_rate": SR, "files": meta})

if __name__ == "__main__":
    main()
