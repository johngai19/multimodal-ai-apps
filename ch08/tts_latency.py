"""Chapter 8 - TTS streaming latency breakdown with Kokoro.

Kokoro's pipeline is a generator: audio arrives chunk by chunk. This script
measures the latency composition of one broadcast line - time to first chunk,
per-chunk gaps, total synthesis time vs audio duration (RTF). Only the method
and the numbers are kept; what they mean for product design is the book's job.

Run: python ch08/tts_latency.py
"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import save_result

TEXT = ("Inspection broadcast. Pump CPX-4500 is normal. "
        "Compressor AC-220T needs coupling replacement this week. "
        "Cooling tower fan CTF-880 belt tension needs adjustment.")

def main():
    from kokoro import KPipeline
    t_load0 = time.time()
    pipe = KPipeline(lang_code="a")
    load_s = time.time() - t_load0
    # Feed the broadcast sentence by sentence: each yield of the generator is
    # one synthesis chunk, which is how a streaming player would receive it.
    sentences = [s.strip() for s in TEXT.split(". ") if s.strip()]
    t0 = time.time()
    chunks = []
    for sent in sentences:
        for _, _, audio in pipe(sent, voice="af_heart"):
            chunks.append({"t_offset_s": round(time.time() - t0, 3),
                           "samples": int(len(audio)), "audio_s": round(len(audio) / 24000, 3)})
    total_s = time.time() - t0
    audio_total = sum(c["audio_s"] for c in chunks)
    out = {"engine": "kokoro-82M", "voice": "af_heart", "model_load_s": round(load_s, 2),
           "text_chars": len(TEXT), "chunks": chunks, "num_chunks": len(chunks),
           "time_to_first_chunk_s": chunks[0]["t_offset_s"] if chunks else None,
           "total_synth_s": round(total_s, 3), "audio_duration_s": round(audio_total, 2),
           "rtf": round(total_s / audio_total, 3) if audio_total else None}
    print(out)
    save_result("ch08", "tts_latency", out)
    print("ch08 done")

if __name__ == "__main__":
    main()
