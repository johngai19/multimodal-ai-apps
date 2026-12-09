"""Chapter 17 (new numbering) - automatic assembly of an inspection short.

Inputs: a generated video clip (from the hosted video-generation route of
Chapter 16), a narration WAV (Kokoro output), and subtitle lines with
timings. moviepy trims the clip to the narration length, mixes the audio,
burns the subtitles and exports the finished short.

If a fresh narration WAV is passed as argv[2] it is used; otherwise the
narration asset produced by the speech chapters is reused.

Run: python ch17-short-video/assemble_short.py [clip.mp4] [narration.wav]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

SUBTITLES = [(0.0, "Compressor AC-220T - weekly inspection"),
             (3.0, "Abnormal vibration reported"),
             (6.0, "Recommendation: replace the coupling this week")]

def main():
    from moviepy import (VideoFileClip, AudioFileClip, TextClip,
                         CompositeVideoClip, CompositeAudioClip)
    clip_src = Path(sys.argv[1]) if len(sys.argv) > 1 else ASSETS / "generated" / "gateway_h3_clip.mp4"
    narration = Path(sys.argv[2]) if len(sys.argv) > 2 else ASSETS / "speech_en_1.wav"
    clip = VideoFileClip(str(clip_src))
    audio = AudioFileClip(str(narration))
    # Never stretch the audio beyond its own length: the final duration is
    # the shorter of clip and narration (an over-long audio track makes the
    # ffmpeg reader fail at the narration's end).
    dur = min(clip.duration, audio.duration)
    clip = clip.subclipped(0, dur).resized(width=854)
    layers = [clip]
    for start, text in SUBTITLES:
        if start >= dur:
            break
        end = min(start + 3.0, dur)
        layers.append(TextClip(text=text, font_size=26, color="yellow")
                      .with_start(start).with_duration(end - start)
                      .with_position(("center", "bottom")))
    final = CompositeVideoClip(layers).with_audio(
        CompositeAudioClip([audio.with_duration(dur)]))
    out = ASSETS / "generated" / "inspection_short_ch17.mp4"
    final.write_videofile(str(out), fps=24, codec="libx264",
                          audio_codec="aac", logger=None)
    res = {"clip": clip_src.name, "narration": narration.name,
           "output": out.name, "duration_s": round(dur, 2),
           "subtitles": len([s for s in SUBTITLES if s[0] < dur]),
           "size_bytes": out.stat().st_size}
    print(res)
    save_result("ch17-short-video", "assemble", res)
    print("ch17 done")

if __name__ == "__main__":
    main()
