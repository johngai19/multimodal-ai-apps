"""Chapter 11b - video processing pipeline with moviepy (the chapter's main run).

Takes the ch10 synthetic clip: trims segments, burns subtitles, adds a title
card and a crossfade, and exports a finished inspection brief video.

Run: python ch11/video_edit_moviepy.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

def main():
    from moviepy import VideoFileClip, TextClip, CompositeVideoClip, concatenate_videoclips, vfx
    src = VideoFileClip(str(ASSETS / "inspection_clip.mp4"))
    seg1 = src.subclipped(0, 3).with_effects([vfx.FadeIn(0.4)])
    seg2 = src.subclipped(3, 6).with_effects([vfx.CrossFadeIn(0.5)])
    seg3 = src.subclipped(6, 9)
    subs = [(0, "Panel overview"), (3, "Pump station"), (6, "Boiler room - warning")]
    clips = []
    for seg, (t, txt) in zip([seg1, seg2, seg3], subs):
        label = (TextClip(text=txt, font_size=28, color="yellow")
                 .with_duration(seg.duration).with_position(("center", "bottom")))
        clips.append(CompositeVideoClip([seg, label]))
    title = (TextClip(text="Weekly Inspection Brief", font_size=44, color="white",
                      size=(900, 480)).with_duration(1.5))
    final = concatenate_videoclips([title, *clips], method="compose", padding=-0.3)
    out_path = ASSETS / "generated" / "inspection_brief.mp4"; out_path.parent.mkdir(exist_ok=True)
    final.write_videofile(str(out_path), fps=10, codec="libx264", audio=False, logger=None)
    res = {"input": "inspection_clip.mp4", "output": out_path.name,
           "duration_s": round(final.duration, 2), "segments": 3, "subtitles": 3,
           "title_card_s": 1.5}
    print(res); save_result("ch11", "moviepy", res)
    print("ch11b done")

if __name__ == "__main__":
    main()
