"""Chapter 9 - image generation and editing with diffusers.

Text-to-image and image-to-image at the tier that fits a 12 GB GPU
(SD 1.5 by default; override with IMG_MODEL env var, e.g. an SDXL-Turbo repo).
Outputs are saved under assets/generated/.

Run: python ch09/image_gen.py
"""
import os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

MODEL = os.environ.get("IMG_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
OUT = ASSETS / "generated"; OUT.mkdir(exist_ok=True)

def main():
    from diffusers import AutoPipelineForText2Image, AutoPipelineForImage2Image
    t0 = time.time()
    pipe = AutoPipelineForText2Image.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
    load_s = time.time() - t0
    prompt = "industrial centrifugal pump in a clean plant room, nameplate on the side, photorealistic"
    t0 = time.time()
    img = pipe(prompt, num_inference_steps=20, guidance_scale=7.5,
               generator=torch.Generator("cuda").manual_seed(42)).images[0]
    t2i_s = time.time() - t0
    p1 = OUT / "pump_t2i.png"; img.save(p1)
    pipe_i2i = AutoPipelineForImage2Image.from_pipe(pipe)
    t0 = time.time()
    img2 = pipe_i2i("same pump at night, warning light on, photorealistic", image=img,
                    strength=0.55, num_inference_steps=20,
                    generator=torch.Generator("cuda").manual_seed(7)).images[0]
    i2i_s = time.time() - t0
    p2 = OUT / "pump_i2i.png"; img2.save(p2)
    out = {"model": MODEL, "load_s": round(load_s, 1), "t2i_s": round(t2i_s, 1),
           "i2i_s": round(i2i_s, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "outputs": [p1.name, p2.name]}
    print(out)
    save_result("ch09", "image_gen", out)
    print("ch09 done")

if __name__ == "__main__":
    main()
