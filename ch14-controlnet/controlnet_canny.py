"""Chapter 14 (new numbering) - ControlNet with Canny edge conditioning.

Pipeline: source image -> OpenCV Canny edge map -> Stable Diffusion +
ControlNet (canny) generates a new image that follows the source layout.

Requirements beyond the base environment: a ControlNet canny checkpoint
and its base diffusion model in the local cache. Neither is cached and the
fleet gateway offers no ControlNet route, so this script produces the edge
map and exits with code 2 (listing what is missing) instead of downloading
anything; the generation step is recorded as pending Aria approval.

Run: python ch14-controlnet/controlnet_canny.py [image] [--edges-only]
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, RESULTS, save_result

CONTROLNET_ID = "lllyasviel/sd-controlnet-canny"
BASE_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

def cached(repo_id):
    from huggingface_hub import scan_cache_dir
    return any(r.repo_id == repo_id for r in scan_cache_dir().repos)

def canny_map(image_path, low=100, high=200):
    import cv2
    import numpy as np
    from PIL import Image
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    edges = cv2.Canny(img, low, high)
    return Image.fromarray(np.stack([edges] * 3, axis=-1))

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src = Path(args[0]) if args else ASSETS / "panel_1.png"
    edge = canny_map(src)
    edge_path = RESULTS / "ch14-canny_edges.png"
    edge.save(edge_path)
    print("edge map saved:", edge_path)
    missing = [m for m in (CONTROLNET_ID, BASE_ID) if not cached(m)]
    if "--edges-only" in sys.argv or missing:
        print(f"BLOCKED: models not in local cache: {missing}; "
              "generation skipped, no download attempted.")
        save_result("ch14-controlnet", "controlnet",
                    {"status": "blocked_model_not_cached", "missing": missing,
                     "edge_map": edge_path.name, "source": src.name})
        return 2
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
    t0 = time.time()
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_ID, controlnet=controlnet, torch_dtype=torch.float16).to("cuda")
    out = pipe("industrial control panel, gauges and valves, technical photo",
               image=edge, num_inference_steps=20).images[0]
    out_path = RESULTS / "ch14-controlnet_out.png"
    out.save(out_path)
    save_result("ch14-controlnet", "controlnet",
                {"status": "ok", "output": out_path.name, "edge_map": edge_path.name,
                 "seconds": round(time.time() - t0, 1)})
    print("ch14-controlnet done")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
