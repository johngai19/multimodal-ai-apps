"""Chapter 6 - image-text retrieval with CLIP (open_clip).

Builds a small gallery from the panel images plus nameplates, each with one
caption, then measures bidirectional retrieval recall@1/3/5.

Run: python ch06/clip_retrieval.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, save_result

def main():
    import torch, open_clip
    from PIL import Image
    gt = json.loads((ASSETS / "ground_truth.json").read_text(encoding="utf-8"))
    items = [(k, v["caption"]) for k, v in gt["panels"].items()]
    for dev_id, dev in gt["devices"].items():
        items.append((f"nameplate_{dev_id}", f"nameplate of {dev['name']} model {dev['model']}"))
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    imgs, caps = [], []
    for key, cap in items:
        imgs.append(preprocess(Image.open(ASSETS / f"{key}.png").convert("RGB")))
        caps.append(cap)
    with torch.no_grad():
        img_emb = model.encode_image(torch.stack(imgs)); img_emb /= img_emb.norm(dim=-1, keepdim=True)
        txt_emb = model.encode_text(tokenizer(caps)); txt_emb /= txt_emb.norm(dim=-1, keepdim=True)
    sim = (img_emb @ txt_emb.T).cpu()
    n = len(items)
    def recall(sim_matrix, k):
        topk = sim_matrix.topk(min(k, n), dim=1).indices
        return sum(1 for i in range(n) if i in topk[i].tolist()) / n
    out = {"model": "ViT-B-32 laion2b_s34b_b79k", "gallery_size": n,
           "items": [k for k, _ in items],
           "image_to_text": {f"recall@{k}": recall(sim, k) for k in (1, 3, 5)},
           "text_to_image": {f"recall@{k}": recall(sim.T, k) for k in (1, 3, 5)}}
    print(json.dumps(out, indent=2))
    save_result("ch06", "clip_retrieval", out)
    print("ch06 done")

if __name__ == "__main__":
    main()
