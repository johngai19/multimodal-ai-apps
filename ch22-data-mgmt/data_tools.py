"""Chapter 22 (new numbering) - multimodal dataset management, local only.

Four operations over the book's asset set:
  1. content-hash inventory (sha256) with duplicate detection;
  2. annotation conversion COCO -> YOLO and YOLO -> COCO (round-trip
     checked: boxes must survive within rounding tolerance);
  3. a dataset manifest (JSON) listing every asset with its annotations;
  4. a version snapshot: the manifest is content-addressed, and a
     snapshots/ entry records manifest hash + file count + timestamp.

Annotations come from assets/ground_truth.json (panel objects with pixel
boxes on 900x600 images, treated as COCO-style boxes [x, y, w, h] after
conversion from the stored [x1, y1, x2, y2]).

Run: python ch22-data-mgmt/data_tools.py
"""
import hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ASSETS, RESULTS

OUT = RESULTS / "ch22-dataset"

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def inventory(asset_dir):
    rows, by_hash = [], {}
    for p in sorted(asset_dir.iterdir()):
        if p.is_file():
            digest = sha256_of(p)
            rows.append({"file": p.name, "bytes": p.stat().st_size, "sha256": digest})
            by_hash.setdefault(digest, []).append(p.name)
    dups = {h: names for h, names in by_hash.items() if len(names) > 1}
    return rows, dups

def to_coco(gt):
    images, annotations, cats = [], [], {}
    ann_id = 1
    from PIL import Image
    for img_id, (name, panel) in enumerate(sorted(gt["panels"].items()), start=1):
        with Image.open(ASSETS / f"{name}.png") as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": f"{name}.png",
                       "width": w, "height": h})
        for obj in panel["objects"]:
            label = obj["label"]
            if label not in cats:
                cats[label] = len(cats) + 1
            x1, y1, x2, y2 = obj["box"]
            annotations.append({"id": ann_id, "image_id": img_id,
                                  "category_id": cats[label],
                                  "bbox": [x1, y1, x2 - x1, y2 - y1],
                                  "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            ann_id += 1
    return {"images": images, "annotations": annotations,
            "categories": [{"id": v, "name": k} for k, v in sorted(cats.items(), key=lambda kv: kv[1])]}

def coco_to_yolo(coco):
    """Returns {file_name: [ 'cls cx cy w h', ... ]} with normalised coords."""
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    cat_idx = {c["name"]: i for i, c in enumerate(sorted(coco["categories"], key=lambda c: c["id"]))}
    imgs = {im["id"]: im for im in coco["images"]}
    out = {}
    for ann in coco["annotations"]:
        im = imgs[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        line = (f"{cat_idx[cat_name[ann['category_id']]]} "
                f"{(x + w / 2) / im['width']:.6f} {(y + h / 2) / im['height']:.6f} "
                f"{w / im['width']:.6f} {h / im['height']:.6f}")
        out.setdefault(im["file_name"], []).append(line)
    return out

def yolo_to_coco(yolo, coco_template):
    """Inverse of coco_to_yolo, reusing the template's images/categories."""
    imgs = {im["file_name"]: im for im in coco_template["images"]}
    cats = sorted(coco_template["categories"], key=lambda c: c["id"])
    annotations, ann_id = [], 1
    for fname, lines in sorted(yolo.items()):
        im = imgs[fname]
        for line in lines:
            cls, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx), float(cy), float(w), float(h)
            x = (cx - w / 2) * im["width"]; y = (cy - h / 2) * im["height"]
            annotations.append({"id": ann_id, "image_id": im["id"],
                                "category_id": cats[int(cls)]["id"],
                                "bbox": [round(x), round(y),
                                         round(w * im["width"]), round(h * im["height"])],
                                "area": round(w * im["width"]) * round(h * im["height"]),
                                "iscrowd": 0})
            ann_id += 1
    return {"images": coco_template["images"], "annotations": annotations,
            "categories": coco_template["categories"]}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, dups = inventory(ASSETS)
    print(f"inventory: {len(rows)} files, duplicate groups: {len(dups)}")
    gt = json.loads((ASSETS / "ground_truth.json").read_text(encoding="utf-8"))
    coco = to_coco(gt)
    (OUT / "annotations_coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    yolo = coco_to_yolo(coco)
    for fname, lines in yolo.items():
        (OUT / f"yolo_{Path(fname).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    back = yolo_to_coco(yolo, coco)
    orig = sorted((a["image_id"], a["category_id"], a["bbox"]) for a in coco["annotations"])
    rt = sorted((a["image_id"], a["category_id"], a["bbox"]) for a in back["annotations"])
    max_dev = max(abs(o[2][i] - r[2][i]) for o, r in zip(orig, rt) for i in range(4))
    print(f"conversion: {len(coco['annotations'])} boxes, round-trip max deviation {max_dev}px")
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "assets": rows, "duplicates": dups,
                "annotations": {"coco_boxes": len(coco["annotations"]),
                                "categories": [c["name"] for c in coco["categories"]],
                                "roundtrip_max_deviation_px": max_dev}}
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest["manifest_sha256"] = manifest_hash
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    snap_dir = OUT / "snapshots"; snap_dir.mkdir(exist_ok=True)
    snap = {"version": f"v{time.strftime('%Y%m%d-%H%M%S')}", "manifest_sha256": manifest_hash,
            "files": len(rows), "annotation_boxes": len(coco["annotations"])}
    (snap_dir / f"{snap['version']}.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print("snapshot:", snap)
    from common import save_result
    save_result("ch22-data-mgmt", "data_tools",
                {"files": len(rows), "duplicate_groups": len(dups),
                 "coco_boxes": len(coco["annotations"]),
                 "roundtrip_max_deviation_px": max_dev, "snapshot": snap})
    print("ch22 done")

if __name__ == "__main__":
    main()
