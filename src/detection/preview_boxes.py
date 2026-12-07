"""Draw COCO bounding boxes on random exported detection images (quality check).

    python src/detection/preview_boxes.py --variant 3 --split train --count 12
    python src/detection/preview_boxes.py --variant 5 --split valid --count 12

Does not modify original images. Output: results/detection/previews/*.jpg
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from detection_common import PROJECT_ROOT, detection_dir, label_names, read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=int, choices=(3, 5), default=3)
    p.add_argument("--dataset", choices=("graid", "own"), default="graid")
    p.add_argument("--own-root", type=Path, default=PROJECT_ROOT / "data/processed/wlasne_karty_v1")
    p.add_argument("--split", choices=("train", "valid", "test"), default="train")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/detection")
    p.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results/detection/previews")
    args = p.parse_args()
    root = detection_dir(args.variant, args.data_root, args.dataset, args.own_root)
    annotation_file = (root / "annotations" / f"instances_{args.split}.json")
    if args.dataset == "own":
        annotation_file = root / args.split / "_annotations.coco.json"
    data = read_json(annotation_file)
    classes = {int(c["id"]): c["name"] for c in data["categories"]}
    if list(classes.values()) != label_names(args.dataset, args.variant):
        raise ValueError("Class names inconsistent with dataset")
    by_id = defaultdict(list)
    for ann in data["annotations"]:
        by_id[ann["image_id"]].append(ann)
    images = list(data["images"])
    rng = random.Random(args.seed)
    chosen = rng.sample(images, min(args.count, len(images)))
    folder = args.output_root.resolve() / args.dataset / f"variant_{args.variant}" / args.split
    folder.mkdir(parents=True, exist_ok=True)
    for i, info in enumerate(chosen, 1):
        path = (root / args.split / info["file_name"] if args.dataset == "own"
                else root / "images" / args.split / info["file_name"])
        with Image.open(path) as img:
            img = img.convert("RGB")
            canvas = ImageDraw.Draw(img)
            for ann in by_id[info["id"]]:
                x, y, w, h = ann["bbox"]
                name = classes[ann["category_id"]]
                canvas.rectangle((x, y, x + w, y + h), outline="red", width=2)
                canvas.text((x, max(0, y - 14)), name, fill="red")
            outfile = folder / f"{i:02d}_{Path(info['file_name']).name}"
            if outfile.suffix.lower() in (".jpg", ".jpeg"):
                img.save(outfile, quality=95)
            else:
                img.save(outfile)
    print(f"Zapisano {len(chosen)} obrazów z bounding boxami do: {folder}")


if __name__ == "__main__":
    main()
