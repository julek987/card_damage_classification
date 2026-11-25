"""Read multilabel CSVs produced by prepare_labels.py without modifying COCO.

Each row is a full card image. A valid all-zero vector is a negative example.
The class order is taken from labels_3/metadata.json or labels_5/metadata.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLITS = ("train", "valid", "test")


def load_metadata(processed_root: Path, variant: int) -> dict[str, Any]:
    path = Path(processed_root) / f"labels_{variant}" / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run prepare_labels.py --empty-policy include")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if str(metadata.get("variant")) != str(variant):
        raise ValueError(f"Incorrect variant in {path}")
    if metadata.get("empty_policy") != "include":
        raise ValueError(
            f"{path}: empty_policy must be 'include'. "
            "Run python src/prepare_labels.py --empty-policy include"
        )
    labels = metadata.get("labels_in_order")
    if not isinstance(labels, list) or len(labels) != variant or len(set(labels)) != len(labels):
        raise ValueError(f"Incorrect labels in {path}: {labels}")
    if "other" in labels:
        raise ValueError("Class 'other' must not be a target")
    return metadata


def load_rows(processed_root: Path, variant: int, split: str, labels: list[str]) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    csv_path = Path(processed_root) / f"labels_{variant}" / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "source_name", "annotation_status", *labels}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Wrong CSV columns in {csv_path}; expected {sorted(required)}")
        for lineno, item in enumerate(reader, start=2):
            try:
                target = [int(item[label]) for label in labels]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid labels in {csv_path}:{lineno}") from exc
            if any(x not in (0, 1) for x in target):
                raise ValueError(f"Non-binary label in {csv_path}:{lineno}")
            if item["annotation_status"] == "unannotated" and any(target):
                raise ValueError(f"Unannotated image with positive label in {csv_path}:{lineno}")
            relative = Path(item["image_path"])
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != split:
                raise ValueError(f"Unexpected image_path in {csv_path}:{lineno}: {relative}")
            rows.append({
                "image_path": relative.as_posix(),
                "source_name": item["source_name"],
                "annotation_status": item["annotation_status"],
                "target": target,
            })
    if not rows:
        raise ValueError(f"Empty split: {csv_path}")
    return rows


def check_split_leakage(processed_root: Path, variant: int, labels: list[str]) -> dict[str, int]:
    """Reject shared Roboflow source names across train/valid/test."""
    source_by_split = {
        split: {row["source_name"] for row in load_rows(processed_root, variant, split, labels)}
        for split in SPLITS
    }
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = source_by_split[a] & source_by_split[b]
        if overlap:
            raise ValueError(f"DATA LEAKAGE {a}/{b}: {len(overlap)} matching source names, e.g. {sorted(overlap)[:3]}")
    return {split: len(source_by_split[split]) for split in SPLITS}


def make_transform(image_size: int):
    if image_size < 64:
        raise ValueError("image_size must be >= 64")
    # Roboflow already included train augmentations; do not add mirror-text artefacts.
    # Keep preprocessing identical across all three architectures and all splits.
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CardDamageDataset(Dataset):
    def __init__(self, raw_root: Path, processed_root: Path, variant: int, split: str,
                 labels: list[str], image_size: int = 224):
        self.raw_root = Path(raw_root)
        self.rows = load_rows(Path(processed_root), variant, split, labels)
        self.labels = labels
        self.transform = make_transform(image_size)
        missing = [r["image_path"] for r in self.rows if not (self.raw_root / r["image_path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} images in {self.raw_root}; e.g. {missing[:3]}")
        self.targets = np.asarray([r["target"] for r in self.rows], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        path = self.raw_root / row["image_path"]
        with Image.open(path) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")
            tensor = self.transform(image)
        return tensor, torch.from_numpy(self.targets[idx].copy())
