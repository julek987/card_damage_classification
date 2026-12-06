"""Multilabel dataset loader for Graid COCO exports and personal LabelMe cards.

Graid: data/raw/{split} + data/processed/labels_{variant}/{split}.csv.
Own cards: <own_root>/classification/{split}.csv and <own_root>/coco/{split}/*.png.

The personal dataset was exported with prepare_own_cards_dataset.py.
Its CSV uses `image, scratch, crease, whitening, is_damaged, source, split, ...`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLITS = ("train", "valid", "test")
OWN_LABELS = ("scratch", "crease", "whitening")
DATASET_KINDS = ("graid", "own")
RESIZE_MODES = ("stretch", "pad")


def load_metadata(processed_root: Path, variant: int, dataset_kind: str = "graid",
                  own_root: Path | None = None) -> dict[str, Any]:
    if dataset_kind == "own":
        if variant != 3:
            raise ValueError("The personal dataset has exactly 3 classes. Use --variant 3")
        if own_root is None:
            raise ValueError("own_root must be provided for the personal dataset")
        report_path = Path(own_root) / "dataset_report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("classes") != list(OWN_LABELS):
                raise ValueError(f"Unexpected class names or order in {report_path}: {report.get('classes')}")
        return {"variant": 3, "labels_in_order": list(OWN_LABELS),
                "empty_policy": "include", "dataset_kind": "own"}
    if dataset_kind != "graid":
        raise ValueError(f"Unknown dataset kind: {dataset_kind!r}")
    path = Path(processed_root) / f"labels_{variant}" / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run prepare_labels.py --empty-policy include")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if str(metadata.get("variant")) != str(variant):
        raise ValueError(f"Incorrect variant in {path}")
    if metadata.get("empty_policy") != "include":
        raise ValueError(f"{path}: empty_policy must be 'include'")
    labels = metadata.get("labels_in_order")
    if not isinstance(labels, list) or len(labels) != variant or len(set(labels)) != len(labels):
        raise ValueError(f"Incorrect labels in {path}: {labels}")
    if "other" in labels:
        raise ValueError("Class 'other' must not be a target")
    metadata["dataset_kind"] = "graid"
    return metadata


def _binary_target(item: dict, labels: list[str], csv_path: Path, lineno: int) -> list[int]:
    try:
        target = [int(item[name]) for name in labels]
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"Invalid class labels at {csv_path}:{lineno}") from exc
    if any(v not in (0, 1) for v in target):
        raise ValueError(f"Non-binary class label at {csv_path}:{lineno}")
    return target


def load_rows(processed_root: Path, variant: int, split: str, labels: list[str],
              dataset_kind: str = "graid", own_root: Path | None = None) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if dataset_kind == "own":
        if own_root is None:
            raise ValueError("own_root is required for the personal dataset")
        if variant != 3 or labels != list(OWN_LABELS):
            raise ValueError("Own dataset must have the labels scratch, crease, whitening in that order")
        csv_path = Path(own_root) / "classification" / f"{split}.csv"
        required = {"image", "source", "split", "is_damaged", *labels}
    elif dataset_kind == "graid":
        csv_path = Path(processed_root) / f"labels_{variant}" / f"{split}.csv"
        required = {"image_path", "source_name", "annotation_status", *labels}
    else:
        raise ValueError(f"Unknown dataset kind: {dataset_kind!r}")
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    rows = []
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Wrong columns in {csv_path}; expected {sorted(required)}")
        for lineno, item in enumerate(reader, 2):
            target = _binary_target(item, labels, csv_path, lineno)
            if dataset_kind == "own":
                name = str(item["image"]).replace("\\", "/")
                relative = PurePosixPath(name)
                if (relative.is_absolute() or ":" in name or ".." in relative.parts
                        or len(relative.parts) != 3 or relative.parts[:2] != ("coco", split)):
                    raise ValueError(f"Unexpected personal image path at {csv_path}:{lineno}: {name!r}")
                if item["split"] != split:
                    raise ValueError(f"Split mismatch at {csv_path}:{lineno}")
                if item["is_damaged"] not in ("0", "1"):
                    raise ValueError(f"Invalid is_damaged at {csv_path}:{lineno}")
                is_damaged = int(item["is_damaged"])
                if is_damaged != int(any(target)):
                    raise ValueError(f"Inconsistent is_damaged/labels at {csv_path}:{lineno}")
                source = item["source"].strip()
                if not source:
                    raise ValueError(f"Missing source at {csv_path}:{lineno}")
                rows.append({"image_path": relative.as_posix(), "source_name": source,
                             "annotation_status": "annotated" if is_damaged else "verified_clean",
                             "target": target})
            else:
                relative = PurePosixPath(str(item["image_path"]).replace("\\", "/"))
                if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != split:
                    raise ValueError(f"Unexpected Graid image_path in {csv_path}:{lineno}: {relative}")
                if item["annotation_status"] == "unannotated" and any(target):
                    raise ValueError(f"Unannotated image has positive label at {csv_path}:{lineno}")
                rows.append({"image_path": relative.as_posix(),
                             "source_name": item["source_name"],
                             "annotation_status": item["annotation_status"],
                             "target": target})
    if not rows:
        raise ValueError(f"Empty split: {csv_path}")
    return rows


def check_split_leakage(processed_root: Path, variant: int, labels: list[str],
                        dataset_kind: str = "graid", own_root: Path | None = None) -> dict[str, int]:
    sources = {split: {row["source_name"] for row in load_rows(
        processed_root, variant, split, labels, dataset_kind, own_root)} for split in SPLITS}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = sources[a] & sources[b]
        if overlap:
            raise ValueError(f"DATA LEAKAGE {a}/{b}: {len(overlap)} matching source names, e.g. {sorted(overlap)[:3]}")
    return {split: len(sources[split]) for split in SPLITS}


class PadToSquare:
    """Picklable transform for Windows DataLoader workers."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageOps.pad(image, (self.size, self.size),
                            method=Image.Resampling.BILINEAR,
                            color=(127, 127, 127), centering=(0.5, 0.5))


def make_transform(image_size: int, resize_mode: str = "stretch"):
    if image_size < 64:
        raise ValueError("image_size must be >= 64")
    if resize_mode not in RESIZE_MODES:
        raise ValueError(f"Unknown resize mode: {resize_mode}")
    if resize_mode == "pad":
        # Preserve card proportions, adding neutral-gray borders as required.
        resize = PadToSquare(image_size)
    else:
        resize = transforms.Resize((image_size, image_size),
                                   interpolation=transforms.InterpolationMode.BILINEAR)
    return transforms.Compose([
        resize,
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CardDamageDataset(Dataset):
    def __init__(self, raw_root: Path, processed_root: Path, variant: int, split: str,
                 labels: list[str], image_size: int = 224,
                 dataset_kind: str = "graid", own_root: Path | None = None,
                 resize_mode: str = "stretch"):
        self.dataset_kind = dataset_kind
        if dataset_kind == "own" and own_root is None:
            raise ValueError("own_root is required for the personal dataset")
        self.image_root = (Path(own_root) if dataset_kind == "own" else Path(raw_root))
        self.rows = load_rows(Path(processed_root), variant, split, labels, dataset_kind, own_root)
        self.labels = labels
        self.transform = make_transform(image_size, resize_mode)
        missing = [row["image_path"] for row in self.rows
                   if not (self.image_root / row["image_path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} images under {self.image_root}; e.g. {missing[:3]}")
        self.targets = np.asarray([row["target"] for row in self.rows], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(self.image_root / row["image_path"]) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
            tensor = self.transform(image)
        return tensor, torch.from_numpy(self.targets[idx].copy())
