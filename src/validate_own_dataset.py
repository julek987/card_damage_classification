"""Validate personal classification CSVs and image paths without training.

Usage from project root:
 python src/classification/validate_own_dataset.py --own-root data/processed/wlasne_karty_v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dataset import OWN_LABELS, check_split_leakage, load_metadata, load_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own-root", type=Path, default=Path("data/processed/wlasne_karty_v1"))
    args = parser.parse_args()
    root = args.own_root
    metadata = load_metadata(Path("."), 3, "own", root)
    labels = metadata["labels_in_order"]
    assert tuple(labels) == OWN_LABELS
    split_sizes = check_split_leakage(Path("."), 3, labels, "own", root)
    print(f"Dataset: {root.resolve()}")
    print(f"Labels: {', '.join(labels)}")
    print("No duplicated source filenames across train/valid/test")
    for split in ("train", "valid", "test"):
        rows = load_rows(Path("."), 3, split, labels, "own", root)
        missing = [row["image_path"] for row in rows
                   if not (root / row["image_path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"{split}: {len(missing)} images missing: {missing[:5]}")
        n_clean = sum(not any(row["target"]) for row in rows)
        per_class = {label: sum(row["target"][i] for row in rows)
                     for i, label in enumerate(labels)}
        print(f"{split:5s} | images={len(rows):5d} | healthy={n_clean:5d} | "
              f"unique_sources={split_sizes[split]:5d} | positives={per_class}")
    print("Dataset CSV and image paths validated successfully.")


if __name__ == "__main__":
    main()
