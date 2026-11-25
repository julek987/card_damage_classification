"""Create multilabel classification CSVs from COCO segmentation annotations.

Output: data/processed/labels_3/ and data/processed/labels_5/.
The 'other' class is removed from BOTH tasks. Any source image annotated
with 'other' (including when mixed with other defects) is excluded entirely.

Existing train/valid/test splits are preserved. Source COCO and images are
NEVER modified. Images with no annotations are excluded by default.

Run from project's root:
    python src/prepare_labels.py
    python src/prepare_labels.py --empty-policy include  # ONLY after checking negatives
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")
BACKGROUND = "trading-cards-Gv5t"

LABEL_MAPS = {
    "3": {
        "big scratch": "scratch", "small scratch": "scratch",
        "tiny scratch": "scratch", "big crease": "crease_tear",
        "small crease": "crease_tear", "big tear": "crease_tear",
        "small tear": "crease_tear", "corner wear": "wear",
        "edge wear": "wear",
    },
    "5": {
        "big crease": "crease", "small crease": "crease",
        "big scratch": "scratch", "small scratch": "scratch",
        "tiny scratch": "scratch", "big tear": "tear",
        "small tear": "tear", "corner wear": "corner_wear",
        "edge wear": "edge_wear",
    },
}
LABELS = {
    "3": ["scratch", "crease_tear", "wear"],
    "5": ["crease", "scratch", "tear", "corner_wear", "edge_wear"],
}
KNOWN_CLASSES = set(LABEL_MAPS["5"]) | {"other"}


def source_name(image):
    original = (image.get("extra") or {}).get("name")
    if original:
        return str(original)
    return re.sub(
        r"_(?:jpg|jpeg|png)\.rf\.[a-f0-9]+(?=\.[^.]+$)",
        "", image["file_name"], flags=re.IGNORECASE,
    )


def read_split(root, split):
    path = root / split / "_annotations.coco.json"
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono: {path}")
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    names = {c["id"]: c["name"] for c in data["categories"]}
    images = data["images"]
    image_ids = {i["id"] for i in images}
    if len(image_ids) != len(images):
        raise ValueError(f"{split}: powtarzające się image.id")
    annotations = defaultdict(set)
    for ann in data["annotations"]:
        if ann["image_id"] not in image_ids:
            raise ValueError(f"{split}: annotation wskazuje nieistniejący image_id")
        name = names.get(ann["category_id"])
        if name is None:
            raise ValueError(f"{split}: nieznane category_id={ann['category_id']}")
        if name == BACKGROUND:
            continue
        if name not in KNOWN_CLASSES:
            raise ValueError(f"{split}: nieobsługiwana klasa '{name}'")
        annotations[ann["image_id"]].add(name)
    return images, annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--empty-policy", choices=("exclude", "include"),
                        default="exclude", help="Co zrobić z obrazami bez anotacji")
    parser.add_argument("--allow-split-overlap", action="store_true",
                        help="Obejdź blokadę przy wspólnych źródłach w różnych splitach")
    parser.add_argument("--allow-missing-images", action="store_true",
                        help="Pozwól eksportować CSV, mimo braku plików obrazów")
    args = parser.parse_args()

    loaded = {}
    source_splits = defaultdict(set)
    sources_with_other = set()
    for split in SPLITS:
        images, annotations = read_split(args.data_root, split)
        loaded[split] = (images, annotations)
        for image in images:
            src = source_name(image)
            source_splits[src].add(split)
            if "other" in annotations[image["id"]]:
                sources_with_other.add(src)

    overlap = [name for name, splits in source_splits.items() if len(splits) > 1]
    if overlap and not args.allow_split_overlap:
        raise RuntimeError(
            f"Wykryto {len(overlap)} wspólnych nazw źródłowych między splitami "
            f"(np. {overlap[:3]}). Najpierw napraw podział lub świadomie "
            "uruchom --allow-split-overlap (niezalecane do ewaluacji)."
        )

    missing = [
        f"{split}/{image['file_name']}"
        for split, (images, _) in loaded.items()
        for image in images
        if not (args.data_root / split / image["file_name"]).is_file()
    ]
    if missing and not args.allow_missing_images:
        raise FileNotFoundError(
            f"Brakuje {len(missing)} obrazów, np. {missing[:3]}. "
            "Sprawdź --data-root lub użyj --allow-missing-images."
        )

    for variant in ("3", "5"):
        label_names = LABELS[variant]
        mapping = LABEL_MAPS[variant]
        target_dir = args.output_dir / f"labels_{variant}"
        target_dir.mkdir(parents=True, exist_ok=True)
        reports = {}

        for split, (images, annotations) in loaded.items():
            rows = []
            discarded = Counter()
            positives = Counter()
            for image in images:
                original_classes = annotations[image["id"]]
                # Skip ALL copies of any original source marked 'other'.
                # This avoids keeping an apparently clean augmented copy.
                if source_name(image) in sources_with_other:
                    discarded["source_contains_other"] += 1
                    continue
                if not original_classes and args.empty_policy == "exclude":
                    discarded["no_annotations"] += 1
                    continue

                classes = {mapping[name] for name in original_classes}
                row = {
                    "image_path": f"{split}/{image['file_name']}",
                    "source_name": source_name(image),
                    "annotation_status": "annotated" if original_classes else "unannotated",
                }
                row.update({label: int(label in classes) for label in label_names})
                rows.append(row)
                positives.update(classes)

            file_path = target_dir / f"{split}.csv"
            with file_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["image_path", "source_name", "annotation_status", *label_names],
                )
                writer.writeheader()
                writer.writerows(rows)
            reports[split] = {
                "total_images": len(images),
                "exported": len(rows),
                "excluded": dict(discarded),
                "images_with_label": dict(sorted(positives.items())),
                "all_zero_labels": sum(
                    not any(row[label] for label in label_names) for row in rows
                ),
            }
            print(f"labels_{variant}/{split}.csv: {len(rows)} obrazów, "
                  f"pominięto {sum(discarded.values())}; "
                  f"zerowe etykiety: {reports[split]['all_zero_labels']}")

        metadata = {
            "variant": variant,
            "labels_in_order": label_names,
            "source_to_target": mapping,
            "empty_policy": args.empty_policy,
            "other_policy": "exclude_entire_source_if_any_variant_contains_other",
            "splits": reports,
            "warnings": [
                "No annotations does not necessarily mean undamaged.",
                "Source-name matching is heuristic, not image-level deduplication.",
            ],
        }
        (target_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    legacy_dir = args.output_dir / "labels_6"
    if legacy_dir.exists():
        print(f"\nUWAGA: wykryto starszy folder {legacy_dir}; zawiera nieaktualny wariant z 'other'.")
        print("Nie używaj go do treningu. Możesz go usunąć po upewnieniu się, że nie jest potrzebny.")
    print("\nGotowe. Pliki wejściowe JSON i obrazy pozostały bez zmian.")
    if args.empty_policy == "exclude":
        print("Pominięto obrazy bez anotacji. Dodaj je dopiero po weryfikacji negatywów.")


if __name__ == "__main__":
    main()
