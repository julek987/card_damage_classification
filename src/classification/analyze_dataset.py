"""Audit a Roboflow COCO dataset split into train/valid/test.

Usage:
    python src/analyze_dataset.py --data-root data/raw

Requires only Python's standard library. Never modifies the source dataset.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")
BACKGROUND = {"trading-cards-Gv5t"}


def source_name(image):
    """Best available *heuristic* for grouping augmented copies of an image."""
    original = (image.get("extra") or {}).get("name")
    if original:
        return str(original)
    filename = image["file_name"]
    return re.sub(r"_(?:jpg|jpeg|png)\.rf\.[a-f0-9]+(?=\.[^.]+$)",
                  "", filename, flags=re.IGNORECASE)


def load_coco(path):
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono: {path}")
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    for field in ("images", "annotations", "categories"):
        if not isinstance(data.get(field), list):
            raise ValueError(f"{path}: brak tablicy '{field}'")
    return data


def analyze_split(split, root):
    folder = root / split
    data = load_coco(folder / "_annotations.coco.json")
    images = data["images"]
    annotations = data["annotations"]
    ids_to_name = {category["id"]: category["name"] for category in data["categories"]}
    image_ids = {image["id"] for image in images}

    if len(image_ids) != len(images):
        raise ValueError(f"{split}: powtarzające się image.id")
    ann_ids = [ann["id"] for ann in annotations]
    if len(set(ann_ids)) != len(ann_ids):
        raise ValueError(f"{split}: powtarzające się annotation.id")

    image_classes = defaultdict(set)
    annotation_counts = Counter()
    orphan_annotations = 0
    unknown_categories = set()
    for ann in annotations:
        if ann["image_id"] not in image_ids:
            orphan_annotations += 1
            continue
        name = ids_to_name.get(ann["category_id"])
        if name is None:
            unknown_categories.add(ann["category_id"])
            continue
        if name not in BACKGROUND:
            image_classes[ann["image_id"]].add(name)
            annotation_counts[name] += 1

    per_image_counts = Counter(
        name for classes in image_classes.values() for name in classes
    )
    negatives = sum(not image_classes[img["id"]] for img in images)
    multi = sum(len(image_classes[img["id"]]) > 1 for img in images)
    only_other = sum(image_classes[img["id"]] == {"other"} for img in images)
    other_mixed = sum(
        "other" in image_classes[img["id"]]
        and len(image_classes[img["id"]]) > 1
        for img in images
    )

    sources = defaultdict(list)
    for image in images:
        sources[source_name(image)].append(image["file_name"])
    missing_files = [
        image["file_name"] for image in images
        if not (folder / image["file_name"]).is_file()
    ]

    report = {
        "images": len(images),
        "annotations": len(annotations),
        "unique_source_names": len(sources),
        "images_without_damage_annotations": negatives,
        "images_with_multiple_damage_classes": multi,
        "images_with_only_other": only_other,
        "images_with_other_and_another_class": other_mixed,
        "annotations_per_class": dict(sorted(annotation_counts.items())),
        "images_per_class": dict(sorted(per_image_counts.items())),
        "missing_image_count": len(missing_files),
        "missing_image_examples": missing_files[:10],
        "orphan_annotations": orphan_annotations,
        "unknown_category_ids": sorted(unknown_categories),
    }
    return report, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/dataset_analysis"))
    args = parser.parse_args()
    root = args.data_root

    reports = {}
    all_sources = defaultdict(lambda: defaultdict(list))
    for split in SPLITS:
        report, sources = analyze_split(split, root)
        reports[split] = report
        for source, filenames in sources.items():
            all_sources[source][split].extend(filenames)
        print(f"\n--- {split.upper()} ---")
        print(f"Obrazy: {report['images']} | Anotacje: {report['annotations']}")
        print(f"Zdjęcia źródłowe (wg nazw): {report['unique_source_names']}")
        print(f"Bez oznaczonych uszkodzeń: {report['images_without_damage_annotations']}")
        print(f"Z wieloma klasami uszkodzeń: {report['images_with_multiple_damage_classes']}")
        print(f"Tylko 'other': {report['images_with_only_other']}")
        print(f"'other' i inne klasy: {report['images_with_other_and_another_class']}")
        print(f"Brakujące obrazy: {report['missing_image_count']}")
        print("Klasa                    Anotacje    Obrazy")
        for name in sorted(report["annotations_per_class"]):
            print(f"{name:<25} {report['annotations_per_class'][name]:>7} "
                  f"{report['images_per_class'].get(name, 0):>9}")
        if report["orphan_annotations"] or report["unknown_category_ids"]:
            print("UWAGA: niepoprawne odniesienia w anotacjach!", report)

    overlap = [
        (source, group) for source, group in all_sources.items() if len(group) > 1
    ]
    overlap.sort(key=lambda x: x[0])
    reports["cross_split_overlap"] = {
        "source_names_in_multiple_splits": len(overlap),
        "examples": [
            {"source_name": source, "splits": sorted(group)}
            for source, group in overlap[:20]
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    overlap_path = args.output_dir / "cross_split_overlap.csv"
    with overlap_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_name", "splits", "image_count"])
        for source, group in overlap:
            writer.writerow([source, ",".join(sorted(group)),
                             sum(len(v) for v in group.values())])

    print("\n--- KONTROLA PRZECIEKU DANYCH ---")
    print(f"Nazwy zdjęć występujące w wielu splitach: {len(overlap)}")
    if overlap:
        print("UWAGA: możliwy data leakage! Przykłady:")
        for source, group in overlap[:10]:
            print(f"  {source}: {', '.join(sorted(group))}")
    print(f"Raport: {report_path}")
    print(f"Lista przecięć: {overlap_path}")
    print("Uwaga: wykrywanie duplikatów po nazwach nie zastępuje porównania obrazów.")
    print("Brak anotacji nie dowodzi, że obraz przedstawia nieuszkodzoną kartę.")


if __name__ == "__main__":
    main()
