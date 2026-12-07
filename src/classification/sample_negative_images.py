"""Randomly copy potential negative card images for manual review.

Candidates are images without any annotated damage. The sampler checks ALL
augmented variants belonging to the same source name and excludes a source if
ANY variant has an annotated defect. It selects at most one variant per source.

Default sample: 20 train + 5 valid + 5 test, deterministic with seed 42.
The original COCO files and images are NEVER modified.

Run from the project's root:
    python src/sample_negative_images.py
    python src/sample_negative_images.py --seed 123
    python src/sample_negative_images.py --train-count 15 --valid-count 10 --test-count 5
"""

import argparse
import csv
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")
BACKGROUND = "trading-cards-Gv5t"


def source_name(image):
    original = (image.get("extra") or {}).get("name")
    if original:
        return str(original)
    return re.sub(
        r"_(?:jpg|jpeg|png)\.rf\.[a-f0-9]+(?=\.[^.]+$)",
        "", image["file_name"], flags=re.IGNORECASE,
    )


def discover_candidates(root):
    """Return candidate source groups by split, excluding inconsistent sources."""
    source_variants = defaultdict(list)

    for split in SPLITS:
        json_path = root / split / "_annotations.coco.json"
        if not json_path.is_file():
            raise FileNotFoundError(f"Brak pliku: {json_path}")
        with json_path.open(encoding="utf-8") as f:
            data = json.load(f)

        classes = {cat["id"]: cat["name"] for cat in data["categories"]}
        images_by_id = {img["id"]: img for img in data["images"]}
        if len(images_by_id) != len(data["images"]):
            raise ValueError(f"{split}: zduplikowane ID obrazów")

        damage_ids = set()
        for annotation in data["annotations"]:
            image_id = annotation["image_id"]
            if image_id not in images_by_id:
                raise ValueError(f"{split}: anotacja wskazuje nieistniejący obraz: {image_id}")
            category = classes.get(annotation["category_id"])
            if category is None:
                raise ValueError(f"{split}: nieznane category_id={annotation['category_id']}")
            if category != BACKGROUND:
                damage_ids.add(image_id)

        for image in data["images"]:
            source_variants[source_name(image)].append(
                (split, image, image["id"] in damage_ids)
            )

    candidates = {split: [] for split in SPLITS}
    conflicting = 0
    shared = 0
    for source, variants in source_variants.items():
        # Exclude all variants if any variant has a defect annotation.
        if any(has_defect for _, _, has_defect in variants):
            if any(not has_defect for _, _, has_defect in variants):
                conflicting += 1
            continue
        splits = {split for split, _, _ in variants}
        # Prevent a source accidentally being sampled twice from different splits.
        if len(splits) != 1:
            shared += 1
            continue
        split = next(iter(splits))
        candidates[split].append((source, [im for _, im, _ in variants]))

    return candidates, conflicting, shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-count", type=int, default=20)
    parser.add_argument("--valid-count", type=int, default=5)
    parser.add_argument("--test-count", type=int, default=5)
    args = parser.parse_args()

    counts = {
        "train": args.train_count,
        "valid": args.valid_count,
        "test": args.test_count,
    }
    if any(count < 0 for count in counts.values()) or sum(counts.values()) == 0:
        parser.error("Liczba zdjęć musi być nieujemna, a suma musi być > 0")

    destination = args.output_dir or Path(
        f"results/negative_review/sample_{sum(counts.values())}_seed_{args.seed}"
    )
    candidates, conflicting, shared = discover_candidates(args.data_root)
    print("Dostępne unikalne zdjęcia źródłowe BEZ anotacji uszkodzeń:")
    for split in SPLITS:
        available = len(candidates[split])
        print(f"  {split}: {available} (do wylosowania: {counts[split]})")
        if counts[split] > available:
            raise ValueError(
                f"Za mało kandydatów w {split}: {available} < {counts[split]}"
            )
    if conflicting:
        print(f"Pominięto {conflicting} źródeł o sprzecznych anotacjach augmentacji.")
    if shared:
        print(f"Pominięto {shared} źródeł obecnych w kilku splitach.")

    if destination.exists():
        raise FileExistsError(
            f"Folder docelowy już istnieje: {destination}. "
            "Wybierz inny --output-dir albo usuń poprzednią próbkę ręcznie."
        )

    rng = random.Random(args.seed)
    chosen = []
    for split in SPLITS:
        selected_groups = rng.sample(candidates[split], counts[split])
        for source, variants in selected_groups:
            image = rng.choice(variants)  # exactly one augmented copy per source
            original = args.data_root / split / image["file_name"]
            # Reject dangerous paths inside untrusted COCO exports.
            if not original.resolve().is_relative_to((args.data_root / split).resolve()):
                raise ValueError(f"Niebezpieczna ścieżka pliku: {image['file_name']}")
            if not original.is_file():
                raise FileNotFoundError(f"Brak obrazu: {original}")
            chosen.append((split, source, image, original))

    # Only create the directory once the sample has been fully checked.
    destination.mkdir(parents=True, exist_ok=False)
    manifest = []
    for index, (split, source, image, original) in enumerate(chosen, start=1):
        copied_name = f"{index:02d}_{split}_{Path(image['file_name']).name}"
        shutil.copy2(original, destination / copied_name)
        manifest.append({
            "number": index,
            "copied_file": copied_name,
            "split": split,
            "source_name": source,
            "image_id": image["id"],
            "original_file": image["file_name"],
            "review_result": "",  # fill in manually: clean / damaged / uncertain
            "notes": "",
        })

    with (destination / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    print(f"\nSkopiowano {len(manifest)} zdjęć do: {destination}")
    print(f"Arkusz do oznaczania wyników przeglądu: {destination / 'manifest.csv'}")
    print("W 'review_result' wpisuj: clean, damaged albo uncertain.")
    print("Brak anotacji oznacza wyłącznie potencjalny, niepotwierdzony negatyw.")


if __name__ == "__main__":
    main()
