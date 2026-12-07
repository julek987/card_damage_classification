"""Train YOLO11n on detection_3 / detection_5 at native 640x640 resolution.

Windows CUDA example:
    python src/detection/train_yolo.py --variant 3 --device cuda --batch-size 1
    python src/detection/train_yolo.py --variant 5 --device cuda --batch-size 1

No additional augmentation (Roboflow dataset already contains augmentations).
Uses Ultralytics' built-in validation checkpoint selection, then unified COCOeval
in evaluate_detection.py for final mAP comparison with Torchvision detectors.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from detection_common import (PROJECT_ROOT, CocoDetectionDataset, detection_dir, label_names,
                              make_yolo_yaml, select_device, set_seed, write_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=int, choices=(3, 5), required=True)
    p.add_argument("--dataset", choices=("graid", "own"), default="graid")
    p.add_argument("--own-root", type=Path, default=PROJECT_ROOT / "data/processed/wlasne_karty_v1")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/detection")
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto / cuda / cpu")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="Optional CUDA FP16 mixed precision")
    args = p.parse_args()
    if args.image_size is None:
        args.image_size = 1024 if args.dataset == "own" else 640

    if args.image_size < 32 or args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        p.error("Niepoprawna rozdzielczość, epochs, batch-size lub num-workers")
    if args.lr <= 0 or args.weight_decay < 0:
        p.error("lr musi być dodatni, a weight-decay nieujemny")
    device = select_device(args.device)
    if args.amp and device.type != "cuda":
        p.error("--amp jest obsługiwane tylko dla CUDA")
    yolo_device = "0" if device.type == "cuda" else str(device)
    dataset_root = detection_dir(args.variant, args.data_root, args.dataset, args.own_root)
    dataset = CocoDetectionDataset(dataset_root, "train")
    expected = label_names(args.dataset, args.variant)
    if dataset.names != expected:
        raise ValueError(f"Niepoprawne klasy COCO: {dataset.names} != {expected}")
    if args.dataset == "graid" and not (dataset_root / "data.yaml").is_file():
        raise FileNotFoundError(f"Nie znaleziono data.yaml: {dataset_root}")

    run = f"yolo11n_{'own_' if args.dataset == 'own' else ''}v{args.variant}_seed{args.seed}"
    results_root = (args.results_root or PROJECT_ROOT / ("results/detection_own" if args.dataset == "own" else "results/detection")).resolve()
    run_dir = results_root / run
    if run_dir.exists():
        raise FileExistsError(f"Run {run_dir} istnieje. Nie nadpisuję wcześniejszych wyników")
    results_root.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    from ultralytics import YOLO

    config = {
        "model": "yolo11n", "dataset": args.dataset, "variant": args.variant, "seed": args.seed,
        "labels": dataset.names, "image_size": args.image_size,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "patience": args.patience, "device": str(device), "amp": args.amp,
        "pretrained": True, "data_root": str(dataset_root),
        "own_root": str(args.own_root.resolve()) if args.dataset == "own" else None,
        "dataset_train": len(dataset), "nms_threshold": 0.7,
        "score_threshold": 0.001, "max_detections_per_img": 100,
        "metric_selection": "ultralytics_valid_fitness",
        "augmentation": "disabled (dataset already augmented)",
        "optimizer": "AdamW", "nbs": 1,
    }
    # Let Ultralytics create the directory; writing first is safe with exist_ok=True.
    run_dir.mkdir(parents=True)
    data_yaml = (make_yolo_yaml(args.own_root, run_dir, "yolo_detection", dataset.names)
                 if args.dataset == "own" else dataset_root / "data.yaml")
    config["data_yaml"] = str(data_yaml)
    write_json(run_dir / "run_config.json", config)
    print(f"Run: {run} | {device} | train={len(dataset)} | labels={dataset.names}", flush=True)
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(data_yaml),
        imgsz=args.image_size,
        epochs=args.epochs,
        batch=args.batch_size,
        workers=args.num_workers,
        seed=args.seed,
        deterministic=True,
        device=yolo_device,
        project=str(results_root),
        name=run,
        exist_ok=True,
        optimizer="AdamW", lr0=args.lr, lrf=1.0,
        weight_decay=args.weight_decay, momentum=0.9,
        nbs=1, warmup_epochs=0, cos_lr=False,
        patience=args.patience,
        pretrained=True, val=True, save=True, plots=True,
        amp=args.amp,
        cache=False,
        # First-pass baseline: disable augmentation on both datasets; revisit for own scans.
        mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        erasing=0.0,
    )
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Ultralytics nie zapisał najlepszego checkpointu: {best}")
    print(f"Finished: {best}")
    print("Final TEST evaluation: src/detection/evaluate_detection.py")


if __name__ == "__main__":
    main()
