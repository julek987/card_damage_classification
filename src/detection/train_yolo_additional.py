"""Train YOLO11s, YOLO26n, YOLO26s object detectors on own-card or Graid v6 data.

Usage (from PROJECT ROOT):
  python src/detection/train_yolo_additional.py --model yolo11s --dataset own --variant 3
  python src/detection/train_yolo_additional.py --model yolo26n --dataset graid --variant 3 --image-size 640

Keeps the original train_yolo.py unchanged. New model identifiers are persisted
in run_config.json for unified COCO evaluation. Graid paths are portable across PCs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from detection_common import (
    PROJECT_ROOT, CocoDetectionDataset, detection_dir, label_names,
    make_yolo_yaml, select_device, set_seed, write_json,
)

WEIGHTS = {
    "yolo11s": "yolo11s.pt",
    "yolo26n": "yolo26n.pt",
    "yolo26s": "yolo26s.pt",
}


def portable_graid_yaml(root: Path, run_dir: Path, names: list[str]) -> Path:
    """Produce a Windows-safe YAML without overwriting the original data.yaml."""
    for sub in ("images/train", "images/valid", "labels/train", "labels/valid"):
        if not (root / sub).is_dir():
            raise FileNotFoundError(f"Brakuje folderu YOLO Graid: {root / sub}")
    out = run_dir / "data_runtime.yaml"
    out.write_text(
        f"path: {json.dumps(root.resolve().as_posix(), ensure_ascii=False)}\n"
        "train: images/train\nval: images/valid\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(names)),
        encoding="utf-8",
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=tuple(WEIGHTS), required=True)
    p.add_argument("--dataset", choices=("graid", "own"), required=True)
    p.add_argument("--variant", type=int, choices=(3, 5), default=3)
    p.add_argument("--own-root", type=Path, default=PROJECT_ROOT / "data/processed/wlasne_karty_v1")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/detection")
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision")
    a = p.parse_args()

    if a.dataset == "own" and a.variant != 3:
        p.error("Własny dataset obsługuje wyłącznie wariant 3")
    if a.image_size is None:
        a.image_size = 1024 if a.dataset == "own" else 640
    if a.image_size < 32 or a.epochs < 1 or a.patience < 1 or a.batch_size < 1 or a.num_workers < 0:
        p.error("Niepoprawne image-size, epochs, patience, batch-size lub num-workers")
    if a.image_size % 32:
        p.error("Dla powtarzalności podaj --image-size podzielne przez 32")
    if a.lr <= 0 or a.weight_decay < 0:
        p.error("lr musi być dodatni, a weight-decay nieujemne")

    device = select_device(a.device)
    if a.amp and device.type != "cuda":
        p.error("AMP wymaga GPU CUDA")
    yolo_device = "0" if device.type == "cuda" else str(device)
    root = detection_dir(a.variant, a.data_root, a.dataset, a.own_root)
    train_ds = CocoDetectionDataset(root, "train")
    expected = label_names(a.dataset, a.variant)
    if train_ds.names != expected:
        raise ValueError(f"Niezgodne nazwy klas COCO: {train_ds.names} != {expected}")

    run = f"{a.model}_{'own_' if a.dataset == 'own' else ''}v{a.variant}_seed{a.seed}"
    results_root = (
        a.results_root or PROJECT_ROOT / ("results/detection_own" if a.dataset == "own" else "results/detection")
    ).resolve()
    run_dir = results_root / run
    if run_dir.exists():
        raise FileExistsError(f"Katalog {run_dir} już istnieje; nie nadpisuję wcześniejszych wyników")
    run_dir.mkdir(parents=True, exist_ok=False)
    set_seed(a.seed)

    yaml_file = (
        make_yolo_yaml(a.own_root, run_dir, "yolo_detection", expected)
        if a.dataset == "own" else portable_graid_yaml(root, run_dir, expected)
    )
    config = {
        "model": a.model, "model_weights": WEIGHTS[a.model],
        "dataset": a.dataset, "variant": a.variant, "seed": a.seed,
        "labels": expected, "image_size": a.image_size,
        "epochs": a.epochs, "patience": a.patience, "batch_size": a.batch_size,
        "lr": a.lr, "weight_decay": a.weight_decay,
        "device": str(device), "amp": a.amp, "num_workers": a.num_workers,
        "pretrained": True, "optimizer": "AdamW", "nbs": 1,
        "data_root": str(root), "data_yaml": str(yaml_file),
        "own_root": str(a.own_root.resolve()) if a.dataset == "own" else None,
        "dataset_train": len(train_ds), "nms_threshold": 0.7,
        "score_threshold": 0.001, "max_detections_per_img": 100,
        "metric_selection": "ultralytics_valid_fitness",
        "augmentation": "disabled (same as YOLO11n detection baseline)",
        "trainer": "train_yolo_additional.py",
    }
    write_json(run_dir / "run_config.json", config)
    print(f"DETECTION | {a.model} | {a.dataset}/v{a.variant} | {a.image_size}px | "
          f"epochs={a.epochs} | lr={a.lr} | amp={a.amp}", flush=True)

    try:
        from ultralytics import YOLO
        import ultralytics
    except ImportError as exc:
        raise RuntimeError("Brakuje Ultralytics: python -m pip install -U ultralytics") from exc
    config["ultralytics_version"] = ultralytics.__version__
    write_json(run_dir / "run_config.json", config)
    model = YOLO(WEIGHTS[a.model])
    model.train(
        task="detect", data=str(yaml_file), imgsz=a.image_size,
        epochs=a.epochs, batch=a.batch_size, workers=a.num_workers,
        seed=a.seed, deterministic=True, device=yolo_device,
        project=str(results_root), name=run, exist_ok=True,
        optimizer="AdamW", lr0=a.lr, lrf=1.0, weight_decay=a.weight_decay,
        momentum=0.9, nbs=1, warmup_epochs=0, cos_lr=False,
        patience=a.patience, pretrained=True, val=True, save=True, plots=True,
        amp=a.amp, cache=False,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0,
    )
    checkpoint = run_dir / "weights" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Brak checkpointu: {checkpoint}")
    print(f"DONE | {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
