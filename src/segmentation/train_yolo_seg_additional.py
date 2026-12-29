"""Train YOLO11s-seg, YOLO26n-seg, YOLO26s-seg on own-card or Graid masks.

Keeps train_yolo_seg.py unchanged. Writes model-specific run_config.json and
Windows-portable runtime YAML for Graid; never overwrites existing results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from segmentation_common import (
    PROJECT_ROOT, CocoMaskDataset, data_dir, label_names,
    make_yolo_yaml, write_json, seed_all, device_of,
)

WEIGHTS = {
    "yolo11s": "yolo11s-seg.pt",
    "yolo26n": "yolo26n-seg.pt",
    "yolo26s": "yolo26s-seg.pt",
}


def portable_graid_yaml(root: Path, run_dir: Path, names: list[str]) -> Path:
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
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/segmentation")
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    a = p.parse_args()
    if a.dataset == "own" and a.variant != 3:
        p.error("Własny dataset obsługuje wyłącznie wariant 3")
    if a.image_size is None:
        a.image_size = 1024 if a.dataset == "own" else 640
    if a.epochs < 1 or a.image_size < 32 or a.patience < 1 or a.batch_size < 1 or a.workers < 0:
        p.error("Niepoprawne image-size, epochs, patience, batch-size lub workers")
    if a.image_size % 32:
        p.error("Dla powtarzalności podaj --image-size podzielne przez 32")
    if a.lr <= 0 or a.weight_decay < 0:
        p.error("lr musi być dodatni, a weight-decay nieujemne")
    device = device_of(a.device)
    if a.amp and device.type != "cuda":
        p.error("AMP wymaga GPU CUDA")
    yolo_device = "0" if device.type == "cuda" else str(device)
    root = data_dir(a.variant, a.data_root, a.dataset, a.own_root)
    train_ds = CocoMaskDataset(root, "train")
    expected = label_names(a.dataset, a.variant)
    if train_ds.names != expected:
        raise ValueError(f"Niezgodne nazwy klas COCO: {train_ds.names} != {expected}")

    name = f"{a.model}_seg_{'own_' if a.dataset == 'own' else ''}v{a.variant}_seed{a.seed}"
    results_root = (
        a.results_root or PROJECT_ROOT / ("results/segmentation_own" if a.dataset == "own" else "results/segmentation")
    ).resolve()
    out = results_root / name
    if out.exists():
        raise FileExistsError(f"Katalog {out} już istnieje; nie nadpisuję wcześniejszych wyników")
    out.mkdir(parents=True, exist_ok=False)
    seed_all(a.seed)
    data_yaml = (
        make_yolo_yaml(a.own_root, out, expected)
        if a.dataset == "own" else portable_graid_yaml(root, out, expected)
    )
    config = {
        "model": f"{a.model}_seg", "model_name": f"{a.model}_seg",
        "model_weights": WEIGHTS[a.model],
        "dataset": a.dataset, "variant": a.variant, "seed": a.seed,
        "image_size": a.image_size, "epochs": a.epochs,
        "patience": a.patience, "batch_size": a.batch_size,
        "lr": a.lr, "weight_decay": a.weight_decay,
        "device": str(device), "amp": a.amp, "workers": a.workers,
        "classes": expected, "class_names": expected,
        "dataset_dir": str(root), "data_yaml": str(data_yaml),
        "optimizer": "AdamW", "pretrained": True, "nbs": a.batch_size,
        "augmentation": "disabled (same as YOLO11n segmentation baseline)",
        "trainer": "train_yolo_seg_additional.py",
    }
    write_json(out / "run_config.json", config)
    print(f"SEGMENTATION | {a.model} | {a.dataset}/v{a.variant} | {a.image_size}px | "
          f"epochs={a.epochs} | lr={a.lr} | amp={a.amp}", flush=True)

    try:
        from ultralytics import YOLO
        import ultralytics
    except ImportError as exc:
        raise RuntimeError("Brakuje Ultralytics: python -m pip install -U ultralytics") from exc
    import torch
    config["ultralytics_version"] = ultralytics.__version__
    config["torch_version"] = torch.__version__
    write_json(out / "run_config.json", config)
    m = YOLO(WEIGHTS[a.model])
    m.train(
        task="segment", data=str(data_yaml), imgsz=a.image_size,
        epochs=a.epochs, batch=a.batch_size, lr0=a.lr, lrf=1.0,
        weight_decay=a.weight_decay, optimizer="AdamW", patience=a.patience,
        seed=a.seed, deterministic=True, device=yolo_device, workers=a.workers,
        project=str(results_root), name=name, exist_ok=True,
        pretrained=True, amp=a.amp,
        mosaic=0.0, mixup=0.0, copy_paste=0.0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0,
        perspective=0.0, fliplr=0.0, flipud=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        warmup_epochs=0, nbs=a.batch_size, plots=True,
    )
    checkpoint = out / "weights" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Brak checkpointu: {checkpoint}")
    print(f"DONE | {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
