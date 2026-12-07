"""Train Faster R-CNN or RetinaNet with the same 3/5-class COCO dataset.

Windows CUDA example (run from project root):
    python src/detection/train_torchvision.py --model fasterrcnn --variant 3 --device cuda
    python src/detection/train_torchvision.py --model retinanet --variant 5 --device cuda --amp

Selection: maximum COCO bbox AP@[.50:.95] on VALID (not TEST).
TEST is intentionally never read in this script. Images remain 640x640 by default.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from detection_common import (
    PROJECT_ROOT, CocoDetectionDataset, build_torchvision_model, coco_eval,
    collate_detection, detection_dir, label_names, predict_torchvision, save_history_row,
    select_device, set_seed, write_json,
)


def train_epoch(model, loader, optimizer, scaler, device, use_amp: bool, max_grad_norm: float):
    model.train()
    total_loss, batches = 0.0, 0
    for step, (images, targets) in enumerate(loader, 1):
        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(f"Niefinity loss w kroku {step}: {losses}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach().item())
        batches += 1
        if step % 500 == 0:
            print(f"    batch {step}/{len(loader)} loss={total_loss / batches:.4f}", flush=True)
    return total_loss / max(1, batches)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fasterrcnn", "retinanet"), required=True)
    parser.add_argument("--dataset", choices=("graid", "own"), default="graid")
    parser.add_argument("--own-root", type=Path, default=PROJECT_ROOT / "data/processed/wlasne_karty_v1")
    parser.add_argument("--variant", type=int, choices=(3, 5), required=True)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/detection")
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu / mps")
    parser.add_argument("--amp", action="store_true", help="Optional CUDA FP16 mixed precision")
    parser.add_argument("--no-pretrained", action="store_true", help="For debugging only")
    parser.add_argument("--max-grad-norm", type=float, default=5.0)
    args = parser.parse_args()
    if args.image_size is None:
        args.image_size = 1024 if args.dataset == "own" else 640
    if args.image_size < 32 or args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("Niepoprawna wartość image-size, epochs, batch-size lub num-workers")
    if args.lr <= 0 or args.weight_decay < 0 or args.max_grad_norm <= 0:
        parser.error("Niepoprawna wartość lr, weight-decay lub max-grad-norm")
    return args


def main():
    args = parse_args()
    device = select_device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp jest obsługiwane tylko dla CUDA")
    set_seed(args.seed)
    data_path = detection_dir(args.variant, args.data_root, args.dataset, args.own_root)
    train_ds = CocoDetectionDataset(data_path, "train")
    valid_ds = CocoDetectionDataset(data_path, "valid")
    expected = label_names(args.dataset, args.variant)
    if train_ds.names != valid_ds.names or train_ds.names != expected:
        raise ValueError(f"Niezgodne klasy COCO: {train_ds.names} != {expected}")
    run = f"{args.model}_{'own_' if args.dataset == 'own' else ''}v{args.variant}_seed{args.seed}"
    results_root = args.results_root or PROJECT_ROOT / ("results/detection_own" if args.dataset == "own" else "results/detection")
    run_dir = results_root.resolve() / run
    if run_dir.exists():
        raise FileExistsError(f"Folder {run_dir} już istnieje; nie nadpisuję wcześniejszego treningu")
    run_dir.mkdir(parents=True)
    config = {
        "model": args.model, "dataset": args.dataset, "variant": args.variant, "seed": args.seed,
        "labels": train_ds.names, "image_size": args.image_size,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "patience": args.patience, "device": str(device), "amp": args.amp,
        "pretrained": not args.no_pretrained, "max_grad_norm": args.max_grad_norm,
        "data_root": str(data_path), "own_root": str(args.own_root.resolve()) if args.dataset == "own" else None,
        "dataset_train": len(train_ds),
        "dataset_valid": len(valid_ds),
        "metric_selection": "valid_COCO_bbox_AP_50_95",
        "nms_threshold": 0.7, "score_threshold": 0.001, "max_detections_per_img": 100,
    }
    write_json(run_dir / "run_config.json", config)
    print(f"Run: {run} | {device} | train={len(train_ds)} valid={len(valid_ds)}", flush=True)
    print(f"Labels: {train_ds.names}", flush=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=collate_detection, pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=1, shuffle=False, num_workers=args.num_workers,
        collate_fn=collate_detection, pin_memory=device.type == "cuda",
    )
    model = build_torchvision_model(
        args.model, len(train_ds.names), pretrained=not args.no_pretrained,
        image_size=args.image_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    best_ap, best_epoch, bad_epochs = -math.inf, 0, 0
    history_cols = ("epoch", "train_loss", "val_map_50_95", "val_map_50", "val_ap_small",
                    "val_ap_medium", "val_ap_large", "epoch_sec")
    try:
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            loss = train_epoch(model, train_loader, optimizer, scaler, device,
                               args.amp, args.max_grad_norm)
            predictions, inference_sec, count = predict_torchvision(model, valid_loader, device)
            metrics = coco_eval(valid_ds.annotation_file, predictions)
            ap = metrics["map_50_95"]
            if ap is None:
                raise RuntimeError("COCO AP jest niezdefiniowane na zbiorze valid")
            row = {
                "epoch": epoch, "train_loss": round(loss, 6),
                "val_map_50_95": ap, "val_map_50": metrics["map_50"],
                "val_ap_small": metrics["ap_small"],
                "val_ap_medium": metrics["ap_medium"],
                "val_ap_large": metrics["ap_large"],
                "epoch_sec": round(perf_counter() - start, 2),
            }
            save_history_row(run_dir / "history.csv", row, history_cols)
            print(f"epoch {epoch:02d}/{args.epochs} train_loss={loss:.4f} "
                  f"val_mAP50-95={ap:.4f} val_mAP50={metrics['map_50']:.4f} "
                  f"{row['epoch_sec']}s", flush=True)
            if ap > best_ap + 1e-5:
                best_ap, best_epoch, bad_epochs = ap, epoch, 0
                torch.save({"model_state_dict": model.state_dict(), "config": config,
                            "epoch": epoch, "val_map_50_95": ap}, run_dir / "best.pt")
                write_json(run_dir / "best_valid_metrics.json", metrics)
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print(f"Early stopping after {bad_epochs} epochs without improvement")
                    break
    except torch.cuda.OutOfMemoryError as err:
        raise RuntimeError("CUDA OOM: pamięć GPU może nie wystarczyć. Spróbuj mniejszego --image-size lub --amp, "
                           "zamknij inne aplikacje GPU; batch-size=1 jest już minimum.") from err
    write_json(run_dir / "training_summary.json", {
        "model": args.model, "dataset": args.dataset, "variant": args.variant, "seed": args.seed,
        "best_epoch": best_epoch, "best_val_map_50_95": best_ap,
        "training_finished": True,
    })
    print(f"Best epoch={best_epoch}, val mAP50-95={best_ap:.4f}, checkpoint={run_dir / 'best.pt'}")
    print("Final TEST evaluation: src/detection/evaluate_detection.py (run only after setup is fixed)")


if __name__ == "__main__":
    main()
