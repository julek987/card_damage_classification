"""Reproducible PyTorch multilabel training for one architecture and label variant.

From project root, after prepare_labels.py --empty-policy include:
    python src/train.py --model resnet50 --variant 3 --epochs 15
    python src/train.py --model efficientnet_b0 --variant 5 --epochs 15
    python src/train.py --model convnext_tiny --variant 5 --batch-size 4

Do not use TEST to select epochs, hyperparameters or class thresholds.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from dataset import CardDamageDataset, check_split_leakage, load_metadata, RESIZE_MODES
from evaluate import (evaluate_predictions, file_sha256, get_device, predict,
                      save_predictions, select_thresholds)
from models import MODEL_NAMES, classifier_head, create_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Exact bitwise determinism is not guaranteed by all MPS kernels.


def train_epoch(model, loader, optimizer, criterion, device, freeze_backbone: bool,
                model_name: str) -> float:
    if freeze_backbone:
        # Keep BatchNorm stats of frozen backbone untouched; head still trains.
        model.eval()
        classifier_head(model, model_name).train()
    else:
        model.train()
    loss_total, count = 0.0, 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        loss_total += loss.item() * images.size(0)
        count += images.size(0)
    return loss_total / count


def write_history(output: Path, history: list[dict]) -> None:
    if not history:
        return
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--variant", choices=(3, 5), type=int, required=True,
                        help="For personal cards use 3; for Graid use 3 or 5")
    parser.add_argument("--dataset", choices=("graid", "own"), default="graid",
                        help="Training dataset; default retains legacy Graid behavior")
    parser.add_argument("--own-root", type=Path, default=Path("data/processed/wlasne_karty_v1"),
                        help="Root of prepared personal dataset")
    parser.add_argument("--resize-mode", choices=RESIZE_MODES, default=None,
                        help="Default: pad for personal cards, stretch for Graid")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stop based on validation macro-average precision")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-pos-weight", type=float, default=10.0)
    parser.add_argument("--disable-pos-weight", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Quick baseline; for final experiment train all layers")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="DEBUG ONLY; not recommended for final experiments")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("epochs, patience and batch-size must be positive")
    if args.lr <= 0 or args.weight_decay < 0 or args.num_workers < 0 or args.max_pos_weight < 1:
        parser.error("lr must be >0, other numeric options nonnegative, max-pos-weight >=1")
    if args.image_size < 64:
        parser.error("image-size must be at least 64")
    if args.run_name and ("/" in args.run_name or "\\" in args.run_name or args.run_name in (".", "..")):
        parser.error("run-name must not contain directory separators")

    if args.dataset == "own" and args.variant != 3:
        parser.error("The personal dataset has 3 labels. Use --variant 3")
    resize_mode = args.resize_mode or ("pad" if args.dataset == "own" else "stretch")
    seed_everything(args.seed)
    device = get_device(args.device)
    metadata = load_metadata(args.processed_root, args.variant, args.dataset, args.own_root)
    labels = metadata["labels_in_order"]
    unique_sources = check_split_leakage(args.processed_root, args.variant, labels,
                                         args.dataset, args.own_root)

    train_ds = CardDamageDataset(args.raw_root, args.processed_root,
                                 args.variant, "train", labels, args.image_size,
                                 args.dataset, args.own_root, resize_mode)
    valid_ds = CardDamageDataset(args.raw_root, args.processed_root,
                                 args.variant, "valid", labels, args.image_size,
                                 args.dataset, args.own_root, resize_mode)
    # Test images are intentionally not read or evaluated here.
    loader_config = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                         pin_memory=(device.type == "cuda"))
    train_loader = DataLoader(train_ds, shuffle=True, **loader_config)
    valid_loader = DataLoader(valid_ds, shuffle=False, **loader_config)

    counts = train_ds.targets.sum(axis=0)
    if (counts == 0).any():
        missing = [labels[i] for i in np.flatnonzero(counts == 0)]
        raise ValueError(f"No positive training samples for: {missing}")
    if args.disable_pos_weight:
        weights = np.ones(len(labels), dtype=float)
    else:
        weights = (len(train_ds) - counts) / counts
        # Clip to avoid extreme gradients from rare targets; do not upweight
        # already common positives. Both policies are recorded in config.
        weights = np.clip(weights, 1.0, args.max_pos_weight)

    model = create_model(args.model, len(labels), pretrained=(not args.no_pretrained),
                         freeze_backbone=args.freeze_backbone).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device=device, dtype=torch.float32))

    default_prefix = "own_" if args.dataset == "own" else ""
    run_name = args.run_name or f"{default_prefix}{args.model}_v{args.variant}_seed{args.seed}"
    output_dir = args.results_root / run_name
    if output_dir.exists() and (output_dir / "best.pt").exists():
        raise FileExistsError(f"Results for {run_name} already exist. Use --run-name for a new run")
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        split: ((args.own_root / "classification" / f"{split}.csv") if args.dataset == "own"
                else (args.processed_root / f"labels_{args.variant}" / f"{split}.csv"))
        for split in ("train", "valid", "test")
    }
    hashes = {split: file_sha256(path) for split, path in paths.items()}
    config = {**vars(args), "model": args.model, "labels": labels,
              "label_variant": args.variant,
              "source_images_by_split": unique_sources,
              "train_class_positive_images": dict(zip(labels, [int(x) for x in counts])),
              "pos_weight": dict(zip(labels, [float(x) for x in weights])),
              "samples_train": len(train_ds), "samples_valid": len(valid_ds),
              "csv_hashes": hashes, "device_actual": str(device),
              "python_version": sys.version.split()[0], "torch_version": torch.__version__,
              "torchvision_version": torchvision.__version__, "sklearn_version": sklearn.__version__,
              "split_policy": "source names distinct; original Roboflow splits retained",
              "model_selection": "max validation macro average precision",
              "threshold_policy": "per-class validation F1 grid 0.10..0.90 step 0.05",
              "test_policy": "test untouched during training, final inference with evaluate.py"}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Run={run_name} | dataset={args.dataset} | resize={resize_mode} | "
          f"device={device} | train={len(train_ds)} | valid={len(valid_ds)}")
    print(f"Labels={labels}; pos_weight={np.round(weights, 3)}")
    best_score, best_epoch = -float("inf"), 0
    patience_left = args.patience
    history = []
    checkpoint_path = output_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device,
                                 args.freeze_backbone, args.model)
        valid = predict(model, valid_loader, device, criterion)
        chosen_thresholds = select_thresholds(valid["targets"], valid["probabilities"])
        metrics = evaluate_predictions(valid["targets"], valid["probabilities"],
                                       labels, chosen_thresholds)
        score = metrics["macro_average_precision"]
        if score is None:
            raise ValueError("No class has both positives and negatives in validation")
        epoch_time = time.perf_counter() - start
        row = {"epoch": epoch, "train_loss": train_loss,
               "valid_loss": valid["loss"],
               "valid_macro_ap": score, "valid_macro_f1": metrics["macro_f1"],
               "valid_micro_f1": metrics["micro_f1"], "epoch_seconds": epoch_time}
        history.append(row)
        write_history(output_dir / "history.csv", history)
        print(f"epoch {epoch:02d}/{args.epochs}  train_loss={train_loss:.4f} "
              f"val_loss={valid['loss']:.4f}  macroAP={score:.4f} "
              f"macroF1={metrics['macro_f1']:.4f}  {epoch_time:.1f}s")

        if score > best_score + 1e-6:
            best_score, best_epoch = float(score), epoch
            patience_left = args.patience
            checkpoint = {
                "model_name": args.model, "variant": args.variant,
                "dataset_kind": args.dataset, "resize_mode": resize_mode,
                "labels": labels, "image_size": args.image_size,
                "epoch": epoch, "best_valid_macro_ap": best_score,
                "thresholds": chosen_thresholds, "csv_hashes": hashes,
                "model_state_dict": model.state_dict(),
            }
            torch.save(checkpoint, checkpoint_path)
            metrics["epoch"] = epoch
            metrics["split"] = "valid"
            metrics["dataset_kind"] = args.dataset
            metrics["forward_seconds_per_image"] = valid["forward_seconds_per_image"]
            (output_dir / "validation_metrics.json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            save_predictions(output_dir / "valid_predictions.csv", valid_ds.rows,
                             labels, valid["targets"], valid["probabilities"], chosen_thresholds)
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"Early stopping: no validation macroAP improvement for {args.patience} epochs")
                break
    print(f"Best epoch: {best_epoch}, valid macroAP: {best_score:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    additional = f" --own-root {args.own_root}" if args.dataset == "own" else ""
    print(f"Final test (ONCE, after fixing setup): "
          f"python src/classification/evaluate.py --checkpoint {checkpoint_path}{additional}")


if __name__ == "__main__":
    main()
