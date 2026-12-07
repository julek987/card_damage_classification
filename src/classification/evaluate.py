"""Evaluate saved model using VALID-derived thresholds, without refitting on TEST.

Example:
    python src/evaluate.py --checkpoint results/resnet50_v3_seed42/best.pt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader

from dataset import CardDamageDataset, check_split_leakage, load_metadata
from models import create_model


def get_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS not available")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    return torch.device(requested)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "mps":
        torch.mps.synchronize()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.inference_mode()
def predict(model, loader, device: torch.device, criterion=None):
    model.eval()
    probs, targets = [], []
    total_loss = 0.0
    forward_time = 0.0
    n = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        synchronize(device)
        start = time.perf_counter()
        logits = model(images)
        synchronize(device)
        forward_time += time.perf_counter() - start
        if criterion is not None:
            total_loss += float(criterion(logits, labels).item()) * len(images)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        targets.append(labels.cpu().numpy().astype(int))
        n += len(images)
    return {
        "probabilities": np.concatenate(probs, axis=0),
        "targets": np.concatenate(targets, axis=0),
        "loss": total_loss / n if criterion is not None else None,
        "forward_seconds_per_image": forward_time / n,
    }


def select_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> list[float]:
    """Select per-class F1 maximizing thresholds using VALID only.

    Tie-break: prefer the threshold closest to 0.5. If valid class contains
    only one label value, keep 0.5 instead of tuning on uninformative data.
    """
    values = np.round(np.arange(0.10, 0.901, 0.05), 2)
    chosen = []
    for i in range(y_true.shape[1]):
        if np.unique(y_true[:, i]).size < 2:
            chosen.append(0.5)
            continue
        scores = np.array([
            f1_score(y_true[:, i], y_prob[:, i] >= t, zero_division=0)
            for t in values
        ])
        best = np.flatnonzero(np.isclose(scores, scores.max()))
        idx = min(best, key=lambda j: abs(float(values[j]) - 0.5))
        chosen.append(float(values[idx]))
    return chosen


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray,
                         labels: list[str], thresholds: list[float]) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape or y_true.shape[1] != len(labels):
        raise ValueError("Wrong prediction/target shapes")
    thresholds_arr = np.asarray(thresholds, dtype=float)
    if len(thresholds_arr) != len(labels):
        raise ValueError("Wrong number of thresholds")
    y_pred = (y_prob >= thresholds_arr[None, :]).astype(int)
    per_class = {}
    aps = []
    for i, name in enumerate(labels):
        t = y_true[:, i]
        p = y_pred[:, i]
        ap = float(average_precision_score(t, y_prob[:, i])) if np.unique(t).size == 2 else None
        if ap is not None:
            aps.append(ap)
        per_class[name] = {
            "support_positive": int(t.sum()),
            "support_negative": int((1 - t).sum()),
            "threshold": float(thresholds_arr[i]),
            "precision": float(precision_score(t, p, zero_division=0)),
            "recall": float(recall_score(t, p, zero_division=0)),
            "f1": float(f1_score(t, p, zero_division=0)),
            "average_precision": ap,
            "tp": int(((t == 1) & (p == 1)).sum()),
            "tn": int(((t == 0) & (p == 0)).sum()),
            "fp": int(((t == 0) & (p == 1)).sum()),
            "fn": int(((t == 1) & (p == 0)).sum()),
        }
    return {
        "n_images": int(len(y_true)),
        "n_all_zero_targets": int((y_true.sum(axis=1) == 0).sum()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "subset_accuracy": float(np.all(y_true == y_pred, axis=1).mean()),
        "macro_average_precision": float(np.mean(aps)) if aps else None,
        "classes_with_defined_ap": len(aps),
        "per_class": per_class,
    }


def save_predictions(output: Path, rows: list[dict], labels: list[str],
                     targets: np.ndarray, probabilities: np.ndarray,
                     thresholds: list[float]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["image_path", "source_name"]
        for label in labels:
            fieldnames += [f"actual_{label}", f"prob_{label}", f"pred_{label}"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, target, probs in zip(rows, targets, probabilities):
            record = {k: row[k] for k in ("image_path", "source_name")}
            for i, name in enumerate(labels):
                record[f"actual_{name}"] = int(target[i])
                record[f"prob_{name}"] = round(float(probs[i]), 6)
                record[f"pred_{name}"] = int(probs[i] >= thresholds[i])
            writer.writerow(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dataset", choices=("auto", "graid", "own"), default="auto",
                        help="Infer data format from checkpoint (recommended)")
    parser.add_argument("--own-root", type=Path, default=Path("data/processed/wlasne_karty_v1"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--allow-csv-changes", action="store_true", help="NOT for thesis experiments")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive, num-workers nonnegative")
    # weights_only=True prevents arbitrary Python object unpickling.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    variant = int(checkpoint["variant"])
    dataset_kind = checkpoint.get("dataset_kind", "graid")  # Old Graid checkpoints still work.
    if args.dataset != "auto" and args.dataset != dataset_kind:
        raise ValueError(f"Checkpoint belongs to {dataset_kind!r}, but --dataset={args.dataset!r}")
    resize_mode = checkpoint.get("resize_mode", "stretch")
    metadata = load_metadata(args.processed_root, variant, dataset_kind, args.own_root)
    labels = metadata["labels_in_order"]
    if labels != checkpoint["labels"]:
        raise ValueError("Label order differs from checkpoint")
    check_split_leakage(args.processed_root, variant, labels, dataset_kind, args.own_root)
    csv_path = ((args.own_root / "classification" / f"{args.split}.csv") if dataset_kind == "own"
                else (args.processed_root / f"labels_{variant}" / f"{args.split}.csv"))
    actual_hash = file_sha256(csv_path)
    old_hash = checkpoint["csv_hashes"][args.split]
    if actual_hash != old_hash and not args.allow_csv_changes:
        raise ValueError(f"CSV changed since training: {csv_path}. Do not evaluate different data")
    dataset = CardDamageDataset(args.raw_root, args.processed_root, variant, args.split,
                                labels, checkpoint["image_size"], dataset_kind,
                                args.own_root, resize_mode)
    device = get_device(args.device)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    model = create_model(checkpoint["model_name"], len(labels), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    predictions = predict(model, loader, device)
    metrics = evaluate_predictions(predictions["targets"], predictions["probabilities"],
                                   labels, checkpoint["thresholds"])
    metrics.update({
        "split": args.split,
        "model": checkpoint["model_name"],
        "variant": variant,
        "dataset_kind": dataset_kind,
        "resize_mode": resize_mode,
        "best_epoch": checkpoint["epoch"],
        "validation_selected_thresholds": checkpoint["thresholds"],
        "forward_seconds_per_image": predictions["forward_seconds_per_image"],
        "device": str(device),
    })
    output_dir = args.checkpoint.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{args.split}_metrics.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    save_predictions(output_dir / f"{args.split}_predictions.csv", dataset.rows,
                     labels, predictions["targets"], predictions["probabilities"], checkpoint["thresholds"])
    print(f"{args.split.upper()} | {metrics['model']} | {dataset_kind} | "
          f"labels_{variant} | device={device}")
    print(f"macro-F1={metrics['macro_f1']:.4f}, micro-F1={metrics['micro_f1']:.4f}, "
          f"macro-AP={metrics['macro_average_precision']}")
    print(f"Saved: {output} and {args.split}_predictions.csv")


if __name__ == "__main__":
    main()
