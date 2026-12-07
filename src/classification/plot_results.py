"""Create thesis-ready training and per-class evaluation plots for one experiment.

Example:
    python src/plot_results.py --run-dir results/resnet50_v3_seed42
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    args = p.parse_args()
    folder = args.run_dir
    history = folder / "history.csv"
    if not history.exists():
        raise FileNotFoundError(history)
    with history.open(encoding="utf-8", newline="") as h:
        records = list(csv.DictReader(h))
    epoch = [int(r["epoch"]) for r in records]
    train_loss = [float(r["train_loss"]) for r in records]
    valid_loss = [float(r["valid_loss"]) for r in records]
    macro_ap = [float(r["valid_macro_ap"]) for r in records]
    plots = folder / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(epoch, train_loss, label="train loss")
    plt.plot(epoch, valid_loss, label="valid loss")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted BCE loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "loss.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(epoch, macro_ap, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Validation macro average precision")
    plt.ylim(0, 1)
    plt.title("Model selection metric")
    plt.tight_layout()
    plt.savefig(plots / "validation_macro_ap.png", dpi=180)
    plt.close()

    metrics_path = folder / "test_metrics.json"
    if not metrics_path.exists():
        metrics_path = folder / "validation_metrics.json"
    metric = json.loads(metrics_path.read_text(encoding="utf-8"))
    names = list(metric["per_class"])
    f1 = [metric["per_class"][name]["f1"] for name in names]
    ap = [metric["per_class"][name]["average_precision"] for name in names]

    y = np.arange(len(names))
    plt.figure(figsize=(8, max(3.5, len(names) * 0.65)))
    plt.barh(y, f1)
    plt.yticks(y, names)
    plt.xlim(0, 1)
    plt.xlabel("F1")
    plt.title(f"Per-class F1 ({metric['split']})")
    plt.tight_layout()
    plt.savefig(plots / "per_class_f1.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, max(3.5, len(names) * 0.65)))
    plt.barh(y, [float(v) if v is not None else 0 for v in ap])
    plt.yticks(y, names)
    plt.xlim(0, 1)
    plt.xlabel("Average precision (AP)")
    plt.title(f"Per-class AP ({metric['split']}) — undefined as 0 for plotting only")
    plt.tight_layout()
    plt.savefig(plots / "per_class_average_precision.png", dpi=180)
    plt.close()
    print(f"Saved plots to: {plots} (used {metrics_path.name})")


if __name__ == "__main__":
    main()
