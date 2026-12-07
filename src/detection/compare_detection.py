"""Summarize 3 detectors x 2 variants from the shared COCO test evaluation.

Reads run_dir/test_metrics.json files, WITHOUT re-running inference.
Saves comparison_runs.csv, comparison_summary.csv, per_class_ap.csv and plots
(PNG + vector PDF) to results/detection/comparison_plots.

    python src/detection/compare_detection.py
    python src/detection/compare_detection.py --results-root results/detection
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from detection_common import PROJECT_ROOT, DETECTORS, VARIANTS, label_names, read_json

RUN_FIELDS = ("model", "variant", "seed", "image_size", "n_images", "n_ground_truth_boxes",
              "map_50_95", "map_50", "map_75", "ap_small", "ap_medium", "ap_large",
              "ar_100", "inference_ms_per_image", "run_dir")
METRICS = ("map_50_95", "map_50", "ap_small", "ap_medium", "ap_large")


def as_num(value):
    if value is None or value == "":
        return None
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def write_csv(path: Path, fields: list[str] | tuple[str, ...], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def discover(results_root: Path, dataset: str = "graid"):
    runs = []
    class_rows = []
    for path in sorted(results_root.glob("*/test_metrics.json")):
        metric = read_json(path)
        model = metric.get("model")
        variant = int(metric.get("variant", 0))
        if model not in DETECTORS or variant not in VARIANTS:
            continue
        if metric.get("dataset", "graid") != dataset:
            continue
        row = {k: metric.get(k) for k in RUN_FIELDS}
        row["run_dir"] = path.parent.name
        runs.append(row)
        for name in label_names(dataset, variant):
            info = metric.get("per_class", {}).get(name, {})
            class_rows.append({
                "model": model, "variant": variant, "seed": metric.get("seed"),
                "class_name": name, "ap_50_95": info.get("ap_50_95"),
                "ap_50": info.get("ap_50"), "ground_truth_boxes": info.get("ground_truth_boxes"),
                "run_dir": path.parent.name,
            })
    return runs, class_rows


def aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["variant"])].append(r)
    output = []
    for (model, variant), group in sorted(groups.items(), key=lambda e: (e[0][1], DETECTORS.index(e[0][0]))):
        result = {"model": model, "variant": variant, "n_runs": len(group)}
        for metric in METRICS:
            valid = [as_num(r.get(metric)) for r in group]
            valid = [v for v in valid if v is not None]
            result[f"{metric}_mean"] = round(mean(valid), 6) if valid else None
            result[f"{metric}_std"] = round(stdev(valid), 6) if len(valid) >= 2 else None
        output.append(result)
    return output


def save_figure(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()


def plot_main(summaries: list[dict], folder: Path, variant: int):
    lookup = {(r["model"], r["variant"]): r for r in summaries}
    models = [m for m in DETECTORS if (m, variant) in lookup]
    if not models:
        return
    labels = ["COCO AP50:95", "COCO AP50", "AP small", "AP medium", "AP large"]
    metrics = list(METRICS)
    x = np.arange(len(metrics))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, name in enumerate(models):
        rec = lookup[(name, variant)]
        values = [as_num(rec.get(m + "_mean")) for m in metrics]
        ys = [np.nan if v is None else v for v in values]
        pos = x - 0.4 + (i + 0.5) * width
        bars = ax.bar(pos, ys, width=width, label=name)
        for bar, v in zip(bars, values):
            if v is not None:
                ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width()/2, v),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Average Precision")
    ax.set_title(f"Detekcja: {variant} kategorii | wyniki testowe (COCO)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_figure(folder / f"main_metrics_v{variant}")


def plot_per_class(class_rows: list[dict], folder: Path, variant: int, dataset: str):
    names = label_names(dataset, variant)
    groups = defaultdict(list)
    for rec in class_rows:
        if rec["variant"] == variant:
            groups[(rec["model"], rec["class_name"])].append(rec)
    models = [m for m in DETECTORS if any((m, n) in groups for n in names)]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(max(9, variant * 2.4), 5))
    x = np.arange(len(names))
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        values = []
        for name in names:
            vals = [as_num(e["ap_50_95"]) for e in groups.get((model, name), [])]
            vals = [v for v in vals if v is not None]
            values.append(mean(vals) if vals else float("nan"))
        pos = x - 0.4 + (i + 0.5) * width
        ax.bar(pos, values, width=width, label=model)
    ax.set_xticks(x, [n.replace("_", " ") for n in names], rotation=15)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("COCO AP50:95")
    ax.set_title(f"AP według rodzaju uszkodzenia — wariant {variant}")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_figure(folder / f"per_class_ap_v{variant}")


def load_history(run_dir: Path):
    # Torchvision's own history.csv or Ultralytics' results.csv.
    candidates = (run_dir / "history.csv", run_dir / "results.csv")
    for path in candidates:
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as fh:
                raw_rows = list(csv.DictReader(fh))
            rows = [{key.strip(): value for key, value in rec.items()} for rec in raw_rows]
            result = []
            for i, rec in enumerate(rows, 1):
                epoch = as_num(rec.get("epoch"))
                # Ultralytics history epoch counter is 1-based in current versions.
                epoch = int(epoch) if epoch is not None else i
                if "val_map_50_95" in rec:
                    ap = as_num(rec.get("val_map_50_95"))
                else:
                    ap = as_num(rec.get("metrics/mAP50-95(B)"))
                if ap is not None:
                    result.append((epoch, ap))
            return result
    return []


def plot_learning_curves(root: Path, runs: list[dict], folder: Path, variant: int):
    rows = [r for r in runs if r["variant"] == variant]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False
    for row in rows:
        history = load_history(root / row["run_dir"])
        if not history:
            continue
        x, y = zip(*history)
        ax.plot(x, y, marker="o", markersize=3,
                label=f"{row['model']} / seed {row['seed']}")
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_ylabel("Walidacja AP50:95")
    ax.set_xlabel("Epoka")
    ax.set_title(f"Krzywe walidacyjne — wariant {variant} (uwaga: implementacje walidatorów różne)")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    save_figure(folder / f"validation_curves_v{variant}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--dataset", choices=("graid", "own"), default="graid")
    args = p.parse_args()
    root = (args.results_root or PROJECT_ROOT / ("results/detection_own" if args.dataset == "own" else "results/detection")).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Nie ma folderu: {root}")
    runs, classes = discover(root, args.dataset)
    if not runs:
        raise FileNotFoundError(
            f"Brak plików test_metrics.json w {root}. Najpierw uruchom evaluate_detection.py"
        )
    summary = aggregate(runs)
    write_csv(root / "comparison_runs.csv", RUN_FIELDS, runs)
    fields = ["model", "variant", "n_runs"]
    for m in METRICS:
        fields.extend((f"{m}_mean", f"{m}_std"))
    write_csv(root / "comparison_summary.csv", fields, summary)
    write_csv(root / "per_class_ap.csv", ("model", "variant", "seed", "class_name",
              "ap_50_95", "ap_50", "ground_truth_boxes", "run_dir"), classes)
    folder = root / "comparison_plots"
    for variant in ((3,) if args.dataset == "own" else VARIANTS):
        plot_main(summary, folder, variant)
        plot_per_class(classes, folder, variant, args.dataset)
        plot_learning_curves(root, runs, folder, variant)
    report = ["# Detection results (COCOeval bounding boxes)", "",
              "Same pycocotools implementation for final evaluation of all detectors.",
              "Checkpoint selection: YOLO built-in validation fitness vs Torchvision COCO AP on validation.",
              "Inference speed is NOT directly comparable between implementations.",
              "", "| Model | Variant | Runs | AP50:95 | AP50 | AP small |", "|---|---:|---:|---:|---:|---:|"]
    for rec in summary:
        def fmt(key):
            v = rec.get(key)
            return f"{v:.4f}" if v is not None else "N/A"
        report.append(f"| {rec['model']} | {rec['variant']} | {rec['n_runs']} | "
                      f"{fmt('map_50_95_mean')} | {fmt('map_50_mean')} | {fmt('ap_small_mean')} |")
    (root / "comparison_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Gotowe: {len(runs)} ewaluacji z {root}")
    print(f"CSV: comparison_runs.csv, comparison_summary.csv, per_class_ap.csv")
    print(f"Wykresy: {folder}")
    missing = [(name, variant) for variant in ((3,) if args.dataset == "own" else VARIANTS) for name in DETECTORS
               if not any(r['model'] == name and r['variant'] == variant for r in runs)]
    if missing:
        print(f"UWAGA: brak wyników: {missing}")


if __name__ == "__main__":
    main()
