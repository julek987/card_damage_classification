"""Compare all six multi-label classification setups and generate thesis figures.

Expected project layout:
  results/comparison_runs.csv
  results/comparison_summary.csv
  results/<run>/test_metrics.json
  results/<run>/history.csv

Usage (from project root):
  python src/plot_all_comparisons.py
  python src/plot_all_comparisons.py --results-root results --format both

This script NEVER retrains, re-evaluates, or modifies model outputs. It reads
existing TEST metrics and histories, and writes new figures/reports only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("resnet50", "efficientnet_b0", "convnext_tiny")
VARIANTS = (3, 5)
DISPLAY = {
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
}
MAIN_METRICS = (
    ("macro_f1", "Macro-F1"),
    ("micro_f1", "Micro-F1"),
    ("macro_average_precision", "Macro-AP"),
)
OTHER_METRICS = (
    ("macro_precision", "Macro-Precision"),
    ("macro_recall", "Macro-Recall"),
    ("subset_accuracy", "Exact-match accuracy"),
)
PREFERRED_CLASSES = {
    3: ("scratch", "crease_tear", "wear"),
    5: ("crease", "scratch", "tear", "corner_wear", "edge_wear"),
}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run: python src/compare_results.py")
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def numeric(value) -> float:
    if value is None or str(value).strip().lower() in ("", "none", "nan", "null"):
        return float("nan")
    try:
        return float(value)
    except (ValueError, TypeError):
        return float("nan")


def int_variant(raw) -> int | None:
    try:
        value = int(float(raw))
    except (ValueError, TypeError):
        return None
    return value if value in VARIANTS else None


def save_figure(fig, path: Path, formats: str, dpi: int):
    for extension in (("png", "pdf") if formats == "both" else (formats,)):
        fig.savefig(path.with_suffix("." + extension), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def label_bar_values(axis, bars, digits=3):
    for bar in bars:
        height = bar.get_height()
        if np.isfinite(height):
            axis.annotate(f"{height:.{digits}f}",
                          (bar.get_x() + bar.get_width() / 2, height),
                          xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8)


def check_summary(summary: list[dict], runs: list[dict]):
    expected = {(v, m) for v in VARIANTS for m in MODELS}
    present = {(int_variant(r.get("variant")), r.get("model")) for r in summary}
    missing = expected - present
    if missing:
        msg = ", ".join(f"{m}/v{v}" for v, m in sorted(missing))
        raise ValueError(f"Missing setup(s) in comparison_summary.csv: {msg}. "
                         "Evaluate every model on test, then rerun compare_results.py.")
    duplicate = [k for k in expected if sum((int_variant(r.get("variant")), r.get("model")) == k
                                            for r in summary) > 1]
    if duplicate:
        raise ValueError(f"Repeated configurations in comparison_summary.csv: {duplicate}")
    run_counts = defaultdict(int)
    for row in runs:
        run_counts[(int_variant(row.get("variant")), row.get("model"))] += 1
    for row in summary:
        key = (int_variant(row.get("variant")), row.get("model"))
        if key in expected and int(numeric(row.get("n_runs"))) != run_counts[key]:
            raise ValueError(f"Run count inconsistent for {key}: regenerate comparison tables")


def plot_grouped_metric_grid(summary_map: dict, metrics: tuple, output: Path,
                             title: str, formats: str, dpi: int):
    fig, axes = plt.subplots(len(VARIANTS), 3,
                             figsize=(15, 4.7 * len(VARIANTS)),
                             constrained_layout=True, squeeze=False)
    for i, variant in enumerate(VARIANTS):
        for j, (field, display) in enumerate(metrics):
            ax = axes[i, j]
            values = [numeric(summary_map[(variant, model)].get(field + "_mean")) for model in MODELS]
            stds = [numeric(summary_map[(variant, model)].get(field + "_std")) for model in MODELS]
            # Single runs have undefined std: deliberately do not draw error bars for them.
            yerr = np.array([s if np.isfinite(s) and s >= 0 else 0.0 for s in stds])
            bars = ax.bar(np.arange(3), np.nan_to_num(values, nan=0.0), width=0.58,
                          yerr=yerr, capsize=4 if np.any(yerr > 0) else 0)
            label_bar_values(ax, bars)
            for k, val in enumerate(values):
                if not np.isfinite(val):
                    bars[k].set_alpha(0.2)
                    ax.text(k, 0.07, "N/A", ha="center", fontsize=9)
            ax.set_xticks(np.arange(3), [DISPLAY[m] for m in MODELS], rotation=12, ha="right")
            ax.set_ylim(0, 1.12)
            ax.set_ylabel(display)
            ax.set_title(f"{variant}-label task — {display}")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            n_runs = [int(numeric(summary_map[(variant, m)].get("n_runs"))) for m in MODELS]
            for k, n in enumerate(n_runs):
                ax.text(k, 0.008, f"n={n}", ha="center", va="bottom", fontsize=7,
                        color="dimgray")
    fig.suptitle(title + " — TEST set (higher is better)", fontsize=14)
    save_figure(fig, output, formats, dpi)


def parse_individual_metrics(runs: list[dict], results_root: Path):
    items = []
    for run in runs:
        variant = int_variant(run.get("variant"))
        model = run.get("model")
        if variant not in VARIANTS or model not in MODELS:
            continue
        run_name = run.get("run", "").strip()
        if not run_name or Path(run_name).name != run_name:
            print(f"Warning: unsafe or missing run folder: {run_name!r}")
            continue
        run_dir = results_root / run_name
        metric_path = run_dir / "test_metrics.json"
        if not metric_path.is_file():
            print(f"Warning: missing {metric_path}; per-class plots will be incomplete")
            continue
        payload = json.loads(metric_path.read_text(encoding="utf-8"))
        if payload.get("split") != "test" or int_variant(payload.get("variant")) != variant or payload.get("model") != model:
            print(f"Warning: unexpected TEST metric metadata in {metric_path}; skipping")
            continue
        class_dict = payload.get("per_class") or {}
        if not isinstance(class_dict, dict):
            print(f"Warning: invalid per_class in {metric_path}; skipping")
            continue
        for cls, vals in class_dict.items():
            items.append({"variant": variant, "model": model, "run": run_name,
                          "class": cls, "f1": numeric(vals.get("f1")),
                          "average_precision": numeric(vals.get("average_precision")),
                          "precision": numeric(vals.get("precision")),
                          "recall": numeric(vals.get("recall")),
                          "positive_test_images": numeric(vals.get("support_positive"))})
    return items


def aggregated_per_class(per_class_rows, output_dir: Path, formats: str, dpi: int):
    grouped = defaultdict(list)
    for row in per_class_rows:
        grouped[(row["variant"], row["class"], row["model"])].append(row)
    output_rows = []
    for (variant, cls, model), group in sorted(grouped.items()):
        rec = {"variant": variant, "class": cls, "model": model, "n_runs": len(group)}
        for key in ("f1", "average_precision", "precision", "recall", "positive_test_images"):
            vals = [r[key] for r in group if np.isfinite(r[key])]
            rec[key + "_mean"] = mean(vals) if vals else ""
            rec[key + "_std"] = stdev(vals) if len(vals) > 1 else ""
        output_rows.append(rec)
    if output_rows:
        with (output_dir / "per_class_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
            writer.writeheader()
            writer.writerows(output_rows)

    lookup = {(int(r["variant"]), r["class"], r["model"]): r for r in output_rows}
    for variant in VARIANTS:
        present = {key[1] for key in lookup if key[0] == variant}
        if present == set(PREFERRED_CLASSES.get(variant, ())):
            classes = PREFERRED_CLASSES[variant]
        elif present == {"scratch", "crease", "whitening"}:
            classes = ("scratch", "crease", "whitening")
        else:
            classes = tuple(sorted(present))
        if not classes:
            continue
        for field, display, file_name in (("f1", "F1", "per_class_f1"),
                                          ("average_precision", "Average Precision", "per_class_ap")):
            fig, ax = plt.subplots(figsize=(max(9, len(classes) * 2.2), 5.8), constrained_layout=True)
            x = np.arange(len(classes))
            width = 0.25
            for m_index, model in enumerate(MODELS):
                heights = []
                errs = []
                for cls in classes:
                    record = lookup.get((variant, cls, model), {})
                    heights.append(numeric(record.get(field + "_mean")))
                    sd = numeric(record.get(field + "_std"))
                    errs.append(sd if np.isfinite(sd) else 0.0)
                positions = x + (m_index - 1) * width
                bars = ax.bar(positions, np.nan_to_num(heights, nan=0.0), width,
                              yerr=errs, capsize=3 if max(errs, default=0) > 0 else 0,
                              label=DISPLAY[model])
                for k, val in enumerate(heights):
                    if not np.isfinite(val):
                        bars[k].set_alpha(0.18)
                        ax.annotate("N/A", (positions[k], 0.02), ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x, [cls.replace("_", " ") for cls in classes])
            ax.set_ylim(0, 1.08)
            ax.set_ylabel(display)
            ax.set_title(f"TEST per-class {display} — {variant}-label task")
            ax.legend(loc="upper right")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            if field == "average_precision":
                ax.text(0.01, -0.16, "N/A = undefined AP (e.g. no positive test examples); not zero.",
                        transform=ax.transAxes, fontsize=9, color="dimgray")
            save_figure(fig, output_dir / f"{file_name}_v{variant}", formats, dpi)
    return output_rows


def training_curves(runs: list[dict], results_root: Path, output_dir: Path,
                    formats: str, dpi: int):
    histories = defaultdict(lambda: defaultdict(list))
    for run in runs:
        variant = int_variant(run.get("variant"))
        model = run.get("model")
        if variant not in VARIANTS or model not in MODELS:
            continue
        run_name = run.get("run", "").strip()
        if Path(run_name).name != run_name or not run_name:
            continue
        path = results_root / run_name / "history.csv"
        if not path.is_file():
            continue
        for epoch in read_csv(path):
            e = numeric(epoch.get("epoch"))
            if not np.isfinite(e):
                continue
            for col in ("valid_macro_ap", "train_loss", "valid_loss"):
                value = numeric(epoch.get(col))
                if np.isfinite(value):
                    histories[(variant, col, model)][int(e)].append(value)
    for variant in VARIANTS:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), constrained_layout=True)
        for ax, field, label in ((axes[0], "valid_macro_ap", "Validation macro-AP"),
                                 (axes[1], "valid_loss", "Validation BCE loss")):
            drew_any = False
            for model in MODELS:
                data = histories.get((variant, field, model), {})
                if not data:
                    continue
                epoch_nums = sorted(data)
                values = [mean(data[e]) for e in epoch_nums]
                line, = ax.plot(epoch_nums, values, marker="o", ms=3,
                                label=DISPLAY[model]); drew_any = True
                if any(len(data[e]) > 1 for e in epoch_nums):
                    sds = [stdev(data[e]) if len(data[e]) > 1 else 0.0 for e in epoch_nums]
                    ax.fill_between(epoch_nums,
                                    np.array(values) - np.array(sds),
                                    np.array(values) + np.array(sds),
                                    color=line.get_color(), alpha=0.10)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(label)
            ax.set_title(label)
            ax.grid(alpha=0.2)
            if field == "valid_macro_ap":
                ax.set_ylim(0, 1.02)
            if drew_any:
                ax.legend()
            else:
                ax.text(.5, .5, "No history.csv files", ha="center", va="center", transform=ax.transAxes)
        fig.suptitle(f"Training histories — {variant}-label task (mean across available runs)", fontsize=13)
        save_figure(fig, output_dir / f"training_curves_v{variant}", formats, dpi)


def performance_and_speed(runs: list[dict], output_dir: Path, formats: str, dpi: int):
    # Times are meaningful only for runs measured on the same hardware and batch settings.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    plotted = False
    for idx, variant in enumerate(VARIANTS):
        ax = axes[idx]
        for model in MODELS:
            rows = [r for r in runs if int_variant(r.get("variant")) == variant and r.get("model") == model]
            xvals = [1000 * numeric(r.get("forward_seconds_per_image")) for r in rows]
            yvals = [numeric(r.get("macro_average_precision")) for r in rows]
            pairs = [(x, y) for x, y in zip(xvals, yvals) if np.isfinite(x) and np.isfinite(y)]
            if pairs:
                ax.scatter([p[0] for p in pairs], [p[1] for p in pairs],
                           label=DISPLAY[model], s=55, alpha=0.75)
                plotted = True
        ax.set_title(f"{variant}-label task")
        ax.set_xlabel("Forward-pass time per image (ms)")
        ax.set_ylabel("Test macro-AP")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(loc="best") if ax.has_data() else None
    fig.suptitle("Accuracy vs inference speed (hardware/batch must be comparable)")
    if plotted:
        save_figure(fig, output_dir / "speed_vs_macro_ap", formats, dpi)
    else:
        plt.close(fig)


def write_report(output_dir: Path, summary_map: dict, n_per_class: int):
    text = ["# Model comparison (TEST)", "",
            "Each row is a model in a DIFFERENT label task. Compare architectures WITHIN variant.",
            "Means are computed across runs/seeds; standard deviation requires at least 2 runs.",
            "", "| Task | Model | Runs | Macro-F1 | Micro-F1 | Macro-AP | Macro-Precision | Macro-Recall |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        for model in MODELS:
            row = summary_map[(variant, model)]
            values = []
            for key in ("macro_f1", "micro_f1", "macro_average_precision", "macro_precision", "macro_recall"):
                score = numeric(row.get(key + "_mean"))
                sd = numeric(row.get(key + "_std"))
                if not np.isfinite(score):
                    values.append("N/A")
                elif np.isfinite(sd):
                    values.append(f"{score:.4f} ± {sd:.4f}")
                else:
                    values.append(f"{score:.4f}")
            text.append(f"| {variant} labels | {DISPLAY[model]} | {row.get('n_runs','?')} | " + " | ".join(values) + " |")
    text += ["", "## Interpretation notes", "",
             "- Macro-F1: unweighted average of each label's F1 after applying thresholds selected on VALID.",
             "- Micro-F1: pool TP/FP/FN across labels before calculating F1; prevalent classes influence it more.",
             "- Macro-AP: unweighted average of defined class-wise Average Precision scores; threshold-independent.",
             "- Macro-Precision: unweighted average of label-wise precision; penalizes false positives.",
             "- Macro-Recall: unweighted average of label-wise recall; penalizes missed positives.",
             "- Exact-match/subset accuracy: proportion of cards for which ALL labels match simultaneously.",
             "- Undefined per-class AP (missing positive or negative test class) is displayed as N/A, never zero.",
             "- Missing standard deviation means one run (or no valid values), not zero variability.",
             "- If you have inspected TEST outcomes already, avoid tuning thresholds/hyperparameters using TEST.",
             "- Inference times exclude image decoding and should only be compared under the same device/batch settings.",
             "- Training curves from different runs may have different lengths due to early stopping; "
             "late-epoch means reflect surviving runs only.",
             "", f"Individual class-run observations loaded: {n_per_class}.", ""]
    (output_dir / "comparison_report.md").write_text("\n".join(text), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--format", choices=("png", "pdf", "both"), default="both")
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    root = args.results_root
    out = args.output_dir or root / "comparison_plots"
    summary = read_csv(root / "comparison_summary.csv")
    runs = read_csv(root / "comparison_runs.csv")
    # Personal cards have only the 3-class configuration, unlike Graid (3 and 5).
    # Do not silently mix comparisons from different datasets in the same results root.
    datasets = {row.get("dataset_kind") or "graid" for row in summary}
    if len(datasets) != 1:
        raise ValueError(f"Mixed datasets in {root}: {sorted(datasets)}. "
                         "Use a separate --results-root for each dataset.")
    available = tuple(sorted({int_variant(row.get("variant")) for row in summary
                              if int_variant(row.get("variant")) is not None}))
    if not available:
        raise ValueError("No valid class variants in comparison_summary.csv")
    global VARIANTS
    VARIANTS = available
    check_summary(summary, runs)
    summary_map = {(int_variant(r.get("variant")), r.get("model")): r for r in summary}
    out.mkdir(parents=True, exist_ok=True)

    plot_grouped_metric_grid(summary_map, MAIN_METRICS, out / "main_metrics",
                             "Core comparison", args.format, args.dpi)
    plot_grouped_metric_grid(summary_map, OTHER_METRICS, out / "additional_metrics",
                             "Precision, recall and exact match", args.format, args.dpi)
    per_class = parse_individual_metrics(runs, root)
    if per_class:
        aggregated_per_class(per_class, out, args.format, args.dpi)
    else:
        print("Warning: no per-class TEST metrics found; skipping per-class plots")
    training_curves(runs, root, out, args.format, args.dpi)
    performance_and_speed(runs, out, args.format, args.dpi)
    write_report(out, summary_map, len(per_class))
    print(f"Saved plots and tables in: {out.resolve()}")
    for item in sorted(out.iterdir()):
        print(" -", item.name)


if __name__ == "__main__":
    main()
