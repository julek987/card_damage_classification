"""Collect TEST metrics of completed runs into a compact comparison table.

Run from project root:
    python src/compare_results.py
Only runs with test_metrics.json are included; this never runs inference.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

FIELDS = ("dataset_kind", "variant", "model", "seed", "run", "best_epoch", "macro_f1", "micro_f1",
          "macro_average_precision", "macro_precision", "macro_recall",
          "subset_accuracy", "forward_seconds_per_image", "n_images")
METRICS = ("macro_f1", "micro_f1", "macro_average_precision", "macro_precision",
           "macro_recall", "subset_accuracy")


def write_csv(path: Path, records: list[dict], cols: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args()
    records = []
    for path in sorted(args.results_root.glob("*/test_metrics.json")):
        config_path = path.parent / "config.json"
        if not config_path.exists():
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        row = {field: metrics.get(field) for field in FIELDS}
        row.update({"dataset_kind": metrics.get("dataset_kind", config.get("dataset_kind", "graid")),
                    "variant": metrics.get("variant"), "model": metrics.get("model"),
                    "seed": config.get("seed"), "run": path.parent.name,
                    "best_epoch": metrics.get("best_epoch")})
        records.append(row)
    if not records:
        print("No test_metrics.json + config.json pairs found. Evaluate checkpoints first.")
        return
    records.sort(key=lambda r: (str(r["dataset_kind"]), int(r["variant"]),
                                str(r["model"]), int(r["seed"])))
    args.results_root.mkdir(parents=True, exist_ok=True)
    detailed = args.results_root / "comparison_runs.csv"
    write_csv(detailed, records, list(FIELDS))
    groups = {}
    for r in records:
        groups.setdefault((r["dataset_kind"], r["variant"], r["model"]), []).append(r)
    summary = []
    for (dataset_kind, variant, model), group in sorted(groups.items()):
        row = {"dataset_kind": dataset_kind, "variant": variant,
               "model": model, "n_runs": len(group)}
        for metric in METRICS:
            vals = [float(r[metric]) for r in group if r[metric] is not None]
            row[f"{metric}_mean"] = mean(vals) if vals else ""
            row[f"{metric}_std"] = stdev(vals) if len(vals) > 1 else ""
        summary.append(row)
    columns = ["dataset_kind", "variant", "model", "n_runs"]
    for metric in METRICS:
        columns += [f"{metric}_mean", f"{metric}_std"]
    aggregate = args.results_root / "comparison_summary.csv"
    write_csv(aggregate, summary, columns)
    print(f"Saved {len(records)} runs to {detailed}")
    print(f"Saved {len(summary)} architecture/variant groups to {aggregate}")
    print("Note: std is undefined for a single run; results are not paired statistical tests.")


if __name__ == "__main__":
    main()
