"""Run 24 additional YOLO trainings (11s/26n/26s, detect+segment, own+Graid, A+B).

From the project root on Windows:
    python src/train_additional_yolo_all.py --dry-run
    python src/train_additional_yolo_all.py
    python src/train_additional_yolo_all.py --skip-completed

A: 15 epochs / patience 5; B: 35 epochs / patience 10.
Own cards: 1024 px + AMP; Graid v6 3 classes: 640 px, no AMP.
Identical LR=1e-4, WD=1e-4, batch=1, seed=42 across all runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALL_MODELS = ("yolo11s", "yolo26n", "yolo26s")
ALL_DATASETS = ("own", "graid")
ALL_EXPERIMENTS = ("A", "B")
ALL_TASKS = ("detection", "segmentation")
CONFIGS = {"A": {"epochs": 15, "patience": 5},
           "B": {"epochs": 35, "patience": 10}}


@dataclass(frozen=True)
class Job:
    dataset: str
    experiment: str
    task: str
    model: str
    size: int
    epochs: int
    patience: int
    amp: bool
    seed: int
    lr: float
    weight_decay: float
    batch_size: int
    device: str
    workers: int
    root: Path
    own_root: Path
    detection_root: Path
    segmentation_root: Path

    @property
    def id(self) -> str:
        return f"{self.dataset}_{self.experiment}_{self.task}_{self.model}_seed{self.seed}"

    @property
    def model_name(self) -> str:
        suffix = "_seg" if self.task == "segmentation" else ""
        own = "own_" if self.dataset == "own" else ""
        return f"{self.model}{suffix}_{own}v3_seed{self.seed}"

    @property
    def task_root(self) -> Path:
        return self.root / f"{self.dataset}_{self.experiment}" / self.task

    @property
    def run_dir(self) -> Path:
        return self.task_root / self.model_name

    @property
    def checkpoint(self) -> Path:
        return self.run_dir / "weights" / "best.pt"

    @property
    def log(self) -> Path:
        return self.root / "logs" / f"{self.id}.log"

    @property
    def trainer_script(self) -> Path:
        if self.task == "detection":
            return PROJECT_ROOT / "src/detection/train_yolo_additional.py"
        return PROJECT_ROOT / "src/segmentation/train_yolo_seg_additional.py"

    @property
    def signature(self) -> dict[str, Any]:
        return {
            "model": self.model, "dataset": self.dataset, "variant": 3,
            "task": self.task, "experiment": self.experiment,
            "image_size": self.size, "epochs": self.epochs,
            "patience": self.patience, "lr": self.lr,
            "weight_decay": self.weight_decay, "batch_size": self.batch_size,
            "seed": self.seed, "device": self.device,
            "amp": self.amp, "workers": self.workers,
            "own_root": str(self.own_root),
            "detection_root": str(self.detection_root),
            "segmentation_root": str(self.segmentation_root),
        }

    def command(self) -> list[str]:
        cmd = [
            sys.executable, str(self.trainer_script),
            "--model", self.model,
            "--dataset", self.dataset, "--variant", "3",
            "--results-root", str(self.task_root),
            "--own-root", str(self.own_root),
            "--data-root", str(self.detection_root if self.task == "detection" else self.segmentation_root),
            "--image-size", str(self.size),
            "--epochs", str(self.epochs), "--patience", str(self.patience),
            "--batch-size", str(self.batch_size),
            "--lr", str(self.lr), "--weight-decay", str(self.weight_decay),
            "--seed", str(self.seed), "--device", self.device,
        ]
        cmd += (["--num-workers"] if self.task == "detection" else ["--workers"])
        cmd += [str(self.workers)]
        if self.amp:
            cmd.append("--amp")
        return cmd


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"suite": "additional_yolo_2026", "created_utc": now_iso(), "runs": {}}


def check_existing_checkpoint(job: Job) -> bool:
    """Never skip a different configuration merely because its best.pt exists."""
    if not job.checkpoint.is_file():
        return False
    config_path = job.run_dir / "run_config.json"
    if not config_path.is_file():
        raise RuntimeError(f"Checkpoint istnieje, ale brak run_config.json: {job.run_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expect_name = job.model + ("_seg" if job.task == "segmentation" else "")
    checks = {
        "model": expect_name,
        "dataset": job.dataset, "variant": 3,
        "image_size": job.size, "epochs": job.epochs,
        "patience": job.patience, "seed": job.seed,
        "batch_size": job.batch_size, "lr": job.lr,
        "weight_decay": job.weight_decay, "amp": job.amp,
    }
    for key, expected in checks.items():
        if config.get(key) != expected:
            raise RuntimeError(
                f"Nie można pominąć {job.id}: zapisany {key}={config.get(key)!r}, "
                f"oczekiwany {expected!r}. Przenieś ten katalog przed ponownym uruchomieniem."
            )
    return True


def preflight(jobs: list[Job]) -> None:
    for script in {job.trainer_script for job in jobs}:
        if not script.is_file():
            raise FileNotFoundError(f"Brak pliku treningowego: {script}")
    if any(job.device.startswith("cuda") for job in jobs):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Brakuje torch. Aktywuj interpreter PyCharm z PyTorch CUDA.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA niedostępna w tym interpreterze. Sprawdź PyTorch CUDA przed treningiem.")
    if any(job.model.startswith("yolo26") for job in jobs):
        try:
            import ultralytics
        except ImportError as exc:
            raise RuntimeError("Brakuje ultralytics: python -m pip install -U ultralytics") from exc
        print(f"Ultralytics: {ultralytics.__version__} (YOLO26 wymaga aktualnego wydania)", flush=True)
    roots_seen: set[tuple[str, str]] = set()
    for job in jobs:
        key = (job.dataset, job.task)
        if key in roots_seen:
            continue
        roots_seen.add(key)
        if job.dataset == "own":
            assert job.own_root
            annotation = job.own_root / "coco/train/_annotations.coco.json"
            task_dir = job.own_root / ("yolo_detection" if job.task == "detection" else "yolo_segmentation")
            needs = [annotation, task_dir / "images/train", task_dir / "labels/train",
                     task_dir / "images/valid", task_dir / "labels/valid"]
        else:
            task_root = job.detection_root if job.task == "detection" else job.segmentation_root
            task_dir = task_root / "detection_3" if job.task == "detection" else task_root / "segmentation_3"
            needs = [task_dir / "annotations/instances_train.json",
                     task_dir / "annotations/instances_valid.json",
                     task_dir / "images/train", task_dir / "labels/train",
                     task_dir / "images/valid", task_dir / "labels/valid"]
        for path in needs:
            if not path.exists():
                raise FileNotFoundError(f"Niekompletne dane {job.dataset}/{job.task}: {path}")


def save_csv(path: Path, summary: dict) -> None:
    columns = ("job", "status", "dataset", "experiment", "task", "model", "image_size",
               "epochs", "patience", "amp", "checkpoint", "log", "duration_seconds", "error")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for name, rec in summary["runs"].items():
            sig = rec.get("signature", {})
            writer.writerow({
                "job": name, "status": rec.get("status"),
                "dataset": sig.get("dataset"), "experiment": sig.get("experiment"),
                "task": sig.get("task"), "model": sig.get("model"),
                "image_size": sig.get("image_size"), "epochs": sig.get("epochs"),
                "patience": sig.get("patience"), "amp": sig.get("amp"),
                "checkpoint": rec.get("checkpoint"), "log": rec.get("log"),
                "duration_seconds": rec.get("duration_seconds"), "error": rec.get("error"),
            })


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=ALL_DATASETS, default=list(ALL_DATASETS))
    p.add_argument("--experiments", nargs="+", choices=ALL_EXPERIMENTS, default=list(ALL_EXPERIMENTS))
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    p.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    p.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results/expanded_yolo")
    p.add_argument("--own-root", type=Path, default=PROJECT_ROOT / "data/processed/wlasne_karty_v1")
    p.add_argument("--detection-root", type=Path, default=PROJECT_ROOT / "data/processed/detection")
    p.add_argument("--segmentation-root", type=Path, default=PROJECT_ROOT / "data/processed/segmentation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--image-size-own", type=int, default=1024)
    p.add_argument("--image-size-graid", type=int, default=640)
    p.add_argument("--no-amp-own", action="store_true", help="Disable AMP on own-card YOLO trainings")
    p.add_argument("--amp-graid", action="store_true", help="Enable AMP on Graid YOLO trainings")
    p.add_argument("--dry-run", action="store_true", help="Print commands without training or creating files")
    p.add_argument("--skip-completed", action="store_true", help="Skip only matching finished checkpoints")
    p.add_argument("--continue-on-error", action="store_true", help="Continue remaining jobs if one fails")
    a = p.parse_args()
    if a.seed < 0 or a.workers < 0 or a.batch_size < 1:
        p.error("Niepoprawny seed, workers lub batch-size")
    if a.lr <= 0 or a.weight_decay < 0:
        p.error("lr musi być dodatni, a weight-decay nieujemne")
    for size in (a.image_size_own, a.image_size_graid):
        if size < 32 or size % 32:
            p.error("Rozdzielczości muszą być dodatnimi wielokrotnościami 32")

    root = a.results_root.resolve()
    own_root = a.own_root.resolve()
    det_root = a.detection_root.resolve()
    seg_root = a.segmentation_root.resolve()
    jobs = [
        Job(
            dataset=dataset, experiment=experiment, task=task, model=model,
            size=a.image_size_own if dataset == "own" else a.image_size_graid,
            epochs=CONFIGS[experiment]["epochs"],
            patience=CONFIGS[experiment]["patience"],
            amp=(not a.no_amp_own) if dataset == "own" else a.amp_graid,
            seed=a.seed, lr=a.lr, weight_decay=a.weight_decay, batch_size=a.batch_size,
            device=a.device, workers=a.workers, root=root, own_root=own_root,
            detection_root=det_root, segmentation_root=seg_root,
        )
        for dataset in ALL_DATASETS if dataset in a.datasets
        for experiment in ALL_EXPERIMENTS if experiment in a.experiments
        for task in ALL_TASKS if task in a.tasks
        for model in ALL_MODELS if model in a.models
    ]
    if a.dry_run:
        print(f"DRY RUN | {len(jobs)} trainings; no files created")
        for i, job in enumerate(jobs, 1):
            print(f"\n[{i:02}/{len(jobs)}] {job.id}\n  "+subprocess.list2cmdline(job.command()))
            print(f"  checkpoint: {job.checkpoint}")
        return 0

    preflight(jobs)
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "experiment_summary.json"
    summary = read_json(summary_path)
    done = 0
    failed = 0
    for i, job in enumerate(jobs, 1):
        print(f"\n{'=' * 78}\n[{i}/{len(jobs)}] {job.id}\n{'=' * 78}", flush=True)
        if job.run_dir.exists():
            if a.skip_completed and check_existing_checkpoint(job):
                print(f"SKIP (checkpoint verified): {job.checkpoint}", flush=True)
                summary["runs"][job.id] = {
                    "status": "success", "source": "existing_checkpoint",
                    "signature": job.signature, "checkpoint": str(job.checkpoint),
                    "log": str(job.log), "finished_utc": now_iso(),
                }
                atomic_json(summary_path, summary)
                save_csv(root / "experiment_summary.csv", summary)
                done += 1
                continue
            raise FileExistsError(
                f"Katalog {job.run_dir} istnieje. Nie nadpisuję. "
                "Jeśli trening został ukończony, użyj --skip-completed. "
                "Jeśli był przerwany, najpierw przenieś lub zmień nazwę jego katalogu."
            )
        job.log.parent.mkdir(parents=True, exist_ok=True)
        summary["runs"][job.id] = {
            "status": "running", "signature": job.signature,
            "checkpoint": str(job.checkpoint), "run_directory": str(job.run_dir),
            "log": str(job.log), "command": job.command(), "started_utc": now_iso(),
        }
        atomic_json(summary_path, summary)
        save_csv(root / "experiment_summary.csv", summary)
        start = time.monotonic()
        code = None
        error = None
        process = None
        try:
            with job.log.open("w", encoding="utf-8") as log:
                log.write("COMMAND: " + subprocess.list2cmdline(job.command()) + "\n")
                log.flush()
                process = subprocess.Popen(
                    job.command(), cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                )
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
        except KeyboardInterrupt:
            error = "Przerwano ręcznie (Ctrl+C)"
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if process and process.poll() is None:
                process.kill()
                process.wait()
        elapsed = round(time.monotonic() - start, 1)
        success = (code == 0 and job.checkpoint.is_file() and error is None)
        if not success and error is None:
            error = f"Kod wyjścia={code}, checkpoint obecny={job.checkpoint.is_file()}"
        summary["runs"][job.id].update({
            "status": "success" if success else "interrupted" if code is None and error and error.startswith("Przerwano") else "failed",
            "return_code": code, "duration_seconds": elapsed,
            "checkpoint_present": job.checkpoint.is_file(),
            "finished_utc": now_iso(), "error": error,
        })
        atomic_json(summary_path, summary)
        save_csv(root / "experiment_summary.csv", summary)
        if success:
            done += 1
            print(f"SUCCESS ({elapsed:.1f} s): {job.id}", flush=True)
        else:
            failed += 1
            print(f"FAILED: {job.id} | {error}\nLog: {job.log}", flush=True)
            if error == "Przerwano ręcznie (Ctrl+C)" or not a.continue_on_error:
                break

    print(f"\nSUMMARY: successful/skipped={done}; failed={failed}; selected={len(jobs)}")
    print(f"Summary: {summary_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
