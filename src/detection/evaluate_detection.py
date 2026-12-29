"""Unified COCO bounding-box evaluation for YOLO11n / Faster R-CNN / RetinaNet.

Use the SAME pycocotools COCOeval evaluator for all 3 detectors, including
negative images. COCO IDs: 1..K, YOLO class IDs: 0..K-1.

    python src/detection/evaluate_detection.py --run-dir results/detection/yolo11n_v3_seed42
    python src/detection/evaluate_detection.py --run-dir results/detection/fasterrcnn_v3_seed42

Default split is TEST; a run's test metrics file cannot be silently overwritten.
Do not use TEST results to select hyperparameters or training checkpoints.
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
    collate_detection, detection_dir, predict_torchvision, read_json,
    select_device, write_json,
)


def predict_yolo(run_dir: Path, ds: CocoDetectionDataset, device: torch.device,
                 image_size: int, nms_threshold: float, score_threshold: float,
                 max_detections: int) -> tuple[list[dict], float, int]:
    from ultralytics import YOLO

    weights = run_dir / "weights" / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Brak checkpointu YOLO: {weights}")
    model = YOLO(str(weights))
    yolo_device = "0" if device.type == "cuda" else str(device)
    preds = []
    elapsed = 0.0
    for idx, info in enumerate(ds.images):
        path = ds.image_path(info)
        if device.type == "cuda":
            torch.cuda.synchronize()
        begin = perf_counter()
        res = model.predict(
            source=str(path), device=yolo_device, imgsz=image_size,
            conf=score_threshold, iou=nms_threshold, max_det=max_detections,
            verbose=False, save=False, augment=False, half=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += perf_counter() - begin
        boxes = res[0].boxes
        if boxes is not None:
            coords = boxes.xyxy.detach().cpu().tolist()
            classes = boxes.cls.detach().cpu().tolist()
            scores = boxes.conf.detach().cpu().tolist()
            for (x1, y1, x2, y2), klass, score in zip(coords, classes, scores):
                klass_id = int(klass) + 1
                if klass_id not in ds.category_ids:
                    raise ValueError(f"Niewłaściwa klasa YOLO {klass_id}: {path}")
                x1, y1 = max(0., x1), max(0., y1)
                x2, y2 = min(info["width"], x2), min(info["height"], y2)
                if x2 <= x1 or y2 <= y1 or not math.isfinite(float(score)):
                    continue
                preds.append({"image_id": int(info["id"]), "category_id": klass_id,
                              "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
        if (idx + 1) % 100 == 0:
            print(f"YOLO predictions: {idx + 1}/{len(ds)}", flush=True)
    return preds, elapsed, len(ds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/detection")
    p.add_argument("--dataset", choices=("graid", "own"), default=None, help="Default: checkpoint dataset")
    p.add_argument("--own-root", type=Path, default=PROJECT_ROOT / "data/processed/wlasne_karty_v1")
    p.add_argument("--split", choices=("valid", "test"), default="test")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=1, help="Torchvision inference batch size")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="Allow replacing existing metrics")
    args = p.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        p.error("batch-size musi być dodatni, num-workers nieujemne")

    run_dir = args.run_dir.resolve()
    config = read_json(run_dir / "run_config.json")
    model_name = config["model"]
    variant = int(config["variant"])
    size = int(config["image_size"])
    dataset_name = config.get("dataset", "graid")
    if args.dataset is not None and args.dataset != dataset_name:
        p.error(f"Checkpoint is for dataset={dataset_name!r}, but --dataset={args.dataset!r}")
    dataset_root = detection_dir(variant, args.data_root, dataset_name, args.own_root)
    dataset = CocoDetectionDataset(dataset_root, args.split)
    if config["labels"] != dataset.names:
        raise ValueError("Nazwy lub kolejność etykiet nie zgadzają się z checkpointem")
    output_metrics = run_dir / f"{args.split}_metrics.json"
    output_preds = run_dir / f"{args.split}_predictions.coco.json"
    if output_metrics.exists() and not args.overwrite:
        raise FileExistsError(f"Ewaluacja już istnieje: {output_metrics}; użyj --overwrite")
    device = select_device(args.device)
    threshold = float(config.get("score_threshold", 0.001))
    nms = float(config.get("nms_threshold", 0.7))
    max_det = int(config.get("max_detections_per_img", 100))
    print(f"EVAL | model={model_name} v{variant} | split={args.split} "
          f"| images={len(dataset)} | device={device}", flush=True)

    if model_name in ("yolo11n", "yolo11s", "yolo26n", "yolo26s"):
        preds, infer_seconds, count = predict_yolo(
            run_dir, dataset, device, size, nms, threshold, max_det)
        time_method = "wall_time_per_image_including_YOLO_preprocess_postprocess"
    elif model_name in ("fasterrcnn", "retinanet"):
        checkpoint_path = run_dir / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (checkpoint["config"]["model"] != model_name
                or checkpoint["config"]["variant"] != variant
                or checkpoint["config"].get("dataset", "graid") != dataset_name):
            raise ValueError("Niezgodny checkpoint")
        model = build_torchvision_model(
            model_name, len(dataset.names), pretrained=False, image_size=size)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model = model.to(device)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_detection,
            pin_memory=device.type == "cuda",
        )
        preds, infer_seconds, count = predict_torchvision(model, loader, device)
        time_method = "forward_pass_only_tensors_preloaded_per_batch"
    else:
        raise ValueError(f"Unknown model in run_config.json: {model_name}")

    metric = coco_eval(dataset.annotation_file, preds)
    metric.update({
        "model": model_name, "dataset": dataset_name, "variant": variant, "seed": config["seed"],
        "split": args.split, "image_size": size, "device": str(device),
        "inference_seconds": round(infer_seconds, 4),
        "inference_ms_per_image": round(infer_seconds * 1000 / max(1, count), 4),
        "inference_time_method": time_method,
        "note": "Cross-model time values are NOT directly comparable: YOLO includes preprocessing/postprocessing",
        "evaluator": "pycocotools.COCOeval bbox; maxDets=[1,10,100]",
    })
    write_json(output_preds, preds)
    write_json(output_metrics, metric)
    print(f"COCO AP50-95={metric['map_50_95']} | AP50={metric['map_50']} ")
    print(f"Saved: {output_metrics} and {output_preds}")


if __name__ == "__main__":
    main()
