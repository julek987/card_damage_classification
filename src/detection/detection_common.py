"""Shared helpers for Graid and own-card COCO object detection experiments.

Generated detection datasets are expected at:
    data/processed/detection/detection_{3,5}/
with images/{train,valid,test} and annotations/instances_{split}.json.

COCO categories are 1-based; index 0 is reserved as background for Torchvision.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "valid", "test")
VARIANTS = (3, 5)
NAMES = {
    3: ("scratch", "crease_tear", "wear"),
    5: ("crease", "scratch", "tear", "corner_wear", "edge_wear"),
}
OWN_NAMES = ("scratch", "crease", "whitening")
DETECTORS = ("yolo11n", "yolo11s", "yolo26n", "yolo26s", "fasterrcnn", "retinanet")


def label_names(dataset: str, variant: int) -> list[str]:
    if dataset == "own":
        if variant != 3:
            raise ValueError("Własny dataset ma dokładnie 3 klasy; użyj --variant 3")
        return list(OWN_NAMES)
    if dataset == "graid" and variant in NAMES:
        return list(NAMES[variant])
    raise ValueError(f"Nieprawidłowy dataset/wariant: {dataset}/{variant}")


def detection_dir(variant: int, data_root: Path | None = None,
                  dataset: str = "graid", own_root: Path | None = None) -> Path:
    """Return Graid's detection_<variant>/ or own cards' coco/ folder."""
    label_names(dataset, variant)
    if dataset == "own":
        base = Path(own_root) if own_root is not None else PROJECT_ROOT / "data/processed/wlasne_karty_v1"
        result = (base / "coco").resolve()
        annotations = result / "train" / "_annotations.coco.json"
    else:
        root = Path(data_root) if data_root else PROJECT_ROOT / "data/processed/detection"
        result = (root / f"detection_{variant}").resolve()
        annotations = result / "annotations" / "instances_train.json"
    if not annotations.is_file():
        raise FileNotFoundError(f"Nie znaleziono anotacji: {annotations}")
    return result


def image_path_for_coco(dataset_root: Path, split: str, file_name: str) -> Path:
    """Resolve images for both supported COCO layouts."""
    root = Path(dataset_root)
    if (root / "annotations" / f"instances_{split}.json").is_file():
        return root / "images" / split / file_name
    return root / split / file_name


def make_yolo_yaml(own_root: Path, run_dir: Path, task: str,
                   names: list[str]) -> Path:
    """Generate a Windows-portable runtime YAML; never modify the Mac YAML."""
    root = (Path(own_root) / task).resolve()
    if task not in ("yolo_detection", "yolo_segmentation"):
        raise ValueError(task)
    if not (root / "images/train").is_dir() or not (root / "labels/train").is_dir():
        raise FileNotFoundError(f"Niekompletny folder YOLO: {root}")
    yaml_path = Path(run_dir) / "data_runtime.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    # JSON double-quoted strings are valid YAML, including paths containing spaces.
    yaml_path.write_text(
        f"path: {json.dumps(root.as_posix(), ensure_ascii=False)}\n"
        "train: images/train\nval: images/valid\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {json.dumps(name)}\n" for i, name in enumerate(names)),
        encoding="utf-8")
    return yaml_path


def read_json(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value):
    """Convert NumPy and PyTorch values to standard JSON-compatible Python types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        payload, indent=2, ensure_ascii=False, allow_nan=False,
        default=_json_default,
    )
    path.write_text(serialized, encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA nie jest dostępna: sprawdź sterowniki i instalację PyTorch z CUDA")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS nie jest dostępny")
    return torch.device(device)


class CocoDetectionDataset(Dataset):
    """Images + xyxy bboxes; empty targets are valid negative examples."""

    def __init__(self, dataset_root: Path, split: str):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        self.root = Path(dataset_root)
        self.annotation_file = (self.root / "annotations" / f"instances_{split}.json")
        if not self.annotation_file.is_file():
            self.annotation_file = self.root / split / "_annotations.coco.json"
        if not self.annotation_file.is_file():
            raise FileNotFoundError(self.annotation_file)
        data = read_json(self.annotation_file)
        self.images = sorted(data["images"], key=lambda img: img["id"])
        self.names = [x["name"] for x in sorted(data["categories"], key=lambda c: c["id"])]
        self.category_ids = [x["id"] for x in sorted(data["categories"], key=lambda c: c["id"])]
        if self.category_ids != list(range(1, len(self.category_ids) + 1)):
            raise ValueError("COCO category IDs must be 1..K, with 0 for Torchvision background")
        self.by_image = defaultdict(list)
        if not self.images:
            raise ValueError(f"Pusty split: {self.annotation_file}")
        image_ids = {image["id"] for image in self.images}
        for ann in data["annotations"]:
            if ann["image_id"] not in image_ids or ann["category_id"] not in self.category_ids:
                raise ValueError("Anotacja wskazuje nieznany obraz lub klasę")
            self.by_image[ann["image_id"]].append(ann)

    def image_path(self, info: dict) -> Path:
        return image_path_for_coco(self.root, self.split, info["file_name"])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index: int):
        info = self.images[index]
        path = self.image_path(info)
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            if (width, height) != (int(info["width"]), int(info["height"])):
                raise ValueError(f"Wymiary obrazu nie zgadzają się z COCO: {path}")
            tensor = to_tensor(image)
        anns = self.by_image[info["id"]]
        if anns:
            boxes = torch.tensor(
                [[float(a["bbox"][0]), float(a["bbox"][1]),
                  float(a["bbox"][0] + a["bbox"][2]), float(a["bbox"][1] + a["bbox"][3])]
                 for a in anns], dtype=torch.float32)
            labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)
            areas = torch.tensor([a["bbox"][2] * a["bbox"][3] for a in anns], dtype=torch.float32)
            iscrowd = torch.tensor([a.get("iscrowd", 0) for a in anns], dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        target = {
            "boxes": boxes, "labels": labels, "area": areas, "iscrowd": iscrowd,
            "image_id": torch.tensor(info["id"], dtype=torch.int64),
        }
        return tensor, target


def collate_detection(batch):
    return tuple(zip(*batch))


def configure_score_threshold(model: torch.nn.Module, model_name: str,
                              score: float = 0.001, nms: float = 0.7, max_det: int = 100):
    """Use common low confidence to retain recall for COCO AP; 100 predictions/image."""
    if model_name == "fasterrcnn":
        model.roi_heads.score_thresh = score
        model.roi_heads.nms_thresh = nms
        model.roi_heads.detections_per_img = max_det
    elif model_name == "retinanet":
        model.score_thresh = score
        model.nms_thresh = nms
        model.detections_per_img = max_det
    else:
        raise ValueError(model_name)
    return model


def build_torchvision_model(model_name: str, num_labels: int,
                            pretrained: bool = True, image_size: int = 640):
    """ResNet50-FPN detectors. Full COCO pretraining except replaced classification head."""
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn, retinanet_resnet50_fpn,
        FasterRCNN_ResNet50_FPN_Weights, RetinaNet_ResNet50_FPN_Weights,
    )
    if num_labels < 1:
        raise ValueError("num_labels must be positive")
    if model_name == "fasterrcnn":
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        kwargs = dict(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
            weights_backbone=None, min_size=image_size, max_size=image_size,
            box_detections_per_img=100, box_batch_size_per_image=128,
            rpn_pre_nms_top_n_train=1000, rpn_post_nms_top_n_train=500,
        )
        model = fasterrcnn_resnet50_fpn(**kwargs)
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features, num_labels + 1)
    elif model_name == "retinanet":
        from torchvision.models.detection.retinanet import RetinaNetClassificationHead
        kwargs = dict(
            weights=RetinaNet_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
            weights_backbone=None, min_size=image_size, max_size=image_size,
            detections_per_img=100,
        )
        model = retinanet_resnet50_fpn(**kwargs)
        old = model.head.classification_head
        num_anchors = model.anchor_generator.num_anchors_per_location()[0]
        in_channels = old.conv[0][0].in_channels if isinstance(old.conv[0], torch.nn.Sequential) else old.conv[0].in_channels
        model.head.classification_head = RetinaNetClassificationHead(
            in_channels, num_anchors, num_labels + 1)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return configure_score_threshold(model, model_name)


def coco_bboxes_from_torch_predictions(outputs: list[dict], image_ids: list[int],
                                       score_floor: float = 0.001) -> list[dict]:
    result = []
    for pred, image_id in zip(outputs, image_ids):
        boxes = pred["boxes"].detach().cpu().tolist()
        labels = pred["labels"].detach().cpu().tolist()
        scores = pred["scores"].detach().cpu().tolist()
        for (x1, y1, x2, y2), label, score in zip(boxes, labels, scores):
            if not (float(score) >= score_floor and int(label) >= 1):
                continue
            if not all(map(math.isfinite, (x1, y1, x2, y2, score))):
                continue
            w, h = max(0., x2 - x1), max(0., y2 - y1)
            if w <= 0 or h <= 0:
                continue
            result.append({
                "image_id": int(image_id), "category_id": int(label),
                "bbox": [float(x1), float(y1), float(w), float(h)], "score": float(score),
            })
    return result


def coco_eval(annotation_file: Path, predictions: list[dict]) -> dict:
    """Same COCOeval implementation for YOLO and Torchvision detectors.

    COCOeval returns -1 for metrics without ground-truth, replaced here with None.
    Preds can be empty (unlike COCO.loadRes([]), which raises IndexError).
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as err:
        raise RuntimeError("Zainstaluj pycocotools: python -m pip install pycocotools") from err
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotation_file))
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {"info": gt.dataset.get("info", {}), "images": gt.dataset["images"],
                          "categories": gt.dataset["categories"], "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = sorted(gt.getImgIds())
        evaluator.params.catIds = sorted(gt.getCatIds())
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    metric_keys = ["map_50_95", "map_50", "map_75", "ap_small", "ap_medium", "ap_large",
                   "ar_1", "ar_10", "ar_100", "ar_small", "ar_medium", "ar_large"]

    def good_number(x):
        x = float(x)
        return round(x, 6) if math.isfinite(x) and x >= 0 else None

    out = {k: good_number(v) for k, v in zip(metric_keys, stats)}
    names = {int(cat["id"]): cat["name"] for cat in gt.dataset["categories"]}
    precision = evaluator.eval["precision"]  # [IoU, recall, cat, area, maxDet]
    recat = evaluator.params.catIds
    all_iou = np.asarray(evaluator.params.iouThrs)
    index50 = int(np.argmin(np.abs(all_iou - 0.5)))
    per_class = {}
    for index, cat_id in enumerate(recat):
        at_all_iou = precision[:, :, index, 0, 2]
        at50 = precision[index50, :, index, 0, 2]
        valid_all = at_all_iou[at_all_iou > -1]
        valid50 = at50[at50 > -1]
        per_class[names[cat_id]] = {
            "ap_50_95": round(float(np.mean(valid_all)), 6) if valid_all.size else None,
            "ap_50": round(float(np.mean(valid50)), 6) if valid50.size else None,
            "ground_truth_boxes": int(sum(int(a["category_id"]) == cat_id for a in gt.dataset["annotations"])),
        }
    out["per_class"] = per_class
    out["n_images"] = len(gt.dataset["images"])
    out["n_ground_truth_boxes"] = len(gt.dataset["annotations"])
    out["n_predictions"] = len(predictions)
    return out


def save_history_row(path: Path, row: dict, columns: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if new:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in columns})

@torch.inference_mode()
def predict_torchvision(model, dataloader, device: torch.device) -> tuple[list[dict], float, int]:
    model.eval()
    all_predictions = []
    elapsed = 0.0
    n_images = 0
    for images, targets in dataloader:
        inp = [im.to(device) for im in images]
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        outputs = model(inp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += perf_counter() - start
        ids = [int(target["image_id"]) for target in targets]
        all_predictions.extend(coco_bboxes_from_torch_predictions(outputs, ids))
        n_images += len(ids)
    return all_predictions, elapsed, n_images
