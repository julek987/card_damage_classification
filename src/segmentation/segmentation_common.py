"""Shared COCO instance segmentation tools for Graid and own-card scans.

COCO categories are 1..K; Torchvision uses 0 for background;
Mask2Former uses labels 0..K-1 (and its own no-object class).
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ('train', 'valid', 'test')
CLASSES = {3: ['scratch', 'crease_tear', 'wear'],
           5: ['crease', 'scratch', 'tear', 'corner_wear', 'edge_wear']}
OWN_CLASSES = ['scratch', 'crease', 'whitening']
METRIC_NAMES = ('map_50_95','map_50','map_75','ap_small','ap_medium','ap_large',
                'ar_1','ar_10','ar_100','ar_small','ar_medium','ar_large')


def label_names(dataset: str, variant: int) -> list[str]:
    if dataset == 'own':
        if variant != 3:
            raise ValueError('Wlasny dataset obsluguje tylko --variant 3')
        return list(OWN_CLASSES)
    if dataset == 'graid' and variant in CLASSES:
        return list(CLASSES[variant])
    raise ValueError(f'Unsupported dataset and variant: {dataset}/{variant}')


def data_dir(variant: int, root: Path | None = None, dataset: str = 'graid',
             own_root: Path | None = None):
    label_names(dataset, variant)
    if dataset == 'own':
        base = Path(own_root) if own_root is not None else PROJECT_ROOT / 'data/processed/wlasne_karty_v1'
        d = (base / 'coco').resolve()
        annotations = d / 'train' / '_annotations.coco.json'
    else:
        p = Path(root) if root is not None else PROJECT_ROOT / 'data/processed/segmentation'
        d = (p / f'segmentation_{variant}').resolve()
        annotations = d / 'annotations/instances_train.json'
    if not annotations.is_file():
        raise FileNotFoundError(f'No segmentation data: {annotations}')
    return d


def make_yolo_yaml(own_root: Path, run_dir: Path, names: list[str]) -> Path:
    """Regenerate runtime YAML on Windows; original Mac YAML remains untouched."""
    root = (Path(own_root) / 'yolo_segmentation').resolve()
    if not (root / 'images/train').is_dir() or not (root / 'labels/train').is_dir():
        raise FileNotFoundError(f'Incomplete YOLO segment dataset: {root}')
    yaml_path = Path(run_dir) / 'data_runtime.yaml'
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        f'path: {json.dumps(root.as_posix(), ensure_ascii=False)}\n'
        'train: images/train\nval: images/valid\ntest: images/test\n'
        'names:\n' + ''.join(f'  {i}: {json.dumps(n)}\n' for i, n in enumerate(names)),
        encoding='utf-8')
    return yaml_path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _default_json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Not JSON serializable: {type(value)}')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=_default_json), encoding='utf-8')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_of(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return torch.device(name)


def mask_to_rle(binary: np.ndarray) -> dict:
    from pycocotools import mask as mu
    arr = np.asfortranarray(binary.astype(np.uint8))
    encoded = mu.encode(arr)
    return {'size': [int(x) for x in encoded['size']],
            'counts': encoded['counts'].decode('ascii')}


def bbox_from_rle(rle: dict):
    from pycocotools import mask as mu
    encoded = {'size': rle['size'], 'counts': rle['counts'].encode('ascii')}
    return [float(x) for x in mu.toBbox(encoded).tolist()]


def segmentation_prediction(image_id: int, label: int, score: float, binary: np.ndarray):
    if label < 1 or not math.isfinite(float(score)) or not binary.any():
        return None
    rle = mask_to_rle(binary)
    return {'image_id': int(image_id), 'category_id': int(label),
            'segmentation': rle, 'bbox': bbox_from_rle(rle), 'score': float(score)}


class CocoMaskDataset(Dataset):
    """Returns RGB PIL image, target with 0..N uint8 instance masks, and image metadata.

    Masks are independently rasterized; overlapping masks are retained.
    No image augmentation, matching original detection baseline.
    """
    def __init__(self, dataset_root: Path, split: str):
        if split not in SPLITS:
            raise ValueError(f'Bad split: {split}')
        self.split = split
        self.root = Path(dataset_root)
        self.annotation_file = self.root / 'annotations' / f'instances_{split}.json'
        if not self.annotation_file.is_file():
            self.annotation_file = self.root / split / '_annotations.coco.json'
        if not self.annotation_file.is_file():
            raise FileNotFoundError(self.annotation_file)
        self.coco = read_json(self.annotation_file)
        self.images = sorted(self.coco['images'], key=lambda x: int(x['id']))
        self.categories = sorted(self.coco['categories'], key=lambda x: int(x['id']))
        self.names = [c['name'] for c in self.categories]
        if [c['id'] for c in self.categories] != list(range(1, len(self.names) + 1)):
            raise ValueError('Expected COCO category IDs 1..K')
        ids = {x['id'] for x in self.images}
        self.by_image = defaultdict(list)
        if not self.images:
            raise ValueError(f'Empty split: {self.annotation_file}')
        for ann in self.coco['annotations']:
            if ann['image_id'] not in ids or not 1 <= int(ann['category_id']) <= len(self.names):
                raise ValueError('Orphan annotation or invalid category')
            self.by_image[ann['image_id']].append(ann)

    def image_path(self, info):
        if (self.root / 'annotations' / f'instances_{self.split}.json').is_file():
            return self.root / 'images' / self.split / info['file_name']
        return self.root / self.split / info['file_name']

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        from pycocotools import mask as mu
        info = self.images[idx]
        path = self.image_path(info)
        with Image.open(path) as src:
            img = src.convert('RGB')
        W, H = img.size
        if (W,H) != (int(info['width']), int(info['height'])):
            raise ValueError(f'Image shape differs from COCO: {path}')
        anns = self.by_image[info['id']]
        masks, labels, boxes, areas = [], [], [], []
        for a in anns:
            polygons = mu.frPyObjects(a['segmentation'], H, W)
            if isinstance(polygons, list):
                polygons = mu.merge(polygons)
            mask = mu.decode(polygons).astype(np.uint8)
            if mask.ndim != 2 or not mask.any():
                raise ValueError(f'Invalid raster mask in {path} annotation={a["id"]}')
            masks.append(mask)
            labels.append(int(a['category_id']))
            boxes.append([float(a['bbox'][0]), float(a['bbox'][1]),
                          float(a['bbox'][0] + a['bbox'][2]),
                          float(a['bbox'][1] + a['bbox'][3])])
            areas.append(float(a['area']))
        if masks:
            mask_tensor = torch.from_numpy(np.stack(masks))
            box_tensor = torch.tensor(boxes, dtype=torch.float32)
        else:
            mask_tensor = torch.zeros((0,H,W), dtype=torch.uint8)
            box_tensor = torch.zeros((0,4), dtype=torch.float32)
        target = {
            'boxes': box_tensor,
            'labels': torch.tensor(labels, dtype=torch.int64),
            'masks': mask_tensor,
            'area': torch.tensor(areas, dtype=torch.float32),
            'iscrowd': torch.zeros((len(labels),), dtype=torch.int64),
            'image_id': torch.tensor(info['id'], dtype=torch.int64),
        }
        return img, target, info


def collate(batch):
    return tuple(zip(*batch))


def coco_score(annotation_file: Path, predictions: list[dict], iou_type='segm') -> dict:
    """COCO official evaluation on exactly the same masks for all architectures.

    For bbox score, bbox is derived from predicted mask to allow a uniform
    secondary comparison. The main metric is mask mAP.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if iou_type not in ('segm', 'bbox'):
        raise ValueError(iou_type)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotation_file))
        if predictions:
            # For segm COCO.loadRes must compute detection area from RLE, NOT
            # bbox area; its bbox-first branch would use the wrong area bins.
            inputs = ([{k: v for k, v in rec.items() if k != 'bbox'}
                       for rec in predictions] if iou_type == 'segm' else predictions)
            dt = gt.loadRes(inputs)
        else:
            dt = COCO()
            dt.dataset = {'info': gt.dataset.get('info', {}),
                          'images': gt.dataset['images'], 'categories': gt.dataset['categories'],
                          'annotations': []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, iou_type)
        evaluator.params.imgIds = sorted(gt.getImgIds())
        evaluator.params.catIds = sorted(gt.getCatIds())
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    def valid(val):
        x = float(val)
        return round(x, 6) if math.isfinite(x) and x >= 0 else None
    result = dict(zip(METRIC_NAMES, map(valid, evaluator.stats)))
    precision = evaluator.eval['precision']
    iou_idx = int(np.argmin(abs(np.asarray(evaluator.params.iouThrs)-0.50)))
    per_class = {}
    counts = defaultdict(int)
    for ann in gt.dataset['annotations']:
        counts[int(ann['category_id'])] += 1
    for k, cat_id in enumerate(evaluator.params.catIds):
        name = gt.cats[cat_id]['name']
        all_arr = precision[:,:,k,0,2]
        at50 = precision[iou_idx,:,k,0,2]
        good_all, good50 = all_arr[all_arr>=0], at50[at50>=0]
        per_class[name] = {
            'ap_50_95': valid(good_all.mean()) if good_all.size else None,
            'ap_50': valid(good50.mean()) if good50.size else None,
            'ground_truth_masks': counts[cat_id]
        }
    result['per_class'] = per_class
    result['ground_truth_images'] = len(gt.dataset['images'])
    result['ground_truth_instances'] = len(gt.dataset['annotations'])
    result['predicted_instances'] = len(predictions)
    return result


def evaluate_predictions(annotation_file: Path, preds: list[dict]):
    return {'segm': coco_score(annotation_file, preds, 'segm'),
            'bbox_from_mask': coco_score(annotation_file, preds, 'bbox')}


def build_maskrcnn(num_labels: int, image_size: int, pretrained=True):
    from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    kwargs = dict(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
                  weights_backbone=None, min_size=image_size, max_size=image_size,
                  box_detections_per_img=100, box_batch_size_per_image=128,
                  rpn_pre_nms_top_n_train=1000, rpn_post_nms_top_n_train=500)
    model = maskrcnn_resnet50_fpn(**kwargs)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_labels+1)
    hidden = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(hidden, 256, num_labels+1)
    model.roi_heads.score_thresh = 0.001
    model.roi_heads.nms_thresh = 0.7
    model.roi_heads.detections_per_img = 100
    return model


def maskrcnn_predict(model, dataset: CocoMaskDataset, device, max_images=0,
                     threshold=0.001, max_det=100):
    import torch.nn.functional as F
    from torchvision.transforms.functional import to_tensor
    model.eval()
    output = []
    for i, (img, target, info) in enumerate(dataset):
        if max_images and i >= max_images:
            break
        with torch.inference_mode():
            pred = model([to_tensor(img).to(device)])[0]
        W, H = img.size
        kept = 0
        for label, score, mask in zip(pred['labels'], pred['scores'], pred['masks']):
            if kept >= max_det:
                break
            if float(score) < threshold:
                continue
            arr = mask[0].detach().cpu().numpy() >= 0.5
            row = segmentation_prediction(int(info['id']), int(label), float(score), arr)
            if row:
                output.append(row)
                kept += 1
    return output


def save_checkpoint(path, model, optimizer, epoch, best_map, bad_epochs, config, scaler=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'grad_scaler': scaler.state_dict() if scaler is not None else None,
                'epoch': epoch, 'best_map': best_map, 'bad_epochs': bad_epochs,
                'config': config}, path)


def read_checkpoint(path, device='cpu'):
    # Only load checkpoints that you generated or trust. weights_only=False
    # is needed for optimizer state and training metadata in torch versions.
    return torch.load(path, map_location=device, weights_only=False)
