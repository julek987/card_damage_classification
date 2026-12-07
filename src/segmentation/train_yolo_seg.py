"""Train pretrained Ultralytics YOLO11n-seg on prepared Graid v6 masks.

Examples:
  python src/segmentation/train_yolo_seg.py --variant 3 --epochs 1 --seed 999
  python src/segmentation/train_yolo_seg.py --variant 3 --epochs 15 --batch-size 1 --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from segmentation_common import (PROJECT_ROOT, data_dir, label_names, make_yolo_yaml,
                                 read_json, write_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', type=int, choices=[3,5], required=True)
    p.add_argument('--dataset', choices=['graid', 'own'], default='graid')
    p.add_argument('--own-root', type=Path, default=PROJECT_ROOT/'data/processed/wlasne_karty_v1')
    p.add_argument('--model-weights', default='yolo11n-seg.pt')
    p.add_argument('--data-root', type=Path, default=PROJECT_ROOT/'data/processed/segmentation')
    p.add_argument('--results-root', type=Path, default=None)
    p.add_argument('--image-size', type=int, default=None)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--amp', action='store_true', help='Enable mixed precision; default off for baseline')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.image_size is None:
        a.image_size = 1024 if a.dataset == 'own' else 640
    if min(a.epochs, a.image_size, a.batch_size, a.patience) < 1:
        p.error('Positive epochs/image-size/batch-size/patience required')

    from ultralytics import YOLO
    import ultralytics
    import torch
    root = data_dir(a.variant, a.data_root, a.dataset, a.own_root)
    name = f"yolo11n_seg_{'own_' if a.dataset == 'own' else ''}v{a.variant}_seed{a.seed}"
    results_root = (a.results_root or PROJECT_ROOT / ('results/segmentation_own' if a.dataset == 'own' else 'results/segmentation')).resolve()
    out = results_root / name
    if out.exists():
        p.error(f'{out} exists; choose a different seed or move the previous run. --overwrite disabled for safety')
    out.mkdir(parents=True, exist_ok=True)
    args = vars(a).copy()
    expected = label_names(a.dataset, a.variant)
    from segmentation_common import CocoMaskDataset
    train_ds = CocoMaskDataset(root, 'train')
    if train_ds.names != expected:
        raise ValueError(f'COCO names differ: {train_ds.names} != {expected}')
    data_yaml = (make_yolo_yaml(a.own_root, out, expected) if a.dataset == 'own'
                 else root/'data.yaml')
    if not data_yaml.is_file():
        raise FileNotFoundError(data_yaml)
    args.update({'model_name': 'yolo11n_seg', 'dataset_dir': str(root),
                  'class_names': expected, 'data_yaml': str(data_yaml),
                 'framework': 'ultralytics', 'ultralytics_version': ultralytics.__version__,
                 'torch_version': torch.__version__})
    write_json(out/'run_config.json', args)
    train_count = len(train_ds)
    print(f'Run: {name} | train={train_count} | classes={expected}')
    if a.model_weights != 'yolo11n-seg.pt':
        print('NOTE: custom model weights supplied; run name still uses yolo11n_seg.')
    m = YOLO(a.model_weights)
    device = '0' if a.device == 'cuda' else a.device
    m.train(
        task='segment', data=str(data_yaml), imgsz=a.image_size,
        epochs=a.epochs, batch=a.batch_size, lr0=a.lr, lrf=1.0,
        weight_decay=a.weight_decay, optimizer='AdamW', patience=a.patience,
        seed=a.seed, deterministic=True, device=device, workers=a.workers,
        project=str(results_root), name=name, exist_ok=True,
        pretrained=True, amp=a.amp,
        # Same no-extra-augmentation policy as the earlier detection baseline.
        mosaic=0.0, mixup=0.0, copy_paste=0.0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0,
        perspective=0.0, fliplr=0.0, flipud=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        warmup_epochs=0, nbs=a.batch_size, plots=True,
    )
    best = out / 'weights' / 'best.pt'
    if not best.is_file():
        raise FileNotFoundError(f'Missing YOLO best checkpoint: {best}')
    print(f'Done: {best}')
    print('Run evaluate_segmentation.py for common COCO mask AP on valid/test.')


if __name__ == '__main__':
    main()
