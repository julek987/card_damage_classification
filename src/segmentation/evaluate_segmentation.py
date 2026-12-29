"""Unified COCO instance MASK AP evaluation for YOLO11n-seg and Mask R-CNN.

Examples:
  python src/segmentation/evaluate_segmentation.py --run-dir results/segmentation/yolo11n_seg_v3_seed42 --split valid
  python src/segmentation/evaluate_segmentation.py --run-dir results/segmentation/maskrcnn_v3_seed42 --split test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from segmentation_common import (PROJECT_ROOT, CocoMaskDataset, label_names,
    build_maskrcnn, data_dir, device_of, evaluate_predictions,
    maskrcnn_predict, read_checkpoint, read_json, segmentation_prediction, write_json)


def yolo_predictions(checkpoint, dataset, device, image_size, threshold=0.001):
    from ultralytics import YOLO
    import torch.nn.functional as F
    model = YOLO(str(checkpoint))
    out = []
    for i, info in enumerate(dataset.images):
        path = dataset.image_path(info)
        predictions = model.predict(source=str(path), imgsz=image_size, conf=threshold,
                                    iou=0.7, max_det=100, retina_masks=True,
                                    device='0' if str(device).startswith('cuda') else str(device),
                                    verbose=False)
        res = predictions[0]
        if res.boxes is None or res.masks is None:
            continue
        masks = res.masks.data.detach().cpu()
        labels = res.boxes.cls.detach().cpu().tolist()
        scores = res.boxes.conf.detach().cpu().tolist()
        H,W = int(info['height']), int(info['width'])
        if masks.shape[-2:] != (H,W):
            # Prefer retina_masks=True native size; fallback resize for other versions.
            masks = F.interpolate(masks.unsqueeze(1),size=(H,W),mode='nearest')[:,0]
        if len(labels) != len(masks):
            raise RuntimeError(f'YOLO prediction masks/boxes count mismatch for {path}')
        for k, (label, score) in enumerate(zip(labels,scores)):
            rec = segmentation_prediction(int(info['id']), int(label)+1,
                                          float(score), masks[k].numpy() >= 0.5)
            if rec is not None:
                out.append(rec)
        if (i+1)%50==0:
            print(f'  YOLO inference {i+1}/{len(dataset)}',flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--split',choices=['valid','test'],default='test')
    p.add_argument('--data-root',type=Path,default=PROJECT_ROOT/'data/processed/segmentation')
    p.add_argument('--dataset', choices=['graid', 'own'], default=None, help='Default: checkpoint dataset')
    p.add_argument('--own-root',type=Path,default=PROJECT_ROOT/'data/processed/wlasne_karty_v1')
    p.add_argument('--device',default='auto')
    p.add_argument('--batch-size',type=int,default=1,help='Reserved for CLI consistency; inference processes 1 image')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    run_dir=a.run_dir.resolve()
    config_file=run_dir/'run_config.json'
    if not config_file.is_file():
        p.error(f'Missing run config: {config_file}')
    conf=read_json(config_file)
    architecture=conf['model'] if 'model' in conf else conf['model_name']
    variant=int(conf['variant'])
    dataset_name = conf.get('dataset','graid')
    if a.dataset is not None and a.dataset != dataset_name:
        p.error(f'Checkpoint dataset={dataset_name!r}, but --dataset={a.dataset!r}')
    root=data_dir(variant,a.data_root,dataset_name,a.own_root)
    dataset=CocoMaskDataset(root,a.split)
    if dataset.names!=label_names(dataset_name,variant):
        raise ValueError(f'Classes do not match for {root}: {dataset.names}')
    if conf.get('classes', conf.get('class_names', dataset.names)) != dataset.names:
        raise ValueError('Classes stored in checkpoint metadata differ from COCO')
    out_metrics=run_dir/f'{a.split}_metrics.json'
    out_predictions=run_dir/f'{a.split}_predictions.coco.json'
    if (out_metrics.exists() or out_predictions.exists()) and not a.overwrite:
        p.error(f'Existing {a.split} evaluation in {run_dir}; add --overwrite')
    dev=device_of(a.device)
    image_size=int(conf['image_size'])
    print(f'Evaluate {architecture} v{variant} | {a.split}={len(dataset)} | {dev}')
    if architecture in ('yolo11n_seg', 'yolo11s_seg', 'yolo26n_seg', 'yolo26s_seg'):
        checkpoint=run_dir/'weights/best.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        preds=yolo_predictions(checkpoint,dataset,dev,image_size)
    elif architecture=='maskrcnn':
        checkpoint=read_checkpoint(run_dir/'best.pt','cpu')
        if checkpoint.get('config',{}).get('dataset','graid') != dataset_name:
            raise ValueError('Checkpoint dataset mismatch')
        model=build_maskrcnn(len(dataset.names),image_size,pretrained=False)
        model.load_state_dict(checkpoint['model'])
        model.to(dev)
        preds=maskrcnn_predict(model,dataset,dev)

    else:
        raise ValueError(f'Unknown architecture: {architecture}')
    metrics=evaluate_predictions(dataset.annotation_file,preds)
    payload={'model':architecture,'dataset':dataset_name,'variant':variant,'split':a.split,
             'seed':conf['seed'],'image_size':image_size,'num_images':len(dataset),
             'threshold_policy':'COCO AP; minimum confidence 0.001; max 100 instances/image',
             'metrics':metrics}
    # Write predictions only after successful full evaluation.
    write_json(out_predictions,preds)
    write_json(out_metrics,payload)
    print(f'MASK mAP@50:95: {metrics["segm"]["map_50_95"]}')
    print(f'MASK mAP@50:    {metrics["segm"]["map_50"]}')
    print(f'MASK AP Small:  {metrics["segm"]["ap_small"]}')
    print(f'Box-from-mask AP: {metrics["bbox_from_mask"]["map_50_95"]}')
    print(f'Saved: {out_metrics} and {out_predictions}')


if __name__=='__main__':
    main()
