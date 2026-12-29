"""Aggregate 6 experiment COCO mask AP results into CSV comparison tables.

Usage: python src/segmentation/compare_segmentation.py --split test
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

from segmentation_common import PROJECT_ROOT, read_json


def save_csv(file, rows):
    file.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with file.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,default=None)
    p.add_argument('--dataset',choices=['graid','own'],default='graid')
    p.add_argument('--split',choices=['valid','test'],default='test')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    a.results_root = (a.results_root or PROJECT_ROOT / ('results/segmentation_own' if a.dataset=='own' else 'results/segmentation')).resolve()
    rows,classes=[],[]
    for variant in ((3,) if a.dataset=='own' else (3,5)):
        for model in ('yolo11n_seg', 'yolo11s_seg', 'yolo26n_seg', 'yolo26s_seg', 'maskrcnn'):
            name=f"{model}_{'own_' if a.dataset=='own' else ''}v{variant}_seed{a.seed}"
            filepath=a.results_root/name/f'{a.split}_metrics.json'
            if not filepath.exists():
                print(f'Not yet evaluated: {filepath}')
                continue
            data=read_json(filepath)
            if data.get('dataset','graid') != a.dataset:
                raise ValueError(f'Unexpected dataset for {filepath}')
            segm=data['metrics']['segm']
            bbox=data['metrics']['bbox_from_mask']
            row={'model':model,'dataset':a.dataset,'variant':variant,'seed':a.seed,'split':a.split,
                 'images':data['num_images'],'image_size':data['image_size']}
            row.update({f'mask_{k}':v for k,v in segm.items() if k!='per_class'})
            row['box_derived_map_50_95']=bbox['map_50_95']
            rows.append(row)
            for label,metric in segm['per_class'].items():
                classes.append({'model':model,'variant':variant,'seed':a.seed,
                                'split':a.split,'class':label,**metric})
    out=a.results_root
    save_csv(out/f'comparison_{a.split}.csv',rows)
    save_csv(out/f'per_class_mask_ap_{a.split}.csv',classes)
    print(f'Wrote {len(rows)} runs and {len(classes)} per-class rows to {out}')
    for row in sorted(rows,key=lambda x: x.get('mask_map_50_95') or -1,reverse=True):
        print(f'{row["model"]:13s} v{row["variant"]} MASK mAP50-95={row.get("mask_map_50_95")}')


if __name__=='__main__':
    main()
