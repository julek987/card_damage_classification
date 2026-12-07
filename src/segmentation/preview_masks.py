"""Preview COCO GT instance masks in one of the prepared segmentation datasets.

Usage: python src/segmentation/preview_masks.py --variant 3 --count 12 --positives-only
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from segmentation_common import PROJECT_ROOT, CocoMaskDataset, data_dir, label_names

COLORS=[(217,60,54),(27,150,112),(70,111,214),(217,152,42),(151,86,188)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',type=int,choices=[3,5],required=True)
    p.add_argument('--dataset',choices=['graid','own'],default='graid')
    p.add_argument('--own-root',type=Path,default=PROJECT_ROOT/'data/processed/wlasne_karty_v1')
    p.add_argument('--split',choices=['train','valid','test'],default='train')
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--positives-only',action='store_true')
    p.add_argument('--data-root',type=Path,default=PROJECT_ROOT/'data/processed/segmentation')
    p.add_argument('--output-root',type=Path,default=PROJECT_ROOT/'results/segmentation/previews')
    a=p.parse_args()
    dataset=CocoMaskDataset(data_dir(a.variant,a.data_root,a.dataset,a.own_root),a.split)
    if dataset.names!=label_names(a.dataset,a.variant):
        raise ValueError('COCO label names do not match selected dataset')
    candidate=[i for i,info in enumerate(dataset.images)
               if not a.positives_only or len(dataset.by_image[info['id']])>0]
    chosen=random.Random(a.seed).sample(candidate,min(a.count,len(candidate)))
    folder=a.output_root/a.dataset/f'v{a.variant}'/a.split
    folder.mkdir(parents=True,exist_ok=True)
    for ix in chosen:
        photo,target,info=dataset[ix]
        canvas=np.asarray(photo).copy().astype(np.float32)
        for idx,(mask,label) in enumerate(zip(target['masks'],target['labels'])):
            color=COLORS[(int(label)-1)%len(COLORS)]
            arr=mask.numpy().astype(bool)
            canvas[arr]=0.60*canvas[arr]+0.40*np.array(color)
        img=Image.fromarray(np.uint8(canvas.clip(0,255)))
        draw=ImageDraw.Draw(img)
        for idx,(mask,label,box) in enumerate(zip(target['masks'],target['labels'],target['boxes'])):
            x1,y1,x2,y2=[float(x) for x in box]
            color=COLORS[(int(label)-1)%len(COLORS)]
            draw.rectangle((x1,y1,x2,y2),outline=color,width=2)
            draw.text((x1,max(0,y1-12)),dataset.names[int(label)-1],fill=color)
        out=folder/f'{Path(info["file_name"]).stem}_mask_preview.png'
        img.save(out)
    print(f'Saved {len(chosen)} preview images in {folder}')


if __name__=='__main__':
    main()
