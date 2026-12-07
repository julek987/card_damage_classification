"""Train COCO-pretrained Mask R-CNN R50-FPN, select checkpoint on VALID mask AP.

Examples:
  python src/segmentation/train_maskrcnn.py --variant 3 --epochs 1 --seed 999
  python src/segmentation/train_maskrcnn.py --variant 3 --epochs 15 --device cuda --amp
  python src/segmentation/train_maskrcnn.py --variant 3 --resume
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_tensor

from segmentation_common import (PROJECT_ROOT, CocoMaskDataset, build_maskrcnn,
    collate, data_dir, device_of, evaluate_predictions, label_names,
    maskrcnn_predict, read_checkpoint, save_checkpoint, seed_all, write_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', type=int, choices=[3,5], required=True)
    p.add_argument('--dataset', choices=['graid', 'own'], default='graid')
    p.add_argument('--own-root', type=Path, default=PROJECT_ROOT/'data/processed/wlasne_karty_v1')
    p.add_argument('--data-root', type=Path, default=PROJECT_ROOT/'data/processed/segmentation')
    p.add_argument('--results-root', type=Path, default=None)
    p.add_argument('--image-size', type=int, default=None)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--max-train-images', type=int, default=0, help='Debug only')
    p.add_argument('--max-valid-images', type=int, default=0, help='Debug only; changes score')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.image_size is None:
        a.image_size = 1024 if a.dataset == 'own' else 640
    if a.resume and a.overwrite:
        p.error('--resume and --overwrite are mutually exclusive')
    if min(a.epochs, a.batch_size, a.image_size, a.patience) <= 0:
        p.error('epochs, batch-size, image-size, patience must be > 0')
    if a.max_valid_images:
        p.error('Validation subset is intentionally disabled: COCOeval uses full valid split')
    seed_all(a.seed)
    root = data_dir(a.variant, a.data_root, a.dataset, a.own_root)
    name = f"maskrcnn_{'own_' if a.dataset == 'own' else ''}v{a.variant}_seed{a.seed}"
    results_root = a.results_root or PROJECT_ROOT / ('results/segmentation_own' if a.dataset == 'own' else 'results/segmentation')
    out = results_root.resolve() / name
    if out.exists() and not (a.resume or a.overwrite):
        p.error(f'{out} exists. --resume for last.pt or --overwrite to start over')
    if a.overwrite and out.exists():
        # Keep previous run in an archive rather than deleting checkpoints silently.
        p.error(f'Please rename/delete {out} explicitly to start from scratch')
    out.mkdir(parents=True, exist_ok=True)
    device = device_of(a.device)
    train_data = CocoMaskDataset(root, 'train')
    valid_data = CocoMaskDataset(root, 'valid')
    loader = DataLoader(train_data, batch_size=a.batch_size, shuffle=True,
                        num_workers=a.workers, collate_fn=collate,
                        pin_memory=(device.type == 'cuda'))
    expected = label_names(a.dataset, a.variant)
    if train_data.names != expected or valid_data.names != expected:
        raise ValueError(f'COCO classes differ from expected: {train_data.names} != {expected}')
    model = build_maskrcnn(len(expected), a.image_size,
                           pretrained=not a.resume).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=(a.amp and device.type=='cuda'))
    start_epoch, best_map, bad_epochs = 1, -1.0, 0
    settings = {'model': 'maskrcnn', 'dataset': a.dataset, 'variant': a.variant, 'classes': expected,
                'image_size': a.image_size, 'lr': a.lr, 'weight_decay': a.weight_decay,
                'batch_size': a.batch_size, 'patience': a.patience, 'seed': a.seed,
                'amp': a.amp, 'max_train_images': a.max_train_images,
                'data_root': str(root), 'own_root': str(a.own_root.resolve()) if a.dataset=='own' else None,
                'torch': torch.__version__}
    if a.resume:
        ckpt = read_checkpoint(out/'last.pt', 'cpu')
        for k in ('dataset','variant','classes','image_size','batch_size','amp'):
            if ckpt['config'].get(k, 'graid' if k == 'dataset' else None) != settings[k]:
                p.error(f'Resume config mismatch for {k}: {ckpt["config"].get(k)} vs {settings[k]}')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        if ckpt.get('grad_scaler') is not None:
            scaler.load_state_dict(ckpt['grad_scaler'])
        # Move optimizer states to model device after loading on CPU.
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        start_epoch = ckpt['epoch'] + 1
        best_map, bad_epochs = ckpt['best_map'], ckpt['bad_epochs']
    write_json(out/'run_config.json', settings)
    log_path = out/'history.csv'
    if not log_path.exists() or not a.resume:
        log_path.write_text('epoch,train_loss,valid_mask_map_50_95,valid_mask_map_50,valid_box_map_50_95,seconds\n',
                            encoding='utf-8')
    print(f'Run: {name} | {device} | train={len(train_data)}, valid={len(valid_data)}')
    for epoch in range(start_epoch, a.epochs+1):
        started = perf_counter()
        model.train()
        running, count = 0., 0
        for images, targets, _ in loader:
            image_tensors = [to_tensor(image).to(device) for image in images]
            gt = [{k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                   for k,v in target.items()}
                  for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=a.amp and device.type=='cuda'):
                losses = model(image_tensors, gt)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite training loss at epoch {epoch} batch {count}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            count += 1
            if count % 500 == 0:
                print(f'  batch {count}/{len(loader)} loss={running/count:.4f}', flush=True)
            if a.max_train_images and count * a.batch_size >= a.max_train_images:
                break
        predictions = maskrcnn_predict(model, valid_data, device)
        metrics = evaluate_predictions(valid_data.annotation_file, predictions)
        score = metrics['segm']['map_50_95']
        score = float(score) if score is not None else -1.
        if score > best_map + 1e-6:
            best_map = score
            bad_epochs = 0
            write_json(out/'best_valid_metrics.json', metrics)
            save_checkpoint(out/'best.pt', model, optimizer, epoch, best_map, bad_epochs, settings, scaler)
        else:
            bad_epochs += 1
        save_checkpoint(out/'last.pt', model, optimizer, epoch, best_map, bad_epochs, settings, scaler)
        took = perf_counter()-started
        with log_path.open('a', encoding='utf-8', newline='') as fh:
            csv.writer(fh).writerow([epoch, round(running/max(count,1),6),
                metrics['segm']['map_50_95'], metrics['segm']['map_50'],
                metrics['bbox_from_mask']['map_50_95'], round(took,2)])
        print(f'epoch {epoch:02}/{a.epochs} train_loss={running/max(count,1):.4f} '
              f'valid mask mAP50-95={score:.4f} best={best_map:.4f} '
              f'bad_epochs={bad_epochs} {took:.1f}s', flush=True)
        if bad_epochs >= a.patience:
            print('Early stopping.')
            break
    print(f'Done: {out/"best.pt"}')
    print('Run evaluate_segmentation.py --run-dir ... --split test only after final training.')


if __name__ == '__main__':
    main()
