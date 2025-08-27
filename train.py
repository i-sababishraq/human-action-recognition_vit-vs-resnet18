#!/usr/bin/env python3
import argparse
import os
import time
import json
from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from data.dataset import build_datasets
from models.factory import get_model
from utils.train_utils import TrainConfig, set_seed, train_one_epoch, evaluate, save_json


def parse_args():
    p = argparse.ArgumentParser(description='Train HAR models (ResNet18 vs ViT)')
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--model', type=str, choices=['resnet18', 'vit_b16'], default='resnet18')
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--mean', type=float, nargs=3, default=[0.485, 0.456, 0.406], help='Normalization mean (RGB)')
    p.add_argument('--std', type=float, nargs=3, default=[0.229, 0.224, 0.225], help='Normalization std (RGB)')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'none'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=str, default='outputs/run')
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--val-split', type=float, default=0.0, help='holdout from train for validation [0..0.5]')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)

    train_ds, test_ds = build_datasets(args.data_root, args.img_size, args.mean, args.std)
    num_classes = len(train_ds.classes)

    # Optional validation split
    if args.val_split > 0:
        from sklearn.model_selection import StratifiedShuffleSplit
        import numpy as np
        labels = np.array([y for _, y in train_ds.samples])
        sss = StratifiedShuffleSplit(n_splits=1, test_size=args.val_split, random_state=args.seed)
        train_idx, val_idx = next(sss.split(range(len(labels)), labels))
        subset_train = torch.utils.data.Subset(train_ds, train_idx)
        subset_val = torch.utils.data.Subset(train_ds, val_idx)
        train_loader = DataLoader(subset_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(subset_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
        val_loader = None

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = get_model(args.model, num_classes).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None

    cfg = TrainConfig(model=args.model, img_size=args.img_size, batch_size=args.batch_size, epochs=args.epochs,
                      lr=args.lr, weight_decay=args.weight_decay, scheduler=args.scheduler, seed=args.seed,
                      norm_mean=list(args.mean), norm_std=list(args.std))
    cfg.to_json(os.path.join(args.out, 'config.json'))
    # Human-readable header for logs
    print(json.dumps({
        'start_config': {
            'model': args.model,
            'img_size': args.img_size,
            'mean': args.mean,
            'std': args.std,
        }
    }))
    # Save classes for downstream scripts
    with open(os.path.join(args.out, 'classes.txt'), 'w') as f:
        for c in train_ds.classes:
            f.write(c + "\n")

    best_acc = 0.0
    log = []
    for epoch in range(args.epochs):
        t0 = time.time()
        train_stats = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = None
        if val_loader is not None:
            val_acc, _, _ = evaluate(model, val_loader, device)
        if scheduler is not None:
            scheduler.step()
        dt = time.time() - t0
        row = {
            'epoch': epoch + 1,
            'train_loss': train_stats['loss'],
            'train_acc': train_stats['acc'],
            'val_acc': val_acc,
            'lr': optimizer.param_groups[0]['lr'],
            'time_sec': dt,
        }
        log.append(row)
        print(json.dumps(row))
        save_json({'log': log}, os.path.join(args.out, 'train_log.json'))

        # Save best by train/val accuracy (prefer val if exists)
        metric = val_acc if val_acc is not None else train_stats['acc']
        if metric > best_acc:
            best_acc = metric
            torch.save({'model': model.state_dict(), 'classes': train_ds.classes, 'arch': args.model}, os.path.join(args.out, 'best.pt'))
        torch.save({'model': model.state_dict(), 'classes': train_ds.classes, 'arch': args.model}, os.path.join(args.out, f'epoch_{epoch+1}.pt'))

    # Final test evaluation for convenience
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    acc, y_true, y_pred = evaluate(model, test_loader, device)
    save_json({'test_acc': acc}, os.path.join(args.out, 'final_test_acc.json'))
    print(f'Test accuracy: {acc:.4f}')


if __name__ == '__main__':
    main()
