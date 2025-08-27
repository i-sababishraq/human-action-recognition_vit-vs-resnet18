#!/usr/bin/env python3
import argparse
import os
import json
import csv
from typing import List
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from data.dataset import build_datasets
from models.factory import get_model


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate HAR models on test set and export CSVs')
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--mean', type=float, nargs=3, default=[0.485, 0.456, 0.406], help='Normalization mean (RGB)')
    p.add_argument('--std', type=float, nargs=3, default=[0.229, 0.224, 0.225], help='Normalization std (RGB)')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--out-csv', type=str, default='outputs/test_metrics.csv')
    p.add_argument('--dump-preds', type=str, default='outputs/test_predictions.csv')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    train_ds, test_ds = build_datasets(args.data_root, args.img_size, args.mean, args.std)
    classes = train_ds.classes
    file_paths = [p for p, _ in getattr(test_ds, 'samples', [])]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ckpt = torch.load(args.checkpoint, map_location=device)
    model_name = 'resnet18'
    model = get_model(model_name, num_classes=len(classes)).to(device)
    if isinstance(ckpt, dict) and 'arch' in ckpt:
        model_name = ckpt['arch']
    model = get_model(model_name, num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt)
    model.eval()

    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    y_true, y_pred, y_files = [], [], []
    with torch.no_grad():
        running_index = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            y_true.extend(y.cpu().tolist())
            y_pred.extend(pred.cpu().tolist())
            if file_paths:
                batch_size = x.size(0)
                y_files.extend([os.path.basename(fp) for fp in file_paths[running_index: running_index + batch_size]])
                running_index += batch_size

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()

    # Metrics CSV (macro)
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'value'])
        writer.writerow(['accuracy', acc])
        writer.writerow(['macro_precision', report['macro avg']['precision']])
        writer.writerow(['macro_recall', report['macro avg']['recall']])
        writer.writerow(['macro_f1', report['macro avg']['f1-score']])

    # Predictions CSV
    with open(args.dump_preds, 'w', newline='') as f:
        writer = csv.writer(f)
        # Include image name if available
        if y_files and len(y_files) == len(y_true):
            writer.writerow(['image', 'true_label', 'pred_label'])
            for fn, t, p in zip(y_files, y_true, y_pred):
                writer.writerow([fn, classes[t], classes[p]])
        else:
            writer.writerow(['true_label', 'pred_label'])
            for t, p in zip(y_true, y_pred):
                writer.writerow([classes[t], classes[p]])

    # Also store JSON for detail
    with open(os.path.splitext(args.out_csv)[0] + '.json', 'w') as f:
        json.dump({'accuracy': acc, 'report': report, 'confusion_matrix': cm, 'classes': classes}, f, indent=2)
    print(f'Wrote metrics to {args.out_csv} (acc={acc:.4f})')


if __name__ == '__main__':
    main()
