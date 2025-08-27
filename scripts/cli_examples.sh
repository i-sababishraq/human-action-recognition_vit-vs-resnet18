#!/usr/bin/env bash
# Examples for grading random checks
python train.py --model resnet18 --data-root /data/HAR --epochs 5 --batch-size 128 --out outputs/resnet18
python eval.py --data-root /data/HAR --checkpoint outputs/resnet18/best.pt --out-csv outputs/resnet18/test_metrics.csv --dump-preds outputs/resnet18/test_predictions.csv


