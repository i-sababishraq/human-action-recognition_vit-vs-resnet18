#!/usr/bin/env bash
set -euo pipefail
DATA_ROOT=${1:-/data/human_action}
EPOCHS=${EPOCHS:-12}
BS=${BS:-128}

mkdir -p outputs/resnet18 outputs/vit_b16 logs report

# Train ResNet18
python train.py --model resnet18 --data-root "$DATA_ROOT" --epochs $EPOCHS --batch-size $BS --out outputs/resnet18 | tee logs/train_resnet18.log

# Train ViT
python train.py --model vit_b16 --data-root "$DATA_ROOT" --epochs $EPOCHS --batch-size $BS --out outputs/vit_b16 | tee logs/train_vit_b16.log

# Evaluate
python eval.py --data-root "$DATA_ROOT" --checkpoint outputs/resnet18/best.pt --out-csv outputs/resnet18/test_metrics.csv --dump-preds outputs/resnet18/test_predictions.csv | tee logs/eval_resnet18.log
python eval.py --data-root "$DATA_ROOT" --checkpoint outputs/vit_b16/best.pt --out-csv outputs/vit_b16/test_metrics.csv --dump-preds outputs/vit_b16/test_predictions.csv | tee logs/eval_vit_b16.log



# Benchmarks (params + throughput)
python benchmark.py --model resnet18 --out outputs/resnet18/benchmark.json | tee logs/bench_resnet18.log
python benchmark.py --model vit_b16  --out outputs/vit_b16/benchmark.json | tee logs/bench_vit_b16.log

# Simple report aggregation
python report/generate_report.py --out report/REPORT.md --resnet outputs/resnet18 --vit outputs/vit_b16 | tee logs/report.log
