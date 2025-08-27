# Run Issues and Obstacles Report

Date: 2025-08-27

This report summarizes errors, obstacles, and notable findings while running the Human Action Recognition pipeline in this workspace.

## Executive summary
- No runtime exceptions were captured in artifacts; pipeline runs end-to-end.
- ResNet-18: trained and evaluated successfully (test accuracy ≈ 78.52%).
- ViT-B/16: trained but underperformed (test accuracy ≈ 42.22%) and ran significantly slower per epoch.
- No validation split was used; potential overfitting wasn’t monitored during training.
- No stdout/stderr logs saved in `logs/`, which makes post-mortem debugging harder.

## Evidence from artifacts
- ResNet outputs (`outputs/resnet18/`)
  - `train_log.json`: train_acc rose to ≈ 0.9968 by epoch 20; epoch time ~7.3–8.7s.
  - `final_test_acc.json`: `{ "test_acc": 0.7851851851851852 }`.
  - `test_metrics.csv/json`: accuracy 0.7852; macro F1 ~0.7847.
- ViT outputs (`outputs/vit_b16/`)
  - `train_log.json`: train_acc improved slowly to ≈ 0.4735 by epoch 20; epoch time ~27.3–28.2s.
  - `final_test_acc.json`: `{ "test_acc": 0.4222222222222222 }`.
  - `test_metrics.csv/json`: accuracy 0.4222; macro F1 ~0.4117.
- `logs/` directory is empty (no `.log` files).

## Observed issues and likely root causes
1) ViT hyperparameters not tuned for transformers
- Observed: `outputs/vit_b16/config.json` shows `lr=1e-3` and `weight_decay=5e-4` (ResNet-like defaults).
- ViT typically benefits from lower LR (~3e-4), higher weight decay (~0.05), plus label smoothing and MixUp.
- Effect: Slow/poor convergence (train_acc ~0.47 by epoch 20) and low test accuracy.

2) No validation split (and thus no early stopping)
- Evidence: `val_acc` is null for all epochs in both `train_log.json` files.
- Effect: Overfitting likely (ResNet train_acc ~0.997 vs test_acc ~0.785), and best checkpoint selection relied on training accuracy.

3) Missing run-time logs
- Evidence: `logs/` empty despite outputs existing.
- Effect: Harder to audit warnings (e.g., CUDA, cuDNN, AMP) or intermittent errors during training/eval.

4) Training speed and hardware utilization
- ViT epochs (~27.5s) are ~3–4× slower than ResNet (~7–9s), which is expected but can worsen without AMP.
- If CUDA or mixed precision weren’t in use, speed and accuracy may suffer (not confirmed here).

5) Augmentation/regularization strength
- Current train transforms: Resize→224, RandomHorizontalFlip(0.5), RandomApply(ColorJitter, p=0.3), RandomAffine(±15°, small translate/scale), Normalize.
- These are OK for ResNet but often light for ViT; stronger policies (RandAugment/AutoAugment) and MixUp/CutMix commonly improve ViT.

6) Config vs CLI mismatch
- `configs/vit_b16.yaml` includes recommended values (lr=3e-4, weight_decay=0.05, label_smoothing=0.1), but `train.py` CLI defaults are ResNet-oriented and appear to have been used for the recorded ViT run.

## Actionable recommendations
- Re-train ViT with:
  - `--lr 3e-4 --weight-decay 0.05 --label-smoothing 0.1 --epochs 20 --batch-size 128`.
  - Consider enabling AMP for speed.
  - Consider MixUp (α≈0.2) and/or CutMix; add RandomResizedCrop(224) and optionally RandAugment.
- Use a validation split and select checkpoints by `val_acc`:
  - Add `--val-split 0.1` during training; optionally add early stopping.
- Capture logs for easier debugging:
  - Run via `./run_all.sh <DATA_ROOT>` or pipe to `tee` (e.g., `| tee logs/train_vit_b16.log`).
- Verify `timm` and CUDA availability where applicable.

## Conclusion
The code runs without hard errors. The main obstacles were suboptimal ViT hyperparameters, lack of validation-driven model selection, and missing logs. Addressing these should significantly improve ViT performance and overall reproducibility.

## How to record new results in the timeline
- After you complete a run and `test_metrics.json` (or `final_test_acc.json`) is written under an outputs folder, append it to the timeline and regenerate the markdown:
  - ResNet example:
    - python report/update_timeline.py --model resnet18 --outputs outputs/resnet18 --tag "your change note" --timeline-json report/performance_timeline.json --regenerate-md report/REPORT.md --resnet outputs/resnet18 --vit outputs/vit_b16
  - ViT example:
    - python report/update_timeline.py --model vit_b16 --outputs outputs/vit_b16 --tag "your change note" --timeline-json report/performance_timeline.json --regenerate-md report/REPORT.md --resnet outputs/resnet18 --vit outputs/vit_b16
  - The timeline will be shown in REPORT.md under "Performance timeline".
