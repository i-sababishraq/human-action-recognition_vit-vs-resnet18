# Human Action Recognition: ResNet18 vs ViT

This project trains and evaluates two image classifiers on the Kaggle Human Action Recognition dataset (15 classes):
- ResNet-18 (torchvision)
- ViT-B/16 (timm)

It includes: reproducible training, test-set evaluation to CSV, training logs, demo video generation with overlayed predictions, and a short report with insights and computational comparisons.

## Dataset
Kaggle: https://www.kaggle.com/datasets/shashankrapolu/human-action-recognition-dataset/data

Expected layout after download/unzip:
```
<DATA_ROOT>/
  train/
    <class-1>/...jpg
    ...
  test/
    <class-1>/...jpg
    ...
```

If your archive has a different top-level folder, point `--data-root` to the directory that contains `train/` and `test/`.

## Quickstart

1) Create conda env and install deps
```
conda env create -f environment.yml
conda activate har
```

Alternatively (pip):
```
pip install -r requirements.txt
```

Alternatively (conda requirements.txt style):
```
conda create -n har --yes
conda activate har
conda install --yes --file conda-requirements.txt
pip install -r requirements.txt
```

2) Train models
```
# Option A: Get dataset via Kaggle CLI first (recommended)
#  - Place your Kaggle API token at ~/.kaggle/kaggle.json and run:
#  chmod 600 ~/.kaggle/kaggle.json
#  - Then download/unzip into /data/HAR:
#  bash scripts/download_kaggle.sh /data/HAR

# ResNet-18
python train.py --model resnet18 --data-root /path/to/dataset --epochs 20 --batch-size 128 --out outputs/resnet18

# ViT-B/16
python train.py --model vit_b16 --data-root /path/to/dataset --epochs 20 --batch-size 128 --out outputs/vit_b16
```
Training artifacts: checkpoints (*.pt), JSON metrics, and logs under `outputs/<run>/` and `logs/`.

3) Evaluate on test set and export results
```
# ResNet-18
python eval.py --data-root /path/to/dataset \
  --checkpoint outputs/resnet18/best.pt \
  --out-csv outputs/resnet18/test_metrics.csv \
  --dump-preds outputs/resnet18/test_predictions.csv

# ViT-B/16
python eval.py --data-root /path/to/dataset \
  --checkpoint outputs/vit_b16/best.pt \
  --out-csv outputs/vit_b16/test_metrics.csv \
  --dump-preds outputs/vit_b16/test_predictions.csv
```

The evaluation CSVs above (accuracy, macro metrics) and prediction CSVs are what graders will check.

4) Generate a live-demo video with overlaid predictions
```
python demo_video.py --data-root /path/to/dataset \
  --checkpoint outputs/resnet18/best.pt \
  --split test --num-frames 200 \
  --video-out outputs/resnet18/demo.mp4
```
Use your webcam with `--webcam 0` (requires GUI permissions) or provide `--images-dir`.

5) Auto-run everything
```
bash run_all.sh /path/to/dataset
```
This trains both models (short schedule by default), evaluates, benchmarks, and writes a summary under `report/`.

6) Create submission zip (code + report + logs)
```
bash scripts/make_zip.sh
```
Outputs: `submission_har.zip`.

## Grading checklist mapping
- Conda requirements file: `conda-requirements.txt` (plus `environment.yml`).
- CLI to generate evaluation results: see commands under Quickstart step 3 and `commands.md`.
- Training logs: `outputs/<run>/train_log.json` and `logs/*.log`.
- Test-set CSV metrics: `outputs/<run>/test_metrics.csv` and JSON details side-by-side.
- Demo video: `outputs/<run>/demo.mp4`.

## Reproducibility
- Deterministic seeds (`--seed 42` default)
- Saved config and metric JSON per run
- Fixed train/val split (stratified) when `--val-split > 0`.

## Project Layout
```
HumanActionRecognition/
  configs/
  data/ (dataset + transforms)
  models/
  utils/
  logs/
  outputs/
  report/REPORT.md
  train.py, eval.py, demo_video.py
```

## Notes
- ViT requires larger images (`--img-size 224`) and works best with RandAugment/MixUp (light defaults provided).
- If `timm` isn't available, you can fallback to torchvision ViT by setting `--model vit_tv_b16`.
- Kaggle CLI usage: ensure `~/.kaggle/kaggle.json` exists with your token, and permissions are `600`.
