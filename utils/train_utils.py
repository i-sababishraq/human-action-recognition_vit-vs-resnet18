import os
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm


@dataclass
class TrainConfig:
    model: str
    img_size: int = 224
    batch_size: int = 128
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 5e-4
    scheduler: str = 'cosine'
    seed: int = 42
    label_smoothing: float = 0.0
    # Preprocessing (filled at runtime from dataset transforms)
    norm_mean: list | None = None
    norm_std: list | None = None

    def to_json(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)


def set_seed(seed: int = 42):
    import random
    import numpy as np
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(obj: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running = 0.0
    correct = 0
    n = 0
    for x, y in tqdm(loader, desc='train', leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running += loss.item() * x.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        n += x.size(0)
    return {'loss': running / n, 'acc': correct / n}


def evaluate(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []
    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in tqdm(loader, desc='eval', leave=False):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            y_true.extend(y.cpu().tolist())
            y_pred.extend(pred.cpu().tolist())
    acc = correct / total
    return acc, y_true, y_pred
