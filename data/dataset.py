import os
from typing import Tuple, List, Optional
from PIL import Image
from torchvision import datasets, transforms


def build_transforms(img_size: int, is_train: bool):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.2, 0.1)], p=0.3),
            transforms.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


def build_datasets(data_root: str, img_size: int):
    train_dir = os.path.join(data_root, 'train')
    test_dir = os.path.join(data_root, 'test')
    train_ds = datasets.ImageFolder(train_dir, transform=build_transforms(img_size, True))
    test_ds = datasets.ImageFolder(test_dir, transform=build_transforms(img_size, False))
    return train_ds, test_ds
