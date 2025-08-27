from typing import Tuple
import torch
import torch.nn as nn
from torchvision import models

try:
    import timm
except Exception:
    timm = None


def get_model(name: str, num_classes: int) -> nn.Module:
    name = name.lower()
    if name == 'resnet18':
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    elif name in {'vit_b16', 'vit-b16', 'vit_b_16'}:
        if timm is None:
            # fallback to torchvision vit
            tv_vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
            tv_vit.heads.head = nn.Linear(tv_vit.heads.head.in_features, num_classes)
            return tv_vit
        m = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=num_classes)
        return m
    else:
        raise ValueError(f'Unknown model: {name}')


def count_params_flops(model: nn.Module, img_size: int = 224) -> Tuple[int, int]:
    # lightweight FLOPs estimate using torch.profiler
    device = next(model.parameters()).device
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as prof:
            _ = model(x)
    # Count MACs via number of operations where available
    # This is a very rough proxy; we will report param count reliably and mark FLOPs as approximate.
    params = sum(p.numel() for p in model.parameters())
    flops = 0
    for evt in prof.key_averages():
        if 'aten::conv' in evt.key or 'aten::matmul' in evt.key or 'aten::mm' in evt.key:
            flops += int(evt.cpu_time_total)
    return params, flops
