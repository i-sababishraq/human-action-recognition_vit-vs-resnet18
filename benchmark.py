#!/usr/bin/env python3
import argparse
import json
import time
import torch
from models.factory import get_model


def parse_args():
    p = argparse.ArgumentParser(description='Compute params and throughput for a model')
    p.add_argument('--model', type=str, choices=['resnet18', 'vit_b16'], default='resnet18')
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--iters', type=int, default=100)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--device', type=str, choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--out', type=str, default=None, help='Optional JSON file to write results')
    return p.parse_args()


def main():
    args = parse_args()
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    m = get_model(args.model, num_classes=15).to(device)
    m.eval()
    x = torch.randn(1, 3, args.img_size, args.img_size, device=device)
    with torch.no_grad():
        for _ in range(args.warmup):
            m(x)
        torch.cuda.synchronize() if device == 'cuda' else None
        t0 = time.time()
        for _ in range(args.iters):
            m(x)
        torch.cuda.synchronize() if device == 'cuda' else None
        dt = time.time() - t0
    fps = args.iters / dt
    params = sum(p.numel() for p in m.parameters())
    result = {
        'model': args.model,
        'device': device,
        'img_size': args.img_size,
        'params': int(params),
        'throughput_fps_1batch': fps,
        'iters': args.iters,
        'warmup': args.warmup,
    }
    print(result)
    if args.out:
        import os
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
