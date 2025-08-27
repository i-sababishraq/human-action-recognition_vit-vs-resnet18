#!/usr/bin/env python3
import argparse
import os
import random
from typing import Optional

import cv2
import torch
from torch.nn import functional as F
from PIL import Image

from data.dataset import build_transforms
from models.factory import get_model


def parse_args():
    p = argparse.ArgumentParser(description='Generate a demo video with overlaid predictions')
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--classes', type=str, default=None, help='Optional path to classes.txt; otherwise inferred from folder names')
    p.add_argument('--data-root', type=str, default=None)
    p.add_argument('--images-dir', type=str, default=None, help='Directory of images to stream into a video')
    p.add_argument('--split', type=str, default='test', choices=['train', 'test'])
    p.add_argument('--webcam', type=int, default=None, help='Webcam index (overrides images-dir)')
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--video-out', type=str, default='outputs/demo.mp4')
    p.add_argument('--fps', type=int, default=12)
    p.add_argument('--num-frames', type=int, default=200)
    return p.parse_args()


def load_classes(args):
    if args.classes and os.path.isfile(args.classes):
        with open(args.classes) as f:
            return [l.strip() for l in f if l.strip()]
    if args.data_root:
        classes = []
        d = os.path.join(args.data_root, args.split)
        for name in sorted(os.listdir(d)):
            if os.path.isdir(os.path.join(d, name)):
                classes.append(name)
        return classes
    # fallback
    return None


def put_text(img, text, color=(0, 255, 0)):
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.video_out), exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Infer model architecture from checkpoint name
    model_name = 'resnet18'
    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and 'arch' in ckpt:
        model_name = ckpt['arch']

    classes = load_classes(args)
    num_classes = len(classes) if classes else (len(ckpt.get('classes', [])) if isinstance(ckpt, dict) and 'classes' in ckpt else 15)

    model = get_model(model_name, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt)
    model.eval()

    tfm = build_transforms(args.img_size, is_train=False)

    if args.webcam is not None:
        cap = cv2.VideoCapture(args.webcam)
        assert cap.isOpened(), 'Cannot open webcam'
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(args.video_out, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (w, h))
        frames = 0
        while frames < args.num_frames:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            x = tfm(Image.fromarray(rgb)).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
                probs = F.softmax(logits, dim=1)[0]
                pred = probs.argmax().item()
            label = classes[pred] if classes else f'class_{pred}'
            put_text(frame, f'{label} ({probs[pred]:.2f})')
            out.write(frame)
            frames += 1
        cap.release()
        out.release()
        print(f'Wrote video to {args.video_out}')
        return

    # Image directory mode
    if args.images_dir is None:
        # sample from dataset images
        assert args.data_root, 'Provide --data-root or --images-dir or --webcam'
        split_dir = os.path.join(args.data_root, args.split)
        image_paths = []
        for cls in os.listdir(split_dir):
            cls_dir = os.path.join(split_dir, cls)
            if os.path.isdir(cls_dir):
                for fname in os.listdir(cls_dir)[:50]:
                    if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                        image_paths.append(os.path.join(cls_dir, fname))
    else:
        image_paths = [os.path.join(args.images_dir, f) for f in os.listdir(args.images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    image_paths = image_paths[: args.num_frames]
    assert len(image_paths) > 0, 'No images found'

    # Use first image to set resolution
    first = cv2.imread(image_paths[0])
    h, w = first.shape[:2]
    out = cv2.VideoWriter(args.video_out, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (w, h))

    for p in image_paths:
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = tfm(Image.fromarray(rgb)).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0]
            pred = probs.argmax().item()
        label = classes[pred] if classes else f'class_{pred}'
        put_text(bgr, f'{label} ({probs[pred]:.2f})')
        out.write(bgr)

    out.release()
    print(f'Wrote video to {args.video_out}')


if __name__ == '__main__':
    main()
