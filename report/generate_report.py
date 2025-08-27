#!/usr/bin/env python3
import argparse
import os
import json
from datetime import datetime


def load_metrics(dir_path):
    mpath = os.path.join(dir_path, 'test_metrics.json')
    if not os.path.isfile(mpath):
        # read csv JSON pair
        json_path = os.path.join(dir_path, 'test_metrics.json')
        if os.path.isfile(json_path):
            mpath = json_path
    # try generic json saved by eval.py
    for cand in ['test_metrics.json', 'test_metrics.csv', 'test_metrics.json', 'final_test_acc.json']:
        p = os.path.join(dir_path, cand)
        if os.path.isfile(p):
            if p.endswith('.json'):
                with open(p) as f:
                    try:
                        return json.load(f)
                    except Exception:
                        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=str, required=True)
    ap.add_argument('--resnet', type=str, required=True)
    ap.add_argument('--vit', type=str, required=True)
    # Optional timeline support
    ap.add_argument('--timeline-json', type=str, default=os.path.join('report', 'performance_timeline.json'))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def find_json(path_root):
        # eval.py writes <out_csv>.json alongside CSV; search this folder
        for fname in os.listdir(path_root):
            if fname.endswith('.json') and ('metric' not in fname):
                with open(os.path.join(path_root, fname)) as f:
                    try:
                        obj = json.load(f)
                        if isinstance(obj, dict) and 'accuracy' in obj:
                            return obj
                    except Exception:
                        continue
        return None

    r_metrics = find_json(args.resnet) or {}
    v_metrics = find_json(args.vit) or {}

    def load_bench(root):
        import os, json
        p = os.path.join(root, 'benchmark.json')
        if os.path.isfile(p):
            with open(p) as f:
                try:
                    return json.load(f)
                except Exception:
                    return None
        return None

    rb = load_bench(args.resnet) or {}
    vb = load_bench(args.vit) or {}

    def _fmt_float(v):
        try:
            return f"{float(v):.2f}"
        except Exception:
            return str(v)

    # Load configs for normalization info
    def load_cfg(path_root):
        p = os.path.join(path_root, 'config.json')
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    rcfg = load_cfg(args.resnet) or {}
    vcfg = load_cfg(args.vit) or {}

    with open(args.out, 'w') as f:
        f.write('# Report: Human Action Recognition (Auto-generated)\n\n')
        f.write('## Test Metrics\n')
        r_acc = r_metrics.get('accuracy', 'TBD')
        v_acc = v_metrics.get('accuracy', 'TBD')
        f.write(f'- ResNet-18 accuracy: {r_acc}\n')
        f.write(f'- ViT-B/16 accuracy: {v_acc}\n\n')
        f.write('See per-class metrics in the corresponding JSON files.\n')
        # Preprocessing summary
        r_mean = rcfg.get('norm_mean')
        r_std = rcfg.get('norm_std')
        v_mean = vcfg.get('norm_mean')
        v_std = vcfg.get('norm_std')
        if r_mean and r_std or v_mean and v_std:
            f.write('\n### Preprocessing and normalization\n')
            if r_mean and r_std:
                f.write(f"- ResNet-18 Normalize mean={r_mean}, std={r_std}\n")
            if v_mean and v_std:
                f.write(f"- ViT-B/16 Normalize mean={v_mean}, std={v_std}\n")
        f.write('\n\n## Computational Comparisons\n')
        if rb:
            f.write(f"- ResNet-18 params: {rb.get('params','?')} | throughput (1x{rb.get('img_size','?')}): {_fmt_float(rb.get('throughput_fps_1batch','?'))} fps on {rb.get('device','?')}\n")
        if vb:
            f.write(f"- ViT-B/16 params: {vb.get('params','?')} | throughput (1x{vb.get('img_size','?')}): {_fmt_float(vb.get('throughput_fps_1batch','?'))} fps on {vb.get('device','?')}\n")

        # Optional: Performance Timeline
        tjson = args.timeline_json
        if tjson and os.path.isfile(tjson):
            try:
                with open(tjson) as tf:
                    timeline = json.load(tf)
                if isinstance(timeline, list) and timeline:
                    f.write('\n\n## Performance timeline\n')
                    f.write('Entries are in reverse chronological order.\n\n')
                    # sort by timestamp desc if present
                    def _ts(e):
                        ts = e.get('timestamp')
                        try:
                            return datetime.fromisoformat(ts)
                        except Exception:
                            return datetime.min
                    for entry in sorted(timeline, key=_ts, reverse=True):
                        ts = entry.get('timestamp', 'unknown time')
                        model = entry.get('model', 'unknown model')
                        tag = entry.get('tag')
                        acc = entry.get('metrics', {}).get('accuracy')
                        mf1 = entry.get('metrics', {}).get('macro_f1')
                        outs = entry.get('outputs_path', '')
                        acc_str = _fmt_float(acc) if acc is not None else 'NA'
                        mf1_str = _fmt_float(mf1) if mf1 is not None else 'NA'
                        tag_str = f" [{tag}]" if tag else ''
                        f.write(f"- {ts} — {model}{tag_str}: accuracy={acc_str}, macro_f1={mf1_str} ({outs})\n")
            except Exception:
                # timeline rendering is best-effort
                pass

    print(f'Wrote report to {args.out}')


if __name__ == '__main__':
    main()
