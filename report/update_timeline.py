#!/usr/bin/env python3
"""
Append a single run's results to a persistent performance timeline and (optionally) regenerate the markdown report.

Usage:
  python report/update_timeline.py \
    --model resnet18 \
    --outputs outputs/resnet18 \
    --tag "baseline" \
    --timeline-json report/performance_timeline.json \
    --regenerate-md report/REPORT.md \
    --resnet outputs/resnet18 --vit outputs/vit_b16

Notes:
- This script reads metrics from <outputs>/test_metrics.json or final_test_acc.json.
- It writes/updates a JSON array at timeline-json, each item with keys:
  { timestamp, model, tag, metrics{accuracy, macro_f1}, outputs_path }
- If --regenerate-md is provided, it calls generate_report.py to include the timeline in markdown.
"""
import argparse
import json
import os
from datetime import datetime


def read_metrics(out_dir: str):
    # Prefer test_metrics.json (eval.py), fallback to final_test_acc.json
    cand_jsons = [
        os.path.join(out_dir, 'test_metrics.json'),
        os.path.join(out_dir, 'final_test_acc.json'),
    ]
    for p in cand_jsons:
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    return json.load(f)
            except Exception:
                pass
    # Fallback: try CSV paired JSON next to CSV name
    # Not strictly needed given above files already exist in this repo
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='Model name, e.g., resnet18 or vit_b16')
    ap.add_argument('--outputs', required=True, help='Directory containing test_metrics.json/final_test_acc.json')
    ap.add_argument('--tag', default=None, help='Short note about what changed (e.g., lr=3e-4, wd=0.05)')
    ap.add_argument('--timeline-json', default=os.path.join('report', 'performance_timeline.json'))
    ap.add_argument('--regenerate-md', default=None, help='If set, path to markdown to regenerate via generate_report.py')
    ap.add_argument('--resnet', default=os.path.join('outputs', 'resnet18'))
    ap.add_argument('--vit', default=os.path.join('outputs', 'vit_b16'))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.timeline_json), exist_ok=True)

    metrics = read_metrics(args.outputs)
    accuracy = None
    macro_f1 = None
    if isinstance(metrics, dict):
        accuracy = metrics.get('accuracy') or metrics.get('test_acc')
        macro_f1 = metrics.get('macro_f1')

    entry = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'model': args.model,
        'tag': args.tag,
        'metrics': {
            'accuracy': accuracy,
            'macro_f1': macro_f1,
        },
        'outputs_path': args.outputs,
    }

    timeline = []
    if os.path.isfile(args.timeline_json):
        try:
            with open(args.timeline_json) as f:
                timeline = json.load(f)
                if not isinstance(timeline, list):
                    timeline = []
        except Exception:
            timeline = []

    timeline.append(entry)

    with open(args.timeline_json, 'w') as f:
        json.dump(timeline, f, indent=2)

    # Optionally regenerate markdown report to include timeline
    if args.regenerate_md:
        # Build command: python report/generate_report.py --out <md> --resnet <...> --vit <...> --timeline-json <timeline>
        import subprocess, sys
        cmd = [sys.executable, os.path.join('report', 'generate_report.py'),
               '--out', args.regenerate_md,
               '--resnet', args.resnet,
               '--vit', args.vit,
               '--timeline-json', args.timeline_json]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print('Warning: failed to regenerate markdown:', e)

    print('Appended to timeline:', entry)


if __name__ == '__main__':
    main()
