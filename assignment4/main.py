"""One-command reproduction: Python 3.12; dependency versions in requirements.txt.

Run: python main.py [--data-dir PATH]
All scientific outputs are local. This script performs no network or Git operations.
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import sklearn

import classify
import regress
import ablations
from common import ROOT, load_data


def verify_baseline(data, cls, reg, output):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    command = [sys.executable, str(data.directory / 'baselines.py')]
    process = subprocess.run(command + ['--json'], cwd=data.directory, env=env,
                             text=True, encoding='utf-8', capture_output=True, check=True)
    text = process.stdout
    reference = json.loads(text[text.index('\n{') + 1:])
    (output / 'course_baseline.txt').write_text(text, encoding='utf-8')
    (output / 'baseline.json').write_text(json.dumps(reference, indent=2), encoding='utf-8')
    models = {'cleveland/cls/SVM (linear)': cls['baseline']['linear'],
              'cleveland/cls/SVM (RBF)': cls['baseline']['rbf'],
              'cleveland/reg/Ridge (alpha=1)': reg['baseline']['ridge'],
              'cleveland/reg/Regression Tree (d=3)': reg['baseline']['tree'],
              'cleveland/reg/Lasso (alpha=0.01)': next(r for r in reg['lasso'] if r.params['alpha'] == 0.01)}
    mine, comparisons = {}, []
    for key, result in models.items():
        mine[key] = {metric: round(result.metrics[metric], 6) for metric in reference[key]}
        for metric, expected in reference[key].items():
            actual = mine[key][metric]
            comparisons.append({'method': key, 'metric': metric, 'baseline': expected,
                                'mine': actual, 'difference': actual - expected})
    mine_path = output / 'mine.json'
    mine_path.write_text(json.dumps(mine, indent=2), encoding='utf-8')
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(output / 'reproduction_check.csv', index=False, encoding='utf-8-sig')
    if not comparison['difference'].abs().le(0.01).all():
        raise AssertionError('Baseline reproduction failed; inspect results/reproduction_check.csv.')
    verification = subprocess.run(command + ['--verify', str(mine_path)], cwd=data.directory, env=env,
                                  text=True, encoding='utf-8', capture_output=True, check=True)
    (output / 'baseline_verification.txt').write_text(verification.stdout, encoding='utf-8')
    print(f'Baseline check passed: {len(comparison)} metrics; max difference = '
          f'{comparison.difference.abs().max():.6g}', flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=str)
    parser.add_argument('--report-only', action='store_true', help='Regenerate presentation from the last local run.')
    parser.add_argument('--course-only', action='store_true', help='Only rerun required course scans and ablations.')
    args = parser.parse_args()
    output = ROOT / 'results'
    output.mkdir(exist_ok=True)
    cache = ROOT / 'tmp' / 'experiments.pkl'
    cache.parent.mkdir(exist_ok=True)
    if args.report_only:
        # Trusted local cache generated only by this script; never load downloaded pickle files.
        with cache.open('rb') as stream:
            data, cls, reg, abl, comparison = pickle.load(stream)
    else:
        data = load_data(args.data_dir)
        print('Task A: fixed-fold SVM scans', flush=True)
        cls = classify.run(data, output)
        print('Task B: depth, pruning, Ridge and sparsity checks', flush=True)
        reg = regress.run(data, output)
        comparison = verify_baseline(data, cls, reg, output)
        print('Four required ablations', flush=True)
        abl = ablations.run(data, cls, reg, output)
        with cache.open('wb') as stream:
            pickle.dump((data, cls, reg, abl, comparison), stream)
    versions = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                'scikit-learn': sklearn.__version__, 'matplotlib': matplotlib.__version__}
    manifest = {'versions': versions, 'seed': 42, 'single_split_seeds': list(range(10)),
                'data_sha256': {name: hashlib.sha256((data.directory / name).read_bytes()).hexdigest()
                                for name in ['heart_cleveland.csv', 'splits.json', 'baselines.py']}}
    (output / 'environment.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Generating figures and measured tables; preserving report narrative', flush=True)
    from reporting import create_report
    create_report(data, cls, reg, abl, comparison, versions)
    if not args.course_only:
        from threadpoolctl import threadpool_limits
        from optimization import run as run_optimization
        if args.report_only:
            from optimization_reporting import build_report
            names = ('summary', 'folds', 'inner_candidates', 'selected_parameters',
                     'selected_features', 'oof_predictions', 'paired_differences')
            frames = {name: pd.read_csv(output / 'optimization' / (name + '.csv')) for name in names}
            build_report(data, frames)
        else:
            with threadpool_limits(limits=1):
                run_optimization(data)
    if not args.course_only:
        from iteration2 import run as run_iteration2, load_frames
        if args.report_only:
            from iteration2_reporting import build_report as build_iteration2_report
            build_iteration2_report(load_frames())
        else:
            with threadpool_limits(limits=1):
                run_iteration2(data)
    print('Done. Read report.md and analysis.md; details are in results/ and figures/.', flush=True)


if __name__ == '__main__':
    main()
