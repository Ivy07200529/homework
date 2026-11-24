"""Independently audit saved predictions, row isolation, references and baseline parity."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, r2_score, mean_absolute_error, mean_squared_error)

from common import ROOT, load_data


def main(data_dir=None):
    data = load_data(data_dir)
    directory = ROOT / 'results' / 'optimization'
    summary = pd.read_csv(directory / 'summary.csv')
    folds = pd.read_csv(directory / 'folds.csv')
    predictions = pd.read_csv(directory / 'oof_predictions.csv')
    choices = pd.read_csv(directory / 'selected_parameters.csv')
    metadata = json.loads((directory / 'metadata.json').read_text())
    assert metadata['source_sha256'] == hashlib.sha256((ROOT / 'optimization.py').read_bytes()).hexdigest()
    for name, digest in metadata['data_sha256'].items():
        assert digest == hashlib.sha256((data.directory / name).read_bytes()).hexdigest()
    audit = json.loads((directory / 'split_audit.json').read_text())
    for entry, (expected_train, expected_test) in zip(audit, data.cv):
        train, test = set(entry['train_rows']), set(entry['test_rows'])
        assert train == set(expected_train) and test == set(expected_test)
        assert not train & test
        inner_seen = []
        for inner in entry['inner']:
            fit, validation = set(inner['train_rows']), set(inner['validation_rows'])
            assert fit | validation == train
            assert not fit & validation and not (fit | validation) & test
            assert validation == set(data.cv[inner['course_fold'] - 1][1])
            inner_seen.extend(validation)
        assert sorted(inner_seen) == sorted(train)
    checked = 0
    for record in summary.to_dict('records'):
        run = predictions[predictions.id == record['id']].sort_values('row_index')
        np.testing.assert_array_equal(run.row_index, np.arange(len(data.y)))
        y = data.binary if record['task'] == 'cls' else data.y
        np.testing.assert_array_equal(run.target, y)
        assert np.isfinite(run[['prediction', 'score']]).all().all()
        rebuilt = []
        for fold, (_, test) in enumerate(data.cv, 1):
            target, pred, score = y[test], run.prediction.to_numpy()[test], run.score.to_numpy()[test]
            if record['task'] == 'cls':
                metrics = {'accuracy': accuracy_score(target, pred),
                           'precision': precision_score(target, pred, zero_division=0),
                           'recall': recall_score(target, pred, zero_division=0),
                           'f1': f1_score(target, pred, zero_division=0),
                           'auc': roc_auc_score(target, score),
                           'sensitivity': recall_score(target, pred, zero_division=0),
                           'specificity': recall_score(target, pred, pos_label=0, zero_division=0)}
            else:
                metrics = {'r2': r2_score(target, pred), 'mae': mean_absolute_error(target, pred),
                           'mse': mean_squared_error(target, pred),
                           'rmse': np.sqrt(mean_squared_error(target, pred))}
            saved = folds[(folds.id == record['id']) & (folds.fold == fold)].iloc[0]
            for key, value in metrics.items():
                np.testing.assert_allclose(value, saved[key], atol=1e-12, rtol=1e-12)
                checked += 1
            rebuilt.append(metrics)
        frame = pd.DataFrame(rebuilt)
        means = frame.mean().to_dict()
        if record['task'] == 'reg':
            means['rmse'] = np.sqrt(frame.mse.mean())
        for key, value in means.items():
            np.testing.assert_allclose(value, record[key], atol=1e-12, rtol=1e-12)
    # Confirm fixed extension baselines still reproduce the unchanged course script.
    reference = json.loads((ROOT / 'results' / 'baseline.json').read_text())
    mapping = {'linear': 'cleveland/cls/SVM (linear)', 'rbf': 'cleveland/cls/SVM (RBF)',
               'ridge': 'cleveland/reg/Ridge (alpha=1)', 'tree': 'cleveland/reg/Regression Tree (d=3)'}
    parity = 0
    for family, key in mapping.items():
        saved = summary[(summary.family == family) & (summary.strategy == 'fixed')].iloc[0]
        for metric, value in reference[key].items():
            np.testing.assert_allclose(saved[metric], value, atol=5.1e-7, rtol=0)
            parity += 1
    expected_nested = summary[summary.strategy != 'fixed'].id
    for identifier in expected_nested:
        chosen = choices[choices.id == identifier]
        assert len(chosen) == 5 and set(chosen.fold) == set(range(1, 6))
    links = 0
    for name in ('report.md', 'README.md', 'analysis.md'):
        text = (ROOT / name).read_text(encoding='utf-8')
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if not target.startswith(('https://', 'http://', '#')):
                assert (ROOT / target).is_file(), (name, target)
                links += 1
    result = {'passed': True, 'evaluation_runs': len(summary),
              'oof_rows': len(predictions), 'fold_metric_values_recomputed': checked,
              'fixed_baseline_metrics_verified': parity, 'outer_folds_isolated': len(audit),
              'nested_model_selections': len(choices), 'local_document_links_verified': links,
              'input_and_implementation_hashes_match': True}
    (directory / 'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir')
    main(parser.parse_args().data_dir)
