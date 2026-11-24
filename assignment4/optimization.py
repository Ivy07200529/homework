"""Literature-informed, locally reproducible optimization extension.

The course five folds remain the outer evaluation. Inner validation reuses the
other four supplied fold groups; no fresh random split or new data is introduced.
Run: python optimization.py [--data-dir PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from common import (ROOT, SEED, classification_metrics, evaluate, load_data,
                    pipeline, regression_metrics)
from regress import PathPrunedTree

OUT = ROOT / 'results' / 'optimization'
FIG = ROOT / 'figures' / 'optimization'
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
GAMMA_GRID = ['scale', 0.001, 0.003, 0.01, 0.03, 0.1]
RIDGE_GRID = [0.000001, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
OLD_C = [0.01, 0.1, 1.0, 10.0]
OLD_GAMMA = ['scale', 0.01, 0.1, 1.0, 10.0]
STRATEGIES = ['nested_original', 'nested_refined', 'nested_filter', 'nested_typed']
NOMINAL = ['cp', 'restecg', 'slope', 'thal']
BINARY = ['sex', 'fbs', 'exang']


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (DecisionTreeRegressor, PathPrunedTree)):
        return repr(value)
    raise TypeError(type(value).__name__)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, default=json_default, sort_keys=True)


def estimator(family, strategy, features):
    models = {'linear': SVC(kernel='linear'), 'rbf': SVC(kernel='rbf'),
              'ridge': Ridge(), 'tree': DecisionTreeRegressor(random_state=SEED)}
    model = models[family]
    if strategy == 'nested_typed':
        nominal = [i for i, name in enumerate(features) if name in NOMINAL]
        binary = [i for i, name in enumerate(features) if name in BINARY]
        numeric = [i for i, name in enumerate(features) if name not in NOMINAL + BINARY]
        pre = ColumnTransformer([
            ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                                  ('scale', StandardScaler())]), numeric),
            ('nominal', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                  ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), nominal),
            ('binary', SimpleImputer(strategy='most_frequent'), binary)])
        # Binary and one-hot columns retain 0/1 units: this is an explicitly
        # bundled type-aware preprocessing intervention, not a one-factor test.
        return Pipeline([('preprocess', pre), ('model', model)])
    steps = [('impute', SimpleImputer(strategy='median'))]
    if family != 'tree':
        steps.append(('scale', StandardScaler()))
    if strategy == 'nested_filter':
        steps.append(('select', SelectKBest(f_classif if family in ('linear', 'rbf') else f_regression)))
    return Pipeline(steps + [('model', model)])


def parameter_grid(family, strategy):
    original = strategy == 'nested_original'
    if family in ('linear', 'rbf'):
        grid = {'model__C': OLD_C if original else C_GRID}
        if family == 'rbf':
            grid['model__gamma'] = OLD_GAMMA if original else GAMMA_GRID
    elif family == 'ridge':
        grid = {'model__alpha': [0.000001, 0.01, 0.1, 1, 10, 100, 1000, 10000] if original else RIDGE_GRID}
    elif original:
        return [
            {'model': [DecisionTreeRegressor(random_state=SEED)],
             'model__max_depth': [1, 2, 3, 4, 5, 6, 8, 10, None]},
            {'model': [PathPrunedTree()],
             'model__path_fraction': [0, .25, .5, .65, .75, .85, .9, .95, 1]}]
    else:
        grid = {'model__max_depth': [2, 3, 4, 5, None],
                'model__min_samples_leaf': [1, 3, 5, 10, 20]}
    if strategy == 'nested_filter':
        grid['select__k'] = [7, 10, 'all']
    return grid


def nested_splits(data, outer_train, outer_test):
    """Translate unchanged original fold groups into local training indices."""
    inner, evidence = [], []
    covered = []
    for fold, (_, original_test) in enumerate(data.cv, 1):
        validation = np.intersect1d(outer_train, original_test)
        if not len(validation):
            continue
        train = np.setdiff1d(outer_train, validation)
        assert not np.intersect1d(train, validation).size
        assert not np.intersect1d(np.union1d(train, validation), outer_test).size
        train_local = np.flatnonzero(np.isin(outer_train, train))
        val_local = np.flatnonzero(np.isin(outer_train, validation))
        inner.append((train_local, val_local))
        covered.extend(validation.tolist())
        evidence.append({'course_fold': fold, 'train_rows': train.tolist(), 'validation_rows': validation.tolist()})
    assert len(inner) == 4
    assert np.array_equal(np.sort(covered), outer_train)
    return inner, evidence


def aggregate(rows, task):
    frame = pd.DataFrame(rows)
    names = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'sensitivity', 'specificity'] if task == 'cls' else ['r2', 'mae', 'mse', 'rmse']
    result = {name: float(frame[name].mean()) for name in names}
    metric = 'auc' if task == 'cls' else 'r2'
    result[metric + '_std'] = float(frame[metric].std(ddof=0))
    if task == 'reg':
        result['rmse'] = float(np.sqrt(frame.mse.mean()))
    return result


def audit_fitted_preprocessing(pipe, train_X):
    if 'impute' in pipe.named_steps:
        np.testing.assert_allclose(pipe.named_steps['impute'].statistics_, np.nanmedian(train_X, axis=0))
        if 'scale' in pipe.named_steps:
            expected = pipe.named_steps['impute'].transform(train_X).mean(axis=0)
            np.testing.assert_allclose(pipe.named_steps['scale'].mean_, expected, atol=1e-12)
    else:
        pre = pipe.named_steps['preprocess']
        for name, transform, columns in pre.transformers_:
            if name == 'numeric':
                np.testing.assert_allclose(transform.named_steps['impute'].statistics_, np.nanmedian(train_X[:, columns], axis=0))
            elif name == 'nominal':
                filled = transform.named_steps['impute'].transform(train_X[:, columns])
                for column, levels in enumerate(transform.named_steps['encode'].categories_):
                    np.testing.assert_array_equal(levels, np.unique(filled[:, column]))


def run_nested(data, family, strategy, features, scenario='full'):
    task = 'cls' if family in ('linear', 'rbf') else 'reg'
    y = data.binary if task == 'cls' else data.y
    X = data.frame[features].to_numpy(dtype=float)
    identifier = f'{scenario}/{family}/{strategy}'
    folds, candidates, choices, selections = [], [], [], []
    prediction, scores, coverage = np.full(len(y), np.nan), np.full(len(y), np.nan), np.zeros(len(y), dtype=int)
    for fold, (train, test) in enumerate(data.cv, 1):
        inner, _ = nested_splits(data, train, test)
        search = GridSearchCV(estimator(family, strategy, features), parameter_grid(family, strategy),
                              scoring='roc_auc' if task == 'cls' else 'r2', cv=inner,
                              refit=True, n_jobs=1, error_score='raise', return_train_score=True)
        search.fit(X[train], y[train])
        fitted = search.best_estimator_
        audit_fitted_preprocessing(fitted, X[train])
        pred = fitted.predict(X[test])
        score = fitted.decision_function(X[test]) if task == 'cls' else pred
        metric = classification_metrics(y[test], pred, score) if task == 'cls' else regression_metrics(y[test], pred)
        prediction[test], scores[test] = pred, score
        coverage[test] += 1
        folds.append({'id': identifier, 'family': family, 'strategy': strategy, 'scenario': scenario,
                      'task': task, 'fold': fold, 'n_train': len(train), 'n_test': len(test), **metric})
        choices.append({'id': identifier, 'fold': fold, 'parameters': dumps(search.best_params_),
                        'best_inner_score': search.best_score_, 'candidate_count': len(search.cv_results_['params'])})
        for i, params in enumerate(search.cv_results_['params']):
            row = {'id': identifier, 'outer_fold': fold, 'parameters': dumps(params),
                   'inner_mean': search.cv_results_['mean_test_score'][i],
                   'inner_std': search.cv_results_['std_test_score'][i],
                   'inner_training_mean': search.cv_results_['mean_train_score'][i],
                   'rank': int(search.cv_results_['rank_test_score'][i])}
            for inner_fold in range(4):
                row[f'inner_fold{inner_fold + 1}_score'] = search.cv_results_[f'split{inner_fold}_test_score'][i]
            candidates.append(row)
        if 'select' in fitted.named_steps:
            support = fitted.named_steps['select'].get_support()
            for name, selected in zip(features, support):
                selections.append({'id': identifier, 'fold': fold, 'feature': name, 'selected': bool(selected)})
    assert np.all(coverage == 1) and np.isfinite(scores).all()
    summary = {'id': identifier, 'family': family, 'strategy': strategy, 'scenario': scenario, 'task': task,
               **aggregate(folds, task)}
    oof = pd.DataFrame({'id': identifier, 'row_index': np.arange(len(y)), 'target': y,
                        'prediction': prediction, 'score': scores})
    return summary, folds, candidates, choices, selections, oof


def fixed_baselines(data):
    summaries, folds, predictions = [], [], []
    for family in ('linear', 'rbf', 'ridge', 'tree', 'majority', 'mean'):
        task = 'cls' if family in ('linear', 'rbf', 'majority') else 'reg'
        if family == 'majority':
            pipe = pipeline(DummyClassifier(strategy='most_frequent'))
        elif family == 'mean':
            pipe = pipeline(DummyRegressor(strategy='mean'))
        else:
            pipe = estimator(family, 'fixed', data.features)
            if family == 'tree':
                pipe.set_params(model__max_depth=3)
        run = evaluate(family, pipe, data.X, data.binary if task == 'cls' else data.y, data.cv, task)
        identifier = f'full/{family}/fixed'
        summaries.append({'id': identifier, 'family': family, 'strategy': 'fixed', 'scenario': 'full', 'task': task,
                          **aggregate(run.folds.to_dict('records'), task)})
        folds += run.folds.assign(id=identifier, family=family, strategy='fixed', scenario='full', task=task).to_dict('records')
        predictions.append(pd.DataFrame({'id': identifier, 'row_index': np.arange(len(data.y)),
                                         'target': data.binary if task == 'cls' else data.y,
                                         'prediction': run.prediction, 'score': run.scores}))
    return summaries, folds, predictions


def paired_comparisons(summary, folds):
    rows = []
    for family in ('linear', 'rbf', 'ridge', 'tree'):
        metric = 'auc' if family in ('linear', 'rbf') else 'r2'
        base_id = f'full/{family}/nested_original'
        base = folds[folds.id == base_id].set_index('fold')[metric]
        ids = summary[(summary.family == family) & (summary.scenario == 'full') &
                      summary.strategy.isin(['nested_refined', 'nested_filter', 'nested_typed'])].id
        for identifier in ids:
            current = folds[folds.id == identifier].set_index('fold')[metric]
            delta = current - base
            rows.append({'reference': base_id, 'candidate': identifier, 'metric': metric,
                         'mean_delta': delta.mean(), 'fold_delta_std': delta.std(ddof=0),
                         'improved_folds': int((delta > 0).sum()),
                         **{f'fold{i}_delta': delta.loc[i] for i in range(1, 6)}})
    return pd.DataFrame(rows)


def run(data=None):
    data = data or load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    protocol = []
    for fold, (train, test) in enumerate(data.cv, 1):
        _, evidence = nested_splits(data, train, test)
        protocol.append({'outer_fold': fold, 'train_rows': train.tolist(), 'test_rows': test.tolist(), 'inner': evidence})
    (OUT / 'split_audit.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    summaries, folds, predictions = fixed_baselines(data)
    candidates, choices, selections = [], [], []
    jobs = [(family, strategy, data.features, 'full') for family in ('linear', 'rbf', 'ridge', 'tree')
            for strategy in STRATEGIES if not (family == 'tree' and strategy == 'nested_typed')]
    reduced = [name for name in data.features if name not in ('ca', 'thal')]
    jobs += [(family, 'nested_refined', reduced, 'without_ca_thal') for family in ('linear', 'ridge')]
    for i, (family, strategy, features, scenario) in enumerate(jobs, 1):
        print(f'[{i}/{len(jobs)}] {scenario}/{family}/{strategy}', flush=True)
        summary, ff, cc, ch, ss, pp = run_nested(data, family, strategy, features, scenario)
        summaries.append(summary)
        folds.extend(ff)
        candidates.extend(cc)
        choices.extend(ch)
        selections.extend(ss)
        predictions.append(pp)
        print('  ' + dumps({k: summary[k] for k in ('auc', 'accuracy') if k in summary} or
                           {k: summary[k] for k in ('r2', 'mae')}), flush=True)
    frames = {'summary': pd.DataFrame(summaries), 'folds': pd.DataFrame(folds),
              'inner_candidates': pd.DataFrame(candidates), 'selected_parameters': pd.DataFrame(choices),
              'selected_features': pd.DataFrame(selections), 'oof_predictions': pd.concat(predictions, ignore_index=True)}
    frames['paired_differences'] = paired_comparisons(frames['summary'], frames['folds'])
    for name, frame in frames.items():
        frame.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')
    metadata = {'python': platform.python_version(), 'sklearn': sklearn.__version__, 'seed': SEED,
                'inner_folds': 'four unchanged course fold groups remaining after outer holdout',
                'outer_folds': 5, 'strategies': STRATEGIES, 'C_grid': C_GRID, 'gamma_grid': GAMMA_GRID,
                'ridge_grid': RIDGE_GRID, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'data_sha256': {name: hashlib.sha256((data.directory / name).read_bytes()).hexdigest()
                                for name in ('heart_cleveland.csv', 'splits.json')},
                'evaluation_runs': len(summaries), 'inner_parameter_combinations_across_outer_folds': len(candidates)}
    (OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    from optimization_reporting import build_report
    build_report(data, frames)
    print('Completed: results/optimization/tables.md', flush=True)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    data = load_data(args.data_dir)
    if args.report_only:
        from optimization_reporting import build_report
        frames = {name: pd.read_csv(OUT / (name + '.csv')) for name in
                  ('summary', 'folds', 'inner_candidates', 'selected_parameters', 'selected_features',
                   'oof_predictions', 'paired_differences')}
        build_report(data, frames)
    else:
        with threadpool_limits(limits=1):
            run(data)


if __name__ == '__main__':
    main()
