"""Shared, fold-local experiment machinery. No course baseline implementation is imported."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42


def find_data(directory=None):
    candidates = [Path(directory)] if directory else [
        ROOT / 'assignment4-data', ROOT / 'assignment4-data' / 'assignment4-data',
        ROOT.parent / 'assignment4-data', ROOT]
    for path in candidates:
        if all((path / name).is_file() for name in ('heart_cleveland.csv', 'splits.json', 'baselines.py')):
            return path.resolve()
    raise FileNotFoundError('Use --data-dir to specify the course data directory (CSV, splits.json, baselines.py).')


@dataclass
class Data:
    frame: pd.DataFrame
    X: np.ndarray
    y: np.ndarray
    binary: np.ndarray
    features: list
    cv: list
    directory: Path


def load_data(directory=None):
    path = find_data(directory)
    frame = pd.read_csv(path / 'heart_cleveland.csv')
    features = frame.columns.drop('num').tolist()
    y = frame['num'].to_numpy(dtype=float)
    spec = json.loads((path / 'splits.json').read_text(encoding='utf-8'))['cleveland']
    folds = [np.asarray(f, dtype=int) for f in spec['folds']]
    n = len(frame)
    if n != spec['n'] or len(folds) != 5 or not np.array_equal(np.sort(np.concatenate(folds)), np.arange(n)):
        raise ValueError('The supplied folds must partition the original CSV rows exactly once.')
    if len(features) != 13 or not np.isin(y, np.arange(5)).all():
        raise ValueError('Unexpected feature schema or target values.')
    cv = [(np.setdiff1d(np.arange(n), test), test) for test in folds]
    return Data(frame, frame[features].to_numpy(dtype=float), y, (y > 0).astype(int), features, cv, path)


def pipeline(model, scale=False, polynomial=False):
    steps = [('impute', SimpleImputer(strategy='median'))]
    if polynomial:
        # Center original features before expansion, then scale each expanded term.
        steps += [('input_scale', StandardScaler()),
                  ('polynomial', PolynomialFeatures(2, include_bias=False))]
    if scale:
        steps += [('scale', StandardScaler())]
    return Pipeline(steps + [('model', model)])


def classification_metrics(y, pred, score):
    result = {'accuracy': accuracy_score(y, pred),
              'precision': precision_score(y, pred, zero_division=0),
              'recall': recall_score(y, pred, zero_division=0),
              'f1': f1_score(y, pred, zero_division=0),
              'auc': roc_auc_score(y, score), 'hard_auc': roc_auc_score(y, pred)}
    for label in (0, 1):
        yt, yp = (y == label).astype(int), (pred == label).astype(int)
        result.update({f'class{label}_accuracy': accuracy_score(yt, yp),
                       f'class{label}_precision': precision_score(yt, yp, zero_division=0),
                       f'class{label}_recall': recall_score(yt, yp, zero_division=0),
                       f'class{label}_f1': f1_score(yt, yp, zero_division=0),
                       f'class{label}_auc': roc_auc_score(yt, score if label == 1 else -score)})
    result['sensitivity'] = result['recall']
    result['specificity'] = result['class0_recall']
    return result


def regression_metrics(y, pred):
    return {'r2': r2_score(y, pred), 'mae': mean_absolute_error(y, pred),
            'mse': mean_squared_error(y, pred), 'rmse': np.sqrt(mean_squared_error(y, pred))}


@dataclass
class Result:
    name: str
    params: dict
    task: str
    metrics: dict
    folds: pd.DataFrame
    prediction: np.ndarray
    scores: np.ndarray
    models: list

    def row(self):
        return {'name': self.name, **self.params, **self.metrics}


def evaluate(name, estimator, X, y, cv, task, params=None):
    predictions, scores = np.full(len(y), np.nan), np.full(len(y), np.nan)
    coverage = np.zeros(len(y), dtype=int)
    rows, models = [], []
    for fold, (train, test) in enumerate(cv, 1):
        if np.intersect1d(train, test).size:
            raise ValueError('Train/test overlap.')
        fitted = clone(estimator).fit(X[train], y[train])
        pred = fitted.predict(X[test])
        train_pred = fitted.predict(X[train])
        if task == 'cls':
            if hasattr(fitted, 'decision_function'):
                score, train_score = fitted.decision_function(X[test]), fitted.decision_function(X[train])
            else:
                score, train_score = fitted.predict_proba(X[test])[:, 1], fitted.predict_proba(X[train])[:, 1]
            row = classification_metrics(y[test], pred, score)
            row['train_auc'] = roc_auc_score(y[train], train_score)
            row['train_accuracy'] = accuracy_score(y[train], train_pred)
        else:
            score = pred
            row = regression_metrics(y[test], pred)
            row['train_r2'] = r2_score(y[train], train_pred)
        model = fitted.named_steps['model']
        tree = getattr(model, 'tree_model_', model)
        if hasattr(tree, 'tree_'):
            leaf = tree.tree_.children_left == -1
            counts = tree.tree_.n_node_samples[leaf]
            row.update(leaves=tree.get_n_leaves(), depth=tree.get_depth(),
                       leaf_samples_mean=counts.mean(), leaf_samples_min=counts.min(),
                       singleton_leaves=int((counts == 1).sum()))
        if hasattr(model, 'selected_alpha_'):
            row['ccp_alpha'] = model.selected_alpha_
        if hasattr(model, 'coef_'):
            row['zero_coefficients'] = int((model.coef_ == 0).sum())
        rows.append({'fold': fold, 'n_train': len(train), 'n_test': len(test), **row})
        predictions[test], scores[test] = pred, score
        coverage[test] += 1
        models.append(fitted)
    if not np.all(coverage == 1) or not np.isfinite(scores).all():
        raise AssertionError('OOF predictions must cover each original row exactly once.')
    frame = pd.DataFrame(rows)
    metrics = {col: float(frame[col].mean()) for col in frame if col not in ('fold', 'n_train', 'n_test')}
    primary = 'auc' if task == 'cls' else 'r2'
    metrics[primary + '_std'] = float(frame[primary].std(ddof=0))
    if task == 'reg':
        metrics['mean_fold_rmse'] = metrics['rmse']
        # Match baselines.py: sqrt(mean of fold MSE), not mean of fold RMSE.
        metrics['rmse'] = float(np.sqrt(frame['mse'].mean()))
    return Result(name, params or {}, task, metrics, frame, predictions, scores, models)


def save_results(results, filename, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r.row() for r in results]).to_csv(output / f'{filename}.csv', index=False, encoding='utf-8-sig')
    pd.concat([r.folds.assign(name=r.name, configuration=json.dumps(r.params, ensure_ascii=False))
               for r in results], ignore_index=True).to_csv(output / f'{filename}_folds.csv', index=False, encoding='utf-8-sig')


def best(results, metric, maximize=True):
    return sorted(results, key=lambda r: r.metrics[metric], reverse=maximize)[0]
