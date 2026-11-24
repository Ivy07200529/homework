"""Iteration 2: cross-validated sensitivity targets and severity-aware regression.

Run python iteration2.py. This script uses only local course data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Ridge
from sklearn.metrics import (confusion_matrix, fbeta_score, make_scorer,
                             mean_absolute_error, recall_score)
from sklearn.model_selection import GridSearchCV, cross_val_predict
from threadpoolctl import threadpool_limits

from common import ROOT, classification_metrics, load_data, regression_metrics
from optimization import (C_GRID, GAMMA_GRID, RIDGE_GRID, aggregate,
                          audit_fitted_preprocessing, dumps, estimator, nested_splits)

OUT = ROOT / 'results' / 'iteration2'
RECALL_TARGET = 0.90
TARGETS = [0.85, 0.90, 0.95]
WEIGHTS = [1, 2, 3, 5]
TABLE_NAMES = ['classification_summary', 'classification_folds', 'classification_oof',
               'thresholds', 'inner_oof', 'classification_candidates',
               'classification_severity', 'regression_summary', 'regression_folds',
               'regression_oof', 'regression_candidates', 'regression_choices', 'severity_errors',
               'paired_changes']


def count_tp(y, pred):
    return int(np.sum((y == 1) & (pred == 1)))


def count_tn(y, pred):
    return int(np.sum((y == 0) & (pred == 0)))


def count_positive(y, pred):
    return int(np.sum(y == 1))


def count_negative(y, pred):
    return int(np.sum(y == 0))


def specificity(y, pred):
    return recall_score(y, pred, pos_label=0, zero_division=0)


def macro_grade_mae(y, pred):
    return float(np.mean([mean_absolute_error(y[y == grade], pred[y == grade])
                          for grade in np.unique(y)]))


SCORING = {'auc': 'roc_auc', 'recall': 'recall',
           'specificity': make_scorer(specificity),
           'tp': make_scorer(count_tp), 'tn': make_scorer(count_tn),
           'positive': make_scorer(count_positive), 'negative': make_scorer(count_negative)}


def constrained_best_index(results):
    recall = results['mean_test_tp'] / results['mean_test_positive']
    spec = results['mean_test_tn'] / results['mean_test_negative']
    auc = results['mean_test_auc']
    feasible = np.flatnonzero(recall >= RECALL_TARGET)
    if len(feasible):
        return int(max(feasible, key=lambda i: (spec[i], auc[i], -i)))
    return int(max(range(len(recall)), key=lambda i: (recall[i], spec[i], auc[i], -i)))


def select_recall_threshold(y, scores, target):
    y, scores = np.asarray(y), np.asarray(scores)
    if not 0 < target <= 1 or not np.isfinite(scores).all():
        raise ValueError('Invalid target or non-finite scores.')
    positive_scores = np.sort(scores[y == 1])[::-1]
    if len(positive_scores) == 0:
        raise ValueError('Threshold selection requires positive training examples.')
    required = int(np.ceil(target * len(positive_scores)))
    threshold = float(positive_scores[required - 1])
    assert np.sum((scores >= threshold) & (y == 1)) >= required
    return threshold


class GradeWeightedRidge(RegressorMixin, BaseEstimator):
    """Weights are learned exclusively from the labels passed to each fit call."""
    def __init__(self, alpha=1.0, power=0.0):
        self.alpha = alpha
        self.power = power

    def fit(self, X, y):
        grades, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
        weights = (len(y) / (len(grades) * counts[inverse])) ** self.power
        weights /= weights.mean()
        self.grade_counts_ = dict(zip(grades.tolist(), counts.tolist()))
        self.sample_weight_ = weights
        self.model_ = Ridge(alpha=self.alpha).fit(X, y, sample_weight=weights)
        self.n_features_in_ = X.shape[1]
        self.coef_, self.intercept_ = self.model_.coef_, self.model_.intercept_
        return self

    def predict(self, X):
        return self.model_.predict(X)


def candidate_records(search, fold, source):
    r = search.cv_results_
    rows = []
    for i, params in enumerate(r['params']):
        row = {'outer_fold': fold, 'source': source, 'candidate': i, 'parameters': dumps(params),
               'inner_auc_mean': r['mean_test_auc'][i],
               'inner_pooled_recall': r['mean_test_tp'][i]/r['mean_test_positive'][i],
               'inner_pooled_specificity': r['mean_test_tn'][i]/r['mean_test_negative'][i],
               'selected': i == search.best_index_}
        for inner_fold in range(4):
            for metric in ('auc', 'tp', 'tn', 'positive', 'negative'):
                row[f'inner{inner_fold+1}_{metric}'] = r[f'split{inner_fold}_test_{metric}'][i]
        rows.append(row)
    return rows


def run_classification(data):
    X, y = data.X, data.binary
    folds, oof, threshold_rows, inner_rows, candidates = [], [], [], [], []
    for fold, (train, test) in enumerate(data.cv, 1):
        print(f'Classification outer fold {fold}/5', flush=True)
        inner, _ = nested_splits(data, train, test)
        for source in ('unweighted', 'weighted'):
            grid = {'model__C': C_GRID, 'model__gamma': GAMMA_GRID}
            if source == 'weighted':
                grid['model__class_weight'] = [{0: 1, 1: w} for w in WEIGHTS]
            search = GridSearchCV(estimator('rbf', 'nested_typed', data.features), grid,
                                  scoring=SCORING, refit='auc' if source == 'unweighted' else constrained_best_index,
                                  cv=inner, n_jobs=1, error_score='raise')
            search.fit(X[train], y[train])
            candidates.extend(candidate_records(search, fold, source))
            fitted = search.best_estimator_
            audit_fitted_preprocessing(fitted, X[train])
            # Every threshold-fitting score is from an estimator not fitted on
            # that row. Hyperparameter selection still shares this inner CV.
            inner_scores = cross_val_predict(clone(fitted), X[train], y[train], cv=inner,
                                             method='decision_function', n_jobs=1)
            for idx, score in zip(train, inner_scores):
                inner_rows.append({'outer_fold': fold, 'source': source, 'row_index': idx,
                                   'target': y[idx], 'score': score})
            scores = fitted.decision_function(X[test])
            configs = [('svm_default', None)] + [(f'svm_recall{int(t*100)}', t) for t in TARGETS] if source == 'unweighted' else [
                ('weighted_default', None), ('weighted_recall90', RECALL_TARGET)]
            inner_default = classification_metrics(y[train], (inner_scores >= 0).astype(int), inner_scores)
            chosen = search.cv_results_
            i = search.best_index_
            np.testing.assert_allclose(inner_default['recall'], chosen['mean_test_tp'][i]/chosen['mean_test_positive'][i])
            for strategy, target in configs:
                threshold = 0.0 if target is None else select_recall_threshold(y[train], inner_scores, target)
                pred = (scores >= threshold).astype(int)
                metrics = classification_metrics(y[test], pred, scores)
                metrics['f2'] = fbeta_score(y[test], pred, beta=2, zero_division=0)
                tn, fp, fn, tp = confusion_matrix(y[test], pred, labels=[0, 1]).ravel()
                folds.append({'strategy': strategy, 'fold': fold, 'n_test': len(test),
                              **metrics, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp})
                for idx, prediction, score in zip(test, pred, scores):
                    oof.append({'strategy': strategy, 'fold': fold, 'row_index': idx, 'num': data.y[idx],
                                'target': y[idx], 'prediction': prediction, 'score': score, 'threshold': threshold})
                inner_metrics = classification_metrics(y[train], (inner_scores >= threshold).astype(int), inner_scores)
                threshold_rows.append({'strategy': strategy, 'outer_fold': fold, 'source': source,
                                       'target_recall': target, 'threshold': threshold,
                                       'inner_pooled_recall': inner_metrics['recall'],
                                       'inner_pooled_specificity': inner_metrics['specificity'],
                                       'outer_recall': metrics['recall'], 'outer_specificity': metrics['specificity'],
                                       'selected_parameters': dumps(search.best_params_),
                                       'weighted_selection_feasible': bool(inner_default['recall'] >= RECALL_TARGET)
                                       if source == 'weighted' else None})
    frame, predictions = pd.DataFrame(folds), pd.DataFrame(oof)
    summary, severity = [], []
    for strategy, group in frame.groupby('strategy', sort=False):
        pooled = predictions[predictions.strategy == strategy]
        metrics = aggregate(group.to_dict('records'), 'cls')
        metrics['f2'] = group.f2.mean()
        metrics.update({key: int(group[key].sum()) for key in ('tp', 'tn', 'fp', 'fn')})
        metrics['pooled_recall'] = metrics['tp'] / (metrics['tp'] + metrics['fn'])
        metrics['pooled_specificity'] = metrics['tn'] / (metrics['tn'] + metrics['fp'])
        metrics['target_met_folds_90'] = int((group.recall >= RECALL_TARGET).sum())
        summary.append({'strategy': strategy, **metrics})
        for grade, rows in pooled.groupby('num', sort=True):
            errors = int((rows.prediction != rows.target).sum())
            severity.append({'strategy': strategy, 'grade': int(grade), 'n': len(rows),
                             'false_positives': errors if grade == 0 else 0,
                             'false_negatives': errors if grade > 0 else 0,
                             'class_recall': float((rows.prediction == rows.target).mean())})
    return {'classification_summary': pd.DataFrame(summary), 'classification_folds': frame,
            'classification_oof': predictions, 'thresholds': pd.DataFrame(threshold_rows),
            'inner_oof': pd.DataFrame(inner_rows), 'classification_candidates': pd.DataFrame(candidates),
            'classification_severity': pd.DataFrame(severity)}


def run_regression(data):
    folds, oof, choices, candidates = [], [], [], []
    macro_scorer = make_scorer(macro_grade_mae, greater_is_better=False)
    for fold, (train, test) in enumerate(data.cv, 1):
        print(f'Regression outer fold {fold}/5', flush=True)
        inner, _ = nested_splits(data, train, test)
        for strategy in ('ridge_r2', 'ridge_macro_mae', 'ridge_grade_weighted'):
            pipe = estimator('ridge', 'nested_typed', data.features)
            grid = {'model__alpha': RIDGE_GRID}
            if strategy == 'ridge_grade_weighted':
                pipe.set_params(model=GradeWeightedRidge())
                grid['model__power'] = [0.0, 0.5, 1.0]
            search = GridSearchCV(pipe, grid, scoring={'r2': 'r2', 'macro_mae': macro_scorer},
                                  refit='r2' if strategy == 'ridge_r2' else 'macro_mae', cv=inner,
                                  n_jobs=1, error_score='raise')
            search.fit(data.X[train], data.y[train])
            fitted = search.best_estimator_
            audit_fitted_preprocessing(fitted, data.X[train])
            model = fitted.named_steps['model']
            if isinstance(model, GradeWeightedRidge):
                grades, counts = np.unique(data.y[train], return_counts=True)
                assert model.grade_counts_ == dict(zip(grades.tolist(), counts.tolist()))
                np.testing.assert_allclose(model.sample_weight_.mean(), 1)
            pred = fitted.predict(data.X[test])
            metrics = regression_metrics(data.y[test], pred)
            metrics['macro_grade_mae'] = macro_grade_mae(data.y[test], pred)
            folds.append({'strategy': strategy, 'fold': fold, **metrics})
            for idx, prediction in zip(test, pred):
                oof.append({'strategy': strategy, 'fold': fold, 'row_index': idx,
                            'target': data.y[idx], 'prediction': prediction})
            choices.append({'strategy': strategy, 'outer_fold': fold,
                            'parameters': dumps(search.best_params_),
                            'inner_r2': search.cv_results_['mean_test_r2'][search.best_index_],
                            'inner_macro_mae': -search.cv_results_['mean_test_macro_mae'][search.best_index_],
                            'training_grade_counts': dumps({int(g): int(n) for g, n in
                                                           zip(*np.unique(data.y[train].astype(int), return_counts=True))})})
            for i, params in enumerate(search.cv_results_['params']):
                candidates.append({'strategy': strategy, 'outer_fold': fold, 'parameters': dumps(params),
                                   'inner_r2': search.cv_results_['mean_test_r2'][i],
                                   'inner_macro_mae': -search.cv_results_['mean_test_macro_mae'][i],
                                   'selected': i == search.best_index_})
    frame, predictions = pd.DataFrame(folds), pd.DataFrame(oof)
    summary, errors = [], []
    for strategy, rows in predictions.groupby('strategy', sort=False):
        rows = rows.copy()
        rows['error'] = rows.prediction - rows.target
        rows['absolute_error'] = rows.error.abs()
        rows['under_by_gt1'] = rows.error < -1
        group = frame[frame.strategy == strategy]
        metrics = aggregate(group.to_dict('records'), 'reg')
        metrics['macro_grade_mae'] = group.macro_grade_mae.mean()
        metrics['pooled_macro_grade_mae'] = rows.groupby('target').absolute_error.mean().mean()
        severe = rows[rows.target >= 3]
        metrics['severe_mae'] = severe.absolute_error.mean()
        metrics['severe_under_by_gt1_rate'] = severe.under_by_gt1.mean()
        metrics['outside_0_4'] = int(((rows.prediction < 0) | (rows.prediction > 4)).sum())
        summary.append({'strategy': strategy, **metrics})
        for grade, g in rows.groupby('target', sort=True):
            errors.append({'strategy': strategy, 'grade': int(grade), 'n': len(g),
                           'mean_prediction': g.prediction.mean(), 'bias': g.error.mean(),
                           'mae': g.absolute_error.mean(), 'under_by_gt1': int(g.under_by_gt1.sum()),
                           'rmse': np.sqrt(np.mean(g.error ** 2))})
    return {'regression_summary': pd.DataFrame(summary), 'regression_folds': frame,
            'regression_oof': predictions, 'regression_choices': pd.DataFrame(choices),
            'regression_candidates': pd.DataFrame(candidates), 'severity_errors': pd.DataFrame(errors)}


def pair_changes(frames):
    rows = []
    for key, baseline, metrics in [('classification_folds', 'svm_default', ['recall','specificity','auc','accuracy']),
                                    ('regression_folds', 'ridge_r2', ['r2','mae','macro_grade_mae'])]:
        frame = frames[key]
        base = frame[frame.strategy == baseline].set_index('fold')
        for strategy, group in frame.groupby('strategy', sort=False):
            if strategy == baseline:
                continue
            group = group.set_index('fold')
            for metric in metrics:
                delta = group[metric] - base[metric]
                rows.append({'baseline': baseline, 'candidate': strategy, 'metric': metric,
                             'mean_delta': delta.mean(), **{f'fold{i}': delta.loc[i] for i in range(1,6)}})
    return pd.DataFrame(rows)


def load_frames():
    return {name: pd.read_csv(OUT / (name + '.csv')) for name in TABLE_NAMES}


def run(data=None):
    data = data or load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = []
    for i, (train, test) in enumerate(data.cv, 1):
        _, evidence = nested_splits(data, train, test)
        protocol.append({'outer_fold': i, 'train_rows': train.tolist(), 'test_rows': test.tolist(), 'inner': evidence})
    (OUT / 'split_audit.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    frames = run_classification(data)
    frames.update(run_regression(data))
    frames['paired_changes'] = pair_changes(frames)
    for name, frame in frames.items():
        frame.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    files = ['iteration2.py', 'optimization.py', 'common.py']
    metadata = {'date': '2026-11-24', 'recall_targets': TARGETS, 'positive_weights': WEIGHTS,
                'classification_reference': 'full/rbf/nested_typed', 'regression_reference': 'full/ridge/nested_typed',
                'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
                'data_sha256': {name: hashlib.sha256((data.directory/name).read_bytes()).hexdigest()
                                for name in ('heart_cleveland.csv','splits.json')},
                'classification_strategies': len(frames['classification_summary']),
                'regression_strategies': len(frames['regression_summary'])}
    (OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    from iteration2_reporting import build_report
    build_report(frames)
    print('Completed: results/iteration2/tables.md', flush=True)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.report_only:
        from iteration2_reporting import build_report
        build_report(load_frames())
    else:
        with threadpool_limits(limits=1):
            run(load_data(args.data_dir))


if __name__ == '__main__':
    main()
