"""Four required controls; each changes only its declared experimental factor."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from common import ROOT, best, evaluate, load_data, save_results, classification_metrics
from classify import C_VALUES, svm
from regress import ridge_pipeline, tree_pipeline


def run(data, cls, reg, output):
    keep = [i for i, f in enumerate(data.features) if f not in ('ca', 'thal')]
    feature, pairs = [], []
    # Both fixed and selected settings; do not retune after deleting features.
    for setting in ('baseline', 'best'):
        models = [('linear', cls[setting]['linear']), ('rbf', cls[setting]['rbf']),
                  ('tree', reg[setting]['tree']), ('ridge', reg[setting]['ridge'])]
        for label, original in models:
            reduced = evaluate(label + ' without ca/thal', clone(original.models[0]), data.X[:, keep],
                               data.binary if original.task == 'cls' else data.y, data.cv, original.task,
                               {'setting': setting, **original.params})
            feature.append(reduced)
            metric = 'auc' if original.task == 'cls' else 'r2'
            pairs.append({'model': label, 'setting': setting, 'metric': metric,
                          'full': original.metrics[metric], 'without_ca_thal': reduced.metrics[metric],
                          'delta': reduced.metrics[metric] - original.metrics[metric]})
    raw = []
    for kernel in ('linear', 'rbf'):
        print('  Standardization control:', kernel, flush=True)
        for C in C_VALUES:
            raw.append(evaluate('SVM ' + kernel + ' unscaled', svm(kernel, C, scale=False),
                                data.X, data.binary, data.cv, 'cls', {'kernel': kernel, 'C': C, 'gamma': 'scale'}))
    splits = []
    for seed in range(10):
        train, test = train_test_split(np.arange(len(data.y)), test_size=0.2, random_state=seed)
        model = tree_pipeline(3).fit(data.X[train], data.y[train])
        splits.append({'seed': seed, 'r2': r2_score(data.y[test], model.predict(data.X[test])),
                       'n_train': len(train), 'n_test': len(test)})
    polynomial = [evaluate('Quadratic Ridge', ridge_pipeline(a, polynomial=True), data.X, data.y,
                           data.cv, 'reg', {'alpha': a}) for a in [1, 10, 100, 1000, 10000]]
    thresholds = []
    for name in ('tree', 'ridge'):
        result = reg['best'][name]
        for threshold in [0.3, 0.5, 0.7, 1.0]:
            scores = [classification_metrics(data.binary[test],
                       (result.prediction[test] >= threshold).astype(int), result.prediction[test])
                      for _, test in data.cv]
            thresholds.append({'model': name, 'threshold': threshold,
                               **pd.DataFrame(scores).mean().to_dict()})
    save_results(feature, 'feature_ablation', output)
    save_results(raw, 'svm_unscaled_scan', output)
    save_results(polynomial, 'polynomial_scan', output)
    pairs = pd.DataFrame(pairs)
    splits = pd.DataFrame(splits)
    thresholds = pd.DataFrame(thresholds)
    for name, frame in [('feature_comparison', pairs), ('single_splits', splits), ('regression_as_classifier', thresholds)]:
        frame.to_csv(output / (name + '.csv'), index=False, encoding='utf-8-sig')
    return {'feature': feature, 'pairs': pairs, 'raw': raw, 'splits': splits,
            'polynomial': polynomial, 'best_polynomial': best(polynomial, 'r2'), 'thresholds': thresholds}


if __name__ == '__main__':
    import classify, regress
    data = load_data()
    output = ROOT / 'results'
    run(data, classify.run(data, output), regress.run(data, output), output)
