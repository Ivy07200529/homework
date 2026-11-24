"""Task A: independently implemented fixed-fold SVM experiments."""
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from common import best, evaluate, load_data, pipeline, save_results, ROOT

C_VALUES = [0.01, 0.1, 1.0, 10.0]
GAMMAS = ['scale', 0.01, 0.1, 1.0, 10.0]


def svm(kernel, C=1.0, gamma='scale', scale=True):
    return pipeline(SVC(kernel=kernel, C=C, gamma=gamma), scale=scale)


def run(data, output):
    linear, rbf = [], []
    for kernel, target in [('linear', linear), ('rbf', rbf)]:
        for C in C_VALUES:
            for gamma in (GAMMAS if kernel == 'rbf' else ['scale']):
                target.append(evaluate('SVM ' + kernel, svm(kernel, C, gamma), data.X, data.binary,
                                       data.cv, 'cls', {'C': C, 'gamma': gamma, 'standardized': True}))
    baseline = {kernel: next(r for r in runs if r.params['C'] == 1 and r.params['gamma'] == 'scale')
                for kernel, runs in [('linear', linear), ('rbf', rbf)]}
    selected = {kernel: best(runs, 'auc') for kernel, runs in [('linear', linear), ('rbf', rbf)]}
    dummy = evaluate('Majority class', pipeline(DummyClassifier(strategy='most_frequent')),
                     data.X, data.binary, data.cv, 'cls')
    save_results(linear + rbf + [dummy], 'classification_scan', output)
    return {'linear': linear, 'rbf': rbf, 'baseline': baseline, 'best': selected, 'dummy': dummy}


if __name__ == '__main__':
    result = run(load_data(), ROOT / 'results')
    for model in result['best'].values():
        print(model.row())
