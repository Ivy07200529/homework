"""Task B: tree complexity and linear regularization, using training-only pruning paths."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from common import SEED, ROOT, best, evaluate, load_data, pipeline, save_results

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, None]
ALPHAS = [0.000001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
PRUNE_FRACTIONS = [0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 1.0]


class PathPrunedTree(RegressorMixin, BaseEstimator):
    """A path rank is shared across folds; actual ccp_alpha is derived within fit.

    Generating candidates from the full labeled data before CV would leak test
    targets. Each training fold instead computes its own pruning path.
    """
    def __init__(self, path_fraction=0.9, random_state=SEED):
        self.path_fraction = path_fraction
        self.random_state = random_state

    def fit(self, X, y):
        tree = DecisionTreeRegressor(random_state=self.random_state)
        self.path_alphas_ = tree.cost_complexity_pruning_path(X, y).ccp_alphas
        index = int(round(self.path_fraction * (len(self.path_alphas_) - 1)))
        self.selected_alpha_ = float(self.path_alphas_[index])
        self.tree_model_ = DecisionTreeRegressor(random_state=self.random_state,
                                               ccp_alpha=self.selected_alpha_).fit(X, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self.tree_model_.predict(X)


def tree_pipeline(depth=3):
    return pipeline(DecisionTreeRegressor(max_depth=depth, random_state=SEED))


def ridge_pipeline(alpha=1, polynomial=False):
    return pipeline(Ridge(alpha=alpha), scale=True, polynomial=polynomial)


def run(data, output):
    depths = [evaluate('Regression tree', tree_pipeline(d), data.X, data.y, data.cv, 'reg',
                       {'max_depth': 'None' if d is None else d}) for d in DEPTHS]
    pruned = [evaluate('Post-pruned tree', pipeline(PathPrunedTree(q)), data.X, data.y, data.cv,
                       'reg', {'path_fraction': q}) for q in PRUNE_FRACTIONS]
    ridge = [evaluate('Ridge', ridge_pipeline(a), data.X, data.y, data.cv, 'reg', {'alpha': a}) for a in ALPHAS]
    # Auxiliary mechanism check requested in 4.3: exact sparsity and constant collapse.
    lasso = [evaluate('Lasso mechanism check', pipeline(Lasso(alpha=a, max_iter=10000), scale=True),
                      data.X, data.y, data.cv, 'reg', {'alpha': a}) for a in [0.001, 0.01, 0.1, 1, 10]]
    dummy = evaluate('Training mean', pipeline(DummyRegressor(strategy='mean')),
                     data.X, data.y, data.cv, 'reg')
    baseline = {'tree': next(r for r in depths if r.params['max_depth'] == 3),
                'ridge': next(r for r in ridge if r.params['alpha'] == 1)}
    selected = {'pre': best(depths, 'r2'), 'post': best(pruned, 'r2'), 'ridge': best(ridge, 'r2')}
    selected['tree'] = best([selected['pre'], selected['post']], 'r2')
    for label, runs in [('tree_depth_scan', depths), ('tree_pruning_scan', pruned),
                        ('ridge_scan', ridge), ('lasso_mechanism', lasso)]:
        save_results(runs, label, output)
    return {'depths': depths, 'pruned': pruned, 'ridge': ridge, 'lasso': lasso,
            'baseline': baseline, 'best': selected, 'dummy': dummy}


if __name__ == '__main__':
    result = run(load_data(), ROOT / 'results')
    for key, model in result['best'].items():
        print(key, model.row())
