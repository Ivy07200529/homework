"""Validate threshold isolation, confusion counts, severity diagnostics, and parity."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             fbeta_score, roc_auc_score, confusion_matrix, r2_score,
                             mean_absolute_error, mean_squared_error)

from common import ROOT, load_data
from iteration2 import OUT, GradeWeightedRidge, load_frames, select_recall_threshold


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


def main(data_dir=None):
    data, frames = load_data(data_dir), load_frames()
    metadata = json.loads((OUT / 'metadata.json').read_text())
    for name, expected in metadata['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    for name, expected in metadata['data_sha256'].items():
        assert hashlib.sha256((data.directory/name).read_bytes()).hexdigest() == expected, name
    protocol = json.loads((OUT / 'split_audit.json').read_text())
    for entry, (train, test) in zip(protocol, data.cv):
        assert entry['train_rows'] == train.tolist() and entry['test_rows'] == test.tolist()
        seen = []
        for inner in entry['inner']:
            fit, validation = set(inner['train_rows']), set(inner['validation_rows'])
            assert not fit & validation and fit | validation == set(train)
            assert not (fit | validation) & set(test)
            seen.extend(validation)
        assert sorted(seen) == train.tolist()
    inner_scores = frames['inner_oof']
    threshold_count = 0
    for entry in frames['thresholds'].to_dict('records'):
        fold = entry['outer_fold']
        rows = inner_scores[(inner_scores.outer_fold == fold) & (inner_scores.source == entry['source'])].sort_values('row_index')
        np.testing.assert_array_equal(rows.row_index, data.cv[fold-1][0])
        np.testing.assert_array_equal(rows.target, data.binary[rows.row_index])
        if pd.notna(entry['target_recall']):
            expected = select_recall_threshold(rows.target.to_numpy(), rows.score.to_numpy(), entry['target_recall'])
            close(expected, entry['threshold'])
            required = int(np.ceil(entry['target_recall'] * rows.target.sum()))
            tp = int(((rows.score >= entry['threshold']) & (rows.target == 1)).sum())
            assert tp >= required
            above = np.nextafter(expected, np.inf)
            assert int(((rows.score >= above) & (rows.target == 1)).sum()) < required
            threshold_count += 1
        inner_pred = (rows.score >= entry['threshold']).astype(int)
        close(recall_score(rows.target, inner_pred), entry['inner_pooled_recall'])
    checks = 0
    cls_oof = frames['classification_oof']
    for strategy, rows in cls_oof.groupby('strategy', sort=False):
        rows = rows.sort_values('row_index')
        np.testing.assert_array_equal(rows.row_index, np.arange(len(data.y)))
        np.testing.assert_array_equal(rows.target, data.binary)
        np.testing.assert_array_equal(rows.prediction, (rows.score >= rows.threshold).astype(int))
        rebuilt = []
        for fold, (_, test) in enumerate(data.cv, 1):
            g = rows.iloc[test]
            metrics = {'accuracy': accuracy_score(g.target,g.prediction),
                       'precision': precision_score(g.target,g.prediction,zero_division=0),
                       'recall': recall_score(g.target,g.prediction),
                       'specificity': recall_score(g.target,g.prediction,pos_label=0),
                       'f1': f1_score(g.target,g.prediction), 'f2': fbeta_score(g.target,g.prediction,beta=2),
                       'auc': roc_auc_score(g.target,g.score)}
            saved = frames['classification_folds'].query('strategy == @strategy and fold == @fold').iloc[0]
            for metric,value in metrics.items():
                close(value,saved[metric]); checks += 1
            rebuilt.append(metrics)
        saved = frames['classification_summary'].query('strategy == @strategy').iloc[0]
        for key,value in pd.DataFrame(rebuilt).mean().items():
            close(value,saved[key])
        tn,fp,fn,tp=confusion_matrix(rows.target,rows.prediction,labels=[0,1]).ravel()
        for key,value in zip(('tn','fp','fn','tp'),(tn,fp,fn,tp)):
            assert value==saved[key]
    # Same fitted scores under different thresholds must have identical rankings.
    source = cls_oof[cls_oof.strategy=='svm_default'].sort_values('row_index')
    for strategy in ('svm_recall85','svm_recall90','svm_recall95'):
        close(source.score,cls_oof[cls_oof.strategy==strategy].sort_values('row_index').score)
    for fold in range(1,6):
        rows=frames['classification_candidates'].query('outer_fold == @fold and source == "weighted"')
        feasible=rows[rows.inner_pooled_recall>=.9]
        if len(feasible):
            expected=feasible.sort_values(['inner_pooled_specificity','inner_auc_mean','candidate'],
                                         ascending=[False,False,True]).iloc[0]
        else:
            expected=rows.sort_values(['inner_pooled_recall','inner_pooled_specificity','inner_auc_mean','candidate'],
                                      ascending=[False,False,False,True]).iloc[0]
        actual=rows[rows.selected].iloc[0]
        assert actual.candidate==expected.candidate
    reg_oof = frames['regression_oof']
    for strategy, rows in reg_oof.groupby('strategy',sort=False):
        rows=rows.sort_values('row_index')
        np.testing.assert_array_equal(rows.row_index,np.arange(len(data.y)))
        np.testing.assert_array_equal(rows.target,data.y)
        rebuilt=[]
        for fold,(_,test) in enumerate(data.cv,1):
            g=rows.iloc[test]
            per_grade=[mean_absolute_error(v.target,v.prediction) for _,v in g.groupby('target')]
            values={'r2':r2_score(g.target,g.prediction),'mae':mean_absolute_error(g.target,g.prediction),
                    'mse':mean_squared_error(g.target,g.prediction),'macro_grade_mae':np.mean(per_grade)}
            saved=frames['regression_folds'].query('strategy == @strategy and fold == @fold').iloc[0]
            for key,value in values.items():
                close(value,saved[key]); checks+=1
            rebuilt.append(values)
        summary=frames['regression_summary'].query('strategy == @strategy').iloc[0]
        for key,value in pd.DataFrame(rebuilt).mean().items(): close(value,summary[key])
        close(np.sqrt(pd.DataFrame(rebuilt).mse.mean()),summary.rmse)
        for grade,g in rows.groupby('target'):
            saved=frames['severity_errors'].query('strategy == @strategy and grade == @grade').iloc[0]
            assert saved.n==len(g)
            close(g.prediction.mean(),saved.mean_prediction)
            close((g.prediction-g.target).mean(),saved.bias)
            close(mean_absolute_error(g.target,g.prediction),saved.mae)
    old=pd.read_csv(ROOT/'results/optimization/oof_predictions.csv')
    for strategy,identifier,frame,column in [
        ('svm_default','full/rbf/nested_typed',cls_oof,'score'),
        ('ridge_r2','full/ridge/nested_typed',reg_oof,'prediction')]:
        actual=frame[frame.strategy==strategy].sort_values('row_index')
        prior=old[old.id==identifier].sort_values('row_index')
        close(actual[column],prior[column])
        close(actual.prediction,prior.prediction)
    # Exercise ties and ceil rounding independently of the actual data.
    tie_y=np.array([1,1,1,0]); tie_scores=np.array([.9,.5,.5,.5])
    assert select_recall_threshold(tie_y,tie_scores,2/3)==.5
    assert select_recall_threshold(tie_y,tie_scores,1)==.5
    # An unequal-frequency training set must get equal total grade weights at power=1.
    x=np.arange(12,dtype=float).reshape(6,2); y=np.array([0,0,0,1,1,4])
    weighted=GradeWeightedRidge(alpha=1,power=1).fit(x,y)
    close([weighted.sample_weight_[y==grade].sum() for grade in np.unique(y)],[2,2,2])
    smaller=clone(weighted).fit(x[:5],y[:5])
    assert smaller.grade_counts_=={0:3,1:2}
    close([smaller.sample_weight_[y[:5]==grade].sum() for grade in (0,1)],[2.5,2.5])
    for name in ['report.md', 'README.md', 'analysis.md']:
        text=(ROOT/name).read_text(encoding='utf-8')
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if not target.startswith(('https://','http://','#')): assert (ROOT/target).is_file(),target
    result={'passed':True,'classification_strategies':6,'regression_strategies':3,
            'oof_rows':len(cls_oof)+len(reg_oof),'outer_fold_metric_values_recomputed':checks,
            'training_only_thresholds_verified':threshold_count,
            'prior_round_prediction_parity':True,'threshold_tie_case_passed':True,
            'grade_weight_normalization_passed':True,'input_and_source_hashes_match':True}
    (OUT/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir')
    main(parser.parse_args().data_dir)
