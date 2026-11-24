"""Build the recall/error trade-off report directly from the current iteration."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT
from reporting import table

CLS_LABELS = {'svm_default': '原模型，默认阈值', 'svm_recall85': '原模型，内层召回目标85%',
              'svm_recall90': '原模型，内层召回目标90%', 'svm_recall95': '原模型，内层召回目标95%',
              'weighted_default': '加权SVM，默认阈值', 'weighted_recall90': '加权SVM，内层召回目标90%'}
REG_LABELS = {'ridge_r2': '原岭回归，按R²选参', 'ridge_macro_mae': '原岭回归，按等级MAE选参',
              'ridge_grade_weighted': '等级加权岭回归，按等级MAE选参'}


def with_labels(frame, labels):
    frame = frame.copy()
    frame.insert(1, '方案', frame.strategy.map(labels))
    return frame


def figures(frames):
    out = ROOT / 'figures' / 'iteration2'
    out.mkdir(parents=True, exist_ok=True)
    summary = frames['classification_summary']
    plt.rcParams.update({'font.size': 10})
    fig, ax = plt.subplots(figsize=(9, 5))
    offsets = [(8,10),(8,-15),(8,-17),(8,12),(10,15),(-130,15)]
    for i, row in enumerate(summary.itertuples()):
        ax.scatter(row.fp, row.fn, s=60)
        ax.annotate(row.strategy, (row.fp,row.fn), xytext=offsets[i], textcoords='offset points', fontsize=9)
    ax.set(xlabel='False positives (164 negative patients)', ylabel='False negatives (139 positive patients)',
           title='All 303 held-out predictions: error counts')
    ax.margins(x=.2,y=.2)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'error_tradeoff.png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    severity = frames['severity_errors']
    for strategy, group in severity.groupby('strategy', sort=False):
        axes[0].plot(group.grade, group.mean_prediction, 'o-', label=strategy)
        axes[1].plot(group.grade, group.mae, 'o-', label=strategy)
    axes[0].plot([0,4],[0,4], 'k--', label='Ideal mean prediction')
    axes[0].set_ylabel('Mean prediction')
    axes[1].set_ylabel('Mean absolute error')
    counts = severity[severity.strategy == 'ridge_r2']
    for ax in axes:
        ax.set_xticks(counts.grade, [f'{r.grade}\n(n={r.n})' for r in counts.itertuples()])
        ax.set_xlabel('True severity grade')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'severity_errors.png', dpi=170, bbox_inches='tight')
    plt.close(fig)


def build_report(frames):
    figures(frames)
    cls = frames['classification_summary'].set_index('strategy')
    reg = frames['regression_summary'].set_index('strategy')
    severity = frames['severity_errors']
    baseline, threshold, weighted, both = [cls.loc[key] for key in
                                          ('svm_default','svm_recall90','weighted_default','weighted_recall90')]
    before, after = reg.loc['ridge_r2'], reg.loc['ridge_grade_weighted']
    old4 = severity[(severity.strategy == 'ridge_r2') & (severity.grade == 4)].iloc[0]
    new4 = severity[(severity.strategy == 'ridge_grade_weighted') & (severity.grade == 4)].iloc[0]
    ccols = ['strategy','auc','accuracy','precision','recall','specificity','f1','f2','fn','fp','tp','tn']
    rcols = ['strategy','r2','mae','rmse','macro_grade_mae','pooled_macro_grade_mae',
             'severe_mae','severe_under_by_gt1_rate','outside_0_4']
    threshold_rows = frames['thresholds']
    target_rows = threshold_rows[threshold_rows.strategy == 'svm_recall90']
    reg_oof = frames['regression_oof']
    reference_oof = reg_oof[reg_oof.strategy == 'ridge_r2']
    fold_grade_counts = pd.crosstab(reference_oof.fold, reference_oof.target).reset_index()
    fold_grade_counts.columns = ['fold'] + [f'grade{int(g)}_n' for g in fold_grade_counts.columns[1:]]
    fold_grade_counts.to_csv(ROOT / 'results/iteration2/grade_counts_by_fold.csv', index=False, encoding='utf-8-sig')
    cls_folds = frames['classification_folds']
    cost = []
    for strategy, row in cls.iterrows():
        cost.append({'strategy': strategy, 'FN减少': int(baseline.fn-row.fn),
                     'FP增加': int(row.fp-baseline.fp), 'recall变化': row.recall-baseline.recall,
                     'specificity变化': row.specificity-baseline.specificity,
                     'AUC变化': row.auc-baseline.auc})
    cost = pd.DataFrame(cost)
    cost.to_csv(ROOT / 'results/iteration2/error_costs.csv', index=False, encoding='utf-8-sig')
    parts = ['# 第二轮迭代：阈值、代价与分级误差\n\n由 `python main.py` 自动生成；最终保留 svm_default 和 ridge_r2，其他策略为诊断对照。方法见 [报告](../../report.md)。']
    def add(title, frame, reading):
        parts.append('## ' + title + '\n\n' + table(frame, reading))
    add('分类对照', with_labels(frames['classification_summary'][ccols], CLS_LABELS),
        '降低阈值不改变 AUC；漏诊减少伴随误报增加。计数汇总全部折外样本，其他指标先按折计算再平均。')
    main_oof = frames['classification_oof'].query('strategy == "svm_default"')
    from common import classification_metrics
    per_class = []
    for fold, group in main_oof.groupby('fold'):
        metrics = classification_metrics(group.target, group.prediction, group.score)
        for label in (0, 1):
            per_class.append({'class': label, **{key: metrics[f'class{label}_{key}']
                for key in ('accuracy','precision','recall','f1','auc')}})
    add('主分类模型逐类指标', pd.DataFrame(per_class).groupby('class').mean().reset_index(),
        '负类 recall 是特异性，正类 recall 是敏感性。')
    add('主分类模型混淆矩阵', pd.DataFrame([
        {'真实类别':0,'预测0':int(baseline.tn),'预测1':int(baseline.fp)},
        {'真实类别':1,'预测0':int(baseline.fn),'预测1':int(baseline.tp)}]), '最终主模型采用默认决策阈值。')
    add('训练内选择的阈值', threshold_rows, '召回目标只约束内层经验分数，外层结果不保证达到目标。')
    add('回归对照', with_labels(frames['regression_summary'][rcols], REG_LABELS),
        '等级加权降低少数等级的误差，却损害总体 R² 和 MAE。')
    add('逐等级误差', severity, '4 级样本少，整体误差不能替代按等级检查。')
    add('各测试折等级样本量', fold_grade_counts, '部分折只有 1 例 4 级样本，分组结果容易波动。')
    add('回归内层选择', frames['regression_choices'], '等级权重只由对应拟合子集的标签频数计算。')
    (ROOT / 'results/iteration2/tables.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
