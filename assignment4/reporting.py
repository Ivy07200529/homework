"""Generate measured tables and figures; preserve the authored report narrative."""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.tree import plot_tree

from common import ROOT, best


def fmt(value):
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return '—'
    if isinstance(value, (float, np.floating)):
        return f'{value:.6f}' if 0 < abs(value) < 0.001 else f'{value:.3f}'
    return str(value).replace('|', '/')


def table(frame, reading):
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
             '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None)]
    return '\n'.join(lines) + '\n\n我从这张表里读出了什么：' + reading + '\n'


def scan_table(results, columns, reading):
    return table(pd.DataFrame([r.row() for r in results])[columns], reading)


def description(result):
    return result.name + ' (' + ', '.join(f'{k}={v}' for k, v in result.params.items()
                                        if k not in ('standardized',)) + ')'


def savefig(name):
    plt.tight_layout()
    plt.savefig(ROOT / 'figures' / name, dpi=170, bbox_inches='tight')
    plt.close()


def figures(data, cls, reg, abl, coefficients):
    (ROOT / 'figures').mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    counts = data.frame.num.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color='#3274a1')
    ax.bar_label(bars)
    ax.set(xlabel='Angiographic severity (num)', ylabel='Patients', ylim=(0, 185), xticks=range(5))
    savefig('label_distribution.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([data.frame.loc[data.y == level, 'oldpeak'] for level in range(5)], labels=range(5))
    ax.set(xlabel='Severity (num)', ylabel='ST depression (oldpeak)', title='Observed feature-target association')
    savefig('oldpeak_by_severity.png')
    cvals = sorted({r.params['C'] for r in cls['rbf']})
    gammas = ['scale', 0.01, 0.1, 1.0, 10.0]
    values = np.array([[next(r.metrics['auc'] for r in cls['rbf']
                             if r.params['C'] == c and r.params['gamma'] == g) for g in gammas] for c in cvals])
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(values, aspect='auto', vmin=0.65, vmax=0.93, cmap='viridis')
    ax.set_xticks(range(len(gammas)), list(map(str, gammas)))
    ax.set_yticks(range(len(cvals)), cvals)
    ax.set(xlabel='gamma', ylabel='C', title='RBF SVM: mean fixed-fold validation AUC')
    for i in range(len(cvals)):
        for j in range(len(gammas)):
            ax.text(j, i, f'{values[i,j]:.3f}', ha='center', va='center', color='white' if values[i,j] < .8 else 'black')
    fig.colorbar(im, ax=ax, label='AUC')
    savefig('rbf_auc_heatmap.png')
    rbf_at_one = [r for r in cls['rbf'] if r.params['C'] == 1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(gammas)), [r.metrics['train_auc'] for r in rbf_at_one], 'o-', label='Training AUC')
    ax.plot(range(len(gammas)), [r.metrics['auc'] for r in rbf_at_one], 'o-', label='Validation AUC')
    ax.set_xticks(range(len(gammas)), list(map(str, gammas)))
    ax.set(xlabel='gamma (C=1)', ylabel='AUC', title='Increasing locality widens the generalization gap')
    ax.legend()
    savefig('gamma_generalization_gap.png')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kernel in zip(axes, ['linear', 'rbf']):
        scaled = [r for r in cls[kernel] if r.params['gamma'] == 'scale']
        raw = [r for r in abl['raw'] if r.params['kernel'] == kernel]
        for label, runs in [('Standardized', scaled), ('Unscaled', raw)]:
            ax.semilogx([r.params['C'] for r in runs], [r.metrics['auc'] for r in runs], 'o-', label=label)
        ax.set(xlabel='C', ylabel='Validation AUC', title=kernel + ' SVM (gamma=scale for RBF)')
        ax.legend()
    savefig('standardization_C_scan.png')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    runs = reg['depths']
    x = np.arange(len(runs))
    axes[0].plot(x, [r.metrics['train_r2'] for r in runs], 'o-', label='Train R2')
    axes[0].plot(x, [r.metrics['r2'] for r in runs], 'o-', label='Validation R2')
    axes[0].axhline(reg['best']['ridge'].metrics['r2'], linestyle='--', color='gray', label='Best Ridge validation')
    axes[0].legend()
    axes[1].plot(x, [r.metrics['leaves'] for r in runs], 'o-', label='Leaves')
    axes[1].plot(x, [r.metrics['leaf_samples_mean'] for r in runs], 'o-', label='Mean training samples/leaf')
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(x, [r.params['max_depth'] for r in runs])
        ax.set_xlabel('max_depth')
    savefig('tree_depth_scan.png')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    q = [r.params['path_fraction'] for r in reg['pruned']]
    axes[0].plot(q, [r.metrics['r2'] for r in reg['pruned']], 'o-')
    axes[0].set(xlabel='Training-path rank fraction', ylabel='Validation R2')
    axes[1].plot(q, [r.metrics['leaves'] for r in reg['pruned']], 'o-', label='Leaves')
    axes[1].plot(q, [r.metrics['depth'] for r in reg['pruned']], 'o-', label='Depth')
    axes[1].set_xlabel('Training-path rank fraction')
    axes[1].legend()
    savefig('tree_pruning_scan.png')
    tree = reg['best']['post'].models[0].named_steps['model'].tree_model_
    plt.figure(figsize=(21, 10))
    plot_tree(tree, feature_names=data.features, filled=True, rounded=True, precision=2, fontsize=9)
    plt.title('Post-pruned regression tree, fold 1 training data only')
    savefig('pruned_tree.png')
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, feature in enumerate(data.features):
        sub = coefficients[coefficients.feature == feature]
        ax.semilogx(sub.alpha, sub.coefficient_mean, label=feature, color=plt.get_cmap('tab20')(j))
    ax.set(xlabel='Ridge alpha', ylabel='Mean standardized coefficient across training folds')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    savefig('ridge_coefficients.png')


def create_report(data, cls, reg, abl, comparison, versions):
    output = ROOT / 'results'
    coefficients = []
    for run in reg['ridge']:
        coefs = np.array([p.named_steps['model'].coef_ for p in run.models])
        for j, feature in enumerate(data.features):
            coefficients.append({'alpha': run.params['alpha'], 'feature': feature,
                                 'coefficient_mean': coefs[:, j].mean(), 'coefficient_std': coefs[:, j].std()})
    coefficients = pd.DataFrame(coefficients)
    coefficients.to_csv(output / 'ridge_coefficients.csv', index=False, encoding='utf-8-sig')
    figures(data, cls, reg, abl, coefficients)
    linear, rbf = cls['best']['linear'], cls['best']['rbf']
    ridge, tree, post = reg['best']['ridge'], reg['best']['tree'], reg['best']['post']
    selected_cls = best([linear, rbf], 'auc')
    depths = reg['depths']
    best_mae_tree = best(depths + reg['pruned'], 'mae', maximize=False)
    all_reg = depths + reg['pruned'] + reg['ridge']
    best_mae = best(all_reg, 'mae', maximize=False)
    inverse = next((a, b) for a in depths for b in depths
                   if a.metrics['r2'] > b.metrics['r2'] and a.metrics['mae'] > b.metrics['mae'])
    inv_a, inv_b = inverse
    tail = []
    for run in inverse:
        error = np.abs(data.y - run.prediction)
        large = error > 1
        i = int(error.argmax())
        tail.append({'max_depth': run.params['max_depth'], 'n_abs_error_gt1': large.sum(),
                     'squared_error_share': np.square(error[large]).sum() / np.square(error).sum(),
                     'absolute_error_share': error[large].sum() / error.sum(),
                     'largest_error_row_0based': i, 'true_num': data.y[i],
                     'prediction': run.prediction[i], 'abs_error': error[i]})
    tail = pd.DataFrame(tail)
    tail.to_csv(output / 'regression_error_tails.csv', index=False, encoding='utf-8-sig')
    rankings = pd.DataFrame([{'model': description(r), 'r2': r.metrics['r2'], 'mae': r.metrics['mae']} for r in all_reg])
    rankings['rank_r2'] = rankings.r2.rank(ascending=False, method='min').astype(int)
    rankings['rank_mae'] = rankings.mae.rank(method='min').astype(int)
    rankings.sort_values('rank_r2').to_csv(output / 'regression_rankings.csv', index=False, encoding='utf-8-sig')
    predictions = pd.DataFrame({'row_index': range(len(data.y)), 'num': data.y, 'binary': data.binary})
    predictions['fold'] = 0
    for fold, (_, test) in enumerate(data.cv, 1):
        predictions.loc[test, 'fold'] = fold
    for label, run in [('svm_linear', linear), ('svm_rbf', rbf), ('ridge', ridge), ('tree', tree)]:
        predictions[label + '_prediction'] = run.prediction
        predictions[label + '_score'] = run.scores
    predictions.to_csv(output / 'oof_predictions.csv', index=False, encoding='utf-8-sig')
    summary = []
    for label in ('linear', 'rbf'):
        base, tuned = cls['baseline'][label], cls['best'][label]
        row = {'模型': 'SVM ' + label, '基线（固定超参）': 'C=1, gamma=scale',
               '我的最优（扫描后）': description(tuned)}
        for metric in ('accuracy', 'precision', 'recall', 'f1', 'auc'):
            row[metric + ' 基线 / 最优'] = f'{base.metrics[metric]:.3f} / {tuned.metrics[metric]:.3f}'
        summary.append(row)
    summary.append({'模型': '多数类参考线', '基线（固定超参）': '训练折众数', '我的最优（扫描后）': '不调参',
                    **{metric + ' 基线 / 最优': f'{cls["dummy"].metrics[metric]:.3f} / 同左'
                       for metric in ('accuracy', 'precision', 'recall', 'f1', 'auc')}})
    cls_summary = pd.DataFrame(summary)
    cls_summary.to_csv(output / 'classification_summary.csv', index=False, encoding='utf-8-sig')
    summary = []
    for label, tuned in [('tree', reg['best']['pre']), ('tree', post), ('ridge', ridge)]:
        base = reg['baseline'][label]
        row = {'模型': tuned.name, '基线（固定超参）': description(base), '我的最优（扫描后）': description(tuned)}
        for metric in ('r2', 'mae', 'rmse'):
            row[metric + ' 基线 / 最优'] = f'{base.metrics[metric]:.3f} / {tuned.metrics[metric]:.3f}'
        row['R² 相对均值线提升'] = tuned.metrics['r2'] - reg['dummy'].metrics['r2']
        summary.append(row)
    summary.append({'模型': '训练集均值参考线', '基线（固定超参）': '每折训练均值', '我的最优（扫描后）': '不调参',
                    **{metric + ' 基线 / 最优': f'{reg["dummy"].metrics[metric]:.3f} / 同左'
                       for metric in ('r2', 'mae', 'rmse')}, 'R² 相对均值线提升': 0})
    reg_summary = pd.DataFrame(summary)
    reg_summary.to_csv(output / 'regression_summary.csv', index=False, encoding='utf-8-sig')
    class_rows = []
    for label, run in cls['best'].items():
        for target in (0, 1):
            class_rows.append({'模型': label, '类别': target,
                               **{m: run.metrics[f'class{target}_{m}'] for m in ('accuracy', 'precision', 'recall', 'f1', 'auc')}})
    class_rows = pd.DataFrame(class_rows)
    class_rows.to_csv(output / 'classification_per_class.csv', index=False, encoding='utf-8-sig')
    corr = data.frame[data.features].corr()
    corr_pairs = pd.DataFrame([{'feature1': data.features[i], 'feature2': data.features[j], 'r': corr.iloc[i, j]}
                              for i in range(13) for j in range(i)])
    corr_pairs = corr_pairs.iloc[np.argsort(-np.abs(corr_pairs.r.to_numpy()))].head(6)
    raw_best = {k: best([r for r in abl['raw'] if r.params['kernel'] == k], 'auc') for k in ('linear', 'rbf')}
    scaling_comparison = []
    for k in ('linear', 'rbf'):
        scaled = best([r for r in cls[k] if r.params['gamma'] == 'scale'], 'auc')
        raw = raw_best[k]
        scaling_comparison.append({'kernel': k, 'scaled_best_C': scaled.params['C'], 'scaled_auc': scaled.metrics['auc'],
                                   'unscaled_best_C': raw.params['C'], 'unscaled_auc': raw.metrics['auc']})
    scaling_comparison = pd.DataFrame(scaling_comparison)
    scaling_comparison.to_csv(output / 'standardization_comparison.csv', index=False, encoding='utf-8-sig')
    gamma_extreme = next(r for r in cls['rbf'] if r.params['C'] == 1 and r.params['gamma'] == 10)
    gamma_good = next(r for r in cls['rbf'] if r.params['C'] == 1 and r.params['gamma'] == .01)
    std_splits = float(abl['splits'].r2.std(ddof=0))
    coef_compare = coefficients[coefficients.alpha.isin([1e-6, ridge.params['alpha']])].pivot(
        index='feature', columns='alpha', values='coefficient_mean').reindex(data.features).reset_index()
    coef_compare.columns = ['feature', 'alpha=1e-6', f'alpha={ridge.params["alpha"]:g}']
    coef_compare['difference'] = coef_compare.iloc[:, 2] - coef_compare.iloc[:, 1]
    svm_weights = np.mean([np.abs(m.named_steps['model'].coef_.ravel()) for m in linear.models], axis=0)
    ridge_weights = np.mean([np.abs(m.named_steps['model'].coef_) for m in ridge.models], axis=0)
    importance = pd.DataFrame({'feature': data.features, 'SVM_mean_abs_coef': svm_weights, 'Ridge_mean_abs_coef': ridge_weights})
    importance.to_csv(output / 'feature_importance_comparison.csv', index=False, encoding='utf-8-sig')
    top_svm = importance.nlargest(5, 'SVM_mean_abs_coef').feature.tolist()
    top_ridge = importance.nlargest(5, 'Ridge_mean_abs_coef').feature.tolist()
    overlap = sorted(set(top_svm) & set(top_ridge))
    matrix = confusion_matrix(data.binary, selected_cls.prediction.astype(int), labels=[0, 1])
    pruned_model = post.models[0].named_steps['model']
    tree_details = []
    queue = [(0, 0)]
    t = pruned_model.tree_model_.tree_
    while queue:
        node, depth = queue.pop(0)
        if depth > 1 or t.children_left[node] == -1:
            continue
        tree_details.append({'node': node, 'depth': depth, 'feature': data.features[t.feature[node]],
                             'threshold': t.threshold[node], 'training_samples': t.n_node_samples[node],
                             'left_prediction_mean': t.value[t.children_left[node]].ravel()[0],
                             'right_prediction_mean': t.value[t.children_right[node]].ravel()[0]})
        queue.extend([(t.children_left[node], depth + 1), (t.children_right[node], depth + 1)])
    tree_details = pd.DataFrame(tree_details)
    tree_details.to_csv(output / 'pruned_tree_first_layers.csv', index=False, encoding='utf-8-sig')
    path_rows = []
    for fold, model in enumerate(post.models, 1):
        fitted = model.named_steps['model']
        path_rows += [{'fold': fold, 'path_index': i, 'ccp_alpha': value,
                       'selected': bool(value == fitted.selected_alpha_)} for i, value in enumerate(fitted.path_alphas_)]
    pd.DataFrame(path_rows).to_csv(output / 'pruning_paths.csv', index=False, encoding='utf-8-sig')
    comparison_to_svm = abl['thresholds'][['model', 'threshold', 'accuracy', 'f1', 'auc']].copy()
    comparison_to_svm = pd.concat([comparison_to_svm, pd.DataFrame([
        {'model': description(r), 'threshold': 'decision=0', **{m: r.metrics[m] for m in ('accuracy','f1','auc')}}
        for r in (linear, rbf)])], ignore_index=True)
    ridge_thresholds = abl['thresholds'][abl['thresholds'].model == 'ridge']
    at05 = ridge_thresholds[ridge_thresholds.threshold == .5].iloc[0]
    peak = ridge_thresholds.loc[ridge_thresholds.f1.idxmax()]
    poly = abl['best_polynomial']
    ranges = data.frame.describe().T[['min', 'max']]
    ranges['missing'] = data.frame.isna().sum()
    ranges = ranges.reset_index().rename(columns={'index': 'feature'})
    parts = ['# 课程实验：自动生成的详细结果\n\n由 `python main.py` 重建；正文见 [report.md](../report.md)。数值取三位小数，完整精度保留在本地生成的 CSV 中。扫描最优是同一组五折上的探索性选择。']
    def add(title, frame, reading):
        parts.append('## ' + title + '\n\n' + table(frame, reading))
    add('数据范围与缺失', ranges, '量纲差异明显；缺失填补只在训练折拟合。单位及类型见正文。')
    add('课程基线逐项复现', comparison, '19 项指标与课程脚本一致，不能用讲义示意数字替代实际核对。')
    add('分类总表', cls_summary, '每项按“固定基线 / 扫描最优”列出；默认核的比较不能替代分别调参后的比较。')
    add('线性与 RBF 全部扫描', pd.DataFrame([r.row() for r in cls['linear'] + cls['rbf']])[
        ['name','C','gamma','train_auc','auc','accuracy','precision','recall','f1','sensitivity','specificity']],
        '训练 AUC 随容量提高不等于验证 AUC 同步提高。')
    add('逐类指标', class_rows, '正类召回就是敏感性，负类召回就是特异性；二分类逐类 accuracy 相同。')
    add('探索性最优 SVM 混淆矩阵', pd.DataFrame(matrix, columns=['预测0','预测1']).rename_axis('真实类别').reset_index(),
        '这是课程扫描选中的线性 SVM，最终类型预处理 RBF 的矩阵在迭代附录。')
    add('回归总表', reg_summary, 'Ridge 优于树；均值参考线也仅在训练折拟合。')
    add('树深度扫描', pd.DataFrame([r.row() for r in depths])[
        ['max_depth','train_r2','r2','mae','rmse','leaves','depth','leaf_samples_mean','singleton_leaves']],
        '深树叶内样本少，训练拟合增强而验证误差变大。结构统计是五折均值。')
    add('后剪枝扫描', pd.DataFrame([r.row() for r in reg['pruned']])[
        ['path_fraction','ccp_alpha','train_r2','r2','mae','rmse','leaves','depth']],
        '路径位置在折间相同，实际 ccp_alpha 由各训练折独立产生，表中是均值。')
    add('第一折剪枝树前两层', tree_details, '分裂阈值只描述这一折的树，不能直接视为诊断规则。')
    add('第一折完整剪枝路径', pd.DataFrame(path_rows).query('fold == 1'), 'selected 标识所选路径位置；其他四折路径保存在本地 pruning_paths.csv。')
    add('Ridge 正则扫描', pd.DataFrame([r.row() for r in reg['ridge']])[
        ['alpha','train_r2','r2','mae','rmse','zero_coefficients']], '近零正则和适中正则相近，过强正则增加偏差。')
    add('全部 13 个系数与近零正则对照', coef_compare, '系数是原数值编码下、各训练折标准化后的均值；不能当成因果影响。')
    add('Lasso 稀疏机制', pd.DataFrame([r.row() for r in reg['lasso']])[
        ['alpha','r2','mae','rmse','zero_coefficients']], 'L1 可产生精确零系数；全部为零时回到训练均值预测器。')
    add('R² 排序及 MAE 名次', rankings.sort_values('rank_r2'), '同时保留两个名次，局部逆序不必改变全局最优模型。')
    add('MAE 排序及 R² 名次', rankings.sort_values('rank_mae'), '仅在树中按 MAE 选择时，深度 4 胜出；按 R² 选择深度 3。')
    add('排序逆序的大误差诊断', tail, '少量大偏差贡献了不成比例的平方误差。')
    add('删除 ca / thal', abl['pairs'], '保持原设置再删列，树与其他模型的变化方向不同。')
    add('SVM 标准化对照', scaling_comparison, '保持 C 网格、RBF 的 gamma=scale 规则相同，比较完整预处理方案。')
    add('未标准化扫描', pd.DataFrame([r.row() for r in abl['raw']])[
        ['kernel','C','gamma','train_auc','auc','accuracy','f1']], '重新扫描 C 仍未弥补 RBF 中不合适量纲的影响。')
    add('十次随机 80/20 划分', abl['splits'], '重复留出的测试集会重叠，不能视为十个独立数据集。')
    add('划分波动汇总', pd.DataFrame([{'minimum_R2': abl['splits'].r2.min(),
        'maximum_R2': abl['splits'].r2.max(), 'std_ddof0': std_splits,
        'fixed_5fold_R2': reg['baseline']['tree'].metrics['r2']}]), '单次结果对随机划分敏感。')
    add('二次特征 Ridge', pd.DataFrame([r.row() for r in abl['polynomial']])[
        ['alpha','train_r2','r2','mae','rmse']], '增加到 104 项特征后，强正则未带来超越一次模型的结果。')
    add('回归分数与四个分类阈值', comparison_to_svm, 'AUC 评价排序，accuracy 和 F1 依赖阈值。')
    add('线性 SVM 与 Ridge 系数', importance, '前五项重合反映共享信息，不证明因果关系。')
    (output / 'tables.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
    update_blocks(ROOT / 'report.md', {
        'classification': table(cls_summary, 'RBF 调参后改善明显，但本轮原数值编码的线性核 AUC 仍略高；这是课程扫描结果。'),
        'regression': table(reg_summary.drop(columns=['R² 相对均值线提升']), '当前小样本上 Ridge 的整体误差较小，后剪枝没有超过深度限制。')})


def update_blocks(path, blocks):
    """Refresh measured tables while preserving the authored narrative."""
    text = path.read_text(encoding='utf-8')
    for name, content in blocks.items():
        start, end = f'<!-- BEGIN GENERATED:{name} -->', f'<!-- END GENERATED:{name} -->'
        # Authors may remove a whole generated block when editing the report.
        if start not in text and end not in text:
            continue
        pattern = re.escape(start) + r'.*?' + re.escape(end)
        text, count = re.subn(pattern, lambda _: start + '\n\n' + content + '\n' + end,
                              text, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f'{path.name}: expected exactly one generated block {name}')
    path.write_text(text, encoding='utf-8')
