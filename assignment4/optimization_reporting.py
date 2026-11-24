"""Generate the extension report from measured outer-fold predictions and scores."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT
from reporting import table, update_blocks

LABELS = {'fixed': '课程固定基线', 'nested_original': '原网格，内层选参',
          'nested_refined': '细化网格/叶样本约束', 'nested_filter': '细化网格+折内筛选',
          'nested_typed': '细化网格+类型预处理'}


def make_figures(summary, paired):
    out = ROOT / 'figures' / 'optimization'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10})
    colors = {'fixed': '#888888', 'nested_original': '#337ab7', 'nested_refined': '#e68a24',
              'nested_filter': '#399d77', 'nested_typed': '#9772b5'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, families, metric in [(axes[0], ['linear', 'rbf'], 'auc'), (axes[1], ['ridge', 'tree'], 'r2')]:
        for j, strategy in enumerate(LABELS):
            values = []
            for family in families:
                rows = summary[(summary.family == family) & (summary.strategy == strategy) & (summary.scenario == 'full')]
                values.append(float(rows.iloc[0][metric]) if len(rows) else np.nan)
            ax.bar(np.arange(2) + (j-2)*.15, values, width=.14, color=colors[strategy], label=strategy)
        ax.set_xticks(range(2), families)
        ax.set_ylabel('Mean outer-fold ' + metric.upper())
        ax.set_ylim((.85, .95) if metric == 'auc' else (0, .65))
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=8, loc='lower left')
    axes[0].set_title('SVM classification: 303 original rows')
    axes[1].set_title('Severity regression: same outer folds')
    fig.tight_layout()
    fig.savefig(out / 'nested_comparison.png', dpi=170, bbox_inches='tight')
    plt.close(fig)


def build_report(data, frames):
    summary, folds = frames['summary'], frames['folds']
    paired, choices = frames['paired_differences'], frames['selected_parameters']
    make_figures(summary, paired)
    def row(family, strategy, scenario='full'):
        return summary[(summary.family == family) & (summary.strategy == strategy) & (summary.scenario == scenario)].iloc[0]
    def display(task):
        metrics = ['accuracy','precision','recall','f1','auc','auc_std','sensitivity','specificity'] if task == 'cls' else ['r2','r2_std','mae','rmse']
        frame = summary[(summary.task == task) & (summary.scenario == 'full')][['family','strategy'] + metrics].copy()
        frame.strategy = frame.strategy.map(LABELS)
        return frame
    comparisons = []
    for family in ['linear', 'rbf', 'ridge', 'tree']:
        metric = 'auc' if family in ('linear','rbf') else 'r2'
        reference = row(family, 'nested_original')
        fixed = row(family, 'fixed')
        for strategy in LABELS:
            if strategy in ('fixed','nested_original') or (family == 'tree' and strategy == 'nested_typed'):
                continue
            current = row(family, strategy)
            comparisons.append({'模型': family, '方案': LABELS[strategy], '指标': metric,
                                '固定基线': fixed[metric], '嵌套原方案': reference[metric],
                                '优化方案': current[metric], '相对固定基线': current[metric]-fixed[metric],
                                '相对嵌套原方案': current[metric]-reference[metric]})
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(ROOT / 'results/optimization/before_after.csv', index=False, encoding='utf-8-sig')
    parts = ['# 第一轮迭代：嵌套选参与预处理\n\n由 `python main.py` 自动生成；方法与取舍见 [报告](../../report.md)。各策略的超参数在内层选择，策略之间的最终选择仍是探索性的。']
    def add(title, frame, reading):
        parts.append('## ' + title + '\n\n' + table(frame, reading))
    add('分类方案', display('cls'), '不同预处理下分别调参，类型预处理 RBF 的平均 AUC 最高。')
    add('回归方案', display('reg'), '类型预处理 Ridge 仅小幅改善，树没有超过课程固定基线。')
    add('相同嵌套协议下的改动', comparisons, '不能将课程同折扫描最优分数当作嵌套方案的直接对照。')
    add('逐折变化', paired, '观察到的五折改善方向并非独立数据集上的显著性证明。')
    add('内层选出的参数', choices, '每折可选出不同参数，主模型是训练和选择流程。')
    main_cls, main_reg = row('rbf', 'nested_typed'), row('ridge', 'nested_typed')
    final = pd.DataFrame([
        {'任务':'分类', '保留方案':'类型预处理 RBF SVM，默认阈值', '主指标':f"AUC {main_cls.auc:.3f}",
         '辅助指标':f"accuracy {main_cls.accuracy:.3f}；F1 {main_cls.f1:.3f}"},
        {'任务':'回归', '保留方案':'类型预处理 Ridge，内层按 R² 选参', '主指标':f"R² {main_reg.r2:.3f}",
         '辅助指标':f"MAE {main_reg.mae:.3f}；RMSE {main_reg.rmse:.3f}"}])
    (ROOT / 'results/optimization/tables.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
    update_blocks(ROOT / 'report.md', {'main-models': table(final, '保留第一轮主模型；第二轮的召回和等级误差取舍另作讨论。')})
