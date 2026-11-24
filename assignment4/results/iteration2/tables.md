# 第二轮迭代：阈值、代价与分级误差

由 `python main.py` 自动生成；最终保留 svm_default 和 ridge_r2，其他策略为诊断对照。方法见 [报告](../../report.md)。

## 分类对照

| strategy | 方案 | auc | accuracy | precision | recall | specificity | f1 | f2 | fn | fp | tp | tn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| svm_default | 原模型，默认阈值 | 0.917 | 0.861 | 0.907 | 0.777 | 0.933 | 0.836 | 0.799 | 31 | 11 | 108 | 153 |
| svm_recall85 | 原模型，内层召回目标85% | 0.917 | 0.825 | 0.799 | 0.842 | 0.812 | 0.815 | 0.830 | 22 | 31 | 117 | 133 |
| svm_recall90 | 原模型，内层召回目标90% | 0.917 | 0.799 | 0.731 | 0.899 | 0.714 | 0.804 | 0.858 | 14 | 47 | 125 | 117 |
| svm_recall95 | 原模型，内层召回目标95% | 0.917 | 0.746 | 0.657 | 0.950 | 0.574 | 0.774 | 0.870 | 7 | 70 | 132 | 94 |
| weighted_default | 加权SVM，默认阈值 | 0.911 | 0.772 | 0.708 | 0.878 | 0.684 | 0.779 | 0.834 | 17 | 52 | 122 | 112 |
| weighted_recall90 | 加权SVM，内层召回目标90% | 0.911 | 0.789 | 0.729 | 0.878 | 0.714 | 0.792 | 0.840 | 17 | 47 | 122 | 117 |

我从这张表里读出了什么：降低阈值不改变 AUC；漏诊减少伴随误报增加。计数汇总全部折外样本，其他指标先按折计算再平均。


## 主分类模型逐类指标

| class | accuracy | precision | recall | f1 | auc |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.861 | 0.832 | 0.933 | 0.880 | 0.917 |
| 1 | 0.861 | 0.907 | 0.777 | 0.836 | 0.917 |

我从这张表里读出了什么：负类 recall 是特异性，正类 recall 是敏感性。


## 主分类模型混淆矩阵

| 真实类别 | 预测0 | 预测1 |
| --- | --- | --- |
| 0 | 153 | 11 |
| 1 | 31 | 108 |

我从这张表里读出了什么：最终主模型采用默认决策阈值。


## 训练内选择的阈值

| strategy | outer_fold | source | target_recall | threshold | inner_pooled_recall | inner_pooled_specificity | outer_recall | outer_specificity | selected_parameters | weighted_selection_feasible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| svm_default | 1 | unweighted | — | 0.000 | 0.766 | 0.931 | 0.857 | 0.939 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall85 | 1 | unweighted | 0.850 | -0.406 | 0.856 | 0.740 | 0.929 | 0.788 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall90 | 1 | unweighted | 0.900 | -0.578 | 0.901 | 0.679 | 0.964 | 0.667 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall95 | 1 | unweighted | 0.950 | -0.733 | 0.955 | 0.588 | 0.964 | 0.545 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| weighted_default | 1 | weighted | — | 0.000 | 0.901 | 0.695 | 0.964 | 0.606 | {"model__C": 3.0, "model__class_weight": {"0": 1, "1": 3}, "model__gamma": 0.01} | True |
| weighted_recall90 | 1 | weighted | 0.900 | 0.038 | 0.901 | 0.718 | 0.964 | 0.636 | {"model__C": 3.0, "model__class_weight": {"0": 1, "1": 3}, "model__gamma": 0.01} | True |
| svm_default | 2 | unweighted | — | 0.000 | 0.784 | 0.939 | 0.714 | 0.909 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall85 | 2 | unweighted | 0.850 | -0.204 | 0.856 | 0.885 | 0.750 | 0.848 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall90 | 2 | unweighted | 0.900 | -0.398 | 0.901 | 0.779 | 0.821 | 0.788 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall95 | 2 | unweighted | 0.950 | -0.839 | 0.955 | 0.565 | 1.000 | 0.545 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| weighted_default | 2 | weighted | — | 0.000 | 0.901 | 0.733 | 0.786 | 0.758 | {"model__C": 3.0, "model__class_weight": {"0": 1, "1": 2}, "model__gamma": 0.001} | True |
| weighted_recall90 | 2 | weighted | 0.900 | 0.011 | 0.901 | 0.740 | 0.786 | 0.788 | {"model__C": 3.0, "model__class_weight": {"0": 1, "1": 2}, "model__gamma": 0.001} | True |
| svm_default | 3 | unweighted | — | 0.000 | 0.775 | 0.931 | 0.786 | 0.939 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall85 | 3 | unweighted | 0.850 | -0.379 | 0.856 | 0.802 | 0.893 | 0.697 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall90 | 3 | unweighted | 0.900 | -0.542 | 0.901 | 0.718 | 0.929 | 0.636 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall95 | 3 | unweighted | 0.950 | -0.803 | 0.955 | 0.573 | 0.964 | 0.545 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| weighted_default | 3 | weighted | — | 0.000 | 0.901 | 0.702 | 0.929 | 0.576 | {"model__C": 10.0, "model__class_weight": {"0": 1, "1": 3}, "model__gamma": 0.003} | True |
| weighted_recall90 | 3 | weighted | 0.900 | 0.045 | 0.901 | 0.702 | 0.929 | 0.606 | {"model__C": 10.0, "model__class_weight": {"0": 1, "1": 3}, "model__gamma": 0.003} | True |
| svm_default | 4 | unweighted | — | 0.000 | 0.777 | 0.939 | 0.741 | 0.909 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall85 | 4 | unweighted | 0.850 | -0.285 | 0.857 | 0.809 | 0.852 | 0.788 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall90 | 4 | unweighted | 0.900 | -0.546 | 0.902 | 0.679 | 0.926 | 0.667 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall95 | 4 | unweighted | 0.950 | -0.803 | 0.955 | 0.542 | 0.963 | 0.515 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| weighted_default | 4 | weighted | — | 0.000 | 0.911 | 0.679 | 0.926 | 0.667 | {"model__C": 3.0, "model__class_weight": {"0": 1, "1": 3}, "model__gamma": 0.003} | True |
| weighted_recall90 | 4 | weighted | 0.900 | 0.071 | 0.902 | 0.702 | 0.926 | 0.697 | {"model__C": 3.0, "model__class_weight": {"0": 1, "1": 3}, "model__gamma": 0.003} | True |
| svm_default | 5 | unweighted | — | 0.000 | 0.793 | 0.924 | 0.786 | 0.969 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall85 | 5 | unweighted | 0.850 | -0.220 | 0.856 | 0.833 | 0.786 | 0.938 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall90 | 5 | unweighted | 0.900 | -0.506 | 0.901 | 0.697 | 0.857 | 0.812 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| svm_recall95 | 5 | unweighted | 0.950 | -0.716 | 0.955 | 0.545 | 0.857 | 0.719 | {"model__C": 10.0, "model__gamma": 0.001} | — |
| weighted_default | 5 | weighted | — | 0.000 | 0.919 | 0.682 | 0.786 | 0.812 | {"model__C": 1.0, "model__class_weight": {"0": 1, "1": 3}, "model__gamma": 0.03} | True |
| weighted_recall90 | 5 | weighted | 0.900 | 0.094 | 0.901 | 0.720 | 0.786 | 0.844 | {"model__C": 1.0, "model__class_weight": {"0": 1, "1": 3}, "model__gamma": 0.03} | True |

我从这张表里读出了什么：召回目标只约束内层经验分数，外层结果不保证达到目标。


## 回归对照

| strategy | 方案 | r2 | mae | rmse | macro_grade_mae | pooled_macro_grade_mae | severe_mae | severe_under_by_gt1_rate | outside_0_4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ridge_r2 | 原岭回归，按R²选参 | 0.531 | 0.624 | 0.837 | 0.926 | 0.929 | 1.336 | 0.729 | 46 |
| ridge_macro_mae | 原岭回归，按等级MAE选参 | 0.530 | 0.629 | 0.838 | 0.930 | 0.930 | 1.309 | 0.708 | 54 |
| ridge_grade_weighted | 等级加权岭回归，按等级MAE选参 | 0.437 | 0.712 | 0.903 | 0.906 | 0.906 | 1.128 | 0.521 | 28 |

我从这张表里读出了什么：等级加权降低少数等级的误差，却损害总体 R² 和 MAE。


## 逐等级误差

| strategy | grade | n | mean_prediction | bias | mae | under_by_gt1 | rmse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ridge_r2 | 0 | 164 | 0.363 | 0.363 | 0.455 | 0 | 0.607 |
| ridge_r2 | 1 | 55 | 1.182 | 0.182 | 0.577 | 3 | 0.744 |
| ridge_r2 | 2 | 36 | 1.742 | -0.258 | 0.520 | 4 | 0.643 |
| ridge_r2 | 3 | 35 | 1.970 | -1.030 | 1.089 | 22 | 1.198 |
| ridge_r2 | 4 | 13 | 1.998 | -2.002 | 2.002 | 13 | 2.080 |
| ridge_macro_mae | 0 | 164 | 0.343 | 0.343 | 0.456 | 0 | 0.607 |
| ridge_macro_mae | 1 | 55 | 1.194 | 0.194 | 0.607 | 3 | 0.775 |
| ridge_macro_mae | 2 | 36 | 1.751 | -0.249 | 0.549 | 4 | 0.666 |
| ridge_macro_mae | 3 | 35 | 2.016 | -0.984 | 1.061 | 21 | 1.171 |
| ridge_macro_mae | 4 | 13 | 2.026 | -1.974 | 1.974 | 13 | 2.062 |
| ridge_grade_weighted | 0 | 164 | 0.574 | 0.574 | 0.624 | 0 | 0.811 |
| ridge_grade_weighted | 1 | 55 | 1.488 | 0.488 | 0.698 | 2 | 0.900 |
| ridge_grade_weighted | 2 | 36 | 2.026 | 0.026 | 0.580 | 2 | 0.663 |
| ridge_grade_weighted | 3 | 35 | 2.253 | -0.747 | 0.908 | 13 | 1.014 |
| ridge_grade_weighted | 4 | 13 | 2.279 | -1.721 | 1.721 | 12 | 1.816 |

我从这张表里读出了什么：4 级样本少，整体误差不能替代按等级检查。


## 各测试折等级样本量

| fold | grade0_n | grade1_n | grade2_n | grade3_n | grade4_n |
| --- | --- | --- | --- | --- | --- |
| 1 | 33 | 11 | 5 | 8 | 4 |
| 2 | 33 | 13 | 10 | 4 | 1 |
| 3 | 33 | 10 | 6 | 9 | 3 |
| 4 | 33 | 13 | 6 | 7 | 1 |
| 5 | 32 | 8 | 9 | 7 | 4 |

我从这张表里读出了什么：部分折只有 1 例 4 级样本，分组结果容易波动。


## 回归内层选择

| strategy | outer_fold | parameters | inner_r2 | inner_macro_mae | training_grade_counts |
| --- | --- | --- | --- | --- | --- |
| ridge_r2 | 1 | {"model__alpha": 30.0} | 0.514 | 0.931 | {"0": 131, "1": 44, "2": 31, "3": 27, "4": 9} |
| ridge_macro_mae | 1 | {"model__alpha": 10.0} | 0.510 | 0.926 | {"0": 131, "1": 44, "2": 31, "3": 27, "4": 9} |
| ridge_grade_weighted | 1 | {"model__alpha": 30.0, "model__power": 0.5} | 0.457 | 0.898 | {"0": 131, "1": 44, "2": 31, "3": 27, "4": 9} |
| ridge_r2 | 2 | {"model__alpha": 30.0} | 0.543 | 0.961 | {"0": 131, "1": 42, "2": 26, "3": 31, "4": 12} |
| ridge_macro_mae | 2 | {"model__alpha": 30.0} | 0.543 | 0.961 | {"0": 131, "1": 42, "2": 26, "3": 31, "4": 12} |
| ridge_grade_weighted | 2 | {"model__alpha": 30.0, "model__power": 0.5} | 0.495 | 0.945 | {"0": 131, "1": 42, "2": 26, "3": 31, "4": 12} |
| ridge_r2 | 3 | {"model__alpha": 30.0} | 0.542 | 0.910 | {"0": 131, "1": 45, "2": 30, "3": 26, "4": 10} |
| ridge_macro_mae | 3 | {"model__alpha": 10.0} | 0.539 | 0.904 | {"0": 131, "1": 45, "2": 30, "3": 26, "4": 10} |
| ridge_grade_weighted | 3 | {"model__alpha": 30.0, "model__power": 0.5} | 0.486 | 0.864 | {"0": 131, "1": 45, "2": 30, "3": 26, "4": 10} |
| ridge_r2 | 4 | {"model__alpha": 30.0} | 0.506 | 0.926 | {"0": 131, "1": 42, "2": 30, "3": 28, "4": 12} |
| ridge_macro_mae | 4 | {"model__alpha": 10.0} | 0.501 | 0.922 | {"0": 131, "1": 42, "2": 30, "3": 28, "4": 12} |
| ridge_grade_weighted | 4 | {"model__alpha": 30.0, "model__power": 1.0} | 0.326 | 0.882 | {"0": 131, "1": 42, "2": 30, "3": 28, "4": 12} |
| ridge_r2 | 5 | {"model__alpha": 10.0} | 0.532 | 0.924 | {"0": 132, "1": 47, "2": 27, "3": 28, "4": 9} |
| ridge_macro_mae | 5 | {"model__alpha": 3.0} | 0.527 | 0.923 | {"0": 132, "1": 47, "2": 27, "3": 28, "4": 9} |
| ridge_grade_weighted | 5 | {"model__alpha": 30.0, "model__power": 0.5} | 0.475 | 0.886 | {"0": 132, "1": 47, "2": 27, "3": 28, "4": 9} |

我从这张表里读出了什么：等级权重只由对应拟合子集的标签频数计算。

