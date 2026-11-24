# 第一轮迭代：嵌套选参与预处理

由 `python main.py` 自动生成；方法与取舍见 [报告](../../report.md)。各策略的超参数在内层选择，策略之间的最终选择仍是探索性的。

## 分类方案

| family | strategy | accuracy | precision | recall | f1 | auc | auc_std | sensitivity | specificity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear | 课程固定基线 | 0.835 | 0.837 | 0.798 | 0.815 | 0.910 | 0.018 | 0.798 | 0.866 |
| rbf | 课程固定基线 | 0.838 | 0.853 | 0.784 | 0.815 | 0.898 | 0.025 | 0.784 | 0.884 |
| majority | 课程固定基线 | 0.541 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| linear | 原网格，内层选参 | 0.845 | 0.866 | 0.784 | 0.822 | 0.907 | 0.021 | 0.784 | 0.897 |
| linear | 细化网格/叶样本约束 | 0.799 | 0.942 | 0.610 | 0.708 | 0.905 | 0.022 | 0.610 | 0.957 |
| linear | 细化网格+折内筛选 | 0.815 | 0.903 | 0.684 | 0.751 | 0.905 | 0.023 | 0.684 | 0.927 |
| linear | 细化网格+类型预处理 | 0.855 | 0.899 | 0.770 | 0.829 | 0.915 | 0.023 | 0.770 | 0.927 |
| rbf | 原网格，内层选参 | 0.739 | 0.543 | 0.479 | 0.508 | 0.898 | 0.031 | 0.479 | 0.957 |
| rbf | 细化网格/叶样本约束 | 0.858 | 0.886 | 0.791 | 0.835 | 0.908 | 0.019 | 0.791 | 0.915 |
| rbf | 细化网格+折内筛选 | 0.855 | 0.880 | 0.791 | 0.832 | 0.905 | 0.021 | 0.791 | 0.909 |
| rbf | 细化网格+类型预处理 | 0.861 | 0.907 | 0.777 | 0.836 | 0.917 | 0.023 | 0.777 | 0.933 |

我从这张表里读出了什么：不同预处理下分别调参，类型预处理 RBF 的平均 AUC 最高。


## 回归方案

| family | strategy | r2 | r2_std | mae | rmse |
| --- | --- | --- | --- | --- | --- |
| ridge | 课程固定基线 | 0.523 | 0.049 | 0.635 | 0.842 |
| tree | 课程固定基线 | 0.292 | 0.127 | 0.712 | 1.014 |
| mean | 课程固定基线 | -0.012 | 0.008 | 1.015 | 1.229 |
| ridge | 原网格，内层选参 | 0.524 | 0.049 | 0.634 | 0.841 |
| ridge | 细化网格/叶样本约束 | 0.526 | 0.048 | 0.634 | 0.840 |
| ridge | 细化网格+折内筛选 | 0.524 | 0.052 | 0.633 | 0.841 |
| ridge | 细化网格+类型预处理 | 0.531 | 0.050 | 0.624 | 0.837 |
| tree | 原网格，内层选参 | 0.199 | 0.099 | 0.753 | 1.085 |
| tree | 细化网格/叶样本约束 | 0.284 | 0.138 | 0.707 | 1.032 |
| tree | 细化网格+折内筛选 | 0.258 | 0.110 | 0.714 | 1.042 |

我从这张表里读出了什么：类型预处理 Ridge 仅小幅改善，树没有超过课程固定基线。


## 相同嵌套协议下的改动

| 模型 | 方案 | 指标 | 固定基线 | 嵌套原方案 | 优化方案 | 相对固定基线 | 相对嵌套原方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| linear | 细化网格/叶样本约束 | auc | 0.910 | 0.907 | 0.905 | -0.006 | -0.003 |
| linear | 细化网格+折内筛选 | auc | 0.910 | 0.907 | 0.905 | -0.006 | -0.003 |
| linear | 细化网格+类型预处理 | auc | 0.910 | 0.907 | 0.915 | 0.005 | 0.008 |
| rbf | 细化网格/叶样本约束 | auc | 0.898 | 0.898 | 0.908 | 0.010 | 0.010 |
| rbf | 细化网格+折内筛选 | auc | 0.898 | 0.898 | 0.905 | 0.007 | 0.007 |
| rbf | 细化网格+类型预处理 | auc | 0.898 | 0.898 | 0.917 | 0.020 | 0.019 |
| ridge | 细化网格/叶样本约束 | r2 | 0.523 | 0.524 | 0.526 | 0.003 | 0.002 |
| ridge | 细化网格+折内筛选 | r2 | 0.523 | 0.524 | 0.524 | 0.001 | -0.000423 |
| ridge | 细化网格+类型预处理 | r2 | 0.523 | 0.524 | 0.531 | 0.009 | 0.007 |
| tree | 细化网格/叶样本约束 | r2 | 0.292 | 0.199 | 0.284 | -0.008 | 0.085 |
| tree | 细化网格+折内筛选 | r2 | 0.292 | 0.199 | 0.258 | -0.034 | 0.060 |

我从这张表里读出了什么：不能将课程同折扫描最优分数当作嵌套方案的直接对照。


## 逐折变化

| reference | candidate | metric | mean_delta | fold_delta_std | improved_folds | fold1_delta | fold2_delta | fold3_delta | fold4_delta | fold5_delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full/linear/nested_original | full/linear/nested_refined | auc | -0.003 | 0.007 | 1 | 0.000 | 0.000 | 0.002 | -0.016 | 0.000 |
| full/linear/nested_original | full/linear/nested_filter | auc | -0.003 | 0.005 | 1 | 0.000 | 0.000 | 0.002 | -0.011 | -0.004 |
| full/linear/nested_original | full/linear/nested_typed | auc | 0.008 | 0.009 | 4 | 0.011 | -0.006 | 0.005 | 0.009 | 0.021 |
| full/rbf/nested_original | full/rbf/nested_refined | auc | 0.010 | 0.023 | 2 | -0.003 | 0.050 | -0.013 | 0.020 | -0.004 |
| full/rbf/nested_original | full/rbf/nested_filter | auc | 0.007 | 0.022 | 2 | -0.003 | 0.050 | -0.013 | 0.006 | -0.006 |
| full/rbf/nested_original | full/rbf/nested_typed | auc | 0.019 | 0.012 | 5 | 0.010 | 0.024 | 0.002 | 0.038 | 0.023 |
| full/ridge/nested_original | full/ridge/nested_refined | r2 | 0.002 | 0.003 | 3 | -0.004 | 0.005 | -0.000549 | 0.005 | 0.001 |
| full/ridge/nested_original | full/ridge/nested_filter | r2 | -0.000423 | 0.006 | 3 | -0.004 | -0.011 | 0.007 | 0.004 | 0.002 |
| full/ridge/nested_original | full/ridge/nested_typed | r2 | 0.007 | 0.013 | 3 | -0.004 | 0.022 | -0.009 | 0.021 | 0.004 |
| full/tree/nested_original | full/tree/nested_refined | r2 | 0.085 | 0.195 | 3 | 0.014 | -0.090 | 0.046 | 0.465 | -0.009 |
| full/tree/nested_original | full/tree/nested_filter | r2 | 0.060 | 0.060 | 4 | 0.142 | 0.000110 | 0.046 | 0.116 | -0.006 |

我从这张表里读出了什么：观察到的五折改善方向并非独立数据集上的显著性证明。


## 内层选出的参数

| id | fold | parameters | best_inner_score | candidate_count |
| --- | --- | --- | --- | --- |
| full/linear/nested_original | 1 | {"model__C": 0.01} | 0.903 | 4 |
| full/linear/nested_original | 2 | {"model__C": 0.1} | 0.914 | 4 |
| full/linear/nested_original | 3 | {"model__C": 0.01} | 0.905 | 4 |
| full/linear/nested_original | 4 | {"model__C": 0.01} | 0.911 | 4 |
| full/linear/nested_original | 5 | {"model__C": 0.01} | 0.915 | 4 |
| full/linear/nested_refined | 1 | {"model__C": 0.01} | 0.903 | 9 |
| full/linear/nested_refined | 2 | {"model__C": 0.1} | 0.914 | 9 |
| full/linear/nested_refined | 3 | {"model__C": 0.001} | 0.906 | 9 |
| full/linear/nested_refined | 4 | {"model__C": 0.001} | 0.911 | 9 |
| full/linear/nested_refined | 5 | {"model__C": 0.01} | 0.915 | 9 |
| full/linear/nested_filter | 1 | {"model__C": 0.01, "select__k": "all"} | 0.903 | 27 |
| full/linear/nested_filter | 2 | {"model__C": 0.1, "select__k": "all"} | 0.914 | 27 |
| full/linear/nested_filter | 3 | {"model__C": 0.001, "select__k": "all"} | 0.906 | 27 |
| full/linear/nested_filter | 4 | {"model__C": 0.01, "select__k": 10} | 0.914 | 27 |
| full/linear/nested_filter | 5 | {"model__C": 0.01, "select__k": 10} | 0.920 | 27 |
| full/linear/nested_typed | 1 | {"model__C": 0.01} | 0.909 | 9 |
| full/linear/nested_typed | 2 | {"model__C": 0.01} | 0.927 | 9 |
| full/linear/nested_typed | 3 | {"model__C": 0.03} | 0.916 | 9 |
| full/linear/nested_typed | 4 | {"model__C": 0.01} | 0.914 | 9 |
| full/linear/nested_typed | 5 | {"model__C": 0.03} | 0.915 | 9 |
| full/rbf/nested_original | 1 | {"model__C": 1.0, "model__gamma": 0.01} | 0.901 | 20 |
| full/rbf/nested_original | 2 | {"model__C": 0.1, "model__gamma": "scale"} | 0.915 | 20 |
| full/rbf/nested_original | 3 | {"model__C": 0.01, "model__gamma": 0.01} | 0.906 | 20 |
| full/rbf/nested_original | 4 | {"model__C": 0.01, "model__gamma": 0.01} | 0.910 | 20 |
| full/rbf/nested_original | 5 | {"model__C": 1.0, "model__gamma": 0.01} | 0.911 | 20 |
| full/rbf/nested_refined | 1 | {"model__C": 1.0, "model__gamma": 0.003} | 0.903 | 54 |
| full/rbf/nested_refined | 2 | {"model__C": 3.0, "model__gamma": 0.001} | 0.918 | 54 |
| full/rbf/nested_refined | 3 | {"model__C": 10.0, "model__gamma": 0.001} | 0.908 | 54 |
| full/rbf/nested_refined | 4 | {"model__C": 1.0, "model__gamma": 0.003} | 0.912 | 54 |
| full/rbf/nested_refined | 5 | {"model__C": 3.0, "model__gamma": 0.001} | 0.916 | 54 |
| full/rbf/nested_filter | 1 | {"model__C": 1.0, "model__gamma": 0.003, "select__k": "all"} | 0.903 | 162 |
| full/rbf/nested_filter | 2 | {"model__C": 3.0, "model__gamma": 0.001, "select__k": "all"} | 0.918 | 162 |
| full/rbf/nested_filter | 3 | {"model__C": 10.0, "model__gamma": 0.001, "select__k": "all"} | 0.908 | 162 |
| full/rbf/nested_filter | 4 | {"model__C": 0.1, "model__gamma": 0.03, "select__k": 10} | 0.915 | 162 |
| full/rbf/nested_filter | 5 | {"model__C": 0.3, "model__gamma": 0.03, "select__k": 10} | 0.917 | 162 |
| full/rbf/nested_typed | 1 | {"model__C": 10.0, "model__gamma": 0.001} | 0.908 | 54 |
| full/rbf/nested_typed | 2 | {"model__C": 10.0, "model__gamma": 0.001} | 0.928 | 54 |
| full/rbf/nested_typed | 3 | {"model__C": 10.0, "model__gamma": 0.001} | 0.919 | 54 |
| full/rbf/nested_typed | 4 | {"model__C": 10.0, "model__gamma": 0.001} | 0.915 | 54 |
| full/rbf/nested_typed | 5 | {"model__C": 10.0, "model__gamma": 0.001} | 0.917 | 54 |
| full/ridge/nested_original | 1 | {"model__alpha": 10} | 0.504 | 8 |
| full/ridge/nested_original | 2 | {"model__alpha": 10} | 0.533 | 8 |
| full/ridge/nested_original | 3 | {"model__alpha": 10} | 0.533 | 8 |
| full/ridge/nested_original | 4 | {"model__alpha": 10} | 0.497 | 8 |
| full/ridge/nested_original | 5 | {"model__alpha": 10} | 0.517 | 8 |
| full/ridge/nested_refined | 1 | {"model__alpha": 30.0} | 0.506 | 10 |
| full/ridge/nested_refined | 2 | {"model__alpha": 30.0} | 0.535 | 10 |
| full/ridge/nested_refined | 3 | {"model__alpha": 30.0} | 0.534 | 10 |
| full/ridge/nested_refined | 4 | {"model__alpha": 30.0} | 0.500 | 10 |
| full/ridge/nested_refined | 5 | {"model__alpha": 30.0} | 0.520 | 10 |
| full/ridge/nested_filter | 1 | {"model__alpha": 30.0, "select__k": "all"} | 0.506 | 30 |
| full/ridge/nested_filter | 2 | {"model__alpha": 30.0, "select__k": 10} | 0.539 | 30 |
| full/ridge/nested_filter | 3 | {"model__alpha": 10.0, "select__k": 10} | 0.536 | 30 |
| full/ridge/nested_filter | 4 | {"model__alpha": 30.0, "select__k": 10} | 0.504 | 30 |
| full/ridge/nested_filter | 5 | {"model__alpha": 30.0, "select__k": 7} | 0.521 | 30 |
| full/ridge/nested_typed | 1 | {"model__alpha": 30.0} | 0.514 | 10 |
| full/ridge/nested_typed | 2 | {"model__alpha": 30.0} | 0.543 | 10 |
| full/ridge/nested_typed | 3 | {"model__alpha": 30.0} | 0.542 | 10 |
| full/ridge/nested_typed | 4 | {"model__alpha": 30.0} | 0.506 | 10 |
| full/ridge/nested_typed | 5 | {"model__alpha": 10.0} | 0.532 | 10 |
| full/tree/nested_original | 1 | {"model": "DecisionTreeRegressor(random_state=42)", "model__max_depth": 4} | 0.239 | 18 |
| full/tree/nested_original | 2 | {"model": "PathPrunedTree()", "model__path_fraction": 0.9} | 0.259 | 18 |
| full/tree/nested_original | 3 | {"model": "PathPrunedTree()", "model__path_fraction": 0.95} | 0.272 | 18 |
| full/tree/nested_original | 4 | {"model": "DecisionTreeRegressor(random_state=42)", "model__max_depth": 2} | 0.265 | 18 |
| full/tree/nested_original | 5 | {"model": "DecisionTreeRegressor(random_state=42)", "model__max_depth": 4} | 0.295 | 18 |
| full/tree/nested_refined | 1 | {"model__max_depth": 4, "model__min_samples_leaf": 3} | 0.307 | 25 |
| full/tree/nested_refined | 2 | {"model__max_depth": 3, "model__min_samples_leaf": 10} | 0.351 | 25 |
| full/tree/nested_refined | 3 | {"model__max_depth": 3, "model__min_samples_leaf": 20} | 0.406 | 25 |
| full/tree/nested_refined | 4 | {"model__max_depth": 4, "model__min_samples_leaf": 10} | 0.290 | 25 |
| full/tree/nested_refined | 5 | {"model__max_depth": 4, "model__min_samples_leaf": 5} | 0.297 | 25 |
| full/tree/nested_filter | 1 | {"model__max_depth": 4, "model__min_samples_leaf": 3, "select__k": 7} | 0.338 | 75 |
| full/tree/nested_filter | 2 | {"model__max_depth": 3, "model__min_samples_leaf": 10, "select__k": 10} | 0.359 | 75 |
| full/tree/nested_filter | 3 | {"model__max_depth": 3, "model__min_samples_leaf": 20, "select__k": "all"} | 0.406 | 75 |
| full/tree/nested_filter | 4 | {"model__max_depth": 3, "model__min_samples_leaf": 5, "select__k": 7} | 0.328 | 75 |
| full/tree/nested_filter | 5 | {"model__max_depth": 4, "model__min_samples_leaf": 10, "select__k": 7} | 0.337 | 75 |
| without_ca_thal/linear/nested_refined | 1 | {"model__C": 0.1} | 0.866 | 9 |
| without_ca_thal/linear/nested_refined | 2 | {"model__C": 0.003} | 0.867 | 9 |
| without_ca_thal/linear/nested_refined | 3 | {"model__C": 0.001} | 0.869 | 9 |
| without_ca_thal/linear/nested_refined | 4 | {"model__C": 0.001} | 0.868 | 9 |
| without_ca_thal/linear/nested_refined | 5 | {"model__C": 0.003} | 0.861 | 9 |
| without_ca_thal/ridge/nested_refined | 1 | {"model__alpha": 30.0} | 0.385 | 10 |
| without_ca_thal/ridge/nested_refined | 2 | {"model__alpha": 30.0} | 0.409 | 10 |
| without_ca_thal/ridge/nested_refined | 3 | {"model__alpha": 100.0} | 0.369 | 10 |
| without_ca_thal/ridge/nested_refined | 4 | {"model__alpha": 30.0} | 0.368 | 10 |
| without_ca_thal/ridge/nested_refined | 5 | {"model__alpha": 30.0} | 0.394 | 10 |

我从这张表里读出了什么：每折可选出不同参数，主模型是训练和选择流程。

