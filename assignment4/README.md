# Assignment 4：医学数据分类与回归

阅读 [实验报告](report.md) 和 [三个讨论题](analysis.md)。保留主模型为类型预处理 RBF SVM（默认决策阈值）与 Ridge（内层按 R² 选参）；课程模型及两轮迭代对照均可复现。

## 运行

Python 3.12；依赖版本见 `requirements.txt`。将课程提供的三个文件 `heart_cleveland.csv`、`splits.json`、`baselines.py` 放在 `assignment4-data/`，也支持课程压缩包解压后的双层目录。

```bash
python -m pip install -r requirements.txt
python main.py
```

数据位于其他位置时：

```bash
python main.py --data-dir /path/to/assignment4-data
python validate_optimization.py --data-dir /path/to/assignment4-data
python validate_iteration2.py --data-dir /path/to/assignment4-data
```

`main.py` 默认完整运行课程扫描、四项消融和两轮迭代，生成报告引用的全部图表。正文中保留的结果表和三个附录自动更新，手写分析保留；已从正文删除的完整表格区块不会重新插入。运行包含嵌套搜索；未标准化的线性 SVM 也会较慢，请等待命令完成。

`--course-only` 只跑课程部分；`--report-only` 只用本机最近一次运行缓存重绘，不能用于首次复现。缓存只加载本脚本生成的可信本地文件。

## 文件对应

- `classify.py`、`regress.py`、`ablations.py`：必做模型、扫描、消融与阈值对照。
- `common.py`：数据读取、固定划分、折内预处理和指标。
- `optimization.py`、`iteration2.py`：嵌套选参、类型预处理、特征筛选、阈值和等级加权对照。
- `reporting.py`、`optimization_reporting.py`、`iteration2_reporting.py`：由实测输出生成图表，保留报告正文。
- `validate_optimization.py`、`validate_iteration2.py`：重算指标、检查数据隔离、阈值规则和主模型一致性。
- [课程结果](results/tables.md)、[第一轮结果](results/optimization/tables.md)、[第二轮结果](results/iteration2/tables.md)：自动生成的详细附录。
- `figures/`：报告和附录引用的实验图。

课程数据、作业 PDF、运行缓存、逐样本预测、候选搜索流水和旧草稿不纳入 Git。运行时会重新生成详细 CSV 与审计 JSON，便于本地核查。模型不使用外部数据或在线服务。
