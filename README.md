# 人工智能课程作业

**课程项目 [PhotoCurator](project/)** · [报告](project/report.md) · [演示视频](project/video.mp4) · [评估结果](project/results/)

- [作业 0：我的个人协作工作流](ass0/README.md)
- [作业 1：K 子棋游戏与对抗搜索](assignment1/report.md)
- [作业 1：详细迭代记录](assignment1/iteration_details.md)
- [作业 2：手写数字识别——朴素贝叶斯与贝叶斯网络](assignment2/report.md)
- [作业 4：医学数据的分类与回归](assignment4/report.md)

## 运行作业 4

将课程提供的数据放在 `assignment4/assignment4-data/`，安装依赖后运行：

```bash
cd assignment4
python -m pip install -r requirements.txt
python main.py
```

默认重现课程实验与两轮迭代，保留类型预处理 RBF SVM 和 Ridge 主模型。详细说明见 [assignment4/README.md](assignment4/README.md)。

## 运行作业 2

安装依赖后，将课程提供的四个 MNIST `.gz` 文件及 `mnist_loader.py` 放在同一数据目录，通过 `--data-dir` 指定该目录。

```bash
cd assignment2
python -m pip install -r requirements.txt
python main.py --data-dir /path/to/mnist
python -m unittest -v
```

报告所用评估结果保存在 `assignment2/evaluation/`，图表保存在 `assignment2/figures/`。

## 运行作业 1

需要 Python 3.10 或更高版本，图形界面使用 tkinter。AI 和游戏使用 Python 标准库。

```bash
cd assignment1
python main.py
```

在界面选择人人、人机或机机模式，设置棋盘边长、连珠数和思考时间。命令行示例：

```bash
python main.py --cli --mode pvp --board 9 --win 4
python main.py --cli --mode pva --board 15 --win 5 --time 5
python main.py --cli --mode ava --board 9 --win 4 --time 1 --ai-white random_ai.py
```

## AI 与实验代码

`assignment1/gomoku_ai.py` 是正式 AI。`ai_variants/` 保留原版、快速版、PVS 和 MCTS 四种实现；`ai_lab.py` 负责循环赛，`self_improve.py` 负责离线参数候选生成、评测和导出。运行实验会在本地生成结果文件。

```bash
python arena.py gomoku_ai.py random_ai.py --board 15 --win 5 --time 5 --games 2
python ai_lab.py league --time 1
python self_improve.py iterate --rounds 1 --candidates 2 --time 1 --seed 20261011
```

测试脚本、自动对局和结果统计由 AI 助手协助完成；人机试用包含实际玩家反馈。方法、结果及工具使用说明见报告。
