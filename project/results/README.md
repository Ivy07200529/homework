# PhotoCurator 评估结果

![常规任务首轮通过数与可用性评分](figures/task-comparison.png)

[报告附录 A](../report.md) 的正式评估使用四个相册。12 项常规任务中，AP 排名通过 5 项，CLIP 排名通过 6 项，PhotoCurator V4 通过 11 项。4 项挑战任务另计。V4 指评估时的选片系统版本。

| 文件 | 内容和来源 |
|---|---|
| [results.csv](results.csv) | [量化记录第 1 节](../docs/evaluate/V4_quantitative_results.md)的三种方法汇总。每个计数后紧跟对应分母。 |
| [tasks.csv](tasks.csv) | 同一记录第 2 节的 16 项 PhotoCurator 首轮结果。按 task 对应[任务输入](../docs/evaluate/tasks.json)。空值表示不适用或没有记录。 |
| [pilot.csv](pilot.csv) | 保留三相册早期实验的 18 条记录，未合并到正式结果。 |
| [南京九宫格](figures/nanjin-posts.jpg) · [网页示例](figures/web-ui.png) | 两种发布意图的成品与实际界面。 |

按 `type=standard` 汇总，共输出 50 张，硬性条件满足 25/27。N3 和 T3 只考察排序，排除这 8 张后，主题命中为 41/42。多样性、可用性、美学分及组内相似度按任务等权平均。详见[人工评分与失败案例](../docs/evaluate/README.md)。
