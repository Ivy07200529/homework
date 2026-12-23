# PhotoCurator

[V4 实验设计与量化结果](docs/evaluate/README.md) · [需求解析提示词与修改说明](docs/evaluate/prompts.md)

用自然语言从本地相册选片、安排顺序、生成配文并导出。网页与命令行共用 LangGraph 工作流，支持多轮换图、锁图和微信朋友圈样式预览。

| 阅读入口 | 内容 |
|---|---|
| [安装与部署](docs/SETUP.md) | 从克隆仓库、安装环境和模型，到启动网页、配置 API 和排查问题 |
| [完整工作流](docs/WORKFLOW.md) | 每一步调用什么工具、使用什么数据、为什么走这条分支，以及缓存与多轮状态如何运作 |
| [一次完整的旅行选片推演](docs/CASE_STUDY.md) | 100 张照片的演示脚本，包含澄清、选片、补查、修改、朋友圈预览和导出，附南京真机实测 |

已完成安装时，在 `project/` 下启动网页。

```powershell
conda activate AI4Img
python -m src.web
```

在运行项目的电脑上打开 `http://127.0.0.1:8765/`。网页默认本地模式。

`src/agent/` 存放工作流，`src/web/` 存放网页，`src/models/` 和 `src/modules/` 提供模型适配与算法，`tests/` 存放回归测试。历史方案和阶段报告收在 `docs/archive/`，机器可读的选片输入在 `docs/examples/`。照片、模型权重、缓存与运行产物保存在本地。
