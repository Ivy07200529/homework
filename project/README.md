# PhotoCurator

PhotoCurator 是一个本地照片选片和配文工作台。它用 AP V2.5 为照片打分，用 Chinese-CLIP 检索与去重，按用户的自然语言要求完成多轮选片。可选的视觉 API 提供图片描述、语义复核和配文。网页与命令行共用 LangGraph 工作流。

## 运行

从本仓库的 `project/` 目录执行。首次安装、模型下载和 API 配置见 [安装与运行](docs/SETUP.md)。

```powershell
conda activate AI4Img
python -m src.web
```

打开 [本机工作台](http://127.0.0.1:8765/)。把照片放入 `photos/` 的子目录，或使用网页的「导入照片」。网页默认本地处理，可以从「选 9 张评分最高的，不配文」开始。

1. 在右侧输入选片要求，或点击「预览计划」确认解析结果。右侧保留追问、回复和执行步骤。
2. 在左侧查看入选照片。可以锁定、换图、拖动排序，或从右侧修改配文。
3. 切换到「朋友圈预览」，查看配文在上、方形照片在下的发布效果。超过九张时先预览前九张，网格与列表可查看全部入选。
4. 点击「导出成品」保存 PNG。九宫格单图和文案也会写入该轮输出目录。

命令行离线使用示例。

```powershell
python -m src.agent.album --photos photos/demo
python -m src.agent --photos photos/demo --offline --session demo
```

## 文档

| 文档 | 内容 |
|---|---|
| [安装与运行](docs/SETUP.md) | Python 环境、模型下载、第三方 Responses API、独立模块命令和排查 |
| [完整工作流](docs/WORKFLOW.md) | LangGraph 路由、模型调用时机、证据补查、组合求解、多轮上下文、预览与导出 |
| [组会演示与南京实测](docs/AGENT_DEMO.md) | 186 个文件的真实测试结果、性能、对照与现场操作 |
| [100 张旅行照片推演](docs/cases/TRAVEL_SIMULATION.md) | 从相册准备、澄清、选片到修改配文的完整示例 |
| [历史方案与阶段记录](docs/archive/README.md) | 原始提案、开发方案、V2.x 实验及 Agent 早期验证 |
| [结构化输入示例](examples/) | 可交给独立选片命令的 JSON |

## 目录

| 目录 | 内容 |
|---|---|
| `src/agent/` | 规划、对话、索引与工作流 |
| `src/web/` | 本机 HTTP 服务与网页 |
| `src/models/`、`src/modules/` | 评分、视觉理解、选片与导出 |
| `docs/`、`examples/`、`tests/` | 文档、结构化输入与回归测试 |
| `photos/`、`models/`、`.local/`、`outputs/` | 本机照片、权重、缓存和作品，由 Git 忽略 |

从 `project/` 运行 `python -m unittest discover -s tests`。网页绑定本机回环地址。在线模式可能将缩略图与文字发送给配置的服务商并产生费用，细节见 [API 配置](docs/SETUP.md#可选在线模型)。
