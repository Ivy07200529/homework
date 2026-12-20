# PhotoCurator 安装与运行

[返回 README](../README.md) · [完整工作流](WORKFLOW.md) · [组会演示](AGENT_DEMO.md)

## 安装

以下为 Windows PowerShell 命令，从仓库的 `project/` 目录执行。项目用 Python 3.12 验证。已有 AI4Img 环境的成员直接激活它。新环境可用 `conda create -n AI4Img python=3.12` 创建。按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装匹配的 torch 与 torchvision。

```powershell
conda activate AI4Img
python -m pip install pillow numpy "scipy>=1.9" requests filelock packaging pyyaml tqdm psutil fsspec typing-extensions
python -m pip install --no-deps --target .local/packages -r requirements.txt
python -m pip install --target .local/packages -r requirements-agent.txt
python scripts/download_models.py
python scripts/download_chinese_clip.py
New-Item -ItemType Directory -Force photos,outputs
python -m unittest discover -s tests
```

`src/__init__.py` 会将项目的 `.local/packages` 加入 Python 搜索路径。初次下载两套本地模型会占用数 GB。下载中断可以重跑脚本。AP 在 CPU 上执行，Chinese-CLIP 可使用可用的 CUDA。网页无需 Node 构建。

## 网页与命令行

```powershell
python -m src.web
python -m src.agent.album --photos photos/demo
python -m src.agent --photos photos/demo --offline --session demo
```

先准备至少 10 张演示照片放入 `photos/demo/`。网页在 [127.0.0.1:8765](http://127.0.0.1:8765/) 运行。启动服务后可以在另一个终端执行其余命令。端口占用时用 `python -m src.web --port 8766`。命令行省略查询会进入多轮会话。单次操作可在 `src.agent` 后加引号包裹的需求，再使用 `--preview` 或 `--new`。在线复杂预览可能调用文字模型。

网页允许导入 JPEG、PNG、WebP，单文件最多 60 MiB、8000 万像素。导入副本按内容存放在 `.local/web_imports/`。需要按原始文件日期补录时，直接用本地路径可保留文件时间。EXIF 拍摄时间与文件时间分别记录。

## 可选在线模型

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在项目 `.env` 填写服务商签发的 `OPENAI_API_KEY`，填密钥原文即可。把 `OPENAI_BASE_URL` 配成服务商的 API 根地址，适配器会拼接 `/responses`。例如服务商的请求地址为 `https://example.com/v1/responses`，根地址就是 `https://example.com/v1`。把 `OPENAI_VISION_MODEL` 配成服务商提供的准确型号，南京实测使用 `gpt-6-luna`。可用 `OPENAI_TEXT_MODEL` 覆盖规划和文字复核的默认型号。服务商需支持 Responses API、图片输入和严格 JSON Schema。

```powershell
python -m src.assess photos/demo/sample.jpg --vision --output outputs/check.json
$env:PHOTO_VISION_WORKERS = "12"
python -m src.agent.album --photos photos/demo --vision --workers 12
```

将 sample.jpg 替换成真实测试图。建议先核对 `status`、`description` 和 `usage`，再处理整个目录。默认视觉并发 12，可在 1–24 内调整。相册命令的 `--workers` 优先于环境变量。API 接收最长边 1280 像素的 JPEG 缩略图，每张独立请求并可并行。已成功的结果会缓存，费用以服务商账单为准。网页默认本地，命令行 Agent 可用 `--offline` 禁用所有远端模型。 [视觉请求格式](../src/models/vlm_model.py) · [按需调用条件](WORKFLOW.md)

## 单独运行模块

| 命令 | 作用 |
|---|---|
| `python -m src.assess photos/demo --output outputs/demo_assessed.json` | 本地评分，写入逐图记录 |
| `python -m src.select --photos photos/demo --request docs/examples/nature.json --mode local --only` | 用结构化要求运行本地选片。依赖画面标签的任务可用 `--assessments` 提供已有视觉分析 |
| `python -m src.moment <选片或文本输入> --encoder words` | 为九张图的描述做本地排序和短句，`--write` 启用在线写作 |
| `python -m src.compose <compose.json> --layout grid --out outputs/demo_post` | 使用已有布局输入导出九宫格，其他张数用 `--layout flow` |

尖括号是文件路径占位符。各入口均支持 `--help`。Agent 的 `compose.json` 可以在成功生成作品的轮次目录里找到。程序入口和数据流见 [完整工作流](WORKFLOW.md)。

## Python 接口

```python
from src.agent.workflow import run_agent
from src.modules.assessment import assess_photos

rows = assess_photos(["photos/demo/sample.jpg"])
result = run_agent("选4张评分最高的，不配文", photos="photos/demo", session="demo", offline=True)
```

逐图分析记录包含 `aesthetic_score`、`metadata`、`attributes`、`description` 和 `explanation`。使用 `vision=True` 可上传缺少视觉缓存的照片。Agent 返回 `status`、`job`、`trace`、`ordered` 和 `out` 等字段。调用端可传 `progress` 回调显示步骤，传 `preview=True` 查看结构化计划。 [评分接口](../src/modules/assessment.py) · [Agent 接口](../src/agent/workflow.py)

## 常见问题

| 现象 | 排查 |
|---|---|
| 本机网页打不开 | 确认服务终端仍在运行，并在同一台电脑打开正确端口 |
| 缺少 LangGraph 或权重 | 确认在项目目录执行了依赖安装与模型下载 |
| HTTP 401 | 同时确认密钥与根地址来自同一个服务商。程序会自动加 Bearer |
| HTTP 404 或结构化响应失败 | 检查根地址、模型名与 Responses API / JSON Schema 支持 |
| HTTP 429 | 检查额度和请求频率，尝试降低 `PHOTO_VISION_WORKERS` |
| 结果看不到或条件不满足 | 在右侧查看回复，展开运行步骤，再核对当轮的 `plan.json` 和 `selection.json` |
