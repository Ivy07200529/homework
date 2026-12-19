# PhotoCurator · 照片评分、视觉理解、智能选片与九宫格配文

**组会演示**　[技术架构、流程图与 186 张南京旅行实测](docs/AGENT_DEMO.md) · [组员首次安装](#组员首次安装) · [启动本机网页](#本机网页-demo) · [100 张旅行场景推演](TRAVEL_SIMULATION.md)

这个目录提供照片分析、智能选片、朋友圈策划和图文导出四个入口。`assess_photos()` 用 **Aesthetic Predictor V2.5** 在本地 CPU 打分，按需调用 **GPT-6 Luna** 提取视觉属性、描述和中文简评。智能选片模块结合 Chinese-CLIP、分组约束与可选的 GPT 复核生成选片结果。`make_moment()` 根据九张入选照片的文字描述决定顺序和配文。`compose()` 按指定顺序导出九宫格、九张单图和一段短文。新增的 LangGraph 控制层已接通四个模块，支持对话式调整。第一版网页与命令行共用同一套 Agent。

## 本机网页 Demo

在已完成下方依赖与模型准备的项目目录里执行以下命令。

```powershell
conda activate AI4Img
python -m src.web
```

用浏览器打开 [PhotoCurator](http://127.0.0.1:8765/)。端口占用时可以改用 `python -m src.web --port 8766`，并访问相应地址。前台运行时按 Ctrl+C 停止。前端使用原生 HTML、CSS、JavaScript，无需 Node 构建。仅供单机演示，绑定回环地址，没有多用户权限隔离，请勿对公网开放。

1. 启动时自动扫描 `photos/`。新相册首次准备后尝试生成最多 9 张的样片，有历史结果则优先恢复。9 张只是初始展示数量。点击刷新可重新索引，原有作品不会因新增照片自动重选。
2. 也可以点「导入照片」创建独立相册。支持 JPEG（含部分相机 MPO 主画面）、PNG、WebP，单文件不超过 60 MiB、8000 万像素。导入会在 `.local/web_imports/` 留下按内容哈希命名的副本，相同内容合并。需要按原文件日期补录时建议直接使用原目录，浏览器导入副本的文件时间会变化。
3. 在选片助手里输入「选6张评分最高的，最好2张樱花，最好有咖啡，可选小鹿，尽量避开街景，不配文」。也可以用「添加条件」逐项输入。点「预览计划」检查解析，再发送。预览不执行选片，在线模式下解析本身可能计费。
4. 点击照片看大图和理由，拖动交换位置，或输入「第一张和第三张交换位置」。锁定保留入选资格，单独锁定和解除锁定保持当前顺序。换图会保留其他位置。试试「锁定第一张」「换掉第二张」「撤销」。可在历史记录中回看最近 30 个成功版本。
5. 只选片时先点「生成配文」，再从「导出成品」预览并保存 PNG。网页会话保存在 `outputs/agent/web_<相册标识>/`，主相册为 `web_main`，成品在各轮 `post/post.png`。相册副本、缩略图、缓存和历史会保留在本机，不自动清除，勿提交私人数据或 .env。

**隐私与能力边界**　网页每次加载或切换相册后默认本地模式，视觉内容判断依赖已有描述和标签。全新相册可以先按评分筛选，缺少视觉证据可能导致硬条件无法满足。开启在线模式后，复杂规划、缺少缓存的照片缩略图和配文素材可能发送到 .env 配置的第三方接口并计费。密钥只由后端读取。CLI 默认允许联网，请按需使用 `--offline`。

### 大相册并发分析

网页相册下拉框会列出 `photos/` 下的一级目录。把一次旅行放在独立目录中，选中它就能单独查看或继续编辑。浏览器导入的副本仍然独立保存。

```powershell
conda activate AI4Img
$env:PHOTO_VISION_WORKERS = "12"
python -m src.agent.album --photos photos/nanjin --vision --workers 12
python -m src.agent --photos photos/nanjin --session trip
```

**上面两条 Python 命令允许在线处理。** 使用前检查相册里的截图、票据、聊天记录和人像。在线预分析会把目录中每张尚无缓存的不同图片转换为最长边 1280 像素的 JPEG 并发送给配置的服务商，可能计费。只希望本地运行时，第一条去掉 `--vision`，第二条加 `--offline`。已有缓存的文字复核也能离线复用。

视觉并发默认 12，可在启动前设置环境变量 PHOTO_VISION_WORKERS（1–24），相册命令的 --workers 优先。CPU 评分保持串行，缩略图解码一次一张，网络等待与本地计算可以重叠。每批按文件内容去重，结果按原顺序关联。接口限流时暂停该批次的新请求，瞬时网络错误及 5xx 最多重试两次，结构不合格的响应重试一次，鉴权错误停止派发后续请求。超时重试可能重复计费。文字复核另用最多 4 路并发，每批至多 20 条。

相册命令在 `.local/albums/*.vision.json` 留下最近一批的耗时、峰值、每次尝试及可用的 token 数据。Agent 执行新视觉请求时会在当轮目录生成 `vision_*.json`。中断后重新运行可复用已成功保存的结果。网络批次耗时与所有请求耗时之和不同，首次本地评分和向量计算也会影响总时间。

### 先准备相册，再反复选片

```powershell
python -m src.agent.album --photos photos
python -m src.agent --photos photos --offline --session trip
```

第一条命令提取 EXIF、AP 分和 Chinese-CLIP 图片向量，复用已有视觉缓存。用 `--no-clip` 可跳过向量准备。只有明确希望向视觉 API 发送缺失描述的缩略图时才执行 `python -m src.agent.album --photos photos --vision`。网页启动已自动执行本地准备。

相册清单在 `.local/albums/`，按路径、文件大小、修改时间和系统文件时间判断能否复用，配合模型版本和内容哈希缓存。重新索引时只收录当前文件，新增和变动文件重新检查。选片与换位仍有文件校验、求解和渲染开销。可在 `turn.json` 的 trace 查看 index_hits 和各阶段耗时。

| 用户说法 | 处理方式 |
|---|---|
| 至少1张樱花、排除人物 | 硬配额，无法确认或无法满足时给出原因 |
| 最好2张樱花 | should，每次命中加 0.60，达到目标停止加分 |
| 可选小鹿 | nice_to_have，每次命中加 0.24，达到目标停止加分 |
| 尽量避开街景 | avoid，每个已知匹配扣 0.60，无法保证完全排除 |

这些权重是组合优化的默认值，不改变 AP 原始分数。偏好可重叠，按已有标签和描述近似匹配，不主动为每条偏好逐图发起请求。硬条件与偏好建议分句输入。可在 `selection.json` 和 `turn.json` 的 preferences 核对候选数、命中数和原因。完整案例见 [100 张关西旅行照片推演](TRAVEL_SIMULATION.md)。

```mermaid
flowchart TD
    A[本地目录或网页导入] --> B[相册索引 EXIF / AP / CLIP]
    B --> C[(本机清单与视觉缓存)]
    D[网页或 CLI] --> E[LangGraph 解析需求与会话]
    E --> F[日期 / 设备 / 尺寸预筛]
    C --> F
    F --> G[复用分析或按需在线补充]
    G --> H[硬约束校验与偏好优化]
    H -->|不可行| I[说明缺口并等待调整]
    I --> E
    H -->|只选片| J[候选图与选片说明]
    H -->|生成作品| K[排序 / 配文 / 排版]
    E -->|换位或改文案| L[核验并复用上轮照片]
    L --> K
    J --> M[版本记录与反馈]
    K --> M
```

网页服务和后台任务队列在 `src/web/__main__.py`，界面位于 `src/web/static/`。索引在 `src/agent/album.py`，工作流在 `src/agent/workflow.py`，偏好证据匹配和组合求解分别在 `src/modules/preferences.py`、`src/modules/selection_solver.py`。回归测试命令为 `python -m unittest discover -s tests`。

## 用 Agent 连续选片与修改

> 参见[早期迭代记录与限制](AGENT_TRIALS.md)。首次试用推荐 `python -m src.agent --offline --session demo`。CLI 默认在线模式可能将缩略图、照片描述、需求或任务参数发给配置的第三方接口。含私人内容的相册请优先使用离线模式。

### 先搜候选，再微调

| 你可以说 | Agent 会做什么 |
|---|---|
| 搜3张演唱会现场舞台上的鼓手，连拍只留一张 | 本机 Chinese-CLIP 按语义排序，导出带编号的 `candidates.jpg`，最多预览前 40 张。语义相近并不能证明满足条件 |
| 选3张夜景，不露脸，评分最高的，只选片 | 根据视觉记录筛选，未知人脸状态不通过。分享前仍需人工确认 |
| 选3张上个月的竖图，按时间排，不配文 | 读取相机时间。也支持最近7天、上周、今年五月、3月20号到22号等 |
| 补录只用第一批 | 同一补录日期内按文件时间分批，间隔超过 30 分钟另起一批。批次只作线索，不能证明一次活动 |
| 锁住第一张，换掉第二和第四张 | 按上次展示位置执行。锁图持续生效，可说“解除锁定” |
| 第二张和最后一张换个位置 | 复用原有照片，不重新评分。仅选片的会话仍只导出候选 |
| 同样的条件，多选两张 | 保留已有顺序，新增照片排在末尾。原条件无法满足时提示调整 |
| 撤销刚才的修改 | 用相同相册的上一个成功检查点恢复结果。支持连续撤销，旧版没有检查点的历史无法恢复 |
| 现在选的是什么条件、原图在哪儿、结果在哪里 | 分别查看任务摘要、原图路径、输出路径 |
| 再来一版文案，像发给朋友的，十个字以内 | 复用入选照片和已有拼图，校验配文长度。标点也计入，默认上限 40 字 |

“搜”适合探索，即使相册里没有匹配对象，仍会返回相似候选。需要硬性条件时请使用“选”，必要时加 `--preview` 核对计划。离线模式无法确认的条件不会用相似度代替。在线模式的“只选片”跳过配文，视觉条件仍可能调用接口。

明确说“别上传照片”或“只在本地处理”将使当前相册的本次会话进入本地模式，后续指令也会沿用，直到 `/new` 或 `--new`。为避免口语解析遗漏，涉及敏感相册时请始终使用 `--offline` 参数。预览不会改变会话模式。模型、相册、缓存和运行日志需留在本机。

在项目目录激活 `AI4Img`。本机已经装好依赖。首次使用的新环境先按下方说明安装基础依赖和模型，再执行 `python -m pip install --target .local/packages -r requirements-agent.txt`，这一步需要 pip 自动解析 LangGraph 依赖。原有四个模块仍可单独运行。

```powershell
conda activate AI4Img
python -m src.agent --session trip
```

进入对话后每次输入一句，等待出图后再继续。数字按**上次最终展示顺序**从 1 开始。`换掉第二张` 会排除原照片，并在本轮固定其余入选图片。`保留第一张` 将其 ID 设为后续选片的必选项。`换一组` 排除当前一组，需要足够的剩余候选。`为什么选这几张` 返回选片引擎记录的得分贡献。输入 `/new` 从新任务开始，`/exit` 退出。

```text
选六张，至少两张有人，最多一张横图，尽量多样，按时间排序
为什么选这几张
换掉第二张
文案改得像发给朋友的消息，短一点
改成4张
```

### 一次旅行的多题材选片

在同一会话里依次输入下面的句子。第二句只在缺图时需要。可用 `--preview` 先检查范围、分组和文风。

```text
帮我选4张图代表我今年3月去看樱花的旅行，上传的图片中有一些时间信息错误的写成了12.19，这些图片也是那次旅行的。要求除了樱花的照片，也选一些吃的喝的和带人物的照片 都选最好看的。生成偏文艺风的文案
无法确认的这一张，就随机选一张
结果在哪里
重新执行选片任务 还是按上次的要求选4张，你之前遇到的缺失的就从这次旅行中任选
```

1. [日期与题材解析](src/agent/collection.py) 将整月和用户明确补录的日期取并集。例中只考虑当年 3 月、当年 12 月 19 日。日常按 EXIF 拍摄时间筛选。仅当拍摄时间缺失且明确指定额外日期时，按上海时区核对文件修改日期和系统提供的创建日期。复制文件可能改变这些日期。请在 `scope.json` 的 `file_dates` 中核对，照片记录另有 `included_by_file_date`，原图与 `captured_at` 均不改写。
2. 这次四个名额按樱花、食物、饮品、人物分配，日期只用于范围筛选。人物优先选择标注为人像的照片。其他有人经过的照片也可以候选。根据已有视觉描述、主体、物体和场景标签判断类别，未知信息不会当成已匹配。以 AP 分数和题材覆盖求解，按内容哈希去重。要求“最好看”时，若各组已有互不重复的最高分候选，跳过低于所有入选分数的未分析图。更高分的未知图仍需视觉分析。新相册首次使用可能需要较多请求。
3. [补位处理](src/agent/recovery.py) 只在用户同意后放宽缺少的题材名额。固定其余已确认名额，再在原范围内随机填补，保留全局条件、配额、必选、禁选和总数。若仅允许补一张而缺两张，或硬条件没有可行解，会说明原因。已足额时询问补位只返回当前结果。
4. “结果在哪里”在本地查找实际存在的成品、配文和清单，不改变当前任务。复跑时若图片内容、顺序、描述和文风一致，会复用上次的模型配文。输入“重写文案”可要求生成新版本。

### 单次命令

单次命令与对话模式共用会话。下面三个例子分别展示本地运行、只看计划、完整在线流程。第二、三条复用同一个需求和空白上下文，若当天参数一致，可命中规划缓存。

```powershell
python -m src.agent "从2026年5月5日下午3点左右尼康拍的照片里选2张" --offline --new --session exif
python -m src.agent "选5张，至少两张有人，最多一张横图，偏好清新风格，配文轻松一点" --session weekend --new --preview
python -m src.agent "选5张，至少两张有人，最多一张横图，偏好清新风格，配文轻松一点" --session weekend --new
```

| 参数 | 行为 |
| --- | --- |
| `query` | 可选中文需求，省略后进入连续对话 |
| `--session` | 会话名，默认 `default`。不同相册或用户建议分开命名 |
| `--photos` | 输入文件夹，默认项目 `photos/`，递归收集支持的图片 |
| `--offline` | 只读本地模型、规则和缓存，缺少信息时提示补充。配文走本地短句，文风需要在线模型 |
| `--preview` | 只解析计划，不读取照片。复杂要求可能调用文字 API |
| `--new` | 忽略上一轮上下文，保留历史输出 |
| `-h`、`--help` | 查看参数 |

**在线调用**　默认读取项目 `.env`。复杂需求把用户指令和上次任务参数交给 `OPENAI_TEXT_MODEL`，未指定时用 `OPENAI_VISION_MODEL`。拍摄时间、设备、方向和尺寸会先在本地过滤。常规选片先取本地分数、主色与已有标签，缺少描述时仅对入选图补做视觉分析。人物、场景等硬条件或属性偏好可能需要分析全部预筛候选。视觉分析和按需风格复核会把缩略图发往配置的接口，配文使用编号文字和旧句。未命中的请求可能计费。`只评分` 可以单独做本地评分。`选4张，不配文` 可只取选片清单。

### 控制层与数据流

```mermaid
flowchart TD
    A[用户需求与上轮状态] --> B[本地指令或模型结构化规划]
    B -->|缺条件| C[追问并等待下一轮]
    C --> A
    B -->|仅预览或解释| D[计划或得分依据]
    B -->|新选片或改图| E[EXIF 与尺寸预筛]
    E --> F[AP 评分与视觉缓存]
    F -->|只评分| G[照片记录]
    F --> H[题材匹配与约束求解，按需调用 CLIP 或文字复核]
    H -->|不可行| I[保存失败计划与缺口，保留上一版]
    I -->|用户允许补缺或要求重试| B
    H -->|只选片| J[清单和理由]
    H -->|生成成品| K[整理展示顺序并补充描述]
    B -->|只改文案或顺序| L[核对上轮原图哈希]
    L --> K
    K --> M[生成或复用配文并校验引用]
    M --> N[复用拼图或渲染九宫格与等比拼贴]
    N --> O[保存成品与会话状态]
    J --> O
```

- [规划器](src/agent/planner.py) 优先匹配完整的常用指令。复杂请求复用团队的结构化选片 Schema，校验数量和约束。单独的“至少两张有人”表示符合人数条件的图片数，可和横图等配额重叠。模糊时间“左右”默认前后 30 分钟，精确到分钟。“今天”使用上海日历，匹配以相机当地时间为准。`weekend` 对应周六和周日。
- [相机信息](src/modules/metadata.py) 在 `assessments.json` 的 `metadata` 中记录 EXIF 原始拍摄时间、来源、厂商、型号、摄影师署名、镜头、焦距、光圈、ISO 和曝光秒数。保留可用的亚秒与时区，缺失项为 null。文件日期只用于上述明确补录的例外。真实城市定位和朋友身份需要额外信息。
- [控制层](src/agent/workflow.py) 由 LangGraph 条件边选择下一步，优先复用成功结果。长度为 9 时默认使用九宫格并在文字齐全时调用词项排序，其他张数按原比例自动分行。指定时间、分数顺序或局部换图时优先遵守相应要求。`换掉第二张` 按展示位置替换，若还需要时间顺序，可再说“按时间排序”。
- [任意张数配文](src/agent/writing.py) 将编号映射回照片 ID，检查单行、最多 40 字及引用范围。`source=writer` 代表采用了模型输出，`local` 表示离线或模型失败后使用本地短句。仅重写配文可复用上一轮拼图。模型输出的事实仍需人工核对。

### 结果和后续接入

每轮路径为 `outputs/agent/<会话名>/<时间戳>/`。`turn.json` 记录任务、执行节点耗时、缓存命中、实际展示顺序、文案来源和上轮目录。按执行分支生成 `plan.json`、`scope.json`、`assessments.json`、`selection.json`、`caption.json`、`compose.json` 与 `post/`。预筛后评分表可能只含本地信息，导出清单含补齐的入选图描述。`post/post.png` 为最终成品。

会话根目录的 `current.json` 保存最近成功的选片或成品，`failed.json` 保存执行受阻的计划，`pending.json` 保存待澄清的问题。普通失败不覆盖成功记录，预览不改变会话。用 `/new` 或 `--new` 开始新任务会重置当前上下文，时间戳目录继续保留。同一会话同时只执行一轮。

```python
from src.agent.workflow import run_agent

result = run_agent("选4张竖图，尽量多样", session="trip", offline=True)
if result["status"] == "ok":
    print(result["message"], result["ordered"])
else:
    print(result["status"], result["message"])
```

Python 入口也支持 `photos`、`preview`、`fresh` 和进度回调 `progress`。`clarify` 表示下一轮可以补充条件，`blocked` 表示执行受阻，`info` 表示查询已有结果。接入网页时由后端为不同用户分配独立的相册目录和会话名。

## 智能选片

先按下文配置模型和 API，将照片放入 photos/，运行 python -m src.assess photos --vision 生成 outputs/assessments.json。分组优化需要 SciPy ≥ 1.9。

### V2.3 中文选片

在 project 目录运行。第一条交互输入并选片，第二条仅解析，第三条执行可手动修改的预览任务。

```powershell
python -m src.select --interactive --assessments outputs/assessments.json --only
python -m src.select --query "选六张，人物、建筑、日系各两张，尽量多样" --parse-only
python -m src.select --request outputs/selection_v23_preview/request.json --mode vision --assessments outputs/assessments.json --only
```

也可以用 --query "选四张自然风光，不要有人" 替换 --interactive。中文输入默认 vision，使用 --mode fusion 可关闭图片复核。解析时只提交需求文本，复用 .env 的 OPENAI_TEXT_MODEL 或视觉模型，按服务、模型、提示、结构和原文缓存。分组数量、人物限制、文件名和配额需要能由现有选片引擎表达。解析有疑问时请补充完整需求并重新输入。

默认结果在 outputs/selection_v23，预览在 outputs/selection_v23_preview。request.json 保存任务，parse.json 保存原文与解析用量，后续筛选用量见 text_reviews.json。相同输出目录会复用文件名，可用 --out outputs/run2 另存。Python 可通过 src.modules.request_parser.parse_request(query) 获取任务字典和解析用量，再传给 select_photos 的 request 和 reasoning_mode="vision"。

### V2.2 分组风格评分与按需视觉复核

在项目根目录执行（使用已保存的第一部分相册）：

```powershell
python -m src.select --assessments outputs/assessments.json --request examples/japanese_v22_mixed.json --mode vision --out outputs/v22_mixed
```

分组的 semantic_role 默认 required，文字要求必须通过；显式指定 style 时，仅把该组的 text_requirement 用作软偏好，其他筛选和数量要求仍然强制。风格组满足数量不保证风格符合。japanese_v22.json 保留旧人物与建筑标签条件，mixed 版本额外要求主体明确。

fusion 模式用 70% 原匹配度与 30% 文字判断（通过 1，否定 0）融合，不确定时保留原匹配度。vision 模式先求一次自适应解，再复核风格组内初选或原匹配度前 2×配额中未通过文字确认的候选，初选优先，全任务最多 6 项，仅一轮。明确视觉判断取代文字，权重 45%，不确定退回文字方案。以上为实验参数。随机和审美基线不使用软分。

两种模式可产生文字 API 费用；vision 还会把未缓存的候选缩略图（长边最多 1280）和条件发送至 .env 配置的视觉服务。text_reviews.json 记录共享总用量、文字依据及 style_scores 中的初选、复核和融合分。只需文字时使用 fusion。Python 接口 reasoning_mode 同名。

[V2.1 文字复核与日系对照实验](SELECTION_V21.md) · 默认使用本地模式。

第一部分 `assess_photos()` 通过 AP V2.5 在 CPU 打分，可按需请求视觉 API。第二部分 [V2.0 本地选片](SELECTION_V2.md) 读取评分和可选属性，使用 Chinese-CLIP 和本地优化算法，无需再调用 GPT。

## 只用文字排一条朋友圈

从 `project` 目录运行 [src/moment.py](src/moment.py)。每次输入九个不同 ID 和对应描述，输出一条朋友圈。无需照片文件或照片路径。可用 UTF-8 的 TXT 或 TSV，每行写 ID、一个制表符和英文描述。也可直接传下文的选片 JSON 或九条带描述的评分记录。只有评分时需要补充 `text_by_id`。

已有 NumPy 和项目基础环境时，可以先用词项相似度离线运行。下文的 `input.json` 可直接作为例子。

```powershell
python -m src.moment input.json --encoder words --out outputs/moment.json
```

默认使用 OpenAI CLIP ViT-B/32。已有 PyTorch 和 torchvision 时安装官方 CLIP。首次运行会下载权重到 `.local/clip/`，后续可离线复用。CLIP 只编码文字，超出模型上下文的部分会截断。中文标签可优先选 `words`。

```powershell
python -m pip install "git+https://github.com/openai/CLIP.git"
python -m src.moment captions.txt --out outputs/moment.json
```

**排序和分组**　[album.py](src/modules/album.py) 穷举 9! 种顺序，同排、上下左右相邻、阅读顺序连续的相似度权重分别为 1、0.65、0.4。选定顺序后，比较连续分组与整组的相似度差异，每增加一次分界扣 0.04。每段至少两张，最多四段。输出的 `order` 是九个 ID 的发布顺序，`rows` 固定三行，`groups` 可以是 5+4、3+2+4 或整组。所有段落共用一条 `caption`。权重为初始经验值。

**配文**　从标签、英文词及相邻词组、中文连续双字中寻找两张照片共有的细节，优先选择出现次数少、场景有变化的词。用 `focus` 记录建议的线索，用 `evidence` 记录最终文案引用的 ID。两者可以不同。默认本地套用短句，缺少呼应时只写中心图。可通过 `term_labels` 提供译名，例如 `{"blue umbrella":"蓝伞"}`。此入口不设 40 字上限，原来的 `src.compose` 短句接口仍限 40 字。

**可选模型写作**　配置下文的 `.env` 后，加 `--write` 使用 [moment_writer.py](src/models/moment_writer.py)。本地候选未命中时才会向配置的 Responses API 发送编号、文字描述、标签、分组长度与建议的图号，可能产生费用。模型看到的文字可能包含个人信息。网络故障或响应异常会报错，候选均未通过位置检查时回退到本地短句。`source` 标记为 `draft`、`writer` 或 `local`。位置校验覆盖“图五”“第 5 张”等明确编号，内容是否符合实际仍需核对。

### Agent 接口

```python
from src.moment import make_moment
from src.modules.album import choose_draft

post = make_moment(state)  # 传 encoder=None 可改用词项相似度
state["moment"] = post
# 调整顺序后，只校验已有文案。返回 None 时需要重新配文。
checked = choose_draft(state["moment"]["order"], [post])
```

`state` 使用下文的选片格式。选片模块决定九个入选 ID，朋友圈模块保留全部 ID 并重新排序。可选的 `observations` 按 ID 提供同系列 `series`、呼应标签列表 `echo`、开头 `opening`、中心 `pivot` 或收尾 `closing`。可选的 `drafts` 按优先级排列。文案带图号时必须用 `positions` 将 ID 绑定到从 1 开始的位置。还可通过 `adjacent`、`first_row`、`last` 限定相邻的两个 ID、首行的三个 ID 或末图 ID。以下字段可合并到选片对象。

```json
{
  "observations": {"A": {"pivot": true}, "B": {"echo": ["黄伞"]}},
  "drafts": [
    {"caption": "图五的黄伞，图八里也有。", "evidence": ["A", "B"], "positions": {"A": 5, "B": 8}},
    {"caption": "又遇见一把黄伞。", "evidence": ["A", "B"]}
  ]
}
```

## 九宫格和短文案

从 `project` 目录运行。排版只需要 Pillow 和中文字体，已有评分结果时可离线使用。把九张选好的照片按展示顺序命名为 `01.jpg` 至 `09.jpg`，放在单独的 `photos/selected/` 目录。按下文说明安装好评分模型后，运行以下命令。

```powershell
python -m src.assess photos/selected --output outputs/selected.json
python -m src.compose outputs/selected.json --caption "越过月亮，还有一整片星海。"
```

直接传入 `src.assess` 的结果列表时，程序按列表顺序排列，图片相对路径从 `project` 解析。默认只评分时用 `--caption` 提供短句。已有逐图描述或标签时可以省略它，由本地规则找共同意象或摘取短句。配文模块不发送图片或调用外部模型。

| 文件 | 用途 |
| --- | --- |
| `outputs/post/collage.png` | 1080 × 1080 的无字九宫格，按从左到右、从上到下的顺序排列 |
| `outputs/post/post.png` | 九宫格下方附一小段文字，方便预览或整张分享 |
| `outputs/post/tiles/01.jpg` 至 `09.jpg` | 九张 1080 × 1080 单图，按编号上传，第五张在中央 |
| `outputs/post/caption.txt` | 可复制的 UTF-8 短文，最多 40 字（含标点） |

九宫格要求九个不同的照片 ID，数量不符时会提示重新选择。默认按 EXIF 校正方向后居中裁方，边缘主体可能被裁掉。用 `--fit contain` 可完整保留画面并补边。用 `--layout flow` 可按原比例自动分行，支持其他张数，只导出组图、成图和文字。用 `--font` 指定中文字体文件。重复导出会替换同名结果，换一组照片时可用 `--out outputs/另一组` 单独保存。

### 从选片模块交接

已有本地照片时也可以直接创建如下 `input.json`。把它放在 `project` 下，按实际文件名修改路径，运行 `python -m src.compose input.json`。这种对象格式以 JSON 所在目录为图片路径的起点，可跳过模型安装。示例用短 ID，实际联调沿用评分模块的 `image_id`。

```json
{
  "selected_images": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
  "aesthetic_results": [
    {"image_id": "A", "image_path": "photos/selected/01.jpg"},
    {"image_id": "B", "image_path": "photos/selected/02.jpg"},
    {"image_id": "C", "image_path": "photos/selected/03.jpg"},
    {"image_id": "D", "image_path": "photos/selected/04.jpg"},
    {"image_id": "E", "image_path": "photos/selected/05.jpg"},
    {"image_id": "F", "image_path": "photos/selected/06.jpg"},
    {"image_id": "G", "image_path": "photos/selected/07.jpg"},
    {"image_id": "H", "image_path": "photos/selected/08.jpg"},
    {"image_id": "I", "image_path": "photos/selected/09.jpg"}
  ],
  "text_by_id": {
    "A": ["长廊", "黄伞"], "B": ["水洼", "黄伞"], "C": ["门口", "黄伞"],
    "D": ["屋檐"], "E": ["行人"], "F": ["水滴"],
    "G": ["树影"], "H": ["路灯"], "I": ["窗台"]
  }
}
```

`selected_images` 决定宫格顺序。`aesthetic_results` 可以包含整本相册。`text_by_id` 可提供上游的标签列表或描述句，缺省时读取对应评分行的 `description`。也可在顶层提供 `draft`，如 `{"caption":"长廊、水洼、门口。三次遇见黄伞。","evidence":["A","B","C"]}`。程序校验引用 ID 和字数，内容与照片是否相符仍需核对。`--caption` 优先于 `draft` 和离线生成。

Python 调用方可从 `src.compose` 导入 `compose`，传入上述字典和输出目录。返回值包括 `layout`、`caption`、`evidence`。每张图的坐标按左上角横坐标、纵坐标、宽、高排列，单位为像素。

## 在这台电脑上运行

安装好依赖和权重后，打开 Anaconda PowerShell Prompt，进入仓库中的 `project` 目录，把一张测试图片保存为 `photos/sample.jpg`。后文命令都从 `project` 执行。

```powershell
conda activate AI4Img
python -m src.assess photos/sample.jpg --output outputs/sample.json
Get-Content -Raw -Encoding UTF8 outputs/sample.json
```

把自己的照片放入 `photos/`，也可以直接传路径。目录会递归扫描 JPG、JPEG、PNG、WebP、BMP、TIF 和 TIFF，按路径排序。中文或带空格的路径用引号包住。

```powershell
python -m src.assess photos
python -m src.assess "photos/照片 1.jpg" "photos/照片 2.jpg" --output outputs/pair.json
```

默认仅本地评分，结果写入 `outputs/assessments.json`。同名结果会被新一轮结果替换，`--output` 可指定本项目 `outputs/` 下的其他 JSON 文件。程序对每张成功的图片另存缓存。想看首次推理时间，请换一张内容不同的照片。

## 启用 GPT-6 Luna

1. 用文本编辑器打开本目录的 `.env`。新克隆的仓库可以先运行 `Copy-Item .env.example .env`，已有该文件时跳过。
2. 从所用服务商的 API 控制台创建 Key。用 OpenAI 官方服务时，在 [API Keys](https://platform.openai.com/api-keys) 选择项目并创建密钥，确认项目有可用额度和模型权限。把密钥直接填到第一行等号右侧。只填密钥本身，程序会加 `Bearer` 前缀。
3. 本项目只读这里的 `.env`。官方服务保留下方地址。第三方平台请填写对应的 **API 根地址和它签发的 Key**，核实平台支持 Responses API、图片输入、严格 JSON Schema 和该模型。只支持 Chat Completions 的网关需要单独适配。程序会在根地址后拼接 `/responses`。
4. 先拿一张图执行带 `--vision` 的命令，检查 `status`、`attributes`、`description`、`explanation` 和 `usage`，确认结果后再处理目录。

```dotenv
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_VISION_MODEL=gpt-6-luna
```

```powershell
python -m src.assess .local/sample.jpg --vision --output outputs/vision.json
Get-Content -Raw -Encoding UTF8 outputs/vision.json
python -m src.assess photos --vision --output outputs/album.json
```

**调用与费用**　只有显式启用视觉分析、配置好密钥且没有命中对应短评缓存时，才会向配置的服务商发图。每张图单独请求，按顺序处理。先校正方向，再等比例缩小至最长边 1280 像素，编码为 JPEG，省去原照片 EXIF、路径和本地分数。API 按用量计费。成功响应中的 `usage` 记录本次输入和输出 Token，图片计入输入。缓存命中时 `usage` 为 `null`。按标准未缓存单价粗估，费用为 `（输入 Token × 每百万输入价 + 输出 Token × 每百万输出价）÷ 1000000`。实际费率以服务商账单为准。[官方模型信息](https://developers.openai.com/api/docs/models/gpt-6-luna) · [计费](https://developers.openai.com/api/docs/pricing)

### API 请求格式

程序用 Python `requests` 发送 HTTPS POST。使用官方地址时，目标为 `https://api.openai.com/v1/responses`，请求头包含 `Authorization: Bearer <API_KEY>` 和 `Content-Type: application/json`。下面是便于理解的单字段示意，图片内容已经省略。正常使用只需要填 `.env`，实际完整字段与提示词见 [vlm_model.py](src/models/vlm_model.py)。

```json
{
  "model": "gpt-6-luna",
  "store": false,
  "input": [{
    "role": "user",
    "content": [
      {"type": "input_text", "text": "请用中文描述照片中可以直接看到的内容。"},
      {"type": "input_image", "image_url": "data:image/jpeg;base64,<图片编码>", "detail": "auto"}
    ]
  }],
  "text": {
    "format": {
      "type": "json_schema",
      "name": "photo_analysis",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"description": {"type": "string"}},
        "required": ["description"],
        "additionalProperties": false
      }
    }
  }
}
```

`input_text` 是操作要求，`input_image` 是图片。`text.format` 用 JSON Schema 约定字段、类型和必填项。程序从响应 `output` 中找 `message` 内的 `output_text`，解析 JSON 字符串并用 Pydantic 校验。缺失字段、空文本、额外打分、拒答或未完成响应都按视觉分析失败处理。[快速入门](https://developers.openai.com/api/docs/quickstart) · [图像输入](https://developers.openai.com/api/docs/guides/images-vision) · [结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs)

## 交给 Agent 的接口

```python
from src.modules.assessment import assess_photos

rows = assess_photos(["photos/001.jpg", "photos/002.jpg"], vision=True)
state = {"aesthetic_results": rows}
rankable = [r for r in rows if r["aesthetic_score"] is not None]
with_descriptions = [r for r in rows if r["status"] == "ok"]
```

`vision` 默认值为 `False`。调用方传入文件路径列表，CLI 负责把目录展开。函数直接返回 Python 字典列表，写出汇总 JSON 是 CLI 的工作。以下是完整结果的**格式示例**，文字和用量为示意值。

```json
[
  {
    "image_id": "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a",
    "image_path": ".local/sample.jpg",
    "width": 1546,
    "height": 1213,
    "aesthetic_score": 4.5851,
    "score_model": "aesthetic-predictor-v2-5",
    "vision_model": "gpt-6-luna",
    "attributes": {
      "composition": "centered",
      "color_style": "natural",
      "lighting": "daylight",
      "scene": "outdoors",
      "mood": "relaxed",
      "subject": "dog",
      "objects": ["dog", "grass"],
      "people_count": 0,
      "has_visible_face": false,
      "scene_types": ["animal", "nature"],
      "photography_style": ["realistic"],
      "shot_type": "medium_shot",
      "dominant_colors": ["green", "white"],
      "environment": "outdoor",
      "time_of_day": "daytime",
      "visual_elements": ["shadow"]
    },
    "description": "一只白色的狗在草地上。",
    "explanation": "白色毛发与绿色草地形成鲜明对比，主体突出，背景的枝叶略显杂乱。",
    "usage": {"input_tokens": 1100, "output_tokens": 150},
    "cache_hit": {"score": false, "vision": false},
    "status": "ok",
    "error": null
  }
]
```

| status | 可用内容 | 调用方处理方式 |
| --- | --- | --- |
| `ok` | 分数和视觉结果 | 可参与选片与内容分析 |
| `score_only` | 本地分数及主色 | 本次未请求视觉 API |
| `partial` | 本地分数、主色及 error | 补齐配置或解决 API 错误，再运行同一命令 |
| `error` | 路径、错误原因、空分数和状态 | 跳过该图，检查文件或权重 |

`image_id` 为原文件字节的 SHA-256。重命名后 ID 相同，重复照片仍各占一条记录。`width` 和 `height` 是校正方向后的尺寸。`explanation` 是独立看图得到的简评。当前只提供 AP 审美分，暂缺独立技术质量评分和置信度。CLI 在出现 `partial` 或 `error` 时仍写结果，并以退出码 1 提醒调用方检查。

本地按 128×128 采样图的 HSV 色域统计 `attributes.dominant_colors`，按面积降序保留占比至少 5% 的前三种主色。词表为 black、white、gray、brown、red、orange、yellow、green、cyan、blue、purple、pink。未开启视觉分析或请求失败时，`attributes` 也会包含主色；请用 `status == "ok"` 判断视觉分析是否成功。

启用 `--vision` 时，同一次请求返回原有六个英文标签及九个新增字段，合并本地主色后共 16 项属性。另用一至三句中文描述主体、背景和次要元素。场景和风格可多选，景别单选，词表见 [Attributes](src/models/vlm_model.py)。人数和真人面部无法判断时为 `null`，不等于 0 或 false。物体列表不保证穷尽画面；旧 JSON 缺少新字段时按未知处理。

`environment` 区分室内、室外、混合与未知。`time_of_day` 表示画面光照呈现的时段，不是实际拍摄时间；无法区分晨昏时用 twilight。`visual_elements` 可包含倒影、剪影、光斑等，空数组表示未见词表中的元素，["unknown"] 表示无法判断。

新提示词和 Schema 会使用新的视觉缓存。首次重跑旧照片会重新请求视觉 API；不影响本地审美与选片向量缓存。可先单张运行 `python -m src.assess photos/19.jpg --vision --output outputs/vision_v2_19.json`。

## 智能选片第一版

首次在 project 目录执行 `python scripts/download_chinese_clip.py`，下载并校验 OFA-Sys/chinese-clip-vit-base-patch16 到 `models/chinese-clip-vit-base-patch16/`。下载中断可重跑。选片时仅加载本地文件，优先使用 CUDA，否则使用 CPU。

`src/modules/selection.py` 接收 `assess_photos()` 的结果。贪心方法根据 `image_path` 读取原图，用 Chinese-CLIP 编码图片和中文主题。图像特征按 `image_id` 缓存在 `.local/cache/selection/chinese-clip-vit-base-patch16/`。默认权重为审美 0.5、主题匹配 0.3、相似度惩罚 0.2。已有评分结果时可直接读取 JSON，无需再请求视觉 API。

```python
from src.modules.assessment import assess_photos
from src.modules.selection import select_photos, random_baseline, aesthetic_top_k

rows = assess_photos(["photos/001.jpg", "photos/002.jpg"], vision=True)
result = select_photos(rows, query="校园秋日", count=2,
                       required_ids=[], excluded_terms=["person", "人脸"])
baseline = aesthetic_top_k(rows, count=2, excluded_terms=["person", "人脸"])
random_result = random_baseline(rows, count=2, excluded_terms=["person", "人脸"], seed=42)
```

排除词会在视觉分析的描述和属性标签中做不区分大小写的子串匹配；视觉分析缺失时排除词无法判断，该照片仍可凭审美分和 CLIP 参与选择。没有有效审美分或图片路径的记录会被跳过；硬约束无法满足或合格照片不足时抛出 `ValueError`。随机与 Top-K 基线使用相同的约束，不加载 CLIP。主题为空时贪心方法只平衡审美与多样性。

## 架构与运行原理

| 文件或目录 | 职责 |
| --- | --- |
| [src/assess.py](src/assess.py) | 解析命令、收集图片、写出 JSON |
| [src/compose.py](src/compose.py) | 接收评分列表或选片结果，按入选顺序关联照片路径与文字 |
| [src/modules/layout.py](src/modules/layout.py) | 校正方向、排版、导出整图和单图 |
| [src/modules/caption.py](src/modules/caption.py) | 按主题覆盖率、上下文变化和用户偏好归纳标签，生成短句并检查引用 |
| [tests/test_compose.py](tests/test_compose.py) 和 [tests/test_caption.py](tests/test_caption.py) | 离线验证宫格顺序、裁切与留边、换图后引用及文字接口 |
| [src/modules/assessment.py](src/modules/assessment.py) | 校正 EXIF 方向、转 RGB、计算 ID、合并两路结果、管理缓存 |
| [src/models/aesthetic_model.py](src/models/aesthetic_model.py) | 只加载本地模型，锁内串行 CPU 推理，进程内加载一次 |
| [src/models/vlm_model.py](src/models/vlm_model.py) | 缩图、请求 GPT、生成 Schema、解析并校验返回值 |
| [scripts/download_models.py](scripts/download_models.py) | 下载评分头和 SigLIP，支持断点续传、镜像切换和 SHA-256 校验 |
| [tests/test_assessment.py](tests/test_assessment.py) | 离线模拟 API 和评分器，检查缓存、错误处理和接口 |
| `models/`、`.local/` | 权重、本机补充依赖、样图及结果缓存 |
| `photos/`、`outputs/` | 自己的输入照片与生成的结果 |

**评分**　使用官方图像处理器把照片预处理到 384 × 384。SigLIP 视觉编码器提取特征，AP V2.5 将归一化特征送入回归头，保留四位小数。作者使用 1 至 10 的审美标度，程序保留回归值，适合在同批照片中比较排序。网页展示分档建议用自己的照片校准。[AP V2.5](https://github.com/discus0434/aesthetic-predictor-v2-5) · [SigLIP 权重](https://huggingface.co/google/siglip-so400m-patch14-384)

**缓存**　评分按模型和照片内容缓存，短评另外区分服务地址、模型、提示词、Schema 与图片编码版本。成功结果逐张原子写入 `.local/cache/`，失败的请求可以再次执行。更换提示词后只需重新生成短评。手动清理 `.local/cache/vision/` 下的对应缓存后，下次 `--vision` 会重新请求并产生费用。

## 组员首次安装

本机已完成此节。复现使用 Python 3.12，已经装好 PyTorch、torchvision、Pillow、NumPy、Pydantic、requests 等基础包的 `AI4Img` 环境可直接执行下面的命令。空环境先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装匹配的 torch 与 torchvision，再安装 `pillow numpy "pydantic>=1.10.17,<3" requests filelock packaging pyyaml tqdm psutil fsspec typing-extensions`。本机实测为 PyTorch 2.11.0、torchvision 0.26.0、Pydantic 1.10.26。

```powershell
conda activate AI4Img
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
python -m pip install --no-deps --target .local/packages -r requirements.txt
python -m pip install "scipy>=1.9"
python -m pip install --target .local/packages -r requirements-agent.txt
python scripts/download_models.py
python scripts/download_chinese_clip.py
New-Item -ItemType Directory -Force photos,outputs
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m unittest discover -s tests -v
```

`requirements.txt` 只列补充依赖，`src/__init__.py` 在本项目中加载 `.local/packages`。模型文件约 3.52 GB，脚本优先从 ModelScope 获取编码器，下载失败时切换至 Hugging Face，评分头来自作者 GitHub。中断后重跑下载命令即可。校验通过后纯评分可离线执行。Git 忽略 `.env`、权重、样图、照片、输出和本机依赖，仓库中提供空白 `.env.example`。

### 验证与排查

本机 i7-12700H、16 GB 内存，使用 [PyTorch 公开测试图](https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg) 进行真实 CPU 推理。原图重复两次均为 4.5851，内存中施加半径 16 像素的高斯模糊后为 3.4048。一次测试里包含导入、加载和首次评分约 15.8 秒，后续未走结果缓存的推理约 2.1 至 2.5 秒。这里记录单次运行情况，模型效果需在项目照片上另行评估。GPT 侧使用模拟响应测试，真实计费请求需填写 Key 后运行。

| 现象 | 处理 |
| --- | --- |
| 找不到模块 | 确认已激活 AI4Img，位于 project 目录，使用 `python -m src.assess` 启动 |
| 找不到权重或下载中断 | 重跑 `python scripts/download_models.py` |
| `partial` 提示缺少 Key | 检查项目根目录 `.env` 的第一行以及扩展名 |
| HTTP 400 / 404 | 确认服务支持图片、严格结构化输出、模型名正确且地址只含一段 `/v1` |
| HTTP 401 / 403 | 核对服务商、密钥和项目的模型权限 |
| HTTP 429 | 检查额度和速率限制，再执行原命令 |
| 只看到缓存没有本次 Token | 检查 `cache_hit.vision`，命中时无需再次调用 API |
