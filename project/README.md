# PhotoCurator · 照片评分、视觉理解、智能选片与九宫格配文

这个目录提供照片分析、智能选片、朋友圈策划和图文导出四个入口。`assess_photos()` 用 **Aesthetic Predictor V2.5** 在本地 CPU 打分，按需调用 **GPT-6 Luna** 提取视觉属性、描述和中文简评。智能选片模块结合 Chinese-CLIP、分组约束与可选的 GPT 复核生成选片结果。`make_moment()` 根据九张入选照片的文字描述决定顺序和配文。`compose()` 按指定顺序导出九宫格、九张单图和一段短文。网页和 LangGraph 编排待接入。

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

本机已经配好 `AI4Img`、项目依赖、权重和一张公开测试图。打开 Anaconda PowerShell Prompt，进入本目录。后文命令都从 `project` 执行。

```powershell
conda activate AI4Img
Set-Location -LiteralPath 'D:\dzp\now\BME1322_AI(BME)\proj\homework\project'
python -m src.assess .local/sample.jpg --output outputs/sample.json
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
python scripts/download_models.py
New-Item -ItemType Directory -Force photos,outputs
Copy-Item .env.example .env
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
