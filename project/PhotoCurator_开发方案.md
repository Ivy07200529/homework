# PhotoCurator 开发方案：最后一条回答

来源：[ChatGPT 分享对话](https://chatgpt.com/share/6b17bb6d-4ee4-83ec-ae27-20c0dc31dd01)

> 以下保留原回答的文字与顺序；图片组件替换为随文件夹提供的图片。

---

# 一、首先确定技术路线：三个业务模块 + 一个 Agent 控制层

你们目前的三人分工是合理的，但在工程架构上，我建议稍微调整一下：

不要把 Agent 本身当作第四个独立业务模块，而是把它设计成一个**贯穿三个模块的控制层**。

这样三个人可以分别负责三个业务模块，同时约定统一的数据接口，最后由 Agent 将它们连接起来。

<box border radius="lg" padding={3} gap={3}>
  <title size="lg">PhotoCurator 系统架构</title>
  <box background="rgba(59,130,246,0.08)" padding={3} radius="md" align=center gap={1}>
    <icon name="user-round" size="xl"/>
    **用户输入**
    <text color="secondary" size="xs">照片集合 + 目标数量 + 内容偏好 + 审美风格</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box border radius="md" padding={3} gap={2}>
    **Agent Controller / 工作流控制器**
    <text color="secondary" size="xs">解析需求、分配任务、维护状态、检查结果、处理反馈</text>
    <divider color="subtle"/>
    <box background="rgba(59,130,246,0.07)" padding={2} radius="md">
      **Module 1 — Aesthetic Assessment**

      专用审美模型 + VLM
      <text color="secondary" size="xs">审美评分、技术质量、属性标签、评价解释</text>
    </box>
    <icon name="arrow-down" color="secondary"/>
    <box background="rgba(59,130,246,0.07)" padding={2} radius="md">
      **Module 2 — Intelligent Photo Selection**

      特征融合 + 集合优化 + 用户约束
      <text color="secondary" size="xs">指定数量、指定题材、审美质量和多样性</text>
    </box>
    <icon name="arrow-down" color="secondary"/>
    <box background="rgba(59,130,246,0.07)" padding={2} radius="md">
      **Module 3 — Caption Generation**

      VLM + LLM
      <text color="secondary" size="xs">组图理解、主题提炼、标题、正文和 Hashtags</text>
    </box>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box background="rgba(34,197,94,0.08)" padding={3} radius="md" align=center gap={1}>
    <icon name="instagram" size="xl"/>
    **发布就绪的社交媒体内容**
    <text color="secondary" size="xs">精选照片 + 配文 + 标签 + 用户确认</text>
  </box>
  <row align=center justify="center" gap={2}>
    <icon name="repeat" color="secondary"/>
    <text color="secondary" size="xs">用户反馈 → Agent 修改任务 → 重新调用对应工具</text>
  </row>
</box>

这里我建议使用一种比较成熟的开发范式：

**模块化 Pipeline + Agent Orchestration（智能体工作流编排）。**

两者的区别：

- Pipeline：规定每个模块具体怎么计算。
- Agent：决定什么时候调用哪个模块、使用什么参数，以及出现问题后如何调整。

这比让 LLM 自由决定所有操作更容易调试、复现和评估。

---

# 二、Module 1：照片审美评价系统

<badge color="success">成员 A 负责</badge>

这个模块是整个系统的数据入口，也是后续选片的基础。

我建议采用：

**专用审美模型负责数值评价，VLM 负责语义理解与文字解释，传统计算机视觉负责辅助指标。**

三者不要混在一起。

## 2.1 输入与输出设计

输入：

- 一张原始照片。
- 图片的文件路径、尺寸和基本元数据。

输出：

```python
{
    "image_id": "IMG_001",
    "aesthetic_score": 7.8,
    "technical_score": 8.6,

    "attributes": {
        "composition": "rule_of_thirds",
        "color_style": "warm",
        "lighting": "soft_natural_light",
        "scene": "portrait",
        "mood": "peaceful",
        "subject": "person"
    },

    "explanation": (
        "主体突出，光线柔和，色调统一，"
        "但背景存在一定干扰。"
    ),

    "confidence": 0.82
}
```

这里的分数仅为接口示例。

特别注意：`confidence` 不应该直接让 VLM 自行编造。可以先不提供这个字段，或者使用专门定义的模型不确定性指标。

## 2.2 专用模型选型

我建议你们先比较三个候选，而不是一开始就训练自己的模型。

<box gap={3}>
  <row align=start gap={3}>
    ![原回答中的配图 1](PhotoCurator_开发方案_图片/image_01.jpg)
    <box flex="1" gap={1}>
      **NIMA — Neural Image Assessment**

      <badge color="success">推荐作为审美评分 Baseline</badge>
      - 输出 1–10 分的评分概率分布。
      - 可以计算期望评分。
      - 能保留人类评价者之间的审美分歧。

      Google 官方介绍：<Link ref="turn559639search2" title="NIMA"/>
    </box>
  </row>
  <divider color="subtle"/>
  <row align=start gap={3}>
    ![原回答中的配图 2](PhotoCurator_开发方案_图片/image_02.jpg)
    <box flex="1" gap={1}>
      **MUSIQ — Multi-scale Image Quality Transformer**

      <badge color="info">推荐作为主要候选</badge>
      - 能处理不同分辨率和宽高比的图片。
      - 通过多尺度特征分析视觉质量。
      - 有基于 AVA 数据集训练的 checkpoint。

      ICCV 2021：<Link ref="turn559639search60" title="MUSIQ 论文"/>。<Cite refs={["turn559639search0","turn559639search12"]}/>
    </box>
  </row>
  <divider color="subtle"/>
  <row align=start gap={3}>
    ![原回答中的配图 3](PhotoCurator_开发方案_图片/image_03.jpg)
    <box flex="1" gap={1}>
      **LAION Aesthetic Predictor**

      <badge color="success">最容易快速部署</badge>
      - CLIP 图像特征。
      - 在 CLIP embedding 上训练线性审美预测器。
      - 适合快速得到一个可运行的审美评分系统。

      <Link ref="turn559639search11" title="GitHub 实现"/>。<Cite refs={["turn559639search3","turn559639search11"]}/>
    </box>
  </row>
</box>

### 我的实际选型建议

你们是课程项目，不需要为了模型先进性花费大量时间。

我建议：

- 主模型：MUSIQ（使用 AVA checkpoint）。
- Baseline：LAION Aesthetic Predictor。
- 如果 MUSIQ 环境配置不顺利，就先用 LAION Predictor 完成完整流程。

为什么不直接用普通 IQA 模型？

因为你们关心的是摄影审美，而不只是图片有没有失真。MUSIQ 有不同数据集的 checkpoint，包括 AVA；需要注意选择 AVA 版本，而不是直接把所有技术质量模型的分数都当成审美分数。<Cite refs={["turn559639search12","turn559639search61"]}/>

## 2.3 评价标签如何产生？

这里我建议使用 VLM，而不是为每个标签单独训练分类器。

可以使用 Qwen3-VL 或其他能够接受图片输入的视觉语言模型。

<row align=start gap={3}>
  ![原回答中的配图 4](PhotoCurator_开发方案_图片/image_04.jpg)
  <box flex="1" gap={1}>
    **Qwen3-VL**

    可以对图片进行场景理解、视觉属性分析和自然语言解释。官方提供开源模型及推理代码。<Cite refs={["turn559639search6","turn559639search9"]}/>

    <Link ref="turn559639search9" title="Qwen3-VL GitHub"/>
  </box>
</row>

我建议给 VLM 的任务不是「给这张照片打分」，而是：

1. 识别照片主体和场景。
2. 分析构图和光线。
3. 描述颜色和整体氛围。
4. 找出照片的优点与不足。
5. 输出结构化标签和简短解释。

例如：

<box border radius="lg" padding={3} gap={2}>
  <row align=center gap={3}>
    ![原回答中的配图 5](PhotoCurator_开发方案_图片/image_05.jpg)
    <box flex="1" gap={1}>
      **IMG_001.jpg**
      <title size="2xl" color="success">7.8 / 10</title>
      <text color="secondary" size="xs">专用模型示意评分</text>
    </box>
  </row>
  **VLM 结构化分析**

  - 主体：街道中的行人
  - 构图：引导线构图
  - 色彩：暖色与冷色对比
  - 光线：夜景环境光
  - 情绪：孤独、电影感
  - 优点：光影层次丰富，视觉主体明确
  - 不足：画面边缘存在少量干扰元素
</box>

### 这里有一个非常重要的技术原则

**专用模型输出的评分才是评分依据，VLM 的解释只是辅助信息。**

不能让 VLM 看见 7.8 分以后，反过来编造一段理由证明 7.8 分合理。

更合理的做法是：

- MUSIQ 输出评分。
- VLM 独立分析图片。
- 最后将两者结果合并。
- 如果评价出现明显矛盾，标记为需要人工复核。

## 2.4 开发范式：批处理，而不是逐张调用 Agent

假设用户上传 100 张图片。

不应该让 Agent 对每张照片进行一次完整的自主推理，这样会增加成本和运行时间。

建议：

```python
def assess_collection(image_paths):

    results = []

    for image_path in image_paths:

        aesthetic = aesthetic_model.predict(
            image_path
        )

        visual_tags = vlm_analyze(
            image_path
        )

        result = merge_results(
            aesthetic,
            visual_tags
        )

        results.append(result)

    return results
```

实际实现时，可以让专用模型批量推理，VLM 分批或并发调用，并缓存每张图片的结果。

**最终 Module 1 的交付物：一个结构化 JSON 数据库，保存所有图片的评分、标签和解释。**

这份数据会成为 Module 2 的直接输入。

---

# 三、Module 2：基于用户意图的智能选片系统

<badge color="success">成员 B 负责</badge>

我认为这是你们整个项目最有研究价值的部分。

Module 1 解决的是「单张照片怎么样」，Module 2 解决的是：

**在用户提出具体需求时，怎样从一组照片中选出最适合发布的组合？**

两者并不是简单的排序关系。

## 3.1 用户输入设计

用户可以输入自然语言：

> 从我今天拍摄的照片中选择 9 张，尽量包含人物、街景和建筑，整体偏日系、清新风格，不要出现太多相似的照片。

Agent 首先将它解析成结构化任务：

```json
{
  "target_count": 9,
  "required_subjects": [
    "person",
    "street",
    "architecture"
  ],
  "preferred_style": [
    "Japanese",
    "fresh",
    "minimal"
  ],
  "diversity": "high",
  "quality_priority": "high"
}
```

这里推荐由 LLM 完成自然语言到 JSON 的转换，并使用 Pydantic 做 Schema 校验。

如果用户没有指定数量，才采用默认数量。

## 3.2 不要只按审美分数选 Top-K

举个例子：

假设用户拍了 50 张照片，其中：

| 照片类型 | 数量 | 平均审美评分 |
|---|---:|---:|
| 日落 | 15 | 9.0 |
| 人像 | 10 | 8.3 |
| 建筑 | 15 | 7.9 |
| 街景 | 10 | 7.5 |

如果直接取 Top-9，可能 9 张全部都是日落。

但用户希望得到的是一组内容丰富的社交媒体照片。

所以需要把 Module 1 的信息融合起来。

我建议构建以下三个指标：

| 指标 | 含义 | 数据来源 |
|---|---|---|
| Quality | 单张照片审美质量 | MUSIQ / NIMA |
| Relevance | 与用户需求的匹配程度 | CLIP / VLM |
| Diversity | 与已选照片的差异性 | CLIP embedding |

### 质量评分

\[
Q_i = \frac{A_i}{10}
\]

### 用户偏好匹配

使用 CLIP 的图文相似度，或者 VLM 对图片与用户需求进行匹配。

\[
R_i = \operatorname{sim}(z_i,z_{\text{query}})
\]

这里的 \(z_i\) 是图片向量，\(z_{\text{query}}\) 是用户需求文本向量。

### 多样性

\[
D_i = 1-\max_{j\in S}\operatorname{sim}(z_i,z_j)
\]

也就是候选照片与已选照片越不相似，其多样性奖励越高。

最终可以设计一个贪心选片算法：

\[
Score(i|S)=
\alpha Q_i+
\beta R_i+
\gamma D_i
\]

每次选择当前得分最高的照片，直到达到用户指定数量。

这就是一个非常适合你们课程项目的、可以解释和验证的算法。

注意：相似度计算最好先对 embedding 进行归一化，且 CLIP 的语义多样性不能完全代表摄影风格多样性。你们可以在后续实验中比较是否加入颜色特征。

## 3.3 必须保留硬约束和软约束的区别

这点很重要。

**硬约束：必须满足。**

- 最终选出 9 张。
- 用户明确要求至少包含 2 张人像。
- 不允许同一张照片重复出现。

**软约束：尽可能满足。**

- 整体偏日系。
- 色彩尽量统一。
- 不要过于单调。
- 尽量选审美评分高的照片。

Agent 将硬约束转为筛选规则，将软约束转为优化权重。

这比简单地把用户的所有要求都变成一个 Prompt 要可靠得多。

## 3.4 选片模块的输出

```python
{
    "selected_images": [
        "IMG_003.jpg",
        "IMG_008.jpg",
        "IMG_012.jpg"
    ],
    "selection_reasons": {
        "IMG_003.jpg": "审美质量较高，符合日系风格",
        "IMG_008.jpg": "提供不同的主体与场景",
        "IMG_012.jpg": "补充建筑题材"
    },
    "selection_summary": {
        "requested_count": 9,
        "selected_count": 9,
        "diversity_score": 0.78
    }
}
```

以上为接口示例。

**Module 2 的交付物：精选图片 ID、选片依据、用户需求满足情况。**

---



# 四、Module 3：基于精选图片的社交媒体配文生成

<badge color="success">成员 C 或与 Agent 集成负责人协作</badge>

这个模块看上去最简单，但实际上有一个很有意思的多模态问题：

**如何让模型生成的文案真正反映这一组照片，而不是根据某一张照片随意发挥？**

我建议采用 VLM + LLM 的组合。

## 4.1 输入应该是什么？

不要只把 9 张照片直接交给 LLM。

应当把前两个模块的结构化结果一起传入：

```python
caption_input = {
    "selected_images": [...],
    "image_descriptions": [...],
    "aesthetic_attributes": [...],
    "group_summary": {
        "main_subjects": [
            "street",
            "architecture",
            "portrait"
        ],
        "color_style": "warm and muted",
        "mood": "nostalgic",
        "visual_theme": "urban exploration"
    },
    "user_preference": {
        "platform": "Instagram",
        "tone": "literary",
        "language": "Chinese"
    }
}
```

其中 `group_summary` 可以由 Agent 调用 VLM 对精选图片进行二次综合分析。

## 4.2 推荐的生成流程

<box border radius="lg" padding={3} gap={2}>
  <box background="rgba(59,130,246,0.08)" padding={3} radius="md" align=center>
    **9 张精选图片 + 图片分析结果**
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box background="rgba(59,130,246,0.08)" padding={3} radius="md" align=center>
    **VLM：组图主题理解**

    <text color="secondary" size="xs">提取共同主题、情绪、场景和视觉风格</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box background="rgba(59,130,246,0.08)" padding={3} radius="md" align=center>
    **LLM：配文生成**

    <text color="secondary" size="xs">标题、正文、Hashtags、多种文风</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box background="rgba(59,130,246,0.08)" padding={3} radius="md" align=center>
    **内容质量检查**

    <text color="secondary" size="xs">事实一致性、主题相关性、用户偏好检查</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box background="rgba(34,197,94,0.08)" padding={3} radius="md" align=center>
    **最终社交媒体配文**
  </box>
</box>

## 4.3 配文应该生成什么？

我建议一次输出三个部分：

1. 标题：简短、有吸引力。
2. 正文：描述这一组照片的共同主题与情绪。
3. Hashtags：与实际照片内容相关的标签。

例如：

<box border radius="lg" padding={3} gap={2}>
  <row align=center justify="between">
    **Instagram Caption Preview**
    <badge color="success">示意生成结果</badge>
  </row>
  ![原回答中的配图 6](PhotoCurator_开发方案_图片/image_06.jpg)
  **在城市的缝隙里，收集一些温柔的瞬间。**

  从街道、建筑，到偶然经过的人群。比起寻找目的地，更喜欢记录那些不经意出现的光影。

  #StreetPhotography #Kyoto #UrbanPhotography #FilmAesthetic #TravelDiary
  <divider color="subtle"/>
  <row align=center justify="between">
    <text color="secondary" size="xs">标题、正文与标签均可单独编辑</text>
    <icon name="copy" color="secondary"/>
  </row>
</box>

注意：不能让模型擅自推断照片拍摄地点、人物身份、时间和事件。没有 EXIF 或用户提供的信息，就不应该编造。

## 4.4 配文生成的评估

我建议把它单独评估，不要只依赖最终选片的人工评分。

可以设置三个维度：

| 维度 | 评价内容 |
|---|---|
| Relevance | 文案是否与照片内容一致 |
| Coherence | 是否反映整组照片的共同主题 |
| Naturalness | 是否自然、符合用户期望的文风 |

还可以设置事实错误率：

\[
ErrorRate =
\frac{\text{存在无依据事实的文案数}}
{\text{文案总数}}
\]

这是一个很值得保留的安全性指标。

---

# 五、Agent 控制层：怎样真正把三个模块串联起来？

现在是整个系统最重要的工程设计部分。

我建议使用 **LangGraph 或自定义状态机**，而不是只用普通的 LangChain Prompt Chain。

为什么？

因为你们需要：

- 保存每张图片的评价结果。
- 让选片模块读取前面的结果。
- 让文案模块读取精选图片及其解释。
- 用户修改需求后，仅重新执行必要步骤。
- 检查任务结果，必要时重新调用工具。

这些都非常适合状态图（State Graph）。

## 5.1 定义 Agent State

首先定义一个全局状态。

```python
class PhotoCuratorState(TypedDict):

    # 用户原始输入
    image_paths: list
    user_request: str

    # 用户需求解析
    user_preferences: dict

    # Module 1
    aesthetic_results: list

    # Module 2
    selected_images: list
    selection_reasons: dict

    # Module 3
    group_summary: dict
    generated_caption: dict

    # 系统控制
    current_step: str
    validation_errors: list
    revision_history: list
```

这个 State 就是整个 Agent 的共享记忆。

不是让 LLM 自己记住之前说过什么，而是把实际结果保存在结构化对象中。

## 5.2 将三个模块封装为 Tools

建议采用下面的工具接口：

| Tool | 输入 | 输出 |
|---|---|---|
| `assess_photos` | 图片路径 | 全部照片的评分和标签 |
| `parse_user_request` | 用户自然语言 | 结构化偏好 |
| `select_photos` | 评分、标签、偏好 | 精选图片 |
| `summarize_collection` | 精选图片及分析结果 | 组图主题 |
| `generate_caption` | 组图主题、偏好 | 配文 |
| `validate_result` | 完整输出 | 检查报告 |
| `revise_result` | 用户反馈、现有状态 | 修正结果 |

## 5.3 工作流设计

<box border radius="lg" padding={3} gap={2}>
  <title size="lg">PhotoCurator Agent State Graph</title>
  <box background="rgba(59,130,246,0.08)" radius="md" padding={2} align=center>
    **START：上传照片、输入要求**
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box border radius="md" padding={2} align=center>
    **Parse Request**
    <text color="secondary" size="xs">解析用户偏好和目标数量</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box border radius="md" padding={2} align=center>
    **Assess Photos**
    <text color="secondary" size="xs">专用模型 + VLM</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box border radius="md" padding={2} align=center>
    **Select Photos**
    <text color="secondary" size="xs">联合质量、匹配度与多样性优化</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box border radius="md" padding={2} align=center>
    **Generate Caption**
    <text color="secondary" size="xs">组图分析 + 文案生成</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box border radius="md" padding={2} align=center>
    **Validate Output**
    <text color="secondary" size="xs">数量、内容、事实与格式检查</text>
  </box>
  <icon name="arrow-down" color="secondary"/>
  <box background="rgba(34,197,94,0.08)" radius="md" padding={3} align=center>
    **END：展示完整内容，等待用户确认**
  </box>
  <divider color="subtle"/>
  **用户反馈分支**
  <box background="rgba(245,158,11,0.08)" radius="md" padding={2} gap={1}>
    - 「再选几张人像」→ 重新执行 Module 2
    - 「文案更文艺一些」→ 重新执行 Module 3
    - 「换一批照片重新分析」→ 重新执行 Module 1–3
  </box>
</box>

## 5.4 怎样证明它是 Agent，而不是 Pipeline？

这点老师很可能会问。

你们要区分两种执行模式：

**第一种：正常自动流程**

用户上传照片后，系统按照固定顺序完成三个模块。

这是 Pipeline。

**第二种：带有反馈的自主任务执行**

例如：

用户说：

「我觉得选出来的照片人物太少了，而且配文不够自然。」

Agent 应该：

1. 读取原有 State。
2. 判断问题涉及选片与配文，而不是审美评价。
3. 修改人物照片的选择约束。
4. 保留原有审美评分和标签。
5. 重新运行选片。
6. 根据新选片重新生成配文。
7. 检查最终结果。

这才真正体现了 Agent 的状态保持和反馈修正。

我建议你们采用 **固定工作流 + 条件分支 + 用户反馈循环**，不需要让 LLM 完全自由地规划所有工具调用。

这样更容易保证任务成功率，也更方便向老师展示。

---

# 六、真人体验评价：怎样把你们的想法做成严谨实验？

你们提出通过真人调查比较模型选片、基线方法和随机方法，我非常赞同。

而且这可能比单纯比较几个模型的预测分数更符合项目真正的目标。

毕竟你们最终想解决的问题不是：

「模型能不能预测 AVA 的评分？」

而是：

**「使用这个助手后，用户是否更容易得到自己满意的社交媒体照片组合？」**

这两件事并不相同。

## 6.1 实验设计

我建议采用被试内设计（Within-subject Design）。

同一组原始照片，由三种不同的方法分别选择 9 张：

<box border radius="lg" padding={3} gap={3}>
  **实验条件 A：随机选片**
  <badge>Baseline 1</badge>
  从全部照片中随机选出 9 张。

  <divider color="subtle"/>
  **实验条件 B：Top-9**
  <badge>Baseline 2</badge>
  使用专用审美模型，直接选择分数最高的 9 张。

  <divider color="subtle"/>
  **实验条件 C：PhotoCurator**
  <badge color="success">Proposed</badge>
  使用审美评分、用户偏好、语义多样性等信息进行联合选片。
</box>

注意：三种方法必须使用相同的原始照片、相同的目标数量和相同的用户要求。

而且建议将三种结果匿名化，随机排列展示顺序，避免参与者知道哪一组是 AI 的 Proposed 方案。

## 6.2 人工评分问卷

我建议使用 5 分 Likert Scale。

{@body const criteria = [{name:"整体审美吸引力",desc:"这组照片整体上是否好看？"},{name:"内容丰富度",desc:"照片是否涵盖了足够多样的内容？"},{name:"视觉协调性",desc:"照片之间的色彩、风格和氛围是否协调？"},{name:"社交媒体发布意愿",desc:"你是否愿意将这组照片作为一组内容发布？"},{name:"用户需求满足度",desc:"这组照片是否符合给定的拍摄主题与风格要求？"}]}
{@body const [ratings,setRatings] = DIL.useState({})}
<box border radius="lg" padding={3} gap={3}>
  **问卷原型：对一组照片进行评价**
  <text color="secondary" size="xs">以下是实际调查问卷的交互原型，暂以示例选片为对象。</text>
  ![原回答中的配图 7](PhotoCurator_开发方案_图片/image_07.jpg)
  {#each criteria as c,i}
    <box gap={1}>
      **{i+1}. {c.name}**
      <text color="secondary" size="xs">{c.desc}</text>
      <radio-group direction="row" value={ratings[i] || ""} onChange={v=>setRatings(old=>({...old,[i]:v}))}>
        <radio value="1">1</radio>
        <radio value="2">2</radio>
        <radio value="3">3</radio>
        <radio value="4">4</radio>
        <radio value="5">5</radio>
      </radio-group>
    </box>
  {/each}
  <button block disabled={Object.keys(ratings).length!==5} onClick={()=>GenUI.copy(criteria.map((c,i)=>c.name+": "+ratings[i]).join("\n"))}>复制这份示例评分</button>
</box>

实际问卷中，每位参与者都需要对三种方法的结果评分。

我建议额外询问：

- 你更愿意发布哪一组？
- 是否有明显重复的照片？
- 是否有不符合主题的照片？
- 你认为哪一组最符合你的个人审美？

## 6.3 需要多少参与者？

对于课程项目，我建议：

- 20–30 名参与者作为一个初步可行的目标。
- 准备 10–15 组不同主题的原始照片。
- 每组照片尽量包含 20–50 张原始图片。
- 每名参与者对同一组原始照片的三种选片结果进行比较。

尽量让参与者包含不同摄影经验的人，而不是全部由摄影爱好者组成。

这里还有一个实验设计细节：如果所有参与者评价所有照片组，问卷会比较长。可以把照片组分配给不同参与者，但每个照片组必须有足够数量的评价者。

## 6.4 统计分析：怎样证明存在显著差异？

你们可以根据评分数据进行：

**第一步：描述性统计**

计算三种方法在每个维度上的：

- Mean。
- Standard Deviation。
- Median。
- Interquartile Range。

**第二步：检验总体差异**

如果同一参与者对三种方法进行评分，且评分属于有序等级数据，可以优先考虑 Friedman 检验。

\[
H_0:\quad
A_{\mathrm{random}}
=
A_{\mathrm{top9}}
=
A_{\mathrm{proposed}}
\]

如果总体检验显著，再进行两两 Wilcoxon signed-rank 检验，并采用 Holm 校正多重比较。

如果你们有合理依据将评分视为近似连续数据，也可以考虑重复测量 ANOVA，但需要检查相应假设。

**第三步：报告效应大小**

不要只报告 p 值。

例如：

| 方法 | 平均整体评分 |
|---|---:|
| 随机 | 2.8 |
| Top-9 | 3.7 |
| Proposed | 4.2 |

<text color="secondary" size="xs">仅为假设数据，不能作为实际实验结果。</text>

如果 Proposed 显著优于随机选片，但与 Top-9 没有显著差异，就不能宣称联合优化已经优于 Top-9。

反过来，如果 Top-9 审美分数很高，但 Proposed 在多样性和发布意愿上显著更好，这反而是一个非常有价值的实验发现。

**一个容易被忽视的问题：** 同一个参与者评价多组照片、同一组照片又被多名参与者评价，数据存在重复测量和分层结构。不要把每一张评分都当作相互独立的样本。可以先计算每位参与者在每种方法下的平均评分，或者在样本允许时使用混合效应模型。

---



# 七、三个人的实际开发分工与接口约定

你们目前的三人分工可以保留，我建议进一步明确每个人的代码交付物。

<box border radius="lg" padding={3} gap={3}>
  <row align=start gap={3}>
    <box background="rgba(59,130,246,0.12)" radius="md" size="44px" align=center justify=center>
      <icon name="scan-eye" size="xl"/>
    </box>
    <box flex="1" gap={1}>
      **成员 A：审美评价与视觉理解**

      负责 Module 1。

      - NIMA / MUSIQ / LAION Predictor 部署与比较。
      - VLM 图片分析 Prompt。
      - 结构化标签生成。
      - 审美评价结果验证。
      - 输出统一 JSON。
      <text color="secondary" size="xs">主要交付：`aesthetic.py`、`vision_analysis.py`</text>
    </box>
  </row>
  <divider color="subtle"/>
  <row align=start gap={3}>
    <box background="rgba(59,130,246,0.12)" radius="md" size="44px" align=center justify=center>
      <icon name="images" size="xl"/>
    </box>
    <box flex="1" gap={1}>
      **成员 B：智能选片算法**

      负责 Module 2。

      - 用户需求结构化解析接口。
      - CLIP 特征提取。
      - Top-K、随机、联合优化 Baseline。
      - 数量和题材约束。
      - 选片实验与人工评价数据分析。
      <text color="secondary" size="xs">主要交付：`selection.py`、`ranking.py`、`evaluation.py`</text>
    </box>
  </row>
  <divider color="subtle"/>
  <row align=start gap={3}>
    <box background="rgba(59,130,246,0.12)" radius="md" size="44px" align=center justify=center>
      <icon name="bot" size="xl"/>
    </box>
    <box flex="1" gap={1}>
      **成员 C：文案生成与 Agent 系统集成**

      负责 Module 3 和控制层。

      - VLM 组图理解。
      - Caption Prompt 设计。
      - LangGraph / 状态机。
      - 工具注册和状态保存。
      - 用户反馈循环。
      - 前端与完整系统集成。
      <text color="secondary" size="xs">主要交付：`caption.py`、`agent.py`、`app.py`</text>
    </box>
  </row>
</box>

不过有一点：虽然三个人分别负责三个模块，**Agent 的接口、State 定义和最终集成不能全部拖到最后由成员 C 单独完成。**

建议三个人第一天就共同确定接口。

## 统一代码结构

```text
PhotoCurator/
│
├── README.md
├── proposal.md
├── report.md
├── data.md
├── ai-usage.md
│
├── src/
│   ├── models/
│   │   ├── aesthetic_model.py
│   │   └── vlm_model.py
│   │
│   ├── modules/
│   │   ├── assessment.py
│   │   ├── selection.py
│   │   └── caption.py
│   │
│   ├── agent/
│   │   ├── state.py
│   │   ├── tools.py
│   │   └── workflow.py
│   │
│   ├── evaluation/
│   │   ├── baselines.py
│   │   ├── statistics.py
│   │   └── survey_analysis.py
│   │
│   └── app.py
│
├── data/
│   └── sample_photos/
│
└── results/
    ├── results.csv
    └── figures/
```

建议采用 Git 分支开发，每个人在自己的模块分支上工作，通过统一的 JSON Schema 和函数接口集成。

另外，图片本身不应该直接全部塞进 Agent State。State 中保存图片路径、ID 和分析结果即可；图片文件由各模块按需读取。

---

# 八、开发时间规划：现在最重要的是控制工作量

你们的任务书规定：

- 12 月 9 日：计划书。
- 12 月 23 日：书面报告。
- 12 月 27 日：演示视频。
- 12 月 28 日：课堂展示。

因此，我建议将项目拆成四个阶段。

<list connector="solid" marker="number" gap={3}>
  <list-item>
    **阶段一：12 月 8–9 日，确定架构**

    - 确定三个模块的输入输出。
    - 选择审美评分模型。
    - 确定用户需求 JSON Schema。
    - 完成架构图和一页计划书。

    <badge color="success">里程碑：Proposal 提交</badge>
  </list-item>
  <list-item>
    **阶段二：12 月 10–14 日，三个模块独立跑通**

    - A：批量照片评分与标签分析。
    - B：Top-9、随机、联合选片。
    - C：Caption 生成与 Agent State。
    - 三个人使用统一测试图片进行接口测试。

    <badge color="info">里程碑：三个独立模块可运行</badge>
  </list-item>
  <list-item>
    **阶段三：12 月 15–19 日，系统集成和实验**

    - Agent 工作流打通。
    - 实现用户反馈修正。
    - 完成三种选片方法。
    - 设计并开展真人体验调查。
    - 进行统计分析。

    <badge color="info">里程碑：完整系统 + 初步实验结果</badge>
  </list-item>
  <list-item>
    **阶段四：12 月 20–27 日，完善与提交**

    - 失败案例分析。
    - 完成结果图表。
    - 撰写报告和贡献声明。
    - 完成真实运行演示录像。
    - 检查复现说明和代码。

    <badge color="success">里程碑：报告、视频和代码提交</badge>
  </list-item>
</list>

我特别建议：不要等三个模块都开发完才集成。12 月 10 日就应该让三个人共同跑通一个最简端到端版本，即使当时所有模型都是占位函数。

---

# 九、最终的风险控制

你们的项目有三个比较明显的风险。

| 风险 | 可能表现 | 应对措施 |
|---|---|---|
| 审美模型与人类偏好不一致 | 高分照片不一定是用户喜欢的 | 使用人工评价，允许用户反馈 |
| 选片算法过度追求多样性 | 入选照片虽然丰富，但平均质量下降 | 设置最低质量要求，比较不同权重 |
| VLM 文案出现幻觉 | 编造地点、事件和人物信息 | 只使用有依据的图像描述与元数据，增加事实检查 |

另外还有一个产品范围问题：

你们目前的三个模块实际上完成的是**从照片到发布就绪内容的生成**，还没有真正完成 Instagram 发布。

我建议课程项目不要在三周内强行接入真实账号发布 API。把用户确认、文案编辑和图片导出做好即可。真正的自动发布可以作为后续拓展。

---

# 十、我建议你们最终采用的实验目标

为了避免项目做到最后才发现无法证明效果，我建议现在就确定以下目标。

<box border radius="lg" padding={3} gap={3}>
  <title size="lg">PhotoCurator 成功标准</title>
  <box gap={1}>
    **1. 审美评价模块**
    <text color="secondary" size="xs">在人工标注的测试图片上，与人工评分进行比较。</text>
    - SRCC ≥ 0.50（初始目标）
  </box>
  <divider color="subtle"/>
  <box gap={1}>
    **2. 智能选片模块**
    <text color="secondary" size="xs">Proposed 与随机、Top-9 进行盲评。</text>
    - 人工整体满意度高于随机基线。
    - 多样性优于 Top-9。
    - 整体发布意愿高于 Top-9，作为主要改进目标。
  </box>
  <divider color="subtle"/>
  <box gap={1}>
    **3. 配文生成模块**
    <text color="secondary" size="xs">对内容相关性、自然度和事实一致性进行人工评价。</text>
    - 无依据事实错误率尽可能接近 0。
    - 主要内容与精选照片保持一致。
  </box>
  <divider color="subtle"/>
  <box gap={1}>
    **4. Agent 模块**
    <text color="secondary" size="xs">通过预先设计的反馈任务进行功能测试。</text>
    - 支持三类以上用户修改指令。
    - 能够保留中间结果。
    - 能够仅重新执行受影响的模块。
  </box>
</box>

这些是预设目标，不是实验结果。特别是审美相关性阈值，应该结合你们实际标注样本调整。任务书也明确指出，评价重点是问题真实性、闭环完整性和证据与结论一致，而不是单纯追求某个指标特别高。<FileCite ref_id="turn1file0" line_range_start={8} line_range_end={14}/>

# 十一、我认为还值得做的一项设计：个性化审美偏好

最后，我想额外提出一个不一定需要实现，但值得考虑的研究方向。

目前你们的系统默认认为：

> 一张照片的审美质量是客观且固定的。

但摄影实际上存在很强的主观性。

例如，同一张照片：

- 有人喜欢高饱和、明亮的旅行摄影。
- 有人喜欢低饱和、冷色调的电影感。
- 有人偏爱人物，有人更喜欢建筑和街景。

因此可以考虑将用户偏好作为选片阶段的一个独立变量：

\[
Score_i =
\alpha A_i+
\beta R_i+
\gamma D_i
\]

其中：

- \(A_i\)：模型的通用审美质量。
- \(R_i\)：与用户个人偏好的匹配度。
- \(D_i\)：与已经选中照片的差异性。

用户第一次使用时可以直接指定风格；之后还可以通过反馈逐步建立偏好记录。

这样就不会把「通用审美评分」错误地当作「用户一定喜欢的程度」。

我认为这是你们未来可以发展的一个方向，但不建议现在增加个性化模型训练的工作量。

---

## 最终建议

我会把你们项目的技术定位总结为：

| 层次 | 技术范式 | 核心任务 |
|---|---|---|
| 感知层 | 专用视觉模型 + VLM | 理解与评价照片 |
| 决策层 | 多目标优化算法 | 根据用户意图选片 |
| 生成层 | VLM + LLM | 生成组图文案 |
| 控制层 | Agent + State Graph | 调度、记忆、检查、反馈修正 |
| 评价层 | 人类实验 + 统计检验 | 验证整个系统是否真正有用 |

**最值得坚持的设计原则：模型负责理解，算法负责选择，大模型负责组织，Agent 负责闭环。**

你们的项目不需要训练一个全新的大型多模态模型。把现有模型合理组合，并针对真实社交媒体选片问题设计一个可验证的决策算法，就已经是一个完整且有技术含量的 AI 项目了。

我建议现在最先做的事情是：三个人共同确定 Module 1 的 JSON 输出格式、Module 2 的输入格式，以及全局 Agent State。这三个接口确定之后，就可以并行开发，不会在最后集成时发现三个模块的数据无法衔接。