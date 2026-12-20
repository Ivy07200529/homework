# V2.1 文字复核

在 project 下运行。默认 local；显式指定 text 且条件含 text_requirement 才会按需请求 GPT。配置沿用 .env 的 OPENAI_BASE_URL、OPENAI_API_KEY，OPENAI_TEXT_MODEL 可选，默认复用 OPENAI_VISION_MODEL。服务须支持 Responses 和严格 JSON Schema。运行会向配置的服务发送条件及已有 attributes、description、explanation，按量计费。原图仅供本地校验、CLIP 和绘图。

使用同一批 20 张原图和冻结的第一部分结果，分别比较原始 CLIP 前五、前五加文字确认、取消前五限制改用文字确认：

```powershell
python -m src.select --assessments outputs/groups_japanese_20/album.json --request outputs/groups_japanese_20/request.json --out outputs/jp_local
python -m src.select --assessments outputs/groups_japanese_20/album.json --request docs/examples/japanese_text_top5.json --mode text --out outputs/jp_text5
python -m src.select --assessments outputs/groups_japanese_20/album.json --request docs/examples/japanese_text.json --mode text --out outputs/jp_text_all
```

前五名单固定于本次实验，换相册需更新。全量与前五共享缓存，首次分别最多 5 和 19 条有视觉资料的照片；08.jpg 缺失视觉分析，保留未知。只看第三条即可直接开展全量复核。可加 --only 只运行自适应方法。不要重跑第一部分。比较前先固定人工风格标注；公共候选集对照用于观察过滤效果，全量对照同时改变了候选范围。

Python：select_photos(assessments=rows, request=task, reasoning_mode="text")。在 hard_constraints、groups[].filters 或 quotas[].filters 中加 text_requirement 字符串。与同层其他条件取交集，不能覆盖禁选、人数、白名单等。当地规则已判不符或字段未知时不请求该条件；若要专门检验旧标签漏检，应移除相应的标签门槛。local 遇到文字条件按未知处理，不读取语义缓存。没有文字条件时 text 也不请求 API。没有视觉资料时不会凭主色判断。不确定项不能通过强制条件，对数量上限按可能符合计入。资格确定后复用 V2.0 的评分和求解器。

results.json 中各方法的 text_reviews 给出判断、理由和来源；api_usage 是整次任务共享的文字判断用量，勿将四种方法相加。seconds 只计该方法运行，文字请求单列 text_seconds。未提供的 token 记为 null。成功结果含 unknown 按模型、服务、规则、照片、证据与提示版本单独缓存。每批至多 20 个照片条件组合，不自动重试。API 或格式错误中止，不回退；可行候选不足输出 infeasible。
