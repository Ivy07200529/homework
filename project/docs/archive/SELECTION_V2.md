# PhotoCurator V2.0 本地选片

在 project 目录使用第一部分的 Python 环境，先按 README 配置 AP 和 Chinese-CLIP。分组和上下限需要 SciPy ≥1.9（本机已有 1.13.1；缺失时用 `python -m pip install "scipy>=1.9"`）。选片不会调用 GPT，且不读取额外语义复核缓存。原图和模型留在本机。

## 运行

```powershell
# 从照片目录开始：自动调用第一部分本地评分，默认自然风光选 4 张
python -m src.select --photos photos

# 直接复用上次 20 张消融实验的评分，参考 14.jpg
python -m src.select --assessments outputs/ablation_20/album.json --request docs/examples/reference.json --out outputs/reference

# 以下两条需要先提供完整的第一部分视觉分析 JSON
python -m src.select --assessments outputs/album_v2.json --request docs/examples/groups.json --out outputs/groups
python -m src.select --assessments outputs/album_v2.json --request docs/examples/quotas.json --out outputs/quotas
```

两种输入二选一。已有视觉分析时使用 --assessments；--photos 不自动读取历史视觉标签。图像路径相对运行目录，逐个按原文件 SHA-256 核对，重复文件只保留首条。改变原图后应重新评分。--only 仅运行自适应方法。默认每次覆盖 outputs/selection_v2 下同名结果，可用 --out 分开保存。

- comparison.jpg：对比图，中文文件名以短 ID 显示。
- summary.csv：各方法选片顺序、平均审美、主题分、平均两两余弦、耗时、待确认项和缺口。运行时间包括共享特征首次加载，不能直接作为各算法独立耗时。
- details.csv：组别、路径、分项分、最终分、入选依据和完整 ID。
- results.json：按 random、top_k、fixed_g、adaptive 索引。selected_photos 保留第一部分原记录，api_usage 仅计第二部分。无解时返回 infeasible，CLI 退出码 1；请求格式错误或运行错误为 2。未知条件见 pending_reviews，不会自行放宽或上传原图。

## Python 与 Agent 接口

```python
from src.modules.assessment import assess_photos
from src.modules.selection import select_photos

rows = assess_photos(["photos/14.jpg", "photos/17.jpg", "photos/18.jpg"], vision=False)
request = {"theme":"自然风光", "count":2, "selection_strategy":"balanced"}
result = select_photos(assessments=rows, request=request, reasoning_mode="local")
print(result["selected_ids"], result["unmet_constraints"])
```

传入 request 即为 V2；旧 query/count 入口保留 V1。任务由调用方提供，V2.0 不解析自然语言。参见 [现行字段定义](../../src/modules/selection_request.py) 和 [示例目录](../examples/)。

- count 是正整数；theme 是软主题，不能保证每张符合。negative_themes 以原始主题余弦减去最高负主题余弦。soft_preferences 为属性名到单个标签的映射；preferred_keywords 为描述关键词列表。两者都参与提示文本拼接，有现成证据时匹配项为 80% 归一化语义分 + 20% 已知属性和关键词命中率。无关键词和属性偏好时不额外混分。
- hard_constraints 支持 required_ids、excluded_ids、allowed_ids（完整 ID 或唯一文件名）、orientation（horizontal/vertical/square）、min_width、min_height、people_count、min_people、max_people、has_visible_face。只能使用不同图片。指定同一栋楼需用确认过的 allowed_ids；参考图只能表达相似。
- include/exclude 用属性名映射到标签数组。同一字段内任选一项，字段间同时满足。例：`{"include":{"scene_types":["nature"]},"exclude":{"scene_types":["urban","architecture"]}}`。判断以标签为准，不能保证模型标注正确。缺失字段和 unknown 待确认，objects 未提及目标不能证明其不存在。属性词表见 README。
- groups 每组提供 theme、count、filters，可加 description；组数量总和必须等于 count，一图只能分给一组。意识流示例用抽象、梦幻或超现实标签近似，不能保证主观判断；人物示例指至少一人入镜。可用人工确认的 allowed_ids 替代标签。
- quotas 对最终集合独立计数，可重叠，使用 name、filters、minimum、maximum。下限仅计确认符合的照片，上限也计入未排除的照片。filters 使用上述筛选字段，不含 required_ids、excluded_ids。信息不足时可补充标注后重跑。

## 策略与对照

默认 balanced 采用 G 权重 (0.35,0.50,-0.15)。另有 quality_first、relevance_first、diversity_first、similarity_first、ignore_similarity、aesthetic_only。similarity_preference 可指定 diverse、similar、ignore、reference；reference 需 reference_id，参考图不自动必选。aesthetic_only 始终仅看审美。

审美在合格候选池归一化，匹配分按组归一化。单组无配额时先选必选照片，再逐张贪心：负系数用最大相似度，正系数用平均相似度，参考模式用参考图余弦。多组或配额使用 SciPy MILP，以照片和组的二元指派变量保证约束，组图相似项按所选照片两两平均计算；30 秒限时内若仅返回可行解，则校验后采用，不保证最优。

四种方法共享硬约束。分组随机基线最大化固定种子随机分，并非均匀抽取所有可行组合。固定 G 和自适应在默认均衡任务中应一致；可使用 reference 示例观察策略差异。对比模式统一计算诊断指标，随机与审美排序不使用 CLIP 分决定入选。mean_topic 是实际提示语的原始相似度（有负向提示时为差值），不能代替人工评价。
