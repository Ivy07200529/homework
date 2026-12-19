"""Validated local selection tasks and three-state eligibility checks."""
import re
from typing import Literal

from src.modules.preferences import Preference

from pydantic.v1 import (
    BaseModel,
    Field,
    StrictBool,
    StrictStr,
    conint,
    root_validator,
    validator,
)

Positive = conint(strict=True, gt=0)
Natural = conint(strict=True, ge=0)
TAGS = {"composition", "color_style", "lighting", "scene", "mood", "subject",
        "objects", "scene_types", "photography_style", "shot_type", "environment",
        "time_of_day", "visual_elements", "dominant_colors"}
WEIGHTS = {
    "balanced": (.35, .50, -.15), "quality_first": (.65, .25, -.10),
    "relevance_first": (.20, .70, -.10), "diversity_first": (.25, .45, -.30),
    "similarity_first": (.25, .45, .30), "ignore_similarity": (.40, .60, 0.),
    "aesthetic_only": (1., 0., 0.),
}


class Schema(BaseModel, extra="forbid"):
    @validator("*")
    def nonempty(cls, value):
        if isinstance(value, list) and any(isinstance(x, str) and not x.strip() for x in value):
            raise ValueError("列表中不能有空标签或空 ID")
        return value


Category = Literal["樱花", "食物", "饮品", "人物", "建筑", "动物", "街景", "风景", "不限"]


class Filters(Schema):
    category: Category | None = None
    text_requirement: StrictStr | None = None

    @validator("text_requirement")
    def check_requirement(cls, value):
        if value is not None and not value.strip():
            raise ValueError("文字条件不能为空")
        return value.strip() if value else None

    orientation: Literal["horizontal", "vertical", "square"] | None = None
    min_width: Positive | None = None
    min_height: Positive | None = None
    people_count: Natural | None = None
    min_people: Natural | None = None
    max_people: Natural | None = None
    has_visible_face: StrictBool | None = None
    include: dict[str, list[StrictStr]] = Field(default_factory=dict)
    exclude: dict[str, list[StrictStr]] = Field(default_factory=dict)
    allowed_ids: list[StrictStr] | None = None

    @root_validator(skip_on_failure=True)
    def people_range(cls, v):
        lo = v["min_people"] or 0
        hi = v["max_people"] if v["max_people"] is not None else float("inf")
        n = v["people_count"]
        if lo > hi or (n is not None and not lo <= n <= hi):
            raise ValueError("人数条件冲突")
        return v

    @validator("include", "exclude")
    def check_tags(cls, v):
        for field, tags in v.items():
            if field not in TAGS or not tags or any(not t.strip() or t == "unknown" for t in tags):
                raise ValueError(f"无效属性或标签: {field}")
        return v


class Hard(Filters):
    required_ids: list[StrictStr] = Field(default_factory=list)
    excluded_ids: list[StrictStr] = Field(default_factory=list)
    allow_duplicates: Literal[False] = False


class Group(Schema):
    semantic_role: Literal["required", "style"] = "required"
    theme: StrictStr
    description: StrictStr = ""
    count: Positive
    filters: Filters

    @root_validator(skip_on_failure=True)
    def require_style_prompt(cls, values):
        if values["semantic_role"] == "style" and not values["filters"].text_requirement:
            raise ValueError("风格组需要 text_requirement 描述风格")
        return values

    @validator("theme")
    def named(cls, v):
        if not v.strip():
            raise ValueError("分组必须有主题")
        return v.strip()

    @validator("filters")
    def evidence(cls, v):
        if v == Filters():
            raise ValueError("分组需提供资格条件或 allowed_ids，不能仅凭相似度保证类别")
        return v


class Quota(Schema):
    name: StrictStr
    filters: Filters
    minimum: Natural = 0
    maximum: Natural | None = None

    @root_validator(skip_on_failure=True)
    def bounds(cls, v):
        if v["filters"] == Filters():
            raise ValueError("配额必须提供判定条件")
        if v["maximum"] is not None and v["minimum"] > v["maximum"]:
            raise ValueError("配额下限超过上限")
        return v


class Request(Schema):
    count: Positive
    preferences: list[Preference] = Field(default_factory=list)
    avoid_bursts: StrictBool = False
    search_only: StrictBool = False
    theme: StrictStr = ""
    groups: list[Group] = Field(default_factory=list)
    quotas: list[Quota] = Field(default_factory=list)
    hard_constraints: Hard = Field(default_factory=Hard)
    soft_preferences: dict[str, StrictStr] = Field(default_factory=dict)
    preferred_keywords: list[StrictStr] = Field(default_factory=list)
    negative_themes: list[StrictStr] = Field(default_factory=list)
    selection_strategy: StrictStr = "balanced"
    similarity_preference: Literal["diverse", "similar", "ignore", "reference"] | None = None
    reference_id: StrictStr | None = None
    seed: Natural = 42

    @root_validator(skip_on_failure=True)
    def validate_request(cls, v):
        groups = v["groups"]
        if groups and sum(g.count for g in groups) != v["count"]:
            raise ValueError("分组数量之和必须等于 count")
        for names in ([g.theme for g in groups], [q.name for q in v["quotas"]]):
            if len(names) != len(set(names)):
                raise ValueError("组名或配额名称重复")
        if v["selection_strategy"] not in WEIGHTS:
            raise ValueError("未知选片策略")
        if v["similarity_preference"] == "reference" and not v["reference_id"]:
            raise ValueError("参考图模式需要 reference_id")
        if v["reference_id"] and v["similarity_preference"] != "reference":
            raise ValueError("reference_id 仅用于 reference 模式")
        if set(v["soft_preferences"]) - TAGS:
            raise ValueError("未知软偏好属性")
        return v

    def weights(self):
        if self.search_only:
            return 0.,1.,0.
        a, b, c = WEIGHTS[self.selection_strategy]
        mode = self.similarity_preference
        if mode and self.selection_strategy != "aesthetic_only":
            c = {"ignore": 0., "diverse": -abs(c or .15),
                 "reference": abs(c or .15), "similar": abs(c or .15)}[mode]
        return a,b,c


def category_match(row, category):
    """Use existing facts for concrete subjects. Unknown labels are not affirmative evidence."""
    if category == "不限":
        return True
    attrs = row.get("attributes") or {}
    if category == "人物":
        people = attrs.get("people_count")
        return people > 0 if type(people) is int else None
    scenes = set(attrs.get("scene_types") or [])
    if not scenes and not row.get("description") and not attrs.get("objects"):
        return None
    subject = (attrs.get("subject") or "").lower().replace(" ", "_")
    objects = {s.lower().replace(" ", "_") for s in attrs.get("objects") or []}
    description = row.get("description") or ""
    if category == "樱花":
        return ("樱花" in description or "cherry_blossom" in subject or
                any("cherry_blossom" in obj or "sakura" in obj for obj in objects))
    if category in ("食物", "饮品"):
        beverage = bool({s.removesuffix("s") for s in re.split("[ _-]+",subject)} & {
            "coffee", "drink", "cocktail", "beverage", "juice", "latte", "tea", "milkshake", "beer", "wine"})
        if not beverage and "food" in scenes:
            beverage = bool(re.search(r"[一二两三四五\d]杯.{0,10}(饮品|饮料|鸡尾酒|咖啡|果汁|奶茶|啤酒)",description[:40]))
        beverage = beverage or bool(re.search("饮品|饮料|鸡尾酒|奶茶|果汁|啤酒",subject))
        if category=="饮品":
            return beverage
        if beverage or "food" not in scenes:
            return False
        # A restaurant setting can have a food scene tag even for group portraits.
        if ("portrait" in scenes and subject) or re.search(r"(?:^|_)(?:friends?|people|group|persons?|patrons?|customers?|street|stall|interior|restaurant|bar|menu|receipt)(?:_|$)",subject):
            return bool(re.search(r"(?:^|_)(?:meal|cake|dish|dessert|bread|steak|noodles?|pizza|sushi|burger|sandwich|dumplings?)(?:_|$)",subject))
        return True
    return bool(scenes.intersection({"建筑":{"architecture"}, "动物":{"animal"},
                                     "街景":{"street"}, "风景":{"nature","landscape"}}[category]))


def eligibility(row, filters):
    """All fields must pass. Within a tag field any listed value matches."""
    attrs = row.get("attributes") or {}
    failed, unknown = [], []
    if filters.category:
        match = category_match(row, filters.category)
        if match is None:
            unknown.append(filters.category)
        elif not match:
            failed.append(filters.category)
    if filters.allowed_ids is not None and row["image_id"] not in filters.allowed_ids:
        failed.append("allowed_ids")
    for key in ("width", "height"):
        target = getattr(filters, "min_" + key)
        if target and not row.get(key):
            unknown.append(key)
        elif target and row[key] < target:
            failed.append(key)
    if filters.orientation:
        w, h = row.get("width"), row.get("height")
        if not w or not h:
            unknown.append("orientation")
        elif filters.orientation != ("square" if w == h else "horizontal" if w > h else "vertical"):
            failed.append("orientation")
    for key in ("people_count", "has_visible_face"):
        want = getattr(filters, key)
        if want is not None:
            if attrs.get(key) in (None, "unknown"):
                unknown.append(key)
            elif attrs[key] != want:
                failed.append(key)
    if filters.min_people is not None or filters.max_people is not None:
        n = attrs.get("people_count")
        if type(n) is not int:
            unknown.append("people_count")
        elif n < (filters.min_people or 0) or (filters.max_people is not None and n > filters.max_people):
            failed.append("people_count")
    for include, rules in [(True, filters.include), (False, filters.exclude)]:
        for key, tags in rules.items():
            raw = attrs.get(key)
            actual = {raw} if isinstance(raw, str) else set(raw or [])
            actual.discard("unknown")
            if key == "visual_elements" and raw == []:
                if include:
                    failed.append(key)
            elif not actual:
                unknown.append(key)
            elif actual.intersection(tags):
                if not include:
                    failed.append(key)
            elif key == "objects":
                # Non-exhaustive object lists cannot establish absence.
                unknown.append(key)
            elif include:
                failed.append(key)
    if failed:
        return "fail", failed
    return ("unknown", unknown) if unknown else ("pass", [])
