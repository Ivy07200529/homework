"""Evidence-backed preferences. Soft goals never remove an eligible photo."""

import re
from typing import Literal

from pydantic.v1 import BaseModel, StrictStr, conint, validator


class Preference(BaseModel, extra="forbid"):
    term: StrictStr
    priority: Literal["should", "nice_to_have", "avoid"]
    count: conint(strict=True, ge=1, le=1000) = 1

    @validator("term")
    def check_term(cls, value):
        if not value.strip() or len(value) > 64:
            raise ValueError("偏好需为简短题材")
        return value.strip()


# Known labels augment the free-text description, which can describe arbitrary subjects.
ALIASES = {
    "小鹿": "deer",
    "鹿": "deer",
    "猫": "cat",
    "狗": "dog",
    "咖啡": "coffee",
    "抹茶": "matcha",
    "电车": "tram",
    "合照": "group_photo",
    "自拍": "selfie",
    "背影": "back_view",
    "夜景": "night",
    "白天": "daytime",
    "晚上": "night",
    "吉他": "guitar",
    "鼓": "drum",
    "倒影": "reflection",
    "剪影": "silhouette",
    "截图": "screenshot",
    "电影感": "cinematic",
    "极简": "minimalist",
    "夜樱": "樱花",
    "食物": "food",
    "美食": "food",
    "人像": "portrait",
    "建筑": "architecture",
    "街景": "street",
    "动物": "animal",
    "风景": "landscape",
    "樱花": "cherry_blossom",
}


def matches(row, term):
    from typing import get_args

    from src.modules.selection_request import Category, category_match

    a = row.get("attributes") or {}
    desc = row.get("description") or ""
    tags = [s for v in a.values() for s in (v if isinstance(v, list) else [v]) if isinstance(s, str)]
    screenshot = bool(
        re.search(
            r"截图|截屏|聊天界面|screenshot|chat_interface|chat_message",
            desc + " " + " ".join(tags),
            re.I,
        )
    )
    for word in re.split(r"或者|或|/", term):
        word = word.strip()
        if not word:
            continue
        if word in ("截图", "截屏") and screenshot:
            return True
        if word in ("合影", "合照", "团体照"):
            count = a.get("people_count")
            if (
                not screenshot
                and (count is None or count >= 2)
                and not re.search(r"(没有|未见|并非|不是)(合照|合影)", desc)
                and (
                    re.search("合影|合照|团体照", desc)
                    or re.search("group[ _](photo|portrait|selfie)", a.get("subject", ""))
                )
            ):
                return True
            continue
        if (
            word in ("猫", "狗", "小鹿", "鹿")
            and (
                screenshot
                or re.search(r"贴纸|像素风|卡通|图案|玩偶|雕塑|手办|插画|公仔|挂件|玩具", desc)
            )
            and "animal" not in (a.get("scene_types") or [])
        ):
            continue
        if word == "倒影":
            if re.search(r"倒影|倒映|映出|水中映|水面映|镜中|镜面中", desc) or (
                "reflection" in (a.get("visual_elements") or [])
                and re.search("湖面|水面|河面|水中|镜子", desc)
            ):
                return True
            continue
        if word in ("夜樱", "夜晚樱花", "晚上樱花", "白天樱花"):
            if category_match(row, "樱花") and a.get("time_of_day") == (
                "daytime" if "白天" in word else "night"
            ):
                return True
            continue
        if word in get_args(Category):
            if category_match(row, word):
                return True
            continue
        alias = ALIASES.get(word, word).casefold()
        if any(
            re.search(r"(?:^|[ _])" + re.escape(alias) + r"(?:$|[ _])", tag.casefold()) for tag in tags
        ):
            return True
        if word in desc and not re.search(r"(没有|无|未见|并非|不含)" + re.escape(word), desc):
            return True
    return False


def goals(task, rows, pool):
    result = []
    for pref in task.preferences:
        ids = {i for i in pool if matches(rows[i], pref.term)}
        weight = {"should": 0.60, "nice_to_have": 0.24, "avoid": -0.60}[pref.priority]
        result.append((ids, min(pref.count, task.count), weight))
    return result


def audit(task, goals, chosen):
    report = []
    for pref, (ids, _, weight) in zip(task.preferences, goals):
        hits = len(ids & chosen)
        met = hits == 0 if weight < 0 else hits >= pref.count
        report.append(
            {
                **pref.dict(),
                "candidates": len(ids),
                "hits": hits,
                "met": met,
                "explanation": ("已避开已知匹配" if weight < 0 else "已覆盖")
                if met
                else ("其他约束或综合得分优先" if ids else "没有可确认的合格候选"),
            }
        )
    return report
