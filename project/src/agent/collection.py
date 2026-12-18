"""Calendar boundaries and explicit subject coverage for a photo collection."""

import calendar
import re
from datetime import date


def calendar_scope(query, today):
    """An explicitly included wrong file date is a union, not a six-month interval."""
    month = MONTH.search(query)
    if not month or len(MONTH.findall(query)) != 1 or re.search(r"\d+月\s*(?:到|至|[-~—])", query):
        return {}
    year = (
        int(month[1]) if month[1] else today.year - {None: 0, "今年": 0, "去年": 1, "前年": 2}[month[2]]
    )
    m = int(month[3])
    scope = {"start": date(year, m, 1), "end": date(year, m, calendar.monthrange(year, m)[1])}
    if re.search(r"时间|日期|误标|误记|错标|标错|写错|显示|上传|补录|导入", query) and re.search(
        r"也是|也算|也要|也选|一起算|也属于|都算|也包括|也纳入|算上|一起选|也在|也请|同一次|也算上",
        query,
    ):
        dates = EXTRA_DAY.findall(MONTH.sub("", query))
        if dates:
            scope["extra_dates"] = sorted(
                {date(int(y or today.year), int(mm), int(dd)) for y, mm, dd in dates}
            )
    return scope


MONTH = re.compile(
    r"(?:(\d{4})年|(今年|去年|前年))?(?<!\d)(1[0-2]|0?[1-9])月(?!\s*(?:\d|初|中|底|末|上旬|下旬))"
)
EXTRA_DAY = re.compile(r"(?<!\d)(?:(\d{4})[年./-])?(\d{1,2})[月./-](\d{1,2})(?!\d)[日号]?")

# Labels are evidence categories, independent of the total number of desired photos.
SUBJECTS = {
    "樱花": r"樱花|赏樱",
    "食物": r"美食|食物|吃的|餐食|吃喝",
    "饮品": r"喝的|饮品|饮料|吃喝",
    "人物": r"带人(?:物)?|有人(?:物)?|人物|人像",
    "建筑": r"建筑",
    "动物": r"动物",
    "街景": r"街景",
    "风景": r"风景|自然风光",
}


def collection_request(query, count, today):
    """Parse unnumbered subject lists. Leave complex instructions to the full planner."""
    if re.search(
        r"不要|排除|不含|不能|不想|避免|只要|或者|还是|至少|最多|每类|各[一二三四\d]|横图|竖图|相机|拍摄时间|按时间|排序|不露脸|保留|换掉|不需要|不要配文",
        query,
    ):
        return None
    if len(re.findall(r"[0-9一二两三四五六七八九十]+张", query)) != 1:
        return None
    # Consume only uncomplicated coverage requests. Unknown locations, names and
    # further constraints must reach the general planner rather than disappear.
    body, *instructions = re.split(r"生成|写一段|配一段|配上|文案要|配文要", query, maxsplit=1)
    caption = instructions[0] if instructions else ""
    scope = calendar_scope(body, today)
    if (MONTH.search(body) and not scope) or (EXTRA_DAY.search(body) and not scope.get("extra_dates")):
        return None
    positions = {
        name: match.start() for name, pattern in SUBJECTS.items() if (match := re.search(pattern, body))
    }
    names = sorted(positions, key=positions.get)
    if len(names) < 2 or len(names) > count:
        return None
    rest = re.sub("|".join(SUBJECTS.values()), "", body)
    rest = EXTRA_DAY.sub("", MONTH.sub("", rest))
    rest = re.sub(r"[0-9一二两三四五六七八九十]+张|[\s，。！？、,.!：:；;]", "", rest)
    rest = re.sub(
        r"帮我|请|代表|这次|那次|同一次|旅行|旅程|出游|旅游|游玩|行程|旅拍|这趟|那趟|照片|图片|图|"
        r"上传|有些|一些|时间|日期|信息|错误|写成|写错|标错|显示|补录|导入|这些|它们|属于|算上|"
        r"要求|除了|以外|还要|还有|最好看|审美最高|评分最高|分数最高|尽量多样|挑选|挑|选出|选择|"
        r"包含|包括|涵盖|兼顾|希望|从|各|我|选|去|看|中|有|的|为|了|都|是|也|和|与|及|里|上|拍|外|在|把|还",
        "",
        rest,
    )
    if rest or (
        instructions
        and (not re.search("配文|文案|短句", query) or re.search("选|拼图|排版|九宫格|照片", caption))
    ):
        return None
    if re.search(r"错误|补录|写成|标错|显示", body) and not scope.get("extra_dates"):
        return None
    groups = [{"theme": name, "count": 1, "filters": {"category": name}} for name in names]
    if count > len(names):
        groups.append(
            {"theme": "同范围补充", "count": count - len(names), "filters": {"category": "不限"}}
        )
    strategy = "aesthetic_only" if re.search("最好看|最高", body) else "balanced"
    if "尽量多样" in body:
        strategy = "diversity_first"
    tone = caption.strip("，。 ") or "自然、简短"
    if re.search("旅行|旅程|出游|旅游|游玩|行程|旅拍", body):
        month = f"{scope['start'].month}月" if scope else ""
        tone += f"。用户主题为{month}旅行回忆，结合组图里的具体细节串成一句，避免逐图罗列。"
    return {
        "scope": scope,
        "request": {"groups": groups, "count": count, "selection_strategy": strategy},
        "tone": tone,
    }
