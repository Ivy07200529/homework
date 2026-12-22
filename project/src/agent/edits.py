"""Edits refer to the last display, not filesystem or solver order."""

import re
from pathlib import Path


def positions(query, job, number, pattern):
    token = rf"(?:最后一张|倒数第?(?:{pattern})张|第?(?:{pattern})张?)"

    def index(value):
        if value == "最后一张":
            return job.request.count
        n = number(re.search(pattern, value)[0])
        return job.request.count + 1 - n if value.startswith("倒数") else n

    q = re.sub(r"^(?:请|帮我|把)+", "", query)
    swap = re.fullmatch(
        rf"(?:交换|对调)?({token})(?:和|与|跟|、)({token})(换个位置|交换位置|对调|互换|交换|调换)?", q
    )
    if swap and (swap[3] or q.startswith(("交换", "对调"))):
        job.swap = [index(swap[1]), index(swap[2])]
        job.action = "layout"
        job.order = "selection"
        return True
    action = r"锁住|固定|保留|锁定|换掉|替换|换了"
    parts = re.split(f"({action})", q)
    if parts[0] or len(parts) < 3:
        return False
    for verb, refs in zip(parts[1::2], parts[2::2]):
        refs = refs.rstrip("、")
        if not re.fullmatch(rf"{token}(?:(?:和|与|跟|、|以及){token})*", refs):
            return False
        target = job.keep if verb in ("锁住", "固定", "保留", "锁定") else job.replace
        target.extend(index(ref) for ref in re.findall(token, refs))
    return True


def details(query, previous, failed):
    if re.fullmatch(
        r"(?:查看|看看|打开)?(?:入选|选中的?)?(?:原图|原片)(?:在哪儿|在哪|在哪里|路径|呢)?[?？]?", query
    ):
        return (
            "\n".join(
                f"{i}. {Path(row['image_path'])}"
                for i, row in enumerate(previous.get("ordered", []), 1)
            )
            or "还没有入选照片。"
        )
    if re.fullmatch(
        r"(?:现在|当前|上次|刚才)?(?:选的|选片|的)?(?:是什么|什么|有哪些)?(?:条件|要求|计划|筛选条件)[?？]?",
        query,
    ):
        source = failed or previous
        if not source:
            return "还没有选片任务。"
        if source.get("planning_failed"):
            return "规划尚未成功，可重试：" + source["query"]
        job = source["job"]
        req = job["request"]
        scope = job["scope"]
        hard = req["hard_constraints"]
        lines = [
            "待解决的任务" if failed else "最近成功的任务",
            source["query"],
            f"总计 {req['count']} 张，策略 "
            + ("语义检索，待核对" if req.get("search_only") else req["selection_strategy"]),
        ]
        if scope["start"] or scope["end"]:
            lines.append(f"拍摄日期 {scope['start']} 至 {scope['end']}")
        if scope.get("extra_dates"):
            lines.append("补录 " + ", ".join(scope["extra_dates"]))
        if scope.get("import_batch"):
            lines.append(f"仅补录第 {scope['import_batch']} 批")
        if req.get("avoid_bursts"):
            lines.append("近似连拍只留一张")
        if hard["required_ids"]:
            lines.append(f"已锁定或必选 {len(hard['required_ids'])} 张")
        if hard["text_requirement"]:
            lines.append(hard["text_requirement"])
        if hard.get("max_people") == 0:
            lines.append("无人")
        if hard.get("min_people"):
            lines.append(f"每张至少 {hard['min_people']} 人")
        lines.extend(
            f"{q['name']} 下限 {q['minimum']}，上限 {q['maximum'] if q['maximum'] is not None else '不限'}"
            for q in req["quotas"]
        )
        if req["theme"]:
            lines.append("主题 " + req["theme"])
        lines.extend(f"{g['theme']} {g['count']} 张" for g in req["groups"])
        if hard.get("has_visible_face") is False:
            lines.append("不露脸")
        if hard.get("orientation"):
            lines.append(
                {"vertical": "竖图", "horizontal": "横图", "square": "方图"}[hard["orientation"]]
            )
        lines.append("仅选片" if job["action"] == "select" else "配文 " + job["tone"])
        return "\n".join(lines)
    return None
