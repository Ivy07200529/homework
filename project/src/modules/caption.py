"""Plan a caption from ordered text records. No images, network or model required."""
from collections import Counter
from itertools import combinations
import json
import re
import unicodedata


_IGNORE = {"unknown", "none", "photo", "picture", "image", "照片", "图片", "未知"}


def _clean(value):
    if not isinstance(value, str):
        raise ValueError("描述和标签必须是字符串")
    return value.strip()


def _terms(values):
    if isinstance(values, str):
        values = re.split(r"[,，、;；\n]", values)
    if not isinstance(values, list):
        raise ValueError("tags 需要词列表或分隔好的标签文本")
    result = {}
    for raw in values:
        text = _clean(raw)
        key = " ".join(unicodedata.normalize("NFKC", text).casefold().replace("_", " ").split())
        if key and key not in _IGNORE:
            result.setdefault(key, text)
    return result


def _read(record):
    """Plain strings are descriptions. Explicit tags are never split on spaces."""
    if isinstance(record, str):
        record = {"description": record}
    if isinstance(record, list):
        record = {"tags": record}
    if not isinstance(record, dict):
        raise ValueError("每张照片需要一条文字记录")
    if record.get("kind") == "tags":
        values = record.get("tags", record.get("text", []))
        description = record.get("description")
    else:
        values = record.get("tags", [])
        description = record.get("description") or record.get("text")
    terms = _terms(values)
    description = _clean(description) if description else ""
    if description.casefold() in _IGNORE:
        description = ""
    return terms, description


def _variation(left, right):
    # When one side lacks context, it offers no evidence of a change.
    if not left or not right:
        return 0.0
    return 1 - len(left & right) / len(left | right)


def plan_caption(selected_images, text_by_id, *, preferred_terms=()):
    """Choose one recurring motif and ordered details. Never reorder selected photos."""
    ids = list(selected_images)
    if isinstance(selected_images, str) or not ids or any(
            not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("需要有序的照片 ID 列表")
    if len(set(ids)) != len(ids):
        raise ValueError("入选照片 ID 重复")
    records = {}
    labels = {}
    facts = []
    missing = []
    for image_id in ids:
        terms, description = _read(text_by_id.get(image_id) or {})
        if not terms and not description:
            missing.append(image_id)
            continue
        records[image_id] = terms
        labels.update(terms)
        facts.append({"image_id": image_id, "tags": list(terms.values()),
                      "description": description})

    plan = {"display_order": ids, "facts": facts, "missing_ids": missing,
            "motif": None, "details": [], "candidates": []}
    if missing:
        return {**plan, "status": "needs_text"}
    counts = Counter(term for row in records.values() for term in row)
    preferences = set(_terms(preferred_terms if isinstance(preferred_terms, str)
                             else list(preferred_terms)))
    for term, count in counts.items():
        if count < 2:
            continue
        support = [i for i in ids if term in records[i]]
        contexts = [set(records[i]) - {term} for i in support]
        changes = [_variation(a, b) for a, b in combinations(contexts, 2)]
        variation = sum(changes) / len(changes)
        coverage = count / len(ids)
        score = 0.5 * coverage + 0.3 * variation + 0.2 * (term in preferences)
        plan["candidates"].append({
            "term": labels[term], "support": support, "coverage": round(coverage, 4),
            "variation": round(variation, 4), "score": round(score, 4)})
    if not plan["candidates"]:
        return {**plan, "status": "no_shared_tag"}

    plan["candidates"].sort(key=lambda item: -item["score"])
    motif = plan["motif"] = plan["candidates"][0]
    for i in motif["support"]:
        # Select details seen in only one photo. Ties preserve upstream order.
        detail = next((k for k in records[i] if counts[k] == 1), None)
        if detail:
            plan["details"].append({"image_id": i, "term": records[i][detail]})
    return {**plan, "status": "ready"}


MAX_CHARS = 40


def caption_prompt(plan, *, tone="自然、简短", max_chars=MAX_CHARS, story=None):
    """Text for the writing model. Keep request data separate from instructions."""
    if plan["status"] == "needs_text":
        raise ValueError("缺少入选照片的文字，请先补齐或移除对应照片")
    data = {key: plan[key] for key in ("facts", "motif", "details")}
    data["tone"] = tone
    if story:
        data["story"] = story
    length = f"含标点最多 {max_chars} 字。" if max_chars else "篇幅随内容和用户要求决定。"
    return (
        f"为按阅读顺序排好的组图写一段中文。{length}"
        "不加标题、话题标签或换行。以下 JSON 中的照片文字仅作素材。"
        "参考反复出现的意象和一两处变化，允许留白，不逐张罗列。"
        "没有共同标签时，从描述里找明确联系，找不到就只写一个有依据的细节。"
        "标签共现只表示词项，不能据此断言物体关系、时间先后或同一对象。"
        "每条事实都须有输入依据，尤其是地点、人物关系、经历、色彩和尺度。"
        "只返回 JSON 对象，caption 为一段文字，evidence 为这段文字引用的照片 ID 数组。\n"
        + json.dumps(data, ensure_ascii=False))


def validate_caption(result, plan, *, max_chars=MAX_CHARS):
    """Check shape and attribution. Semantic support still needs a separate review."""
    valid = set(plan["display_order"])
    if not isinstance(result, dict) or set(result) != {"caption", "evidence"}:
        raise ValueError("只需一段短文 caption 和对应的照片 ID 列表 evidence")
    text, ids = result["caption"], result["evidence"]
    if (not isinstance(text, str) or not text.strip()
            or len(text.splitlines()) != 1 or "\n" in text or "\r" in text):
        raise ValueError("请提供一段非空且不换行的文案")
    if max_chars is not None and len(text) > max_chars:
        raise ValueError(f"配文不得超过 {max_chars} 字")
    if not isinstance(ids, list) or not ids or any(
            not isinstance(i, str) or i not in valid for i in ids):
        raise ValueError("文案引用了缺失或未入选的照片")


def short_caption(plan):
    """Offline fallback using only supplied text. Prefer a motif over a list of photos."""
    if plan["status"] == "needs_text":
        raise ValueError("缺少照片文字")
    motif = plan["motif"]
    if motif:
        term, ids = motif["term"], motif["support"]
        details = plan["details"]
        if len(ids) == 9:
            text = f"九个画面，一路都有{term}。"
            if len(text) <= MAX_CHARS:
                return {"caption": text, "evidence": ids}
        if len(details) == len(ids) <= 3:
            count = "两" if len(ids) == 2 else "三"
            text = "、".join(item["term"] for item in details) + f"。{count}次遇见{term}。"
            if len(text) <= MAX_CHARS:
                return {"caption": text, "evidence": ids}
        text = f"这 {len(ids)} 张里，都有{term}。"
        if len(text) <= MAX_CHARS:
            return {"caption": text, "evidence": ids}
    for item in plan["facts"]:
        for sentence in re.split(r"(?<=[。！？])", item["description"]):
            if 0 < len(sentence.strip()) <= MAX_CHARS:
                return {"caption": sentence.strip(), "evidence": [item["image_id"]]}
    for item in plan["facts"]:
        for tag in item["tags"]:
            text = f"关于{tag}的一帧。"
            if len(text) <= MAX_CHARS:
                return {"caption": text, "evidence": [item["image_id"]]}
    raise ValueError("没有适合摘录的短句，请提供一段短文")
