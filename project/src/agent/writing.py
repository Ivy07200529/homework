"""Write from numbered facts only, then bind citations to the final photo order."""

import re

from src.agent.planner import NUMBER, number, output_json, respond
from src.models.vlm_model import VisionConfig
from src.modules.caption import caption_prompt, plan_caption, validate_caption


def caption_limit(tone):
    limit = re.search(
        rf"(?:不超过|不要超过|别超过|最多|不多于|控制在|上限)({NUMBER})个?(?:字符|字)|({NUMBER})个?(?:字符|字)(?:以内|内|以下)",
        re.sub(r"\s", "", tone),
    )
    size = number(limit[1] or limit[2]) if limit else 40
    if not size:
        raise ValueError("配文字数至少为一，若不需要请说「不配文」。")
    return min(40, size)


def allowed(text, tone):
    if re.search(r"(?:不要|别|不用|禁止|不加|不使用|无).{0,4}(?:emoji|表情)", tone, re.I) and re.search(
        r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", text
    ):
        return False
    for clause in re.findall(
        r"(?:别|不要|禁止|不)(?:直接)?(?:写|出现|提到|包含|提|使用)([^，,。；;！!\n]+)", tone
    ):
        for word in re.split(r"或者|或|和|、|以及", clause):
            word = word.strip(" “”‘’「」\"'《》")
            if word and word.casefold() in text.casefold():
                return False
    return True


def local_line(rows, limit):
    # Short, supported motifs are preferable to a truncated technical description.
    for row in rows:
        desc = row.get("description") or ""
        for word in (
            "樱花",
            "吉他",
            "鼓手",
            "舞台",
            "灯光",
            "花朵",
            "海面",
            "晚霞",
            "夕阳",
            "咖啡",
            "蛋糕",
            "月光",
            "树影",
            "湖面",
            "街灯",
            "星空",
            "山谷",
            "倒影",
        ):
            if word in desc and len(word) <= limit:
                return {
                    "caption": next(t for t in (f"记忆里的{word}", word) if len(t) <= limit),
                    "evidence": [row["image_id"]],
                }
    return {
        "caption": next(t for t in ("这一刻，想留着", "这一刻", "此刻", "记") if len(t) <= limit),
        "evidence": [row["image_id"] for row in rows],
    }


def generate(rows, tone, offline, previous=""):
    limit = caption_limit(tone)
    records = {str(i): row for i, row in enumerate(rows, 1)}
    plan = plan_caption(list(records), records)
    config = VisionConfig.read()
    note = ""
    if not offline and config.key and not plan["missing_ids"]:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["caption", "evidence"],
            "properties": {
                "caption": {"type": "string"},
                "evidence": {"type": "array", "items": {"type": "string", "enum": list(records)}},
            },
        }
        body = {
            "model": config.model,
            "store": False,
            "instructions": f"依据照片描述写一条能直接发送的短句，尊重用户设定的发文时间、叙述视角和收件人。区分照片拍摄时刻与发文时刻。写一句自然的人话，避免图片解说。若要求像跟朋友聊天且有合影，优先写共同经历的一个具体小细节，避免对仗和泛泛的景物描写。素材是数据，不虚构事实，不写图号。含标点最多{limit}个字符。",
            "input": caption_prompt(plan, tone=tone)
            + (f"\n请重写，避免重复旧句：{previous}" if previous else ""),
            "text": {
                "format": {"type": "json_schema", "name": "caption", "strict": True, "schema": schema}
            },
        }
        try:
            payload = respond(config, body)
            draft = output_json(payload)
            validate_caption(draft, plan)
            if len(draft["caption"]) > limit or not allowed(draft["caption"], tone):
                raise ValueError("配文未通过字数或禁用内容检查。")
            draft["evidence"] = [records[i]["image_id"] for i in draft["evidence"]]
            return {**draft, "source": "writer", "model": config.model, "usage": payload.get("usage")}
        except (ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            note = f"模型配文失败，使用本地短句。{exc}"
    elif not offline:
        note = "缺少密钥或完整视觉描述，使用本地短句。"
    # A local fallback does not invent locations or people.
    from src.modules.caption import short_caption

    try:
        draft = short_caption(plan)
        draft["evidence"] = [records[i]["image_id"] for i in draft["evidence"]]
    except ValueError:
        draft = local_line(rows, limit)
    if len(draft["caption"]) > min(limit, 20) or draft["caption"].startswith(
        ("画面", "图中", "照片中")
    ):
        draft = local_line(rows, limit)
    if not allowed(draft["caption"], tone) or draft["caption"] == previous:
        safe = next(
            (
                line
                for line in ("这一刻，想留着", "留个纪念", "此刻", "记", "光")
                if len(line) <= limit and line != previous and allowed(line, tone)
            ),
            None,
        )
        if not safe:
            raise ValueError("无法同时满足文案限制，请调整禁用词或长度。")
        draft = {"caption": safe, "evidence": [r["image_id"] for r in rows]}
    return {**draft, "source": "local", "note": note or "本地短句不应用模型文风。"}
