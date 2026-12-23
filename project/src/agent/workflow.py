"""LangGraph workflow with per-session, atomic publication of successful turns."""

import hashlib
import json
import re
import shutil
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from filelock import FileLock, Timeout
from langgraph.graph import END, START, StateGraph
from PIL import Image, ImageDraw, ImageOps

from src import ROOT
from src.agent import album as library
from src.agent.conversation import assistant_reply, planning_history, recent_turns
from src.agent.edits import details as task_details
from src.agent.language import (
    AMBIGUOUS,
    DEDUP,
    NO_CAPTION,
    NO_FACE,
    PRIVATE,
    check_scope,
    normalize,
    validate_job,
)
from src.agent.planner import NUMBER, Clarify, Job, model_plan, number, quick_plan
from src.agent.writing import allowed, caption_limit, generate
from src.compose import compose
from src.modules.album import bind_references
from src.modules.assessment import assess_photos, write_json
from src.modules.layout import captioned_image
from src.modules.metadata import metadata
from src.modules.selection import select_photos
from src.modules.selection_request import Hard, eligibility
from src.moment import make_moment

SESSIONS = ROOT / "outputs" / "agent"
SHANGHAI = timezone(timedelta(hours=8))


class State(TypedDict, total=False):
    context_view: dict
    on_context: Callable[[dict], None]
    history: list
    question: str
    indexed: dict
    progress: Callable[[str], None]
    query: str
    album: Path
    offline: bool
    preview: bool
    previous: dict
    failed: dict
    out: Path
    job: Job
    pending: str
    trace: list
    planning: dict
    paths: list
    rows: list
    selection: dict
    ordered: list
    story: dict | None
    caption: dict
    notes: list
    file_dates: dict
    status: str
    message: str


def result_location(previous, failed):
    lines = []
    if failed:
        lines.append("最近一次任务未完成：" + failed["message"])
        lines.append("诊断记录：" + str(Path(failed["out"]) / "turn.json"))
    if previous:
        if failed:
            lines.append("以下是更早一次成功的结果：")
        folder = Path(previous["out"])
        for label, name in (
            ("成品", "post/post.png"),
            ("配文", "post/caption.txt"),
            ("拼图", "post/collage.png"),
            ("候选预览", "candidates.jpg"),
            ("选片清单", "selection.json"),
            ("分析结果", "assessments.json"),
        ):
            if (folder / name).is_file():
                lines.append(f"{label}：{folder / name}")
        if not (folder / "post/post.png").is_file() and previous.get("ordered"):
            lines.append("这一轮仅完成选片，可输入「生成配文」继续导出。")
    return "\n".join(lines) or "当前会话尚无结果，请先选片。"


def resume_job(query, failed, previous):
    fill = re.search(r"随机(?:选|补|挑)?|任选|随便(?:选|补|挑)|补齐|补足", query)
    repeat = re.search(r"重(?:新执行|试|跑|做)|再来一次|再执行", query) or re.fullmatch(
        rf"按(?:上次|之前)(?:的要求)?(?:选({NUMBER})张)?[。！]?", query
    )
    if re.search(
        r"不要|不选|除外|排除|只要|至少|最多|改成|改为|文案|配文|换掉|竖图|横图|[0-9]月", query
    ):
        return None
    if not (repeat or (fill and re.search(r"缺|补|无法确认|不够|剩下|那一张|这一张|不足|没选", query))):
        return None
    source = failed or previous
    if not source.get("job"):
        raise Clarify("没有可以恢复的任务，请描述原来的选片要求。")
    job = Job.parse_obj(source.get("retry_job", source["job"]))
    if not failed and job.action in ("layout", "caption"):
        job.action = "post"
    if repeat:
        count = re.search(rf"(?<!随机)(?<!随便)(?<!任)选({NUMBER})张", query)
        if count and number(count[1]) != job.request.count:
            if job.request.groups:
                raise Clarify("原任务有分组，请说明调整张数后每组的数量。")
            job.request.count = number(count[1])
    if fill:
        limit = re.search(rf"(?:随机|补|任选|随便)(?:选|挑|补)?({NUMBER})张", query)
        job.fill = number(limit[1]) if limit else job.request.count
    return Job.parse_obj(job.dict())


def separate_album_rules(job, query, planning):
    """Do not send cross-photo operations to a single-photo verifier."""
    unrestricted = bool(re.search(r"(?:不|不要|不用)按(?:拍摄)?(?:日期|时间)筛", query))
    req = job.request
    if unrestricted:
        job.scope.start = job.scope.end = None
    for f in [req.hard_constraints] + [x.filters for x in req.groups + req.quotas]:
        if not f.text_requirement:
            continue
        keep = []
        for clause in re.split("[,，；;。]", f.text_requirement):
            clause = clause.strip()
            if unrestricted and re.fullmatch(r"(?:不|不要|不用)按(?:拍摄)?(?:日期|时间)筛选?", clause):
                continue
            if req.avoid_bursts and re.fullmatch(
                r"(?:同一组|同一|每组)?连拍(?:照片|图)?(?:同一组|每组|中)?(?:只|仅)(?:保留|留|选)[一1]张",
                clause,
            ):
                continue
            if clause:
                keep.append(clause)
        f.text_requirement = "；".join(keep) or None
    for q in req.quotas:
        if (
            q.filters.category == "饮品"
            and q.filters.include.get("scene_types") == ["food"]
            and not re.search("美食场景|餐饮场景|food|场景类型", query, re.I)
        ):
            q.filters.include.pop("scene_types")
            planning.setdefault("changes", []).append("饮品按主体判断，允许咖啡馆或户外场景。")


def plan(s):
    previous = s["previous"]
    failed = s.get("failed") or {}
    answer = task_details(s["query"], previous, failed)
    if answer:
        return {"status": "info", "message": answer}
    if re.fullmatch(
        r"(?:请问|查看|打开)?(?:上次的?)?(?:结果|成品|输出|图片|照片|文件|配文)(?:保存|放|存)?(?:在)?(?:哪儿|哪里|哪|什么地方|路径|目录)(?:了|呢)?[？?。]?",
        s["query"],
    ):
        return {"status": "info", "message": result_location(previous, failed)}
    if re.fullmatch(
        r"(?:为什么选(?:了)?这(?:几|些)张|为什么这么选|选片理由|查看选片理由)[？?]?", s["query"]
    ):
        reasons = previous.get("reasons", {})
        if not reasons:
            raise ValueError("本会话还没有选片依据，请先选片。")
        lines = [
            f"{i}. {Path(row['image_path']).name}  {reasons[row['image_id']]}"
            for i, row in enumerate(previous["ordered"], 1)
        ]
        return {"status": "info", "message": "\n".join(lines)}
    today = datetime.now(SHANGHAI).date()
    query = PRIVATE.sub("", normalize(s["query"])).strip(",。 ")
    check_scope(query)
    if failed.get("planning_failed") and re.fullmatch("重试|再试一次|重跑|重新执行", query):
        query = failed["query"]
    follow_up = query
    if re.fullmatch(
        r"(?:好[的啊]?[，, ]*)?(?:就)?(?:按|用)(?:这个|该|刚才的|你说的)比例(?:吧)?", follow_up
    ):
        reply = s.get("question") or next(
            (t["assistant"] for t in reversed(s.get("history", [])) if t["status"] != "info"), ""
        )
        ratios = set(re.findall(r"(?<!\d)(\d{1,3})\s*[:：比]\s*(\d{1,3})(?!\d)", reply))
        if len(ratios) == 1:
            left, right = next(iter(ratios))
            query += f"\n用户确认采用助手刚才建议的 {left}:{right} 比例，沿用建议中的题材顺序和原任务。"
    if s.get("pending"):
        if re.fullmatch(rf"({NUMBER})张?", query):
            amount = query.removesuffix("张") + "张"
            original = PRIVATE.sub("", normalize(s["pending"])).strip(",。 ")
            if AMBIGUOUS.search(original):
                query = AMBIGUOUS.sub(amount, original, count=1)
            else:
                query = re.sub(r"几张|一些", "", original) + amount
        else:
            query = (
                s["pending"]
                + "\n"
                + (("助手追问：" + s["question"] + "\n") if s.get("question") else "")
                + "用户补充："
                + query
            )
    explicit_recovery = bool(
        re.search(r"上次|之前|刚才|缺(?:的|少)?|无法确认|不够|补齐|补足|重新执行|重试|重跑", query)
    )
    job = resume_job(query, failed, previous) if explicit_recovery else None
    if (
        job
        and not failed
        and job.fill
        and not re.search(r"重新执行|重跑|再执行|重试|重做|再来一次|按上次|按之前", query)
    ):
        return {
            "status": "info",
            "message": "上次选片已足额完成，无需补图。\n" + result_location(previous, {}),
        }
    if not job:
        job = quick_plan(query, previous.get("job"), today)
    planning = {"planner": "local"}
    if job is None:
        if s["offline"]:
            raise ValueError(
                "离线模式无法完整理解这句话。请简化需求，例如“选4张竖图”，或启用在线解析。"
            )
        context = (
            failed if failed and re.search("之前|刚才|上次|缺|改成|放宽|同一|这次", query) else previous
        )
        try:
            history = planning_history(s.get("history", []))
            evidence = library.planning_evidence(s["album"], follow_up)
            if "context_view" in s:
                s["context_view"].update(
                    recent_turns=history,
                    album_evidence=evidence,
                    previous=context.get("job"),
                    query=query,
                    display_count=len(previous.get("ordered", [])),
                    today=str(today),
                )
                if s.get("on_context"):
                    s["on_context"](s["context_view"].copy())
            s["progress"]("正在解析复杂需求 · 读取对话与相册证据")
            job, planning = model_plan(
                query,
                context.get("job"),
                len(previous.get("ordered", [])),
                today,
                history=history,
                evidence=evidence,
            )
        except RuntimeError as exc:
            return {
                "status": "blocked",
                "message": f"{exc}。计划尚未执行，可说「重试」或「搜3张…」在本地找候选。",
                "planning": {"planner": "model", "failed_query": query},
            }
    if DEDUP.search(query):
        job.request.avoid_bursts = True
    if planning["planner"] in ("model", "cache"):
        separate_album_rules(job, query, planning)
    if NO_CAPTION.search(query) and job.action == "post":
        job.action = "select"
    if re.search(
        r"(?:不要|别|排除|不许|不能)(?:选|有|出现)?(?:手机)?截[图屏]", query
    ) and job.action in ("post", "select"):
        hard = job.request.hard_constraints
        if not re.search("截[图屏]", hard.text_requirement or ""):
            hard.text_requirement = "；".join(
                x for x in [hard.text_requirement, "必须是照片，排除截图或屏幕截屏"] if x
            )
    if NO_FACE.search(query):
        if job.action in ("layout", "caption") and not all(
            (row.get("attributes") or {}).get("has_visible_face") is False
            for row in previous.get("ordered", [])
        ):
            raise ValueError("原图中有人脸或缺少判断依据。请先按「不露脸」条件重新选片。")
        job.request.hard_constraints.has_visible_face = False
    validate_job(job)
    if job.action in ("caption", "post"):
        caption_limit(job.tone)
    if any(
        pos < 1 or pos > len(previous.get("ordered", [])) for pos in job.replace + job.keep + job.swap
    ):
        raise ValueError("图号超出上一轮范围，请按展示顺序指定图号。")
    if job.action in ("layout", "caption") and not previous.get("ordered"):
        raise ValueError("当前会话还没有入选照片，请先选片。")
    if job.action in ("caption", "layout") and (job.replace or job.keep):
        raise ValueError("换图与锁图需要重新选片，请先单独指定要换的照片。")
    if job.action in ("layout", "caption"):
        # Only the explicitly edited fields may change on a lightweight follow-up.
        old = Job.parse_obj(previous["job"])
        old.action = job.action
        if job.action == "caption":
            old.tone = job.tone
        else:
            old.layout, old.order, old.fit = job.layout, job.order, job.fit
            old.swap = job.swap
        job = old
    if (
        planning["planner"] in ("model", "cache")
        and job.action in ("caption", "post")
        and re.search("文案|配文", query)
    ):
        constraints = re.split("文案|配文", query, maxsplit=1)[1][:240]
        job.tone = constraints + "。" + job.tone
    if (
        previous.get("ordered")
        and re.fullmatch(
            r"(?:锁定|保留)第[0-9一二两三四五六七八九十]+张|解除锁定|取消锁定|全部解锁", query.strip()
        )
        and not job.replace
    ):
        hard = job.request.hard_constraints
        hard.required_ids = list(
            dict.fromkeys(
                hard.required_ids + [previous["ordered"][p - 1]["image_id"] for p in job.keep]
            )
        )
        planning["lock_only"] = True
    if s.get("progress") and job.action in ("select", "post") and job.request.groups:
        details = "、".join(f"{g.theme} {g.count} 张" for g in job.request.groups)
        s["progress"](f"共选 {job.request.count} 张：{details}")
    if job.request.preferences:
        planning.setdefault("changes", []).append("偏好按已有视觉证据计分，缺少记录不会当作已满足。")
    write_json(s["out"] / "plan.json", json.loads(job.json()))
    return {
        "job": job,
        "planning": planning,
        "status": "preview" if s["preview"] else "ok",
        "notes": planning.get("changes", []),
    }


def scan(s):
    job = s["job"]
    hard = job.request.hard_constraints
    paths, skipped, file_dates, imports = [], [], {}, []
    manifest = library.read(s["album"])
    indexed = {}
    for path in library.files(s["album"]):
        try:
            cached = library.lookup(manifest, path)
            if cached:
                w, h = cached["width"], cached["height"]
                facts = cached["metadata"]
                indexed[str(path)] = cached
            else:
                with Image.open(path) as im:
                    w, h = im.size
                    if im.getexif().get(274) in (5, 6, 7, 8):
                        w, h = h, w
                    facts = metadata(im)
            if facts is not None:
                orientation = "horizontal" if w > h else "vertical" if h > w else "square"
                file_day = None
                if job.scope.extra_dates and not facts["captured_at"]:
                    stat = path.stat()
                    times = [stat.st_mtime]
                    if hasattr(stat, "st_birthtime"):
                        times.append(stat.st_birthtime)
                    for timestamp in times:
                        day = datetime.fromtimestamp(timestamp, SHANGHAI).date()
                        if day in job.scope.extra_dates:
                            file_day = day
                            break
                if (
                    not job.scope.accepts(facts, file_day)
                    or (hard.orientation and hard.orientation != orientation)
                    or w < (hard.min_width or 0)
                    or h < (hard.min_height or 0)
                ):
                    continue
                paths.append(path)
                if file_day:
                    file_dates[str(path)] = file_day.isoformat()
                    imports.append((timestamp, str(path)))
        except (OSError, ValueError, Image.DecompressionBombError):
            skipped.append(path.name)
    notes = list(s.get("notes", []))
    if skipped:
        notes.append(f"无法读取 {len(skipped)} 张：{', '.join(skipped[:5])}")
    if hard.has_visible_face is False or hard.max_people == 0:
        notes.append("只接纳有明确视觉依据的照片，人脸和人数识别可能出错，分享前请核对原图。")
    if job.request.search_only:
        notes.append(
            f"本地语义检索「{job.request.theme}」只返回相似候选，未确认内容，可能完全不匹配。请看预览核对。"
        )
    batches = []
    last, prior_day = 0, None
    for timestamp, name in sorted(imports):
        stamp = datetime.fromtimestamp(timestamp, SHANGHAI)
        if not batches or timestamp - last > 1800 or stamp.date() != prior_day:
            batches.append({"start": stamp.isoformat(timespec="minutes"), "paths": []})
        batches[-1]["paths"].append(name)
        last, prior_day = timestamp, stamp.date()
    if job.scope.import_batch:
        if job.scope.import_batch > len(batches):
            raise ValueError(f"仅找到 {len(batches)} 批可补录的文件，请检查批次。")
        allowed = set(batches[job.scope.import_batch - 1]["paths"])
        paths = [p for p in paths if str(p) not in file_dates or str(p) in allowed]
        file_dates = {k: v for k, v in file_dates.items() if k in allowed}
    if len(batches) > 1:
        summary = "、".join(
            f"第{i}批 {b['start'][:16]} 共{len(b['paths'])}张" for i, b in enumerate(batches, 1)
        )
        notes.append("文件时间分为多批，可能来自不同活动：" + summary + "。可说「补录只用第一批」。")
        if s.get("progress"):
            s["progress"](notes[-1])
    if job.scope.extra_dates:
        notes.append(
            f"范围内 {len(paths)} 张，含 {len(file_dates)} 张按指定补录文件日期纳入，原拍摄时间仍为未知。"
        )
    if s.get("progress"):
        dates = (
            f"{job.scope.start or '不限'} 至 {job.scope.end or '不限'}"
            if job.scope.start or job.scope.end
            else ""
        )
        if job.scope.extra_dates:
            dates += "，另含 " + "、".join(map(str, job.scope.extra_dates))
        s["progress"](f"{dates}  候选 {len(paths)} 张".strip())
    write_json(
        s["out"] / "scope.json",
        {"paths": [str(p) for p in paths], "file_dates": file_dates, "import_batches": batches},
    )
    if len(paths) < job.request.count:
        raise ValueError(
            f"按拍摄时间、设备和尺寸预筛后只有 {len(paths)} 张，需要 {job.request.count} 张。"
            "请检查目录或放宽条件。缺失的元数据无法确认匹配。"
        )
    return {"paths": paths, "notes": notes, "file_dates": file_dates, "indexed": indexed}


def needs_visual(filters):
    return bool(
        filters.category not in (None, "不限")
        or filters.text_requirement
        or filters.people_count is not None
        or filters.min_people is not None
        or filters.max_people is not None
        or filters.has_visible_face is not None
        or (set(filters.include) | set(filters.exclude)) - {"dominant_colors"}
    )


def analyze_paths(s, paths, online):
    indexed = s.get("indexed", {})
    if indexed:
        hits = {
            p: indexed[str(p)]
            for p in paths
            if str(p) in indexed and (not online or indexed[str(p)]["status"] == "ok")
        }
        if hits:
            todo = [p for p in paths if p not in hits]
            fresh = iter(analyze_paths(dict(s, indexed={}), todo, online) if todo else [])
            return [hits[p] if p in hits else next(fresh) for p in paths]
    if not online:
        return assess_photos(paths, cached_vision=True)

    from src.modules.vision_batch import analyze_batch

    rows, report = analyze_batch(paths, progress=s.get("progress"))
    if s.get("out"):
        write_json(s["out"] / f"vision_{int(perf_counter() * 1000000)}.json", report)
    return rows


def category_threshold(rows, categories):
    """Return the lowest winning AP score only for disjoint, confirmed winners."""
    used = set()
    minimum = float("inf")
    for group in categories:
        candidates = [
            r for r in rows if r.get("image_id") and eligibility(r, group.filters)[0] == "pass"
        ]
        if group.filters.category == "人物":
            candidates = [
                r
                for r in candidates
                if "portrait" in (r.get("attributes") or {}).get("scene_types", [])
            ]
        winners = sorted(candidates, key=lambda r: -r["aesthetic_score"])[: group.count]
        used.update(r["image_id"] for r in winners)
        if winners:
            minimum = min(minimum, winners[-1]["aesthetic_score"])
    return minimum if len(used) == sum(g.count for g in categories) else 0.0


def ranked_visual(s, rows, task):
    """With pure AP and per-image rules, stop once no unverified item can win."""
    hard = task.hard_constraints

    def cutoff():
        scores = {
            r["image_id"]: r["aesthetic_score"]
            for r in rows
            if r.get("image_id") and eligibility(r, hard)[0] == "pass"
        }
        return (
            sorted(scores.values(), reverse=True)[task.count - 1]
            if len(scores) >= task.count
            else float("-inf")
        )

    missing = sorted(
        (
            i
            for i, r in enumerate(rows)
            if r["status"] == "score_only" and eligibility(r, hard)[0] == "unknown"
        ),
        key=lambda i: -rows[i]["aesthetic_score"],
    )
    while missing:
        minimum = cutoff()
        if rows[missing[0]]["aesthetic_score"] < minimum:
            s["notes"].append(f"已有足够高分匹配，跳过 {len(missing)} 张不影响结果的视觉请求。")
            break
        indices = [i for i in missing[:2] if rows[i]["aesthetic_score"] >= minimum]
        batch = analyze_paths(s, [rows[i]["image_path"] for i in indices], True)
        for i, r in zip(indices, batch, strict=True):
            if r.get("image_id") and r["image_id"] != rows[i]["image_id"]:
                raise ValueError("扫描后有原图发生变化，请重新选片。")
            rows[i] = r
        del missing[: len(indices)]
    return rows


def assess(s):
    job = s["job"]
    task = job.request
    filters = [task.hard_constraints] + [q.filters for q in task.quotas]
    filters.extend(g.filters.copy(update={"category": None}) for g in task.groups)
    # Only hard visual constraints and attribute ranking require whole-pool analysis.
    full = bool(any(map(needs_visual, filters)) or task.soft_preferences or task.preferred_keywords)
    hard = task.hard_constraints
    ranked = (
        full
        and not s["offline"]
        and task.selection_strategy == "aesthetic_only"
        and not (
            task.quotas
            or task.preferences
            or task.groups
            or task.avoid_bursts
            or task.search_only
            or job.keep
            or job.replace
            or job.append
            or hard.text_requirement
            or hard.allowed_ids is not None
            or hard.excluded_ids
            or hard.required_ids
            or task.soft_preferences
            or task.preferred_keywords
        )
    )
    rows = analyze_paths(s, s["paths"], full and not s["offline"] and not ranked)
    if ranked:
        rows = ranked_visual(s, rows, task)
    categories = [group for group in task.groups if group.filters.category not in (None, "不限")]
    if categories and not full and not s["offline"]:
        missing = [r for r in rows if r["status"] == "score_only"]
        # Under pure AP ranking a lower-scoring unknown cannot displace a confirmed
        # winner. Do not apply this shortcut to complex, overlapping constraints.
        threshold = 0.0
        if (
            missing
            and task.selection_strategy == "aesthetic_only"
            and not (
                task.quotas
                or task.preferences
                or task.avoid_bursts
                or job.append
                or job.replace
                or job.keep
                or task.hard_constraints != Hard()
                or len(categories) != len(task.groups)
            )
        ):
            threshold = category_threshold(rows, categories)
        retry = [r["image_path"] for r in missing if r["aesthetic_score"] >= threshold]
        if retry:
            updates = {r["image_path"]: r for r in analyze_paths(s, retry, True)}
            rows = [updates.get(r["image_path"], r) for r in rows]
        if len(missing) > len(retry):
            s["notes"].append(
                f"{len(missing) - len(retry)} 张缺少视觉描述，已有更高分照片覆盖各类，跳过重复请求。"
            )
    for row in rows:
        if row["image_path"] in s["file_dates"]:
            row["included_by_file_date"] = s["file_dates"][row["image_path"]]
    write_json(s["out"] / "assessments.json", rows)
    errors = [r for r in rows if r["status"] in ("error", "partial")]
    if (s["offline"] and (full or categories)) or task.preferences:
        unknown = sum(r["status"] == "score_only" for r in rows)
        if unknown:
            s["notes"].append(f"{unknown} 张没有视觉缓存，无法用它们确认画面要求。")
    if errors:
        s["notes"].append(f"{len(errors)} 张分析异常，首个原因：{errors[0]['error']}")
    if not any(r.get("image_id") for r in rows):
        raise ValueError("所有照片均分析失败，请检查 assessments.json")
    return {"rows": rows, "notes": s["notes"]}


def contact_sheet(rows, target):
    columns = min(4, len(rows))
    # Bound memory even on a request for the whole library.
    rows = rows[:40]
    sheet = Image.new("RGB", (columns * 264, ((len(rows) + columns - 1) // columns) * 224), "#faf9f5")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x, y = (i % columns) * 264, (i // columns) * 224
        with Image.open(row["image_path"]) as original:
            original.draft("RGB", (250, 186))
            preview = ImageOps.exif_transpose(original)
            preview.thumbnail((250, 186))
            sheet.paste(preview, (x + (264 - preview.width) // 2, y + 6 + (186 - preview.height) // 2))
        draw.text((x + 10, y + 195), f"#{i + 1:02}     AP {row['aesthetic_score']:.2f}", fill="#222222")
    sheet.save(target, quality=90)


def select(s):
    job = s["job"]
    task = job.request.copy(deep=True)
    hard = task.hard_constraints
    old = [row["image_id"] for row in s["previous"].get("ordered", [])]
    removed = {old[i - 1] for i in job.replace}
    locked = {old[i - 1] for i in job.keep}
    if removed & locked:
        raise ValueError("同一张照片不能同时保留和换掉。")
    if removed.intersection(hard.required_ids):
        raise ValueError("要换的照片已锁定。请先说「解除锁定」，或换其他照片。")
    if job.append and task.count <= len(old):
        raise ValueError("追加照片需要比现有数量更多的名额。")
    if removed:
        if len(old) != task.count:
            raise ValueError("请分两次修改张数和替换照片。")
        hard.required_ids = [uid for uid in hard.required_ids if uid not in removed]
        hard.excluded_ids = list(dict.fromkeys(hard.excluded_ids + sorted(removed)))
    hard.required_ids = list(dict.fromkeys(hard.required_ids + sorted(locked)))
    # Remaining photos are pinned for this swap only. Explicit locks persist.
    job.request = task.copy(deep=True)
    if removed or job.append:
        hard.required_ids = list(
            dict.fromkeys(hard.required_ids + [uid for uid in old if uid not in removed])
        )
    mode = "local" if s["offline"] else "vision"
    result = select_photos(
        s["rows"], request=task.dict(), reasoning_mode=mode, progress=s.get("progress")
    )
    if result.get("subject_reviews"):
        reviews = result["subject_reviews"]
        s["notes"].append(
            f"补查 {len(reviews)} 项画面证据，确认 {sum(r['status'] == 'pass' for r in reviews)} 项。补查范围有限。"
        )
    if result["api_usage"].get("subject_review_error"):
        s["notes"].append("画面补查未完成，保留已经确认的证据。")
    if not result["constraints_satisfied"] and job.fill:
        from src.agent.recovery import fill_shortages

        result = fill_shortages(s["rows"], result, task, job.fill, mode)
        if result.get("filled"):
            s["notes"].append("仅在原范围内补足：" + str(result["filled"]))
    write_json(s["out"] / "selection.json", result)
    if result.get("near_duplicate_pairs"):
        s["notes"].append(f"检测到 {len(result['near_duplicate_pairs'])} 对近似画面，每对最多选一张。")
    for p in result.get("preferences", []):
        if not p["met"]:
            s["notes"].append(
                f"偏好「{p['term']}」未完全满足，入选 {p['hits']} 张。{p['explanation']}，保留其他要求。"
            )
    if not result["constraints_satisfied"]:
        context_hint = (
            "。本轮搜索范围有限，可提供原图、截图中的字样或指定图号复核"
            if result.get("subject_reviews")
            else ""
        )
        raise ValueError(
            "；".join(result["unmet_constraints"])
            + context_hint
            + f"。待确认 {len(result['pending_reviews'])} 项。已记住本次要求。"
            + (
                "可说「缺的从本次范围随机补齐」。"
                if result["group_shortages"]
                else "请调整约束或补充照片后重试。"
            )
        )
    ordered = result["selected_photos"]
    if job.append:
        by_id = {r["image_id"]: r for r in ordered}
        ordered = [by_id[uid] for uid in old] + [r for r in ordered if r["image_id"] not in old]
    elif removed:
        by_id = {r["image_id"]: r for r in ordered}
        new = iter(r for r in ordered if r["image_id"] not in old)
        ordered = [next(new) if uid in removed else by_id[uid] for uid in old]
    if len(ordered) != task.count or len({r["image_id"] for r in ordered}) != task.count:
        raise ValueError("选片数量或去重检查失败")
    message = ""
    if job.action == "select":
        if job.order == "score" and not removed and not job.append:
            ordered = sorted(ordered, key=lambda r: -r["aesthetic_score"])
        if job.order == "time" and not removed and not job.append:
            if any(not r["metadata"]["captured_at"] for r in ordered):
                raise ValueError("有入选照片缺少拍摄时间，请改用评分排序。")
            ordered = sorted(
                ordered,
                key=lambda r: datetime.fromisoformat(r["metadata"]["captured_at"]).replace(tzinfo=None),
            )
        preview = s["out"] / "candidates.jpg"
        contact_sheet(ordered, preview)
        message = (
            f"候选预览（前 {min(len(ordered), 40)} 张）：{preview}\n清单：{s['out'] / 'selection.json'}"
        )
    return {
        "selection": result,
        "ordered": ordered,
        "job": job,
        "notes": s["notes"],
        "message": message,
    }


def reuse(s):
    ordered = list(s["previous"]["ordered"])
    for row in ordered:
        path = Path(row["image_path"])
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row["image_id"]:
                raise ValueError(f"{path.name} 内容有变化，请重新选片。")
    job = s["job"]
    if job.swap:
        i, j = (p - 1 for p in job.swap)
        ordered[i], ordered[j] = ordered[j], ordered[i]
    if s.get("planning", {}).get("lock_only"):
        write_json(
            s["out"] / "selection.json",
            {
                "selected_ids": [r["image_id"] for r in ordered],
                "selected_photos": ordered,
                "source": s["previous"]["out"],
            },
        )
        if job.action == "select":
            contact_sheet(ordered, s["out"] / "candidates.jpg")
        return {"ordered": ordered, "message": "已更新锁定状态，保留原顺序。"}
    if (
        job.action == "layout"
        and s["previous"]["job"]["action"] == "select"
        and (job.swap or job.order in ("score", "time"))
    ):
        if job.order == "score":
            ordered.sort(key=lambda r: -r["aesthetic_score"])
        if job.order == "time":
            if any(not r["metadata"]["captured_at"] for r in ordered):
                raise ValueError("部分照片缺少拍摄时间，无法按时间排。")
            ordered.sort(key=lambda r: r["metadata"]["captured_at"])
        job.action = "select"
        contact_sheet(ordered, s["out"] / "candidates.jpg")
        write_json(
            s["out"] / "selection.json",
            {
                "selected_ids": [r["image_id"] for r in ordered],
                "selected_photos": ordered,
                "source": s["previous"]["out"],
            },
        )
        return {"ordered": ordered, "job": job, "message": str(s["out"] / "candidates.jpg")}
    return {"ordered": ordered}


def arrange(s):
    if s["planning"].get("lock_only"):
        return {"ordered": s["ordered"], "story": s["previous"].get("story")}
    job = s["job"]
    rows = s["ordered"]
    if not s["offline"]:
        missing = [r["image_path"] for r in rows if r["status"] == "score_only"]
        if missing:
            updates = analyze_paths(s, missing, True)
            by_id = {r.get("image_id"): r for r in updates}
            if any(r["status"] != "ok" for r in updates):
                s["notes"].append("部分入选图无法生成描述，请查看 compose.json 中的 error。")
            if any(r["image_path"] in missing and r["image_id"] not in by_id for r in rows):
                raise ValueError("入选文件已变化或无法读取，请重新选片。")
            rows = [{**r, **by_id[r["image_id"]]} if r["image_id"] in by_id else r for r in rows]
    allow_sort = job.action != "caption" and not (job.replace or job.append or job.swap)
    if allow_sort:
        if job.order == "time":
            if any(not r["metadata"]["captured_at"] for r in rows):
                raise ValueError("有入选照片缺少 EXIF 拍摄时间，请换用其他排序。")
            rows = sorted(
                rows,
                key=lambda r: datetime.fromisoformat(r["metadata"]["captured_at"]).replace(tzinfo=None),
            )
        elif job.order == "score":
            rows = sorted(rows, key=lambda r: -r["aesthetic_score"])
    story = None
    if len(rows) == 9 and all(r.get("description") for r in rows):
        by_id = {r["image_id"]: r for r in rows}
        if job.action == "caption" and rows == s["previous"]["ordered"]:
            story = s["previous"].get("story")
        if not story:
            story = make_moment(
                {"selected_images": list(by_id), "aesthetic_results": rows},
                encoder=None, keep_order=not (allow_sort and job.order == "auto"),
            )
        rows = [by_id[uid] for uid in story["order"]]
        write_json(s["out"] / "order.json", {k: story[k] for k in ("order", "groups", "focus")})
    return {"ordered": rows, "story": story}


def write(s):
    previous = s["previous"].get("caption") or {}
    job = s["job"]
    limit = caption_limit(job.tone)
    ids = [r["image_id"] for r in s["ordered"]]
    reusable = None
    if previous and set(previous["evidence"]) <= set(ids):
        before = [r["image_id"] for r in s["previous"]["ordered"]]
        try:
            candidate = bind_references(ids, previous, previous_order=before)
            if (limit is None or len(candidate["caption"]) <= limit) and allowed(
                candidate["caption"], job.tone
            ):
                reusable = candidate
        except ValueError:
            s["notes"].append("原文案的图号无法对应当前照片，已重新配文。")

    def signature(rows):
        return [(r["image_id"], r.get("description")) for r in rows]

    unchanged = (
        job.action == "post"
        and previous.get("source") == "writer"
        and reusable is not None
        and s["previous"]["job"]["tone"] == job.tone
        and signature(s["previous"]["ordered"]) == signature(s["ordered"])
    )
    if unchanged:
        draft = {**reusable, "reused": True, "usage": None}
        s["notes"].append("照片、顺序和文风不变，复用上一轮配文。输入「重写文案」可换一版。")
    elif (job.action == "layout" or s["planning"].get("lock_only")) and reusable:
        draft = {**reusable, "reused": True, "usage": None}
    else:
        old = previous.get("caption", "") if job.action == "caption" else ""
        if s.get("progress") and not s["offline"] and job.action == "post":
            names = "、".join(Path(row["image_path"]).name for row in s["ordered"])
            s["progress"](f"已选好 {names}。正在准备文案，可先查看 {s['out'] / 'selection.json'}")
        draft = generate(s["ordered"], job.tone, s["offline"], old, story=s.get("story"))
        if draft.get("note"):
            s["notes"].append(draft["note"])
    write_json(s["out"] / "caption.json", draft)
    return {"caption": draft, "notes": s["notes"]}


def render(s):
    from src.modules.preferences import matches

    job, rows = s["job"], s["ordered"]
    layout = job.layout if job.layout != "auto" else ("grid" if len(rows) == 9 else "flow")
    payload = {
        "selected_images": [r["image_id"] for r in rows],
        "preserve_frame": [r["image_id"] for r in rows if matches(r, "合照")],
        "aesthetic_results": rows,
        "caption_limit": caption_limit(job.tone),
        "draft": {key: s["caption"][key] for key in ("caption", "evidence")},
    }
    write_json(s["out"] / "compose.json", payload)
    if job.action == "caption":
        prior = Path(s["previous"]["out"]) / "post"
        dest = s["out"] / "post"
        if (prior / "collage.png").is_file():
            dest.mkdir()
            shutil.copyfile(prior / "collage.png", dest / "collage.png")
            if (prior / "tiles").is_dir():
                shutil.copytree(prior / "tiles", dest / "tiles")
            with Image.open(dest / "collage.png") as collage:
                captioned_image(collage, s["caption"]["caption"]).save(
                    dest / "post.png", compress_level=2
                )
            (dest / "caption.txt").write_text(s["caption"]["caption"] + "\n", encoding="utf8")
            return {"message": str(dest / "post.png")}
    result = compose(payload, s["out"] / "post", layout=layout, fit=job.fit)
    if list(result["layout"]) != payload["selected_images"]:
        raise ValueError("导出顺序与最终入选顺序不一致")
    return {"message": str(s["out"] / "post/post.png")}


LABELS = {
    "plan": "理解需求",
    "scan": "按元数据预筛",
    "assess": "读取缓存与分析照片",
    "select": "校验约束并选片",
    "reuse": "核对上轮入选照片",
    "arrange": "整理顺序与描述",
    "write": "准备配文",
    "render": "导出成品",
}


def instrument(fn):
    def node(s):
        if s.get("progress"):
            s["progress"](LABELS[fn.__name__])
        start = perf_counter()
        try:
            result = fn(s)
        except Clarify as exc:
            result = {"status": "clarify", "message": str(exc)}
        except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
            result = {"status": "blocked", "message": str(exc)}
        step = {"node": fn.__name__, "seconds": round(perf_counter() - start, 3)}
        if fn is assess and "rows" in result:
            step.update(
                candidates=len(result["rows"]),
                index_hits=sum(r.get("cache_hit", {}).get("index", False) for r in result["rows"]),
                score_hits=sum(r.get("cache_hit", {}).get("score", False) for r in result["rows"]),
                vision_hits=sum(r.get("cache_hit", {}).get("vision", False) for r in result["rows"]),
            )
        return {**result, "trace": s["trace"] + [step]}

    return node


def route(s):
    if s["status"] != "ok":
        return END
    step = s["trace"][-1]["node"]
    action = s["job"].action
    if step == "plan":
        return "reuse" if action in ("caption", "layout") or s["planning"].get("lock_only") else "scan"
    if step == "assess" and action == "assess":
        return END
    if step in ("select", "reuse") and action == "select":
        return END
    return {
        "scan": "assess",
        "assess": "select",
        "select": "arrange",
        "reuse": "arrange",
        "arrange": "write",
        "write": "render",
        "render": END,
    }[step]


@lru_cache(maxsize=1)
def graph():
    builder = StateGraph(State)
    for fn in (plan, scan, assess, select, reuse, arrange, write, render):
        builder.add_node(fn.__name__, instrument(fn))
        builder.add_conditional_edges(fn.__name__, route)
    builder.add_edge(START, "plan")
    return builder.compile()


def run_agent(
    query: str,
    *,
    session="default",
    photos=None,
    offline=False,
    preview=False,
    fresh=False,
    progress=None,
    on_context=None,
):
    """One conversational turn. Return a JSON-serializable report with the artifact directory."""
    if not re.fullmatch(r"[\w-]{1,64}", session) or not query.strip():
        raise ValueError("请提供需求和有效会话名（1–64 个字母、汉字、数字、下划线或短横线）。")
    album = Path(photos or ROOT / "photos").resolve()
    folder = SESSIONS / session
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(folder / ".lock"), timeout=0):
            current = folder / "current.json"
            failed_path = folder / "failed.json"
            failed = {}
            if not fresh and failed_path.is_file():
                failed = json.loads(failed_path.read_text(encoding="utf8"))
                if failed["album"] != str(album):
                    failed = {}
            pending_path = folder / "pending.json"
            pending = ""
            question_text = ""
            if not fresh and pending_path.is_file():
                question = json.loads(pending_path.read_text(encoding="utf8"))
                if question["album"] == str(album):
                    pending = question["query"]
                    question_text = question.get("assistant", "")
            previous = {}
            if not fresh and current.exists():
                previous = json.loads(current.read_text(encoding="utf8"))
                if previous["album"] != str(album):
                    previous = {}
            out = folder / datetime.now(SHANGHAI).strftime("%Y%m%d_%H%M%S_%f")
            history = [] if fresh else recent_turns(folder, album)
            boundary = next((t["id"] for t in history if t["fresh"] and t["status"] != "preview"), "")
            if previous and boundary > Path(previous["out"]).name:
                previous = {}
            activity = []
            context_view = {}

            def publish(message):
                if message not in activity:
                    activity.append(message)
                if progress:
                    progress(message)

            if out.exists():
                from uuid import uuid4

                out = folder / (out.name + "_" + uuid4().hex[:8])
            out.mkdir()
            if re.fullmatch(
                r"(?:撤销|撤回|回退|回到)(?:刚才的修改|上一步|上一次|上一版|上一轮)?[。！!]?",
                query.strip(),
            ):
                parent = previous.get("parent")
                target = {}
                if parent and Path(parent).resolve().parent == folder.resolve():
                    checkpoint = Path(parent) / "checkpoint.json"
                    if checkpoint.is_file():
                        target = json.loads(checkpoint.read_text(encoding="utf8"))
                if target and target["album"] == str(album):
                    reuse({"previous": target, "job": Job.parse_obj(target["job"])})
                    if not preview:
                        write_json(current, target)
                        pending_path.unlink(missing_ok=True)
                        failed_path.unlink(missing_ok=True)
                    msg = (
                        "可恢复至：" if preview else "已恢复上一版，历史文件仍保留。\n"
                    ) + result_location(target, {})
                else:
                    msg = "当前会话没有可恢复的上一版。"
                info = {
                    "query": query,
                    "out": str(out),
                    "album": str(album),
                    "status": "info",
                    "message": msg,
                    "trace": [],
                    "notes": [],
                    "ordered": [],
                    "caption": None,
                    "job": None,
                    "groups": {},
                    "reasons": {},
                    "planning": None,
                    "fresh": fresh,
                    "parent": previous.get("out"),
                }
                write_json(out / "turn.json", info)
                return info
            privacy_path = folder / "local_only.json"
            local_only = bool(PRIVATE.search(query)) or (
                not fresh
                and privacy_path.exists()
                and json.loads(privacy_path.read_text(encoding="utf8"))["album"] == str(album)
            )
            if not preview:
                if local_only:
                    write_json(privacy_path, {"album": str(album)})
                elif fresh:
                    privacy_path.unlink(missing_ok=True)
            state = graph().invoke(
                {
                    "query": query.strip(),
                    "previous": previous,
                    "failed": failed,
                    "album": album,
                    "pending": pending,
                    "question": question_text,
                    "history": history,
                    "context_view": context_view,
                    "on_context": on_context,
                    "offline": offline or local_only,
                    "preview": preview,
                    "out": out,
                    "trace": [],
                    "notes": [],
                    "status": "ok",
                    "progress": publish,
                }
            )
            job = state.get("job")
            reasons = previous.get("reasons", {})
            groups = previous.get("groups", {})
            if "selection" in state:
                reasons = {p["image_id"]: p["reason"] for p in state["selection"]["selected"]}
                groups = {
                    p["image_id"]: p["group"]
                    for p in state["selection"]["selected"]
                    if job.request.groups
                }
            report = {
                "status": state["status"],
                "query": query,
                "album": str(album),
                "out": str(out),
                "reasons": reasons,
                "groups": groups,
                "preferences": state.get("selection", {}).get(
                    "preferences", previous.get("preferences", [])
                ),
                "message": state.get("message", ""),
                "trace": state["trace"],
                "notes": (
                    ["本会话仅本地处理，不调用外部接口。使用 /new 可开始新任务。"] if local_only else []
                )
                + state["notes"],
                "planning": state.get("planning"),
                "job": json.loads(job.json()) if job else None,
                "ordered": state.get("ordered", []),
                "story": state.get("story"),
                "caption": state.get("caption"),
                "parent": previous.get("out"),
                "activity": activity,
                "fresh": fresh,
                "context": context_view,
            }
            report["reply"] = assistant_reply(report)
            write_json(out / "turn.json", report)
            if preview or report["status"] == "info":
                return report
            if fresh:
                pending_path.unlink(missing_ok=True)
                failed_path.unlink(missing_ok=True)
            if report["status"] == "blocked" and job:
                pending_path.unlink(missing_ok=True)
                write_json(
                    failed_path,
                    {key: report[key] for key in ("album", "job", "message", "out", "query")},
                )
            elif (report.get("planning") or {}).get("failed_query"):
                pending_path.unlink(missing_ok=True)
                write_json(
                    failed_path,
                    {
                        "album": str(album),
                        "out": str(out),
                        "message": report["message"],
                        "query": report["planning"]["failed_query"],
                        "planning_failed": True,
                    },
                )
            if report["status"] == "clarify":
                write_json(
                    pending_path,
                    {
                        "album": str(album),
                        "query": (pending + "\n" + query).strip(),
                        "assistant": report["reply"],
                    },
                )
            if report["status"] == "ok":
                pending_path.unlink(missing_ok=True)
                failed_path.unlink(missing_ok=True)
                if job.action != "assess":
                    # Authorization to fill a shortage applies to this selection only.
                    saved_job = dict(report["job"], replace=[], keep=[], swap=[], append=False, fill=0)
                    selection = state.get("selection", {})
                    saved = dict(report, job=saved_job)
                    if selection.get("filled"):
                        # Editing uses actual slots. A rerun can rediscover the missing subject.
                        saved["retry_job"] = dict(saved_job, fill=job.fill)
                        saved["job"] = dict(
                            saved_job,
                            request=dict(saved_job["request"], groups=selection["request"]["groups"]),
                        )
                    write_json(out / "checkpoint.json", saved)
                    write_json(current, saved)
            return report
    except Timeout:
        raise ValueError("这个会话正在处理上一条请求，请稍后再试。") from None
