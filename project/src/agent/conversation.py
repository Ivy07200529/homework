"""Read the same recent exchanges for planning and the web conversation."""

import json


def assistant_reply(report):
    if report.get("reply"):
        return report["reply"]
    if report["status"] == "preview":
        job = report.get("job") or {}
        request = job.get("request") or {}
        if job.get("action") == "assess":
            return "计划为相册评分。可展开检查计划。"
        if job.get("action") in ("caption", "layout"):
            return "计划复用已选照片并调整配文或排版。可展开检查计划。"
        groups = "、".join(f"{g['theme']} {g['count']} 张" for g in request.get("groups", []))
        return (
            f"计划选 {request.get('count', '若干')} 张。"
            + (f"分组为 {groups}。" if groups else "")
            + "可展开检查计划。"
        )
    if report["status"] != "ok":
        return report.get("message") or "当前要求未完成。"
    rows = report.get("ordered") or []
    if not rows:
        return "评分完成，分析记录已保存。"
    action = (report.get("job") or {}).get("action")
    if (report.get("planning") or {}).get("lock_only"):
        return report["message"]
    if action == "layout" or (report.get("job") or {}).get("swap"):
        return f"已调整 {len(rows)} 张照片的顺序或排版。"
    caption = (report.get("caption") or {}).get("caption")
    if action == "caption":
        return f"已更新配文\n{caption or ''}"
    avg = sum(row["aesthetic_score"] for row in rows) / len(rows)
    message = f"已选出 {len(rows)} 张照片，平均审美分 {avg:.2f}。"
    return message + (f"\n配文 · {caption}" if caption else "")


def recent_turns(folder, album, limit=8):
    turns = []
    for path in sorted(folder.glob("*/turn.json"), reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if report.get("album") != str(album):
            continue
        job = report.get("job")
        turns.append(
            {
                "id": path.parent.name,
                "user": report["query"],
                "assistant": assistant_reply(report),
                "status": report["status"],
                "plan": job if report["status"] == "preview" else None,
                "trace": report.get("trace", []),
                "activity": report.get("activity", []),
                "notes": report.get("notes", []),
                "preferences": report.get("preferences", []),
                "fresh": report.get("fresh", False),
                "context": report.get("context"),
            }
        )
        if len(turns) >= limit or report.get("fresh") and report["status"] != "preview":
            break
    return list(reversed(turns))


def planning_history(turns):
    return [
        {
            "user": t["user"][:1000],
            "assistant": t["assistant"][:1000],
            "status": t["status"],
            **({"preview": t["plan"]} if t["plan"] else {}),
        }
        for t in turns
    ]
