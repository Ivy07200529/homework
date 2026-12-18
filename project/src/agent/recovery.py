"""Relax only the missing group slots explicitly authorized by the user."""

from secrets import randbits

from src.modules.local_selection import LocalSelection
from src.modules.selection_request import Filters, Group


def fill_shortages(rows, result, task, limit, mode):
    shortages = result["group_shortages"]
    total = sum(shortages.values())
    if not total:
        result["unmet_constraints"].append("没有可单独放宽的题材缺口，请检查硬条件、配额或候选重叠")
        return result
    if total > limit:
        result["unmet_constraints"].append(f"共缺 {total} 张，仅获准补 {limit} 张")
        return result
    relaxed = task.copy(deep=True)
    for group in relaxed.groups:
        group.count -= shortages.get(group.theme, 0)
    relaxed.groups = [group for group in relaxed.groups if group.count]
    label = "随机补位"
    while any(group.theme == label for group in relaxed.groups):
        label += "图"
    relaxed.groups.append(Group(theme=label, count=total, filters=Filters(category="不限")))
    relaxed.seed = randbits(32)
    solver = LocalSelection(rows, relaxed.dict(), reasoning_mode=mode)
    retry = solver.run(random_group=len(relaxed.groups) - 1)
    if retry["constraints_satisfied"]:
        retry["filled"] = shortages
    retry["original_unmet_constraints"] = result["unmet_constraints"]
    return retry
