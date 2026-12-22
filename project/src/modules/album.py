"""Arrange one nine-photo Moments post. Only IDs and similarities are required."""
from functools import lru_cache
from itertools import combinations, permutations
import re

import numpy as np


@lru_cache(maxsize=1)
def _layouts():
    # 362880 x 9 bytes. Reuse across requests without keeping Python tuples.
    return np.fromiter(permutations(range(9)), dtype=np.dtype((np.int8, 9)),
                       count=362880)


def check_similarity(values):
    array = np.asarray(values, dtype=float)
    if array.shape != (9, 9) or not np.isfinite(array).all() or not np.allclose(array, array.T):
        raise ValueError("需要与九个 ID 对应的对称相似度矩阵")
    return array


def _distance(i, j):
    return abs(i // 3 - j // 3) + abs(i % 3 - j % 3)


def _groups(order, similarity):
    """Compare contiguous scene boundaries in reading order, independent of rows."""
    values = similarity[np.triu_indices(9, 1)]
    baseline = values.mean()
    # Prefer one group when contrasts are weak. Each additional cut has a cost.
    best, cuts = 0., ()
    for count in range(1, 4):
        for split in combinations(range(2, 8), count):
            edges = (0, *split, 9)
            if min(b-a for a, b in zip(edges, edges[1:])) < 2:
                continue
            gain = -0.04 * count
            for a, b in zip(edges, edges[1:]):
                gain += sum(similarity[i, j] - baseline
                            for i, j in combinations(range(a, b), 2)) / 9
            if gain > best:
                best, cuts = gain, split
    return [order[a:b] for a, b in zip((0, *cuts), (*cuts, 9))]


_DIGITS = "一二三四五六七八九"
_REFERENCE = re.compile(r"(?:图\s*([0-9一二三四五六七八九十]+)|第\s*([0-9一二三四五六七八九十]+)\s*张)")


def mentions_number(text):
    return bool(_REFERENCE.search(text))


def bind_references(order, draft, *, previous_order=None):
    """Bind literal figure numbers to evidence IDs and move them with swapped photos."""
    before = previous_order if previous_order is not None else order
    positions = {}

    def replace(match):
        raw = match[1] or match[2]
        if len(raw) != 1 or raw not in _DIGITS + "123456789":
            raise ValueError("图号应在 1 到 9 之间")
        old = int(raw) if raw.isdigit() else _DIGITS.index(raw) + 1
        if old > len(before) or before[old-1] not in draft["evidence"]:
            raise ValueError("文案中的图号缺少对应的照片依据")
        key = before[old-1]
        if draft.get("positions", {}).get(key, old) != old or key not in order:
            raise ValueError("文案引用的照片已经变更")
        new = order.index(key) + 1
        if new > 9:
            raise ValueError("照片已移出九宫格")
        positions[key] = new
        return match[0].replace(raw, str(new) if raw.isdigit() else _DIGITS[new-1])

    text = _REFERENCE.sub(replace, draft["caption"])
    return {**draft, "caption": text, "positions": positions}


def choose_draft(order, drafts, observations=None):
    """Validate evidence and explicit references against the final reading order."""
    positions = {key: i + 1 for i, key in enumerate(order)}
    for option in drafts:
        if not isinstance(option, dict):
            continue
        evidence, text = option.get("evidence"), option.get("caption")
        if not isinstance(text, str) or not text.strip() or not isinstance(evidence, list):
            continue
        if not evidence or any(not isinstance(k, str) or k not in positions or
                               (observations or {}).get(k, {}).get("missing") for k in evidence):
            continue
        expected = option.get("positions", {})
        if not isinstance(expected, dict) or any(
                k not in evidence or positions[k] != v for k, v in expected.items()):
            continue
        # Explicit figure numbers require an ID binding. Never silently reuse a stale line.
        try:
            refs = bind_references(order, option)["positions"]
        except ValueError:
            continue
        if not refs.keys() <= expected.keys():
            continue
        adjacent = option.get("adjacent")
        if adjacent:
            if not isinstance(adjacent, list) or len(adjacent) != 2 or any(
                    k not in evidence for k in adjacent):
                continue
            if _distance(*(positions[k] - 1 for k in adjacent)) != 1:
                continue
        if option.get("last") and order[-1] != option["last"]:
            continue
        if option.get("first_row") and set(order[:3]) != set(option["first_row"]):
            continue
        return {"caption": text.strip(), "evidence": evidence, "positions": expected}
    return None


def plan_moment(ids, text, visual=None, *, observations=None, drafts=(), keep_order=False):
    """Return a permutation, three physical rows and flexible narrative groups."""
    if (isinstance(ids, str) or len(ids) != 9
            or any(not isinstance(k, str) or not k.strip() for k in ids) or len(set(ids)) != 9):
        raise ValueError("一条九宫格朋友圈需要九个不同的 ID")
    observations = observations or {}
    features = [observations.get(key, {}) for key in ids]
    similarity = check_similarity(text)
    if visual is not None:
        similarity = 0.55 * similarity + 0.45 * check_similarity(visual)

    layouts = np.arange(9)[None, :] if keep_order else _layouts()
    series = similarity.copy()
    neighbors = similarity.copy()
    for i, j in combinations(range(9), 2):
        left, right = features[i], features[j]
        if left.get("series") and left["series"] == right.get("series"):
            series[i, j] += 0.45
            series[j, i] += 0.45
        if set(left.get("echo", [])) & set(right.get("echo", [])):
            neighbors[i, j] += 0.85
            neighbors[j, i] += 0.85

    score = np.zeros(len(layouts))
    for i, j in combinations(range(9), 2):
        a, b = layouts[:, i], layouts[:, j]
        if i // 3 == j // 3:
            score += series[a, b]
        if _distance(i, j) == 1:
            score += 0.65 * neighbors[a, b]
        if j == i + 1:
            score += 0.4 * series[a, b]
    for role, slots in (("opening", [0, 1, 2]), ("pivot", [4]), ("closing", [8])):
        mask = np.array([bool(f.get(role)) for f in features])
        for slot in slots:
            score += 0.75 * mask[layouts[:, slot]]
    best = layouts[np.argmax(score.round(8))]
    order = [ids[i] for i in best]
    groups = _groups(order, series[np.ix_(best, best)])
    chosen = choose_draft(order, drafts, observations)
    return {"order": order, "rows": [order[i:i+3] for i in range(0, 9, 3)],
            "groups": groups, **(chosen or {"caption": None, "evidence": [], "positions": {}})}
