"""Text-only Moments planner. Run from project with python -m src.moment --help."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from src import ROOT
from src.modules.album import check_similarity, choose_draft, plan_moment
from src.modules.caption import plan_caption


def read_input(path):
    """Accept the selection state, an assessment list, or filename-tab-caption lines."""
    data = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        payload = json.loads(data)
        if isinstance(payload, list):
            return {"selected_images": [r["image_id"] for r in payload],
                    "aesthetic_results": payload}
        if not isinstance(payload, dict):
            raise ValueError("需要选片对象或评分列表")
        return payload
    captions = {}
    for line in data.splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition("\t")
        if not key.strip() or not value.strip() or key in captions:
            raise ValueError("每行需要一个唯一 ID、制表符和描述")
        captions[key] = value.strip()
    return {"selected_images": list(captions), "text_by_id": captions}


def clip_similarity(sentences):
    import clip
    import torch
    model, _ = clip.load("ViT-B/32", device="cpu", jit=False,
                         download_root=str(ROOT / ".local" / "clip"))
    with torch.inference_mode():
        tokens = clip.tokenize(sentences, truncate=True)
        vectors = torch.nn.functional.normalize(model.encode_text(tokens).float(), dim=-1)
        return (vectors @ vectors.T).numpy()


_STOP = set("a an the in with on at and of or by to from is are this that his her "
            "as behind near next under over around beside front wearing stands standing "
            "young man woman person people photo picture image shows".split())


def _terms(fact):
    tokens = {tag.casefold() for tag in fact["tags"]}
    text = fact["description"].casefold()
    words = re.findall("[a-z]+", text)
    tokens.update(w for w in words if len(w) >= 3)
    tokens.update(a + " " + b for a, b in zip(words, words[1:])
                  if min(len(a), len(b)) >= 3 and a not in _STOP and b not in _STOP)
    for word in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.update(word[i:i+2] for i in range(len(word)-1))
    return tokens - _STOP


def _words(terms):
    """Binary TF-IDF cosine. Also useful with Chinese labels and no installed CLIP."""
    counts = Counter(k for row in terms for k in row)
    weights = {key: np.log(10 / (n + 1)) + 1 for key, n in counts.items()}
    vectors = np.array([[w if k in row else 0.0 for k, w in weights.items()] for row in terms],
                       dtype=float)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    return vectors @ vectors.T


def _focus(ids, terms, similarity, preferred):
    """Reward specific shared details in different contexts, even in just two shots."""
    counts = Counter(k for row in terms for k in row)
    choices = []
    for i, j in combinations(range(9), 2):
        common = terms[i] & terms[j]
        for word in sorted(common):
            if word not in preferred and (word in {"一张", "一个", "画面", "照片", "背景", "前景", "一名"}
                                          or re.search("[的了和着在有是与]", word)):
                continue
            if counts[word] > 4 and word not in preferred:
                continue
            context = (terms[i] | terms[j]) - common
            variation = len(context) / len(terms[i] | terms[j])
            score = 2 / counts[word] + 0.4 * variation + 0.3 * similarity[i, j]
            score += 0.8 * (word in preferred) + 0.12 * (" " in word)
            choices.append((score, {"term": word, "evidence": [ids[i], ids[j]]}))
    return max(choices, key=lambda item: item[0])[1] if choices else None


def _visual_affinity(records):
    """Use existing attributes only for layout, never as copywriting evidence."""
    features = []
    for row in records:
        attrs = (row.get("attributes") or {}) if isinstance(row, dict) else {}
        tags = set()
        for field in ("dominant_colors", "shot_type", "visual_elements", "composition"):
            values = attrs.get(field)
            for value in values if isinstance(values, list) else [values]:
                if value and value != "unknown":
                    tags.add((field, value))
        features.append(tags)
    return _words(features)


def _local_copy(order, focus):
    if not focus:
        return {"caption": "正中间那张，想多看一会儿。",
                "evidence": [order[4]], "positions": {order[4]: 5}}
    pair = sorted(focus["evidence"], key=order.index)
    positions = {k: order.index(k)+1 for k in pair}
    first, second = ["一二三四五六七八九"[p-1] for p in positions.values()]
    term = focus["label"]
    if term:
        line = f"图{first}的{term}，图{second}里也有。"
    elif re.fullmatch(r"[a-z]+ [a-z]+", focus["term"]):
        line = f"图{first}和图{second}的接头暗号是「{focus['term']}」。"
    else:
        line = f"翻到图{second}，又回去看了一眼图{first}。"
    return {"caption": line, "evidence": pair, "positions": positions}


def make_moment(state, *, encoder=clip_similarity, writer=None, keep_order=False):
    """Return one post. A writer can be injected by the Agent after ordering."""
    ids = state["selected_images"]
    if not isinstance(ids, list) or len(ids) != 9:
        raise ValueError("每条朋友圈需要恰好九个 ID")
    records = {r["image_id"]: r for r in state.get("aesthetic_results", [])
               if r.get("status") != "error"}
    records.update(state.get("text_by_id", {}))
    plan = plan_caption(ids, records)
    if plan["missing_ids"]:
        raise ValueError(f"入选照片缺少文字 {plan['missing_ids']}")
    facts = plan["facts"]
    terms = [_terms(f) for f in facts]
    sentences = [" ".join([f["description"], *f["tags"]]).strip() for f in facts]
    similarity = _words(terms) if encoder is None else check_similarity(encoder(sentences))
    preferred = state.get("preferred_terms", [])
    if isinstance(preferred, str):
        preferred = re.split("[,，、]", preferred)
    preferred = {t.strip().casefold() for t in preferred}
    cues = {k: dict(state.get("observations", {}).get(k, {})) for k in ids}
    focus = _focus(ids, terms, similarity, preferred)
    if focus:
        keys = focus["evidence"]
        term = focus["term"]
        focus["label"] = state.get("term_labels", {}).get(term)
        if re.fullmatch(r"[\u4e00-\u9fff]{2,8}", term) and all(
                term in facts[ids.index(k)]["tags"] for k in keys):
            focus["label"] = term
        for key in keys:
            cues[key]["echo"] = [*cues[key].get("echo", []), focus["term"]]
    layout_scores = similarity + 0.1 * _visual_affinity([records[k] for k in ids])
    layout = plan_moment(ids, layout_scores, observations=cues, keep_order=keep_order)
    order = layout["order"]
    draft = choose_draft(order, state.get("drafts", []), cues)
    source = "draft"
    if not draft and writer:
        ordered = [facts[ids.index(k)] for k in order]
        generated = writer(ordered, layout["groups"], focus)
        draft = choose_draft(order, generated, cues)
        source = "writer"
    if not draft:
        draft = choose_draft(order, [_local_copy(order, focus)], cues)
        source = "local"
    if not draft:
        raise ValueError("文案引用的图片缺少依据")
    return {**layout, **draft, "focus": focus, "source": source}


def main():
    parser = argparse.ArgumentParser(description="九条文字生成一条朋友圈，无需照片路径")
    parser.add_argument("input", type=Path, help="选片 JSON 或 ID 与描述用制表符分隔的文本")
    parser.add_argument("--encoder", choices=("clip", "words"), default="clip")
    parser.add_argument("--write", action="store_true", help="调用配置的 Responses API 写文案")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "moment.json")
    args = parser.parse_args()
    writer = None
    if args.write:
        from src.models.moment_writer import write_drafts
        writer = write_drafts
    try:
        if args.input.resolve() == args.out.resolve():
            raise ValueError("输入和输出路径必须不同")
        post = make_moment(read_input(args.input), writer=writer,
                           encoder=clip_similarity if args.encoder == "clip" else None)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(post, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, KeyError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(post["caption"])
    print(args.out)


if __name__ == "__main__":
    main()
