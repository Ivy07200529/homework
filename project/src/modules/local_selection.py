"""V2.0: operate only on assessment data, local Chinese-CLIP and user rules."""
import hashlib
import math
import random
from itertools import combinations
from pathlib import Path

import numpy as np

from src.modules import selection as clip
from src.modules import preferences
from src.modules.selection_request import WEIGHTS, Request, eligibility
from src.modules.selection_solver import greedy, optimize


def normalize(values):
    span = np.ptp(values)
    return (values - values.min()) / span if span else np.ones_like(values)


def prepare(assessments):
    rows, skipped, seen = [], [], set()
    for r in assessments:
        uid = r.get("image_id")
        score = r.get("aesthetic_score")
        p = Path(r.get("image_path") or "")
        reason = None
        if not uid or r.get("status") == "error" or not isinstance(score,(float,int)) or not math.isfinite(score):
            reason = "missing_id_or_score"
        elif not p.is_file():
            reason = "missing_file"
        elif uid in seen:
            reason = "duplicate"
        else:
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != uid:
                    reason = "image_changed_reassess"
        if reason:
            skipped.append(dict(image_id=uid, image_path=str(p), reason=reason))
        else:
            seen.add(uid)
            rows.append(r)
    return rows, skipped


def resolve_ids(task, rows):
    # A filename is accepted only when unambiguous. JSON output uses full SHA-256.
    ids = {r["image_id"] for r in rows}

    def resolve(key):
        if key in ids:
            return key
        matches = [r["image_id"] for r in rows if Path(r["image_path"]).name == key]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"图片不存在、不可用或文件名不唯一: {key}")

    hard = task.hard_constraints
    hard.required_ids = list(dict.fromkeys(map(resolve, hard.required_ids)))
    hard.excluded_ids = list(dict.fromkeys(map(resolve, hard.excluded_ids)))
    for filt in [hard]+[g.filters for g in task.groups+task.quotas]:
        if filt.allowed_ids is not None:
            filt.allowed_ids = list(map(resolve, filt.allowed_ids))
    if task.reference_id:
        task.reference_id = resolve(task.reference_id)


class LocalSelection:
    def check(self, row, filters, soft=False):
        state, fields = eligibility(row, filters)
        if soft or state != "pass" or not filters.text_requirement:
            return state, fields
        verdict = self.reviews.get((row["image_id"], filters.text_requirement))
        state = verdict["status"] if verdict else "unknown"
        return state, [] if state == "pass" else [filters.text_requirement]

    def __init__(self, assessments, request, reasoning_mode="local", progress=None):
        if reasoning_mode not in ("local", "text", "fusion", "vision"):
            raise ValueError("未知选片模式")
        self.style_scores = []
        self.mode = reasoning_mode
        self.progress = progress
        self.reviews = {}
        self.usage = dict(text_calls=0, vision_calls=0)
        self.task = t = Request.parse_obj(request).copy(deep=True)
        if any(g.semantic_role == "style" for g in t.groups) and self.mode not in ("fusion", "vision"):
            raise ValueError("风格软评分需要 fusion 或 vision 模式")
        rows, self.skipped = prepare(assessments)
        self.pending, self.problems = [], []
        self.shortages = {}
        self.conflicts = []
        self.rows, self.edges, self.bounds = [], [], []
        self.counts = [g.count for g in t.groups] or [t.count]
        self.labels = [g.theme for g in t.groups] or [t.theme or "all"]
        self.ref = None
        self.required = set()
        self.images, self.texts = {}, {}
        self.matches = None
        self.sims = None
        self.subject_reviews = []
        try:
            resolve_ids(t, rows)
        except ValueError as exc:
            self.problems.append(str(exc))
            return
        hard = t.hard_constraints
        if reasoning_mode != "local" or any(f.text_requirement for f in [hard]+[x.filters for x in t.groups+t.quotas]):
            from src.modules.text_review import review
            self.reviews, self.usage = review(rows, t,cache_only=reasoning_mode=="local",progress=progress)
        if reasoning_mode == "vision":
            from src.modules.subject_review import review_shortages
            self.subject_reviews = review_shortages(self, rows, progress or (lambda _:None))
        for row in rows:
            uid = row["image_id"]
            if uid == t.reference_id:
                self.ref = row
            state, fields = self.check(row, hard)
            if uid in hard.excluded_ids:
                state, fields = "fail", ["excluded_ids"]
            if state != "pass":
                record = dict(image_id=uid, image_path=row["image_path"], scope="global",
                              status=state, fields=fields)
                self.skipped.append(record)
                if state == "unknown":
                    self.pending.append(record)
                continue
            i = len(self.rows)
            self.rows.append(row)
            if uid in hard.required_ids:
                self.required.add(i)
            if not t.groups:
                self.edges.append((i,0))
            for g,group in enumerate(t.groups):
                status, fields = self.check(row,group.filters,group.semantic_role == "style")
                if status == "pass":
                    self.edges.append((i,g))
                elif status == "unknown":
                    self.pending.append(dict(image_id=uid,scope=group.theme,fields=fields))
        eligible = {i for i,_ in self.edges}
        missing = set(hard.required_ids) - {self.rows[i]["image_id"] for i in eligible}
        if missing:
            self.problems.append("必选照片不符合条件或待确认: " + ", ".join(sorted(missing)))
        if len(self.required) > t.count:
            self.problems.append("必选照片超过总数")
        if len(eligible) < t.count:
            self.problems.append(f"可确认的不同照片只有 {len(eligible)} 张，需要 {t.count} 张")
        for g,label in enumerate(self.labels):
            num = sum(j == g for _, j in self.edges)
            if num < self.counts[g]:
                if t.groups:
                    self.shortages[label] = self.counts[g] - num
                self.problems.append(f"{label}: 需要 {self.counts[g]}，可确认 {num}，缺 {self.counts[g]-num}")
        for q in t.quotas:
            definite, possible = set(), set()
            for i in sorted(eligible):
                row = self.rows[i]
                state, fields = self.check(row, q.filters)
                if state == "pass":
                    definite.add(i)
                if state != "fail":
                    possible.add(i)
                if state == "unknown":
                    self.pending.append(dict(image_id=row["image_id"],scope=q.name,fields=fields))
            self.bounds.append((definite,possible,q.minimum,q.maximum))
            if len(definite) < q.minimum:
                self.problems.append(f"{q.name}: 下限 {q.minimum}，已确认 {len(definite)}")
        self.pool = sorted(eligible)
        if t.avoid_bursts and not self.problems:
            from src.modules.bursts import near_pairs
            for i,j in near_pairs(self.rows,self.pool,self.vector):
                self.conflicts.append([self.rows[i]["image_id"],self.rows[j]["image_id"]])
                self.bounds.append((set(),{i,j},0,1))
        self.provisional = set()
        if (self.mode == "vision" and not self.problems and t.weights()[1]
                and any(g.semantic_role == "style" for g in t.groups)):
            first = self.run()
            if first["constraints_satisfied"]:
                self.provisional = {(p["image_id"],p["group"]) for p in first["selected"]}
                self.matches = None
                self.style_scores = []

    def vector(self, row):
        uid = row["image_id"]
        if uid not in self.images:
            self.images[uid] = clip._image_vector(row)
        return self.images[uid]

    def text(self, value):
        if value not in self.texts:
            self.texts[value] = clip._text_vector(value)
        return self.texts[value]

    def features(self, need_pairs):
        t = self.task
        if need_pairs and self.sims is None:
            self.sims = np.eye(len(self.rows))
            for i,j in combinations(self.pool,2):
                self.sims[i,j] = self.sims[j,i] = self.vector(self.rows[i]) @ self.vector(self.rows[j])
        if self.matches is not None:
            return self.matches
        rel, raw = {}, {}
        for g in range(len(self.labels)):
            group = t.groups[g] if t.groups else None
            parts = [t.theme, group.theme if group else "", group.description if group else ""]
            parts.extend(t.soft_preferences.values())
            parts.extend(t.preferred_keywords)
            prompt = "，".join(x.strip() for x in parts if x.strip())
            ids = [i for i,j in self.edges if j == g]
            for i in ids:
                score = None
                if prompt or t.negative_themes:
                    vec = self.vector(self.rows[i])
                    score = float(vec @ self.text(prompt)) if prompt else 0.
                    if t.negative_themes:
                        score -= max(float(vec @ self.text(x)) for x in t.negative_themes)
                raw[i,g] = score
            scaled = normalize(np.array([raw[i,g] or 0. for i in ids]))
            for i, value in zip(ids,scaled):
                base = float(value) if raw[i,g] is not None else 0.
                attrs = self.rows[i].get("attributes") or {}
                matches = []
                for field,want in t.soft_preferences.items():
                    actual = attrs.get(field)
                    if actual and actual not in ("unknown", ["unknown"]):
                        matches.append(want in actual if isinstance(actual,list) else want == actual)
                description = self.rows[i].get("description")
                if description:
                    matches.extend(kw.casefold() in description.casefold() for kw in t.preferred_keywords)
                rel[i,g] = .8*base + .2*sum(matches)/len(matches) if matches else base
        if any(group.semantic_role == "style" for group in t.groups):
            from src.modules.style_review import fuse
            self.style_scores.extend(fuse(self, rel))
        self.matches = raw, rel
        return self.matches

    def run(self, method="adaptive", diagnostics=False, *, random_group=None):
        t = self.task
        a,b,c = {"adaptive": t.weights(), "fixed_g": WEIGHTS["balanced"],
                 "random": (0.,0.,0.), "top_k": (1.,0.,0.)}[method]
        grouped = bool(t.groups or self.bounds or t.preferences)
        result = dict(status="infeasible", method=method, reasoning_mode=self.mode,
                      solver="milp" if grouped else "greedy", request=t.dict(),
                      count=t.count, query=t.theme, weights=dict(quality=a,relevance=b,similarity=c),
                      constraints_satisfied=False, unmet_constraints=list(self.problems),
                      selected_ids=[], selected=[], selected_photos=[], pending_reviews=self.pending,
                      skipped=self.skipped, api_usage=self.usage, text_reviews=list(self.reviews.values()),
                      style_scores=self.style_scores, subject_reviews=self.subject_reviews, group_shortages=self.shortages,
                      near_duplicate_pairs=self.conflicts)
        if self.problems:
            return result
        goals = preferences.goals(t,self.rows,self.pool) if method == "adaptive" else []
        raw, rel = {}, {}
        reference = self.ref if method == "adaptive" and c else None
        gamma = 0. if reference else c
        if b or gamma or diagnostics:
            raw, rel = self.features(bool(gamma or diagnostics))
        ap = [row["aesthetic_score"] for row in self.rows]
        quality = dict(zip(self.pool,normalize(np.array([ap[i] for i in self.pool]))))
        rng = random.Random(t.seed)
        values, refs = {}, {}
        portraits = set()
        for edge in self.edges:
            i,g = edge
            if reference:
                refs[i] = float(self.vector(self.rows[i]) @ self.vector(reference))
            values[edge] = (rng.random() if method == "random" else
                            a*quality[i] + b*rel.get(edge,0.) + c*refs.get(i,0.))
            # A portrait should represent people before incidental pedestrians.
            if (method == "adaptive" and t.groups and t.groups[g].filters.category == "人物"
                    and "portrait" in ((self.rows[i].get("attributes") or {}).get("scene_types") or [])):
                portraits.add(edge)
                values[edge] += 1.
            if g == random_group:
                values[edge] = 0.
        if grouped:
            chosen, scores = optimize(self.edges,self.required,self.counts,self.bounds,
                                      values,self.sims,gamma,goals)
            if chosen and random_group is not None:
                # Freeze the confirmed assignments. Only draw from remaining feasible photos.
                edges = [e for e in self.edges if e in chosen or e[1] == random_group]
                for edge in edges:
                    if edge[1] == random_group:
                        values[edge] = rng.random()
                chosen, scores = optimize(edges,self.required,self.counts,self.bounds,values,None,0.)
        else:
            chosen, scores = greedy(self.edges,self.required,t.count,values,self.sims,gamma)
        if not chosen:
            if self.conflicts:
                result["unmet_constraints"].append("检测到近似连拍，减少张数或取消去重后重试")
            result["unmet_constraints"].append("分组、配额和必选条件无法同时满足；请检查候选重叠与待确认项")
            return result
        unique = {i for i,_ in chosen}
        result["preferences"] = preferences.audit(t,goals,unique)
        quotas = {q.name: dict(confirmed=len(unique & yes),possible=len(unique & maybe))
                  for q,(yes,maybe,_,_) in zip(t.quotas,self.bounds)}
        if not (len(unique) == len(chosen) == t.count and self.required <= unique
                and set(chosen) <= set(self.edges)
                and all(sum(j == g for _,j in chosen) == k for g,k in enumerate(self.counts))
                and all(len(unique & yes) >= lo and (hi is None or len(unique & maybe) <= hi)
                        for yes,maybe,lo,hi in self.bounds)):
            raise RuntimeError("结果未通过约束校验")
        for (i,g),(score,sim) in zip(chosen,scores):
            row = self.rows[i]
            reason = "必选" if i in self.required else {
                "random":"固定种子随机", "top_k":"审美排序", "fixed_g":"固定 G", "adaptive":t.selection_strategy
            }[method]
            if method != "random":
                reason += f"，审美贡献 {a*quality[i]:.3f}"
            if b:
                reason += f"，匹配贡献 {b*rel[i,g]:.3f}"
            if c:
                reason += "，鼓励相似" if c>0 else "，抑制重复"
                reason += f" {c*refs.get(i,sim):+.3f}"
            if (i,g) in portraits:
                reason += "，人物主体优先"
            if t.search_only:
                reason = f"CLIP 余弦相似度 {raw[i,g]:.3f}，仅供核对，非匹配概率"
            if g == random_group:
                reason = "原范围内随机补位，保留全局约束"
            matched = [p.term for p,(ids,_,w) in zip(t.preferences,goals) if i in ids and w>0]
            if matched:
                reason += "，命中偏好 " + "、".join(matched)
            if t.groups:
                reason = f"用于「{self.labels[g]}」，" + reason
            detail = dict(image_id=row["image_id"], image_path=row["image_path"], group=self.labels[g],
                          aesthetic_score=ap[i], quality=float(quality[i]), topic_similarity=raw.get((i,g)),
                          relevance=rel.get((i,g)), similarity=refs.get(i,sim) if c else None,
                          selection_score=score, reason=reason)
            result["selected"].append(detail)
            result["selected_ids"].append(row["image_id"])
            result["selected_photos"].append(row)
        topics = [raw[e] for e in chosen if raw.get(e) is not None]
        pairs = [self.sims[i,j] for i,j in combinations(sorted(unique),2)] if self.sims is not None else []
        result.update(status="success",constraints_satisfied=True,quota_counts=quotas,
                      clip_model=clip.CLIP_MODEL if self.images else None,
                      group_counts={label:sum(j == g for _,j in chosen)
                                    for g,label in enumerate(self.labels)},
                      metrics=dict(mean_AP=float(np.mean([ap[i] for i,_ in chosen])),
                                   mean_topic=float(np.mean(topics)) if topics else None,
                                   mean_pair_cos=float(np.mean(pairs)) if pairs else None))
        return result
