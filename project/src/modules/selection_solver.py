"""Local greedy and binary optimization over eligible (photo, group) pairs."""
from itertools import combinations
import numpy as np


def greedy(edges, required, k, values, sims, gamma):
    remaining = list(edges)
    chosen, trace = [], []
    for _ in range(k):
        forced = [e for e in remaining if e[0] in required]
        scores = {}
        for edge in forced or remaining:
            similarity = 0.
            if gamma and chosen:
                similarities = [sims[edge[0], j] for j, _ in chosen]
                similarity = max(similarities) if gamma < 0 else np.mean(similarities)
            scores[edge] = (float(values[edge] + gamma * similarity), float(similarity))
        winner = max(scores, key=lambda e: scores[e][0])
        remaining.remove(winner)
        chosen.append(winner)
        trace.append(scores[winner])
    return chosen, trace


def optimize(edges, required, counts, bounds, values, sims, gamma, goals=()):
    """Use pair variables for mean within-set similarity; no duplicate assignments."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    by_photo = {}
    by_group = [[] for _ in counts]
    for idx, (i, g) in enumerate(edges):
        by_photo.setdefault(i, []).append(idx)
        by_group[g].append(idx)
    objective = [-float(values[e]) for e in edges]
    rr, cc, vv, lower, upper = [], [], [], [], []

    def add(indices, lo, hi, pair=None):
        for idx in indices:
            rr.append(len(lower))
            cc.append(idx)
            vv.append(1.)
        if pair is not None:
            rr.append(len(lower))
            cc.append(pair)
            vv.append(-1.)
        lower.append(lo)
        upper.append(hi)

    for indices, count in zip(by_group, counts):
        add(indices, count, count)
    for i, indices in by_photo.items():
        add(indices, int(i in required), 1)
    for definite, possible, low, high in bounds:
        add([j for i in definite for j in by_photo.get(i, [])], low, np.inf)
        if high is not None:
            add([j for i in possible for j in by_photo.get(i, [])], 0, high)

    k = sum(counts)
    # One continuous coverage variable per goal, bounded by selected hits and target.
    # Integral photo assignments make its optimum integral. Avoidance costs each hit.
    for ids, target, weight in goals:
        indices = [j for i in ids for j in by_photo.get(i, [])]
        if not indices:
            continue
        if weight < 0:
            for idx in indices:
                objective[idx] -= weight
        else:
            variable = len(objective)
            objective.append(-weight * target)
            add(indices, 0, np.inf, variable)
            vv[-1] = -float(target)
    if gamma and k > 1:
        incident = {i: [] for i in by_photo}
        for i, j in combinations(by_photo, 2):
            pair = len(objective)
            incident[i].append(pair)
            incident[j].append(pair)
            objective.append(-2 * gamma * float(sims[i,j]) / (k-1))
            add(by_photo[i], 0, np.inf, pair)
            add(by_photo[j], 0, np.inf, pair)
            add(by_photo[i]+by_photo[j], -np.inf, 1, pair)
        # A selected photo belongs to exactly k-1 selected pairs. These equalities
        # tighten the LP relaxation without changing any feasible integer solution.
        for i, pairs in incident.items():
            row = len(lower)
            for idx in by_photo[i]:
                rr.append(row)
                cc.append(idx)
                vv.append(1 - k)
            add(pairs, 0, 0)
    matrix = coo_matrix((vv, (rr,cc)), shape=(len(lower),len(objective))).tocsc()
    # Continuous pair variables are exact once the assignments are integral.
    integer = np.zeros(len(objective))
    integer[:len(edges)] = 1
    solution = milp(objective, integrality=integer, bounds=Bounds(0,1),
                    constraints=LinearConstraint(matrix,lower,upper),
                    options={"time_limit": 30.})
    if solution.status == 2:
        return [], []
    if solution.x is None or solution.status not in (0,1):
        raise RuntimeError(f"整数规划未返回可行解: {solution.message}")
    chosen = [e for idx,e in enumerate(edges) if solution.x[idx] > .5]
    scored = {}
    for e in chosen:
        peers = [sims[e[0],j] for j,_ in chosen if j != e[0]] if gamma else []
        sim = float(np.mean(peers)) if peers else 0.
        scored[e] = (float(values[e] + gamma*sim),sim)
    chosen.sort(key=lambda e: (e[1], -scored[e][0]))
    return chosen, [scored[e] for e in chosen]
