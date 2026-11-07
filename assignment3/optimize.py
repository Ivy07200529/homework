"""Tune optional agents on validation data, then evaluate once on held-out seeds.

Run from the parent directory: python assignment3/optimize.py
The original agents, main experiment, and original results are never overwritten.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__:
    from .main import (STATES, ACTIONS, PROJECT_DIR, evaluate_policy,
                       collect_random_episodes, markdown_table, save_figure)
    from .model_based import ModelBasedAgent
    from .q_learning import QLearningAgent
    from .optimized_agents import UncertaintyPenalizedAgent, ConservativeQLearningAgent
else:
    from main import (STATES, ACTIONS, PROJECT_DIR, evaluate_policy,
                      collect_random_episodes, markdown_table, save_figure)
    from model_based import ModelBasedAgent
    from q_learning import QLearningAgent
    from optimized_agents import UncertaintyPenalizedAgent, ConservativeQLearningAgent

import matplotlib.pyplot as plt
import numpy as np


def candidates():
    configs = [{"id": "MB baseline", "family": "mb_base", "kind": "mb", "penalty": 0.0}]
    configs += [{"id": f"MB penalty={weight:g}", "family": "mb_penalty", "kind": "mb",
                 "penalty": weight} for weight in (0.25, 1.0, 4.0)]
    configs.append({"id": "Q baseline", "family": "q_base", "kind": "q",
                    "alpha": 0.5, "weight": 0.0, "decay": None, "epochs": 1})
    for alpha in (0.05, 0.1, 0.2):
        configs.append({"id": f"Q alpha={alpha:g}", "family": "q_stable", "kind": "q",
                        "alpha": alpha, "weight": 0.0, "decay": None, "epochs": 1})
    for scale in (25, 100):
        configs.append({"id": f"Q decay={scale}", "family": "q_stable", "kind": "q",
                        "alpha": 0.5, "weight": 0.0, "decay": scale, "epochs": 1})
    for alpha in (0.05, 0.1, 0.2):
        for weight in (0.05, 0.2):
            configs.append({"id": f"CQL alpha={alpha:g} weight={weight:g}",
                            "family": "q_cql", "kind": "q", "alpha": alpha,
                            "weight": weight, "decay": None, "epochs": 1})
    for alpha in (0.05, 0.1):
        for weight in (0.0, 0.05):
            configs.append({"id": f"Replay alpha={alpha:g} weight={weight:g}",
                            "family": "q_replay", "kind": "q", "alpha": alpha,
                            "weight": weight, "decay": None, "epochs": 5})
    return configs


def train(config, data, seed):
    if config["id"] == "MB baseline":
        agent = ModelBasedAgent(STATES, ACTIONS)
        agent.learn_model(data)
        agent.run_value_iteration()
        updates = None
    elif config["kind"] == "mb":
        agent = UncertaintyPenalizedAgent(STATES, ACTIONS, penalty_scale=config["penalty"])
        agent.learn_model(data)
        agent.run_value_iteration()
        updates = None
    elif config["id"] == "Q baseline":
        agent = QLearningAgent(STATES, ACTIONS, seed=seed)
        agent.learn(data)
        updates = sum(map(len, data))
    else:
        agent = ConservativeQLearningAgent(
            STATES, ACTIONS, alpha=config["alpha"], seed=seed,
            conservative_weight=config["weight"], decay_visits=config["decay"],
        )
        agent.learn(data, epochs=config["epochs"], shuffle=config["epochs"] > 1)
        updates = agent.total_updates
    return agent, updates


def aggregate(records):
    metrics = [r["metrics"] for r in records]
    return {
        "mean_return": float(np.mean([m["mean_return"] for m in metrics])),
        "return_seed_std": float(np.std([m["mean_return"] for m in metrics], ddof=1)),
        "b3_time_fraction": float(np.mean([m["b3_time_fraction"] for m in metrics])),
        "b1_termination_rate": float(np.mean([m["b1_termination_rate"] for m in metrics])),
    }


def run_split(configs, train_seeds, eval_seeds, eval_episodes, phase):
    records = {config["id"]: [] for config in configs}
    for index, (train_seed, eval_seed) in enumerate(zip(train_seeds, eval_seeds)):
        print(f"{phase} dataset {index + 1}/{len(train_seeds)}: seed={train_seed}", flush=True)
        data = collect_random_episodes(n_episodes=2000, seed=train_seed)
        # Same full policy, same seed and env -> identical evaluation results.
        # Cache simulation only; independently train every candidate.
        evaluation_cache = {}
        for config in configs:
            started = time.perf_counter()
            agent, updates = train(config, data, train_seed)
            training_seconds = time.perf_counter() - started
            policy = tuple(agent.get_policy(s) for s in STATES)
            if policy not in evaluation_cache:
                evaluation_cache[policy] = evaluate_policy(agent, eval_episodes, eval_seed)
            records[config["id"]].append({
                "training_seed": train_seed, "evaluation_seed": eval_seed,
                "training_transitions": sum(map(len, data)), "q_updates": updates,
                "training_seconds": training_seconds,
                "policy": dict(zip(STATES, policy)),
                "metrics": evaluation_cache[policy].copy(),
            })
    return records


def select(configs, records):
    scores = {name: aggregate(rows) for name, rows in records.items()}
    selected = []
    selection_notes = {}
    for family in ("mb_base", "mb_penalty", "q_base", "q_stable", "q_cql", "q_replay"):
        options = [c for c in configs if c["family"] == family]
        baseline = "MB baseline" if family.startswith("mb") else "Q baseline"
        safe = [c for c in options if scores[c["id"]]["b1_termination_rate"]
                <= scores[baseline]["b1_termination_rate"] + 1e-12]
        pool = safe or options
        # Stable list order breaks exact ties, favoring the simpler/smaller
        # settings listed first. Risk filtering is validation-only, not a proof.
        winner = max(pool, key=lambda c: (scores[c["id"]]["mean_return"],
                                          -scores[c["id"]]["b1_termination_rate"]))
        selected.append(winner)
        selection_notes[family] = {
            "selected_id": winner["id"],
            "validation_risk_filter_passed": bool(safe),
            "diagnostic_only": not bool(safe),
        }
    q_options = [c for c in selected if c["kind"] == "q"
                 and selection_notes[c["family"]]["validation_risk_filter_passed"]]
    recommended = max(q_options, key=lambda c: scores[c["id"]]["mean_return"])
    return selected, scores, selection_notes, recommended["id"]


def paired_bootstrap(candidate_rows, base_rows, key="mean_return"):
    differences = np.array([a["metrics"][key] - b["metrics"][key]
                            for a, b in zip(candidate_rows, base_rows)])
    rng = np.random.default_rng(819)
    draws = rng.choice(differences, size=(10000, len(differences)), replace=True).mean(axis=1)
    return {"mean_difference": float(differences.mean()),
            "bootstrap_95_interval": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
            "per_dataset_differences": differences.tolist()}


def write_report(payload, output_dir):
    selected = payload["selected_configs"]
    summaries = payload["test_summary"]
    labels = {"mb_base": "模型法基线", "mb_penalty": "模型不确定性惩罚",
              "q_base": "Q-Learning 基线", "q_stable": "学习率调整",
              "q_cql": "CQL 正则", "q_replay": "经验重放"}
    rows = []
    for config in selected:
        name = config["id"]
        result = summaries[name]
        delta = payload["paired_comparisons"][name]
        lo, hi = delta["bootstrap_95_interval"]
        rows.append([labels[config["family"]], name, f'{result["mean_return"]:.3f}',
                     f'{result["return_seed_std"]:.3f}', f'{result["b3_time_fraction"]:.2%}',
                     f'{result["b1_termination_rate"]:.2%}',
                     f'{delta["mean_difference"]:+.3f} [{lo:+.3f}, {hi:+.3f}]'])
    recommended = payload["recommended_before_test"]
    rec = summaries[recommended]
    rec_delta = payload["paired_comparisons"][recommended]
    mb_name = next(c["id"] for c in selected if c["family"] == "mb_penalty")
    mb_delta = payload["paired_comparisons"][mb_name]
    sections = [
        "# 论文启发的优化实验",
        "本实验是作业之外的可选扩展。原始两个智能体、作业主实验和原报告数值保持不变。",
        "## 实验协议",
        "每个方法在每个数据集上使用同一份 2000 条随机轨迹。先用 3 个不重叠训练数据集"
        "及各 300 条验证轨迹选择超参数，再冻结配置，在另外 10 个训练数据集上各评估 500 条新轨迹。"
        "所有训练数据集种子区间、验证与测试环境区间互不重叠，详细列表见 `optimization_summary.json`。"
        "这里的测试含义是测试选定的训练方法在新训练数据上的泛化，而不是用测试回报继续调参。",
        "调参先过滤验证 B1 终止率高于对应基线的配置，再按验证平均回报排序。"
        "若某一类没有配置通过过滤，仅保留该类回报最高者作诊断，不作推荐。"
        "这个经验过滤不是安全保证，也不是显著性检验。选择文件 `selection.json` 在测试之前写出。",
        "主指标为无折扣平均回报，同时报告 B3 时间占比、B1 终止率和训练数据集间标准差。"
        "差值置信区间通过对 10 个成对数据集的回报差做 10000 次 bootstrap 得到；"
        "只描述当前模拟器、种子设计下的不确定性，不证明真实临床有效性。",
        "## 改进的具体实现",
        "### 模型不确定性惩罚",
        "先从训练经验得到原始模型和参考价值 V，再计算每个经验的 z=r+gamma*V(s')"
        "（进入 B1 时未来项为零）。对每个状态动作计算启发式不确定性 "
        "`u=sqrt(sample_variance(z)/N)+global_range(z)/(N+1)`，未访问组合使用全局范围。"
        "规划使用 `R_hat-beta*u`，候选 beta 为 0.25、1、4。"
        "这个固定的表格惩罚借鉴 MOPO 的思想，但没有复现其神经动力学集成、模型 rollout 或理论误差界；"
        "u 也没有经过概率校准，不能叫作置信上界。",
        "### Q 值稳定化、CQL 与重放",
        "学习率调整组测试固定 alpha=0.05/0.1/0.2，以及 "
        "`alpha_n=0.5/(1+n/k)^0.6`（k=25/100）。这些版本仍只按原顺序扫描数据一次。"
        "CQL 组在单步 TD 平方误差之外加入 "
        "`lambda*(logsumexp(Q(s,:))-Q(s,a_data))`，用对应 softmax 梯度更新整行 Q，"
        "测试 lambda=0.05/0.2 与上述较小固定学习率的组合。"
        "这是离散表格形式的 CQL(H) 正则，不是 GLUCOSE 的回报分布神经网络实现。",
        "经验重放组对相同数据做 5 轮打乱扫描，测试 alpha=0.05/0.1、lambda=0/0.05。"
        "该组没有增加环境交互数据，但 Q 更新次数是基线的 5 倍，因此单列展示，不能宣称计算预算相同。"
        "不重放的组为一次扫描；所有参数都在验证阶段选定。",
        "## 冻结后的最终测试结果",
        markdown_table(["方法", "验证选定配置", "平均回报", "种子间标准差", "B3 比例",
                        "B1 终止率", "相对同路线基线回报差 [95%区间]"], rows),
        "![独立测试对比](optimization_comparison.png)",
        "图中散点是每个独立训练数据集的结果，误差条为训练数据集间正负一个标准差。"
        "表格的区间则针对成对回报差，两者口径不同。",
        "## 结果解释与采用建议",
        f'在查看测试结果前，验证阶段推荐的 Q 配置为 **{recommended}**。'
        f'它的测试回报为 {rec["mean_return"]:.3f}，相对原 Q 基线变化 '
        f'{rec_delta["mean_difference"]:+.3f}；B1 终止率为 {rec["b1_termination_rate"]:.2%}。',
        ("成对回报差的 bootstrap 区间下界大于零，支持该设置下回报有所改善。"
         if rec_delta["bootstrap_95_interval"][0] > 0
         else "成对回报差区间没有完全高于零，目前不足以确认稳定的回报提升。"),
        f'模型不确定性惩罚相对模型法基线的回报变化为 {mb_delta["mean_difference"]:+.3f}。'
        + ("本次测试没有显示模型路线的回报改善，不应把增加惩罚项本身称为优化成功。"
           if mb_delta["bootstrap_95_interval"][0] <= 0 else "本次测试的成对区间支持回报改善。"),
        "逐方法的完整策略、每个数据集的指标、训练耗时和更新次数均保存在汇总 JSON 中。"
        "这些实验只能说明所测候选配置的表现，不代表完整复现相关论文，也不能据此断言某类算法普遍更优。"
        "CQL 与重放的效果必须分别看各自结果；如果最终推荐不包含 CQL，不能把提升归因于 CQL。",
        "本轮选出的学习率调整、CQL 和重放版本在全部 10 个测试数据集上得到相同策略，"
        "并与模型法的策略一致。因此额外正则与重放在这一轮没有带来超出小学习率版本的收益。"
        "主实验之前的单种子结果是 89.47；这里的 68.99 是原 Q 算法在另外 10 个新数据集上的均值，"
        "两者评估设置不同，不能直接用来判断同一个策略退化。",
        "## 使用与复现",
        "```powershell\npython assignment3/optimize.py\npython -m unittest discover -s assignment3 -p \"test_*.py\" -v\n```",
        "优化算法在 `optimized_agents.py`，实验入口为 `optimize.py`。"
        "作业要求固定更新式及主任务一次扫描，所以提交主文件继续使用原实现；"
        "扩展结果可以在报告中单独引用。本轮未改写作业原始结果。",
        "实际使用本轮推荐版本时，原类就支持这个设置：\n\n"
        "```python\nfrom assignment3.q_learning import QLearningAgent\n\n"
        "agent = QLearningAgent(states, actions, gamma=0.9, alpha=0.05, seed=2026)\n"
        "agent.learn(episodes)\n# 下一步动作：agent.get_policy(state)\n```\n\n"
        "这里只调整实例的学习率；原文件默认值仍为课程要求的 0.5。"
        "优化结果是已测试配置的选择，并没有将其写成新的评分默认值。",
        "## 论文来源",
        "- Yu et al. (2020), MOPO: Model-based Offline Policy Optimization, NeurIPS. "
        "奖励不确定性惩罚思想。",
        "- Kumar et al. (2020), Conservative Q-Learning for Offline Reinforcement Learning, NeurIPS. "
        "离散 CQL(H) 的 log-sum-exp 保守正则。",
        "- 学习率衰减与重复经验更新是本次另外设置的消融项，不应冒称为上述论文的完整算法。",
    ]
    (output_dir / "optimization_report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def plot_results(payload, output_path):
    selected = payload["selected_configs"]
    names = [c["id"] for c in selected]
    labels = ["MB base", "MB penalty", "Q base", "Q stable", "CQL", "Replay x5"]
    colors = ["#3D7DA6", "#91B6CC", "#D67A36", "#389468", "#8658A5", "#BA586E"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), layout="constrained")
    for ax, key, title in zip(axes,
                             ["mean_return", "b3_time_fraction", "b1_termination_rate"],
                             ["Test mean return", "Test time in B3", "Test B1 termination rate"]):
        values = np.array([[r["metrics"][key] for r in payload["test_records"][name]] for name in names])
        ax.bar(np.arange(len(names)), values.mean(axis=1), color=colors, alpha=0.75,
               yerr=values.std(axis=1, ddof=1), capsize=3)
        for i, per_seed in enumerate(values):
            ax.scatter(i + np.linspace(-0.14, 0.14, len(per_seed)), per_seed,
                       color="black", s=11, alpha=0.55, zorder=3)
        ax.set_xticks(np.arange(len(names)), labels, rotation=30, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        if key != "mean_return":
            ax.set_ylim(bottom=0)
    fig.suptitle("10 independent training datasets; 500 evaluation episodes each")
    save_figure(fig, output_path)


def run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = candidates()
    protocol = {
        "training_episodes_per_dataset": 2000,
        "validation_train_seeds": [10_000_000 + i * 10000 for i in range(3)],
        "validation_eval_seeds": [20_000_000 + i * 1000 for i in range(3)],
        "validation_eval_episodes": 300,
        "test_train_seeds": [30_000_000 + i * 10000 for i in range(10)],
        "test_eval_seeds": [40_000_000 + i * 1000 for i in range(10)],
        "test_eval_episodes": 500,
        "candidate_configs": configs,
        "selection_rule": "Validation B1 <= route baseline; then maximize mean return. "
                          "If no feasible family member, retain best return for diagnosis only.",
        "baseline_sha256": {
            file: hashlib.sha256((PROJECT_DIR / file).read_bytes()).hexdigest()
            for file in ["model_based.py", "q_learning.py", "main.py"]
        },
    }
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    validation = run_split(configs, protocol["validation_train_seeds"],
                           protocol["validation_eval_seeds"], 300, "Validation")
    selected, val_scores, notes, recommended = select(configs, validation)
    selection = {"configs": selected, "validation_scores": val_scores,
                 "notes": notes, "recommended_before_test": recommended}
    # Persist the decision before touching held-out evaluation data.
    (output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print("Frozen selections:", [c["id"] for c in selected], flush=True)
    print("Pre-test recommendation:", recommended, flush=True)
    test = run_split(selected, protocol["test_train_seeds"],
                     protocol["test_eval_seeds"], 500, "Held-out test")
    paired = {}
    for config in selected:
        base = "MB baseline" if config["kind"] == "mb" else "Q baseline"
        paired[config["id"]] = paired_bootstrap(test[config["id"]], test[base])
    payload = {"protocol": protocol, "selected_configs": selected,
               "validation_records": validation, "validation_summary": val_scores,
               "selection_notes": notes, "recommended_before_test": recommended,
               "test_records": test, "test_summary": {k: aggregate(v) for k, v in test.items()},
               "paired_comparisons": paired}
    (output_dir / "optimization_summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_results(payload, output_dir / "optimization_comparison.png")
    write_report(payload, output_dir)
    for name, result in payload["test_summary"].items():
        print(f'{name}: return={result["mean_return"]:.3f}; '
              f'std={result["return_seed_std"]:.3f}; B1={result["b1_termination_rate"]:.2%}', flush=True)
    print(f"Report: {output_dir / 'optimization_report.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "optimization")
    args = parser.parse_args()
    run(args.output_dir.resolve())
