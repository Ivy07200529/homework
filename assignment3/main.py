"""Reproduce all Assignment 3 experiments: python assignment3/main.py.

Run from the directory containing assignment3/ and the unmodified course files.
Runs the course experiments and the literature-inspired optimization experiments.
Figures and compact aggregate results are written beside this script by default.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR.parent))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from glucose_env import GlucoseEnv, collect_random_episodes

if __package__:
    from .model_based import ModelBasedAgent
    from .q_learning import QLearningAgent
else:
    from model_based import ModelBasedAgent
    from q_learning import QLearningAgent

STATES = [f"B{i}" for i in range(1, 10)]
ACTIONS = ["w", "g", "i1", "i2"]
GAMMA = 0.9
COLORS = ["#2878B5", "#E88632", "#37926D", "#A15A96"]


def evaluate_policy(agent, n_episodes=500, seed_base=200_000):
    """Evaluate frozen greedy policies on a shared set of new environment seeds.

    B3 occupancy = number of post-action states equal to B3 / total steps.
    B1 termination rate = episodes ending in B1 / number of episodes.
    Return is the undiscounted sum of rewards within each episode.
    """
    returns = []
    total_steps = target_steps = low_glucose_episodes = 0
    for episode in range(n_episodes):
        env = GlucoseEnv(seed=seed_base + episode)
        state = env.reset()
        done = False  # reset() returning B1 does NOT terminate the episode.
        episode_return = 0.0
        while not done:
            action = agent.get_policy(state)
            state, reward, done, _ = env.step(action)
            episode_return += reward
            total_steps += 1
            target_steps += int(state == "B3")
        low_glucose_episodes += int(state == "B1")
        returns.append(episode_return)
    return_std = float(np.std(returns, ddof=1)) if n_episodes > 1 else 0.0
    return {
        "episodes": n_episodes,
        "mean_return": float(np.mean(returns)),
        "return_std": return_std,
        "return_sem": return_std / n_episodes ** 0.5,
        "b3_time_fraction": target_steps / total_steps,
        "b1_termination_rate": low_glucose_episodes / n_episodes,
        "mean_episode_length": total_steps / n_episodes,
        "total_steps": total_steps,
    }


def train_online(mode, seed, n_episodes):
    """Collect fresh experience online; share environment seeds across modes."""
    agent = QLearningAgent(STATES, ACTIONS, seed=seed)
    returns, epsilons = [], []
    for episode in range(n_episodes):
        env = GlucoseEnv(seed=seed + episode)
        state = env.reset()
        done = False
        episode_return = 0.0
        epsilons.append(agent.epsilon)
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            episode_return += reward
            state = next_state
        returns.append(episode_return)
        if mode == "decay":
            agent.decay_epsilon()
    return agent, np.asarray(returns), np.asarray(epsilons)


def save_figure(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_visit_counts(agent, path):
    counts = [agent.visit_counts[s][a] for s in STATES for a in ACTIONS]
    fig, ax = plt.subplots(figsize=(13, 4.8), layout="constrained")
    bars = ax.bar(np.arange(len(counts)), counts, color=COLORS * len(STATES))
    ax.set_xticks(np.arange(len(counts)))
    ax.set_xticklabels([f"{s}/{a}" for s in STATES for a in ACTIONS],
                       rotation=65, ha="right", fontsize=8)
    ax.bar_label(bars, fontsize=7, rotation=90, padding=3)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0, max(counts) * 5)
    ax.set_ylabel("Visit count (symlog scale; linear near zero)")
    ax.set_title("Coverage of the shared 2,000-episode random dataset")
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, path)


def plot_comparison(evaluations, path):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    keys = ["mean_return", "b3_time_fraction", "b1_termination_rate"]
    titles = ["Mean return (error: +/-1 SEM)", "Time in B3", "B1 termination rate"]
    names = ["Model-based", "Q-learning"]
    for ax, key, title in zip(axes, keys, titles):
        values = [evaluations[name][key] for name in names]
        errors = [evaluations[name]["return_sem"] for name in names] if key == "mean_return" else None
        bars = ax.bar(names, values, color=COLORS[:2], yerr=errors, capsize=4)
        ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=9)
        ax.set_title(title)
        if key != "mean_return":
            ax.set_ylim(0, 1.12)
        else:
            ax.margins(y=0.22)
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.grid(axis="y", alpha=0.2)
    save_figure(fig, path)


def plot_ablation(ablation, path):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    budgets = [entry["training_episodes"] for entry in ablation]
    keys = ["mean_return", "b3_time_fraction", "b1_termination_rate"]
    titles = ["Mean return (error: +/-1 SEM)", "Time in B3", "B1 termination rate"]
    for ax, key, title in zip(axes, keys, titles):
        values = [entry["evaluation"][key] for entry in ablation]
        if key == "mean_return":
            ax.errorbar(budgets, values,
                        yerr=[entry["evaluation"]["return_sem"] for entry in ablation],
                        marker="o", color=COLORS[0], capsize=4)
        else:
            ax.plot(budgets, values, "o-", color=COLORS[0])
            ax.set_ylim(0, 1)
        ax.set_xticks(budgets)
        ax.set_xlabel("Training episodes (nested prefixes)")
        ax.set_title(title)
        ax.grid(alpha=0.2)
    save_figure(fig, path)


def plot_exploration(curves, epsilon_curves, path, window=50):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained",
                             gridspec_kw={"width_ratios": [2, 1]})
    for index, mode in enumerate(("fixed", "decay")):
        smooth = np.asarray([
            np.convolve(run, np.ones(window) / window, mode="valid")
            for run in curves[mode]
        ])
        mean = smooth.mean(axis=0)
        std = smooth.std(axis=0, ddof=1)
        x = np.arange(window, window + len(mean))
        label = "Fixed epsilon = 0.3" if mode == "fixed" else "Decaying epsilon"
        axes[0].plot(x, mean, label=label, color=COLORS[index])
        axes[0].fill_between(x, mean - std, mean + std,
                             color=COLORS[index], alpha=0.17)
        axes[1].plot(np.arange(1, len(epsilon_curves[mode]) + 1),
                     epsilon_curves[mode], label=label, color=COLORS[index])
    axes[0].set_title("Online training return: 50-episode moving average")
    axes[0].set_ylabel("Undiscounted return (mean +/-1 SD across 5 seeds)")
    axes[1].set_title("Exploration schedule (decay per episode)")
    axes[1].set_ylabel("Epsilon")
    for ax in axes:
        ax.set_xlabel("Training episode")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    save_figure(fig, path)


def markdown_table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
    ])


def write_result_tables(summary, output_path):
    """Write measured results separately, so reruns never overwrite report prose."""
    mb = summary["model_based"]
    ql = summary["q_learning"]
    metrics = summary["evaluations"]
    sections = [
        "# 实验结果（由 main.py 自动生成）",
        "参数与种子见 `summary.json`。所有平均回报均为无折扣回报。",
        "## 离线策略与价值",
        markdown_table(["状态", "Part A 动作", "Part A V", "Part B 动作"], [
            [s, mb["policy"][s], f'{mb["values"][s]:.6f}', ql["policy"][s]]
            for s in STATES
        ]),
        "B1 的 Part A 价值 0 表示终止后的后续价值；该行的动作仅用于 reset() 返回 B1 的情况。",
        "## 最终 Q 表",
        markdown_table(["状态", *ACTIONS], [
            [s, *[f'{ql["q_table"][s][a]:.6f}' for a in ACTIONS]] for s in STATES
        ]),
        "## 状态—动作访问次数",
        markdown_table(["状态", *ACTIONS], [
            [s, *[mb["visit_counts"][s][a] for a in ACTIONS]] for s in STATES
        ]),
        "## 离线策略评估",
        markdown_table(["方法", "平均回报", "回报标准误", "B3 时间比例", "B1 终止率", "平均步数"], [
            [name, f'{m["mean_return"]:.4f}', f'{m["return_sem"]:.4f}',
             f'{m["b3_time_fraction"]:.2%}', f'{m["b1_termination_rate"]:.2%}',
             f'{m["mean_episode_length"]:.2f}']
            for name, m in metrics.items()
        ]),
        f'B2–B9 策略一致率：{summary["policy_agreement"]:.2%}。',
        "## Part A 数据量消融",
        markdown_table(["训练轨迹数", "平均回报", "B3 时间比例", "B1 终止率", "零访问组合数"], [
            [row["training_episodes"], f'{row["evaluation"]["mean_return"]:.4f}',
             f'{row["evaluation"]["b3_time_fraction"]:.2%}',
             f'{row["evaluation"]["b1_termination_rate"]:.2%}', row["unvisited_pairs"]]
            for row in summary["ablation"]
        ]),
        "## 在线探索实验",
        "下表分别汇总 5 个训练种子；训练回报包含探索行为，最终评估采用冻结后的贪心策略。",
        markdown_table(["探索方式", "最后50回合训练回报均值", "种子间标准差",
                        "最终贪心评估回报均值", "最终评估 B3 比例均值", "最终评估 B1 率均值"], [
            [mode, f'{row["last50_return_mean"]:.4f}', f'{row["last50_return_std"]:.4f}',
             f'{row["final_greedy_mean_return"]:.4f}',
             f'{row["final_greedy_b3_fraction"]:.2%}',
             f'{row["final_greedy_b1_rate"]:.2%}']
            for mode, row in summary["online"].items()
        ]),
        "## 补充种子对照（不替换主实验）",
        f'另用 seed={summary["supplementary"]["training_seed"]} 采集 2000 条轨迹，两种方法仍使用同一份数据。'
        '提供的采集器逐回合使用 seed+i，因此此对照与主数据共享 1999 条轨迹，不能视为独立训练重复。',
        markdown_table(["状态", "Part A 动作", "Part B 动作"], [
            [s, summary["supplementary"]["model_policy"][s],
             summary["supplementary"]["q_policy"][s]] for s in STATES
        ]),
        f'补充对照 B2–B9 策略一致率：{summary["supplementary"]["policy_agreement"]:.2%}。',
    ]
    output_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def run_experiments(args):
    output_dir = args.output_dir.resolve()
    figures_dir = output_dir / "figures"
    results_dir = output_dir / "results"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    print("Collecting the shared 2,000-episode dataset...", flush=True)
    # The official helper is explicitly provided for this purpose. Both agents
    # receive the exact same list, without shuffling or additional data passes.
    episodes = collect_random_episodes(n_episodes=2000, seed=args.seed)
    model = ModelBasedAgent(STATES, ACTIONS, gamma=GAMMA)
    model.learn_model(episodes)
    model.run_value_iteration()
    q_agent = QLearningAgent(STATES, ACTIONS, gamma=GAMMA, alpha=0.5, seed=args.seed)
    q_agent.learn(episodes)
    eval_seed = args.seed + 200_000
    evaluations = {
        "Model-based": evaluate_policy(model, args.eval_episodes, eval_seed),
        "Q-learning": evaluate_policy(q_agent, args.eval_episodes, eval_seed),
    }
    for name, metrics in evaluations.items():
        print(f'{name}: return={metrics["mean_return"]:.3f}, '
              f'B3={metrics["b3_time_fraction"]:.2%}, '
              f'B1={metrics["b1_termination_rate"]:.2%}', flush=True)

    ablation = []
    for budget in (500, 1000, 2000):
        if budget == 2000:
            agent, evaluation = model, evaluations["Model-based"]
        else:
            agent = ModelBasedAgent(STATES, ACTIONS, gamma=GAMMA)
            agent.learn_model(episodes[:budget])
            agent.run_value_iteration()
            evaluation = evaluate_policy(agent, args.eval_episodes, eval_seed)
        ablation.append({
            "training_episodes": budget,
            "evaluation": evaluation,
            "policy": {s: agent.get_policy(s) for s in STATES},
            "unvisited_pairs": sum(agent.visit_counts[s][a] == 0
                                    for s in STATES for a in ACTIONS),
        })

    # A declared seed+1 comparison supports analysis of policy disagreements.
    # Keep the seed=2026 primary results unchanged. The official collector uses
    # seed+i per episode: these two datasets share 1,999 trajectories, so this
    # is a sensitivity example, NOT an independent statistical replication.
    extra_data = collect_random_episodes(n_episodes=2000, seed=args.seed + 1)
    extra_model = ModelBasedAgent(STATES, ACTIONS, gamma=GAMMA)
    extra_model.learn_model(extra_data)
    extra_model.run_value_iteration()
    extra_q = QLearningAgent(STATES, ACTIONS, gamma=GAMMA, alpha=0.5)
    extra_q.learn(extra_data)
    extra_model_policy = {s: extra_model.get_policy(s) for s in STATES}
    extra_q_policy = {s: extra_q.get_policy(s) for s in STATES}
    supplementary = {
        "training_seed": args.seed + 1,
        "training_episodes": 2000,
        "shared_episodes_with_primary": 1999,
        "model_policy": extra_model_policy,
        "q_policy": extra_q_policy,
        "policy_agreement": sum(extra_model_policy[s] == extra_q_policy[s] for s in STATES[1:]) / 8,
        "model_action_values": {
            s: {a: extra_model._action_value(s, a, extra_model.V) for a in ACTIONS}
            for s in STATES
        },
        "q_table": extra_q.Q,
        "evaluations": {
            "Model-based": evaluate_policy(extra_model, args.eval_episodes, eval_seed),
            "Q-learning": evaluate_policy(extra_q, args.eval_episodes, eval_seed),
        },
    }

    online_seeds = [args.seed + 1_000_000 + i * (args.online_episodes + 1000)
                    for i in range(5)]
    curves, epsilon_curves, online_summary = {}, {}, {}
    for mode in ("fixed", "decay"):
        runs, final_metrics = [], []
        for index, seed in enumerate(online_seeds):
            print(f"Online {mode}: seed {index + 1}/5, "
                  f"{args.online_episodes} episodes...", flush=True)
            agent, returns, epsilons = train_online(mode, seed, args.online_episodes)
            runs.append(returns)
            final_metrics.append(evaluate_policy(agent, args.eval_episodes, eval_seed))
        curves[mode] = np.asarray(runs)
        epsilon_curves[mode] = epsilons
        last50 = curves[mode][:, -50:].mean(axis=1)
        online_summary[mode] = {
            "seeds": online_seeds,
            "last50_returns_per_seed": last50.tolist(),
            "last50_return_mean": float(last50.mean()),
            "last50_return_std": float(last50.std(ddof=1)),
            "final_greedy_mean_return": float(np.mean([m["mean_return"] for m in final_metrics])),
            "final_greedy_b3_fraction": float(np.mean([m["b3_time_fraction"] for m in final_metrics])),
            "final_greedy_b1_rate": float(np.mean([m["b1_termination_rate"] for m in final_metrics])),
            "final_greedy_per_seed": final_metrics,
            "last_training_epsilon": float(epsilons[-1]),
        }

    model_policy = {s: model.get_policy(s) for s in STATES}
    q_policy = {s: q_agent.get_policy(s) for s in STATES}
    summary = {
        "config": {
            "training_episodes": 2000, "training_seed": args.seed,
            "transitions": sum(map(len, episodes)),
            "time_limit_episodes": sum(ep[-1][3] != "B1" for ep in episodes),
            "evaluation_episodes": args.eval_episodes, "evaluation_seed_base": eval_seed,
            "gamma": GAMMA, "alpha": 0.5, "vi_theta": 1e-4,
            "vi_max_iterations": 1000,
            "online_episodes_per_seed": args.online_episodes, "online_seeds": online_seeds,
            "epsilon_initial": 0.3, "epsilon_decay_per_episode": 0.995,
            "epsilon_min": 0.05, "smoothing_window": 50,
            "b3_definition": "post-action B3 states / total transitions",
            "b1_definition": "episodes ending in B1 / evaluated episodes",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
        },
        "model_based": {
            "policy": model_policy, "values": model.V,
            "visit_counts": model.visit_counts,
            "iterations": model.iterations, "last_delta": model.last_delta,
            "action_values": {
                s: {a: model._action_value(s, a, model.V) for a in ACTIONS}
                for s in STATES
            },
        },
        "q_learning": {"policy": q_policy, "q_table": q_agent.Q},
        "evaluations": evaluations,
        "policy_agreement": sum(model_policy[s] == q_policy[s] for s in STATES[1:]) / 8,
        "disagreement_states": [s for s in STATES[1:] if model_policy[s] != q_policy[s]],
        "ablation": ablation,
        "online": online_summary,
        "supplementary": supplementary,
    }
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_result_tables(summary, results_dir / "tables.md")
    plot_visit_counts(model, figures_dir / "visit_counts.png")
    plot_comparison(evaluations, figures_dir / "policy_comparison.png")
    plot_ablation(ablation, figures_dir / "data_ablation.png")
    plot_exploration(curves, epsilon_curves, figures_dir / "exploration.png")
    print(f"Done. Figures: {figures_dir}\nTables: {results_dir / 'tables.md'}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026,
                        help="Course experiment seed; optimization uses its fixed protocol")
    parser.add_argument("--eval-episodes", type=int, default=500,
                        help="Evaluation episodes for the course experiments")
    parser.add_argument("--online-episodes", type=int, default=2000,
                        help="Online training episodes per seed for the course experiments")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--baseline-only", action="store_true",
                        help="Run only the course experiments, skipping optimization")
    args = parser.parse_args()
    if args.eval_episodes < 1 or args.online_episodes < 50:
        parser.error("eval-episodes must be >=1 and online-episodes must be >=50")
    run_experiments(args)
    if not args.baseline_only:
        print("Running validation and held-out optimization experiments...", flush=True)
        subprocess.run(
            [sys.executable, str(PROJECT_DIR / "optimize.py"),
             "--output-dir", str(args.output_dir.resolve() / "optimization")],
            check=True,
        )
    print("Requested experiments completed successfully.", flush=True)


if __name__ == "__main__":
    main()
