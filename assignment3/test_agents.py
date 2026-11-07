"""Small hand-calculated checks of the algorithms, not performance thresholds.

Run: python -m unittest discover -s assignment3 -p "test_*.py" -v
"""

import unittest
from unittest.mock import patch

from model_based import ModelBasedAgent
from q_learning import QLearningAgent


class ModelBasedTests(unittest.TestCase):
    def test_empirical_counts_rewards_and_unseen_default(self):
        agent = ModelBasedAgent(["s", "x", "y"], ["w", "g"])
        data = [[("s", "w", r, ns, False)
                 for r, ns in [(1, "x"), (2, "x"), (3, "x"), (4, "y"), (5, "y")]]]
        agent.learn_model(data)
        self.assertEqual(agent.get_transition("s", "w"), {"s": 0.0, "x": 0.6, "y": 0.4})
        self.assertEqual(agent.get_reward("s", "w"), 3.0)
        self.assertEqual(agent.get_transition("s", "g"), {s: 1 / 3 for s in ["s", "x", "y"]})
        self.assertEqual(agent.get_reward("s", "g"), 0.0)
        returned = agent.get_transition("s", "w")
        returned["x"] = 99
        self.assertEqual(agent.get_transition("s", "w")["x"], 0.6)

    def test_synchronous_scans_and_bellman_solution(self):
        # Reverse the state order so an accidental in-place update fails.
        agent = ModelBasedAgent(["B", "A"], ["w"], gamma=0.5)
        agent.learn_model([[("A", "w", 0, "B", False),
                            ("B", "w", 1, "B", False)]])
        agent.run_value_iteration(max_iterations=1)
        self.assertEqual(agent.get_value("B"), 1.0)
        self.assertEqual(agent.get_value("A"), 0.0)
        agent.run_value_iteration(theta=1e-10)
        self.assertAlmostEqual(agent.get_value("B"), 2.0, places=8)
        self.assertAlmostEqual(agent.get_value("A"), 1.0, places=8)

    def test_terminal_entry_and_action_after_reset_b1(self):
        agent = ModelBasedAgent(["B1", "B2"], ["w", "g"])
        agent.learn_model([[
            ("B2", "w", -10, "B1", True),
            ("B2", "g", -10, "B1", True),
            ("B1", "w", -10, "B1", True),
            ("B1", "g", 1, "B2", False),
        ]])
        agent.run_value_iteration()
        self.assertEqual(agent.get_value("B1"), 0.0)
        self.assertEqual(agent.get_value("B2"), -10.0)
        self.assertEqual(agent.get_policy("B1"), "g")

    def test_fit_replaces_previous_dataset_and_ties_follow_course_order(self):
        agent = ModelBasedAgent(["B2"], ["i2", "g", "w", "i1"])
        agent.learn_model([[("B2", "w", 4, "B2", False)]])
        agent.learn_model([])
        self.assertEqual(agent.visit_counts["B2"]["w"], 0)
        self.assertEqual(agent.get_reward("B2", "w"), 0.0)
        self.assertEqual(agent.get_policy("B2"), "w")


class QLearningTests(unittest.TestCase):
    def test_quiz12_numerical_update(self):
        agent = QLearningAgent(["s", "next"], ["x", "y"], alpha=0.5, gamma=0.9)
        agent.Q["s"]["x"] = 2.0
        agent.Q["next"] = {"x": 3.0, "y": 7.0}
        agent.update("s", "x", 1, "next", False)
        self.assertAlmostEqual(agent.get_q_value("s", "x"), 4.65)

    def test_terminal_target_does_not_bootstrap(self):
        agent = QLearningAgent(["s", "end"], ["w"])
        agent.Q["end"]["w"] = 1000.0
        agent.update("s", "w", -10, "end", True)
        self.assertEqual(agent.get_q_value("s", "w"), -5.0)

    def test_offline_order_single_pass_no_sampling_no_epsilon_decay(self):
        agent = QLearningAgent(["s"], ["w"], seed=42)
        rng_state = agent.rng.getstate()
        agent.learn([[("s", "w", 2, "s", True)],
                     [("s", "w", 6, "s", True)]], mode="decay")
        self.assertEqual(agent.get_q_value("s", "w"), 3.5)
        self.assertEqual(agent.epsilon, 0.3)
        self.assertEqual(agent.rng.getstate(), rng_state)
        agent.learn([[("s", "w", 0, "s", True)]])
        self.assertEqual(agent.get_q_value("s", "w"), 1.75)

    def test_ties_and_online_epsilon_floor(self):
        agent = QLearningAgent(["s"], ["i2", "g", "w", "i1"], seed=42)
        self.assertEqual(agent.get_policy("s"), "w")
        for _ in range(1000):
            agent.decay_epsilon()
        self.assertEqual(agent.epsilon, 0.05)


class EvaluationTests(unittest.TestCase):
    def test_reset_b1_post_action_occupancy_and_undiscounted_return(self):
        from main import evaluate_policy

        class FakeAgent:
            def __init__(self):
                self.seen = []

            def get_policy(self, state):
                self.seen.append(state)
                return "w"

        class FakeEnv:
            def __init__(self, seed):
                # First episode: reset B1 -> B3 -> B1, return -9.
                # Second episode: reset B2 -> B3 (time limit), return +2.
                self.first = seed == 100
                self.steps = iter([("B3", 1, False, {}), ("B1", -10, True, {})]
                                  if self.first else [("B3", 2, True, {})])

            def reset(self):
                return "B1" if self.first else "B2"

            def step(self, action):
                return next(self.steps)

        agent = FakeAgent()
        with patch("main.GlucoseEnv", FakeEnv):
            metrics = evaluate_policy(agent, n_episodes=2, seed_base=100)
        self.assertEqual(agent.seen, ["B1", "B3", "B2"])
        self.assertEqual(metrics["mean_return"], -3.5)
        self.assertEqual(metrics["total_steps"], 3)
        self.assertAlmostEqual(metrics["b3_time_fraction"], 2 / 3)
        self.assertEqual(metrics["b1_termination_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
