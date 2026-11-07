"""Independent arithmetic and protocol checks for optional optimizations."""

import unittest

from model_based import ModelBasedAgent
from q_learning import QLearningAgent
from optimized_agents import UncertaintyPenalizedAgent, ConservativeQLearningAgent


class OptimizationTests(unittest.TestCase):
    def test_zero_regularization_matches_baseline_q_exactly(self):
        data = [[("s", "w", 1, "s", False), ("s", "g", -2, "s", True)]]
        base = QLearningAgent(["s"], ["w", "g"], alpha=0.5)
        new = ConservativeQLearningAgent(["s"], ["w", "g"], alpha=0.5)
        base.learn(data)
        new.learn(data)
        self.assertEqual(base.Q, new.Q)

    def test_cql_gradient_sign_and_numeric_value(self):
        # At Q=(0,0), softmax=(.5,.5). A terminal zero reward has no TD term.
        agent = ConservativeQLearningAgent(["s"], ["w", "g"],
                                            alpha=0.2, conservative_weight=0.4)
        agent.update("s", "w", 0, "s", True)
        self.assertAlmostEqual(agent.Q["s"]["w"], 0.04)
        self.assertAlmostEqual(agent.Q["s"]["g"], -0.04)

    def test_decay_and_replay_counts(self):
        agent = ConservativeQLearningAgent(["s"], ["w"], alpha=0.5,
                                            decay_visits=1, decay_power=1)
        agent.learn([[("s", "w", 2, "s", True)]], epochs=2)
        self.assertEqual(agent.Q["s"]["w"], 1.25)
        self.assertEqual(agent.total_updates, 2)

    def test_model_zero_penalty_matches_base(self):
        data = [[("B2", "w", 1, "B2", False), ("B2", "g", -10, "B1", True)]]
        base = ModelBasedAgent(["B1", "B2"], ["w", "g"])
        new = UncertaintyPenalizedAgent(["B1", "B2"], ["w", "g"], penalty_scale=0)
        for agent in (base, new):
            agent.learn_model(data)
            agent.run_value_iteration()
        self.assertEqual(base.P, new.P)
        self.assertEqual(base.R, new.R)
        self.assertEqual(base.V, new.V)

    def test_uncertainty_reduces_with_repeated_evidence(self):
        data = [[("B2", "w", 1, "B2", False)]]
        small = UncertaintyPenalizedAgent(["B1", "B2"], ["w", "g"])
        large = UncertaintyPenalizedAgent(["B1", "B2"], ["w", "g"])
        small.learn_model(data)
        large.learn_model(data * 20)
        self.assertGreater(small.uncertainty["B2"]["w"], large.uncertainty["B2"]["w"])
        self.assertGreater(large.uncertainty["B2"]["g"], large.uncertainty["B2"]["w"])

    def test_validation_selection_rejects_higher_return_with_more_b1(self):
        from optimize import candidates, select
        configs = candidates()
        records = {}
        for config in configs:
            name = config["id"]
            reward, risk = 0.0, 0.02
            if name == "Q alpha=0.1":
                reward = 5.0
            if name == "Q alpha=0.2":
                reward, risk = 100.0, 0.03
            if config["family"] == "q_replay":
                reward, risk = 200.0, 0.04
            records[name] = [{"metrics": {"mean_return": reward,
                              "b3_time_fraction": 0.5, "b1_termination_rate": risk}}
                             for _ in range(3)]
        selected, _, notes, recommendation = select(configs, records)
        self.assertEqual(recommendation, "Q alpha=0.1")
        self.assertEqual(notes["q_stable"]["selected_id"], "Q alpha=0.1")
        self.assertTrue(notes["q_replay"]["diagnostic_only"])

    def test_paired_bootstrap_uses_matching_dataset_differences(self):
        from optimize import paired_bootstrap
        base = [{"metrics": {"mean_return": x}} for x in (10, 100, -5)]
        candidate = [{"metrics": {"mean_return": x + 2}} for x in (10, 100, -5)]
        result = paired_bootstrap(candidate, base)
        self.assertEqual(result["mean_difference"], 2.0)
        self.assertEqual(result["bootstrap_95_interval"], [2.0, 2.0])


if __name__ == "__main__":
    unittest.main()
