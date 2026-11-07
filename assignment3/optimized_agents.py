"""Optional research extensions; the mandatory course agents stay unchanged.

UncertaintyPenalizedAgent borrows MOPO's reward-penalty idea, using a fixed
tabular sampling-error proxy rather than reproducing its neural dynamics model.
ConservativeQLearningAgent uses the discrete CQL(H) log-sum-exp regularizer
with a sample TD loss. These extensions make no lower-bound/safety guarantees.
"""

import math

if __package__:
    from .model_based import ModelBasedAgent
    from .q_learning import QLearningAgent
else:
    from model_based import ModelBasedAgent
    from q_learning import QLearningAgent


class UncertaintyPenalizedAgent(ModelBasedAgent):
    def __init__(self, states, actions, gamma=0.9, seed=None, penalty_scale=1.0):
        if penalty_scale < 0:
            raise ValueError("penalty_scale must be nonnegative")
        self.penalty_scale = float(penalty_scale)
        self.uncertainty = None
        super().__init__(states, actions, gamma, seed)

    def learn_model(self, episodes):
        self.uncertainty = None
        super().learn_model(episodes)
        # Reference values are learned from training data only, with no penalty.
        super().run_value_iteration()
        reference_values = self.V.copy()
        targets = {s: {a: [] for a in self.actions} for s in self.states}
        all_targets = []
        for episode in episodes:
            for s, a, reward, ns, _done in episode:
                z = float(reward) + self.gamma * (
                    0.0 if ns == "B1" else reference_values[ns]
                )
                targets[s][a].append(z)
                all_targets.append(z)
        span = max(all_targets) - min(all_targets) if all_targets else 1.0
        span = max(span, 1.0)
        self.uncertainty = {s: {} for s in self.states}
        for s in self.states:
            for a in self.actions:
                observations = targets[s][a]
                n = len(observations)
                if n == 0:
                    self.uncertainty[s][a] = span
                    continue
                mean = sum(observations) / n
                variance = sum((z - mean) ** 2 for z in observations) / max(n - 1, 1)
                # Sampling-error proxy plus a small-count correction. This is
                # neither a calibrated confidence bound nor full MOPO.
                self.uncertainty[s][a] = math.sqrt(variance / n) + span / (n + 1)
        self.V = {s: 0.0 for s in self.states}

    def _action_value(self, state, action, values):
        value = super()._action_value(state, action, values)
        if self.uncertainty is not None:
            value -= self.penalty_scale * self.uncertainty[state][action]
        return value


class ConservativeQLearningAgent(QLearningAgent):
    def __init__(self, states, actions, gamma=0.9, alpha=0.1, seed=None,
                 conservative_weight=0.0, decay_visits=None, decay_power=0.6):
        super().__init__(states, actions, gamma=gamma, alpha=alpha, seed=seed)
        if conservative_weight < 0:
            raise ValueError("conservative_weight must be nonnegative")
        if decay_visits is not None and decay_visits <= 0:
            raise ValueError("decay_visits must be positive or None")
        if decay_power <= 0:
            raise ValueError("decay_power must be positive")
        self.conservative_weight = float(conservative_weight)
        self.decay_visits = decay_visits
        self.decay_power = float(decay_power)
        self.update_counts = {s: {a: 0 for a in self.actions} for s in self.states}
        self.total_updates = 0

    def update(self, state, action, reward, next_state, done):
        previous_count = self.update_counts[state][action]
        eta = self.alpha
        if self.decay_visits is not None:
            eta /= (1.0 + previous_count / self.decay_visits) ** self.decay_power
        old_row = self.Q[state].copy()
        target = float(reward)
        if not done:
            target += self.gamma * max(self.Q[next_state].values())
        self.Q[state][action] += eta * (target - old_row[action])

        if self.conservative_weight:
            # Gradient of logsumexp(Q(s,:)) - Q(s,a_data), computed at old Q.
            # Subtracting max avoids overflow without changing softmax.
            max_q = max(old_row.values())
            exp_q = {a: math.exp(old_row[a] - max_q) for a in self.actions}
            normalizer = sum(exp_q.values())
            for a in self.actions:
                gradient = exp_q[a] / normalizer - float(a == action)
                self.Q[state][a] -= eta * self.conservative_weight * gradient
        self.update_counts[state][action] += 1
        self.total_updates += 1

    def learn(self, episodes, mode="fixed", epochs=1, shuffle=False):
        """Optional replay is explicit and counted; no new environment data."""
        if epochs < 1:
            raise ValueError("epochs must be positive")
        transitions = [transition for episode in episodes for transition in episode]
        for _ in range(epochs):
            order = list(range(len(transitions)))
            if shuffle:
                self.rng.shuffle(order)
            for index in order:
                self.update(*transitions[index])
