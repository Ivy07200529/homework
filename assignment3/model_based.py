"""Part A: empirical model estimation followed by synchronous value iteration.

Only the supplied (state, action, reward, next_state, done) samples are used.
No simulator internals or reinforcement-learning libraries are imported.
"""


class ModelBasedAgent:
    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        if not self.states or not self.actions:
            raise ValueError("states and actions must be nonempty")
        if not 0 <= gamma < 1:
            raise ValueError("gamma must be in [0, 1)")
        self.gamma = float(gamma)
        self.seed = seed  # The empirical estimator and planner are deterministic.
        # The course order decides exact ties, even if the caller reorders actions.
        course_order = ["w", "g", "i1", "i2"]
        self._action_order = [a for a in course_order if a in self.actions]
        self._action_order += [a for a in self.actions if a not in course_order]
        self._reset_model()

    def _reset_model(self):
        self.visit_counts = {
            s: {a: 0 for a in self.actions} for s in self.states
        }
        self.transition_counts = {
            s: {a: {ns: 0 for ns in self.states} for a in self.actions}
            for s in self.states
        }
        self._reward_sums = {
            s: {a: 0.0 for a in self.actions} for s in self.states
        }
        self.P = {
            s: {a: {ns: 1.0 / len(self.states) for ns in self.states}
                for a in self.actions}
            for s in self.states
        }
        self.R = {s: {a: 0.0 for a in self.actions} for s in self.states}
        self.V = {s: 0.0 for s in self.states}
        self.iterations = 0
        self.last_delta = 0.0

    def learn_model(self, episodes: list):
        """Fit a fresh model: transition frequencies and mean observed rewards.

        The required stationary P/R model counts every transition, including
        terminal ones. B1 has zero continuation value during planning. The
        200-step time limit is not modeled as a state; see README.md.
        """
        self._reset_model()
        for episode in episodes:
            for state, action, reward, next_state, _done in episode:
                self.visit_counts[state][action] += 1
                self.transition_counts[state][action][next_state] += 1
                self._reward_sums[state][action] += float(reward)

        for state in self.states:
            for action in self.actions:
                count = self.visit_counts[state][action]
                if count == 0:
                    # Required fallback: uniform next-state distribution, R=0.
                    continue
                self.P[state][action] = {
                    ns: self.transition_counts[state][action][ns] / count
                    for ns in self.states
                }
                self.R[state][action] = self._reward_sums[state][action] / count

    def _action_value(self, state, action, values):
        # R_hat(s,a) already averages the entire immediate reward, action cost
        # included; do not add the environment's reward or action cost again.
        future = sum(
            prob * values[next_state]
            for next_state, prob in self.P[state][action].items()
            if next_state != "B1"
        )
        return self.R[state][action] + self.gamma * future

    def run_value_iteration(self, theta: float = 1e-4,
                            max_iterations: int = 1000):
        """Use only V_k when computing all entries of V_(k+1)."""
        if theta <= 0 or max_iterations < 0:
            raise ValueError("theta must be positive and max_iterations nonnegative")
        self.iterations = 0
        self.last_delta = 0.0
        for iteration in range(max_iterations):
            old_values = self.V.copy()
            new_values = {}
            for state in self.states:
                if state == "B1":
                    new_values[state] = 0.0
                else:
                    new_values[state] = max(
                        self._action_value(state, action, old_values)
                        for action in self._action_order
                    )
            self.last_delta = max(
                abs(new_values[s] - old_values[s]) for s in self.states
            )
            self.V = new_values
            self.iterations = iteration + 1
            if self.last_delta < theta:
                break

    def get_transition(self, state, action) -> dict:
        return self.P[state][action].copy()

    def get_reward(self, state, action) -> float:
        return float(self.R[state][action])

    def get_value(self, state) -> float:
        return float(self.V[state])

    def get_policy(self, state):
        # reset() can return B1 without ending an episode. In that case a real
        # action is still needed: use the learned outgoing model to choose it.
        # After a transition into B1, however, continuation value is zero.
        return max(
            self._action_order,
            key=lambda action: self._action_value(state, action, self.V),
        )
