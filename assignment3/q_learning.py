"""Part B: tabular, off-policy Q-learning from ordered experience."""

import random


class QLearningAgent:
    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.05, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        if not self.states or not self.actions:
            raise ValueError("states and actions must be nonempty")
        if not 0 <= gamma < 1 or not 0 < alpha <= 1:
            raise ValueError("require 0 <= gamma < 1 and 0 < alpha <= 1")
        if not 0 <= epsilon_min <= epsilon <= 1:
            raise ValueError("require 0 <= epsilon_min <= epsilon <= 1")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.rng = random.Random(seed)
        self.Q = {s: {a: 0.0 for a in self.actions} for s in self.states}
        course_order = ["w", "g", "i1", "i2"]
        self._action_order = [a for a in course_order if a in self.actions]
        self._action_order += [a for a in self.actions if a not in course_order]

    def learn(self, episodes: list, mode: str = "fixed"):
        """One ordered pass; mode is reserved and does not trigger exploration.

        Repeated calls continue updating the existing Q table. Neither action
        sampling nor epsilon decay belongs in this offline method.
        """
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                self.update(state, action, reward, next_state, done)

    def update(self, state, action, reward, next_state, done: bool):
        target = float(reward)
        if not done:
            target += self.gamma * max(self.Q[next_state].values())
        old_q = self.Q[state][action]
        self.Q[state][action] = old_q + self.alpha * (target - old_q)

    def get_q_value(self, state, action) -> float:
        return float(self.Q[state][action])

    def get_policy(self, state):
        return max(self._action_order, key=lambda action: self.Q[state][action])

    def select_action(self, state):
        """Epsilon-greedy action selection for the separate ONLINE experiment."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.get_policy(state)

    def decay_epsilon(self):
        """Call once after each online training episode in decay mode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
