import random
import numpy as np


class RandomAgent:
    """Agent losowy wybierający akcję skoku z zadanym prawdopodobieństwem."""

    def __init__(self, jump_prob: float = 0.15, seed: int = 42):
        self.jump_prob = jump_prob
        self.rng = random.Random(seed)

    def select_action(self, state: np.ndarray) -> int:
        return 1 if self.rng.random() < self.jump_prob else 0


class HeuristicAgent:
    """Prosty agent regułowy (baseline): skacze, gdy ptak znajduje się poniżej środka szczeliny."""

    def __init__(self, margin: float = -0.05):
        self.margin = margin

    def select_action(self, state: np.ndarray) -> int:
        bird_y, bird_vel, pipe_dist_x, pipe_gap_y = state
        # Skocz, jeśli ptak jest poniżej środka szczeliny i nie wznosi się już zbyt szybko
        if bird_y < (pipe_gap_y + self.margin) and bird_vel < 0.35:
            return 1
        return 0