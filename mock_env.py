"""
Mock SC2 Environment
====================
A lightweight environment that mimics the SC2 observation/action interface.
Used for testing the full pipeline without StarCraft installed.

Provides:
    - Realistic observation shapes matching PySC2 output
    - Valid step/reset interface
    - Simple reward signal (random with episode termination)
"""

import numpy as np
from typing import Dict, Tuple
from config import (
    NUM_SCREEN_CHANNELS, NUM_MINIMAP_CHANNELS, SCREEN_SIZE,
    SCALAR_FEATURE_DIM, MAX_UNITS, UNIT_FEATURE_DIM, NUM_ACTIONS,
)


class MockSC2Env:
    """
    Mock StarCraft II environment for testing.

    Observation space matches PySC2 feature dimensions exactly.
    Actions are accepted in the same format the bot produces.
    """

    def __init__(
        self,
        max_steps: int = 2000,
        win_probability: float = 0.5,
    ):
        self.max_steps = max_steps
        self.win_probability = win_probability
        self.current_step = 0
        self.done = False

    def reset(self) -> Dict[str, np.ndarray]:
        """Reset and return initial observation."""
        self.current_step = 0
        self.done = False
        return self._get_observation()

    def step(
        self,
        action_id: int,
        spatial_target: Tuple[int, int] = (0, 0),
    ) -> Tuple[Dict, float, bool, Dict]:
        """
        Execute an action and return (obs, reward, done, info).

        Reward shaping:
            - Small positive reward for taking any action (keeps things moving)
            - Occasional larger reward for "good" actions (random)
            - Win/loss reward at episode end
        """
        self.current_step += 1

        # Per-step reward: small baseline + occasional bonus
        reward = 0.01  # alive bonus
        if np.random.random() < 0.05:
            reward += np.random.choice([-0.1, 0.1, 0.2])

        # Episode termination
        if self.current_step >= self.max_steps:
            self.done = True
            # Win/loss
            if np.random.random() < self.win_probability:
                reward += 1.0
            else:
                reward -= 1.0
        elif np.random.random() < 0.001:
            # Rare early termination
            self.done = True
            reward -= 0.5

        obs = self._get_observation()
        info = {
            "game_loop": self.current_step * 8,
            "available_actions": self._get_available_actions(),
        }

        return obs, reward, self.done, info

    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Generate a mock observation with correct shapes."""
        num_units = np.random.randint(10, MAX_UNITS)
        units = np.zeros((MAX_UNITS, UNIT_FEATURE_DIM), dtype=np.float32)
        units[:num_units] = np.random.randn(num_units, UNIT_FEATURE_DIM).astype(np.float32)
        unit_mask = np.zeros(MAX_UNITS, dtype=bool)
        unit_mask[:num_units] = True

        return {
            "screen": np.random.randn(
                NUM_SCREEN_CHANNELS, SCREEN_SIZE, SCREEN_SIZE
            ).astype(np.float32),
            "minimap": np.random.randn(
                NUM_MINIMAP_CHANNELS, SCREEN_SIZE, SCREEN_SIZE
            ).astype(np.float32),
            "scalars": np.random.randn(SCALAR_FEATURE_DIM).astype(np.float32),
            "units": units,
            "unit_mask": unit_mask,
        }

    def _get_available_actions(self):
        """Return a subset of valid actions (simulates SC2 constraints)."""
        # Always include no-op (0) and some common actions
        always_available = [0, 1, 2, 3, 4, 5]  # no-op, move, select, etc.
        random_actions = np.random.choice(
            range(6, NUM_ACTIONS), size=50, replace=False
        ).tolist()
        return always_available + random_actions

    def close(self):
        pass
