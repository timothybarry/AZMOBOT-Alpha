"""
Value Network (PPO Critic)
==========================
Estimates V(s, z) — the expected return from state s under strategy z.
Used during RL training for advantage estimation and during runtime
for confidence-based strategy re-evaluation.

Separate from the policy network (no shared trunk) following best
practices from PPO implementations that show separate critics
reduce variance in advantage estimates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ValueConfig


class ValueNetwork(nn.Module):
    """
    State-value function conditioned on the strategy embedding.

    During RL training: provides baseline for advantage computation.
    During runtime: confidence signal — if V drops below threshold,
    the strategy selector re-samples from the GAN.
    """

    def __init__(self, cfg: ValueConfig = None):
        super().__init__()
        self.cfg = cfg or ValueConfig()

        input_dim = self.cfg.state_dim + self.cfg.strategy_dim

        layers = []
        prev_dim = input_dim
        for _ in range(self.cfg.num_layers):
            layers.extend([
                nn.Linear(prev_dim, self.cfg.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(self.cfg.hidden_dim),
            ])
            prev_dim = self.cfg.hidden_dim

        self.trunk = nn.Sequential(*layers)
        self.value_head = nn.Linear(self.cfg.hidden_dim, 1)

    def forward(
        self,
        state_embed: torch.Tensor,
        strategy_embed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            state_embed:    (B, state_dim)
            strategy_embed: (B, strategy_dim)
        Returns:
            value: (B,) scalar value estimates
        """
        x = torch.cat([state_embed, strategy_embed], dim=-1)
        x = self.trunk(x)
        return self.value_head(x).squeeze(-1)

    def estimate_confidence(
        self,
        state_embed: torch.Tensor,
        strategy_embed: torch.Tensor,
    ) -> float:
        """
        Runtime helper: returns a normalized confidence score [0, 1].
        Used by the strategy selector to decide when to re-sample.
        """
        with torch.no_grad():
            v = self.forward(state_embed, strategy_embed)
            # Sigmoid maps raw value to [0, 1] confidence
            return torch.sigmoid(v).item()
