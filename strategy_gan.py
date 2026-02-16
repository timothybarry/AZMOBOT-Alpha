"""
Strategy GAN
============
Generates diverse build-order strategies to condition the policy network.
This is what makes the system unpredictable — instead of always opening
the same way, the GAN samples from the learned distribution of viable
strategies seen in replay data.

Architecture: Wasserstein GAN with Gradient Penalty (WGAN-GP)
    Generator:     z ~ N(0,1) → sequence of build actions + timing
    Discriminator: build_order → real/fake score (no sigmoid)

The generator output is a (max_build_steps, build_action_vocab + 1) tensor:
    - Softmax over build_action_vocab for each step (what to build)
    - A scalar timing value for each step (when to build)

At runtime, we also encode the generator's output into a fixed-size
strategy_embed vector that gets fed into the policy network.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List
from config import StrategyConfig


class StrategyGenerator(nn.Module):
    """
    Maps latent noise z → build order sequence.

    Output shape: (B, max_build_steps, build_action_vocab + 1)
        - [:, :, :-1] = action probabilities per step
        - [:, :, -1]  = normalized timing per step
    """

    def __init__(self, cfg: StrategyConfig = None):
        super().__init__()
        self.cfg = cfg or StrategyConfig()

        output_per_step = self.cfg.build_action_vocab + 1  # actions + timing
        total_output = self.cfg.max_build_steps * output_per_step

        layers = []
        prev_dim = self.cfg.strategy_latent_dim
        for _ in range(self.cfg.gan_num_layers):
            layers.extend([
                nn.Linear(prev_dim, self.cfg.gan_hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(self.cfg.gan_hidden_dim),
            ])
            prev_dim = self.cfg.gan_hidden_dim

        self.trunk = nn.Sequential(*layers)
        self.output_proj = nn.Linear(self.cfg.gan_hidden_dim, total_output)

        self.output_per_step = output_per_step

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, strategy_latent_dim) — sampled from N(0, 1)
        Returns:
            build_order: (B, max_build_steps, build_action_vocab + 1)
        """
        x = self.trunk(z)
        x = self.output_proj(x)
        x = x.view(-1, self.cfg.max_build_steps, self.output_per_step)

        # Apply softmax over action dimension, sigmoid over timing
        actions = F.softmax(x[:, :, :-1], dim=-1)
        timing = torch.sigmoid(x[:, :, -1:])
        return torch.cat([actions, timing], dim=-1)

    def sample(self, num_strategies: int, device: torch.device) -> torch.Tensor:
        """Sample build orders from the generator."""
        z = torch.randn(num_strategies, self.cfg.strategy_latent_dim, device=device)
        return self.forward(z)


class StrategyDiscriminator(nn.Module):
    """
    Scores build orders as real (from replays) or fake (from generator).
    No sigmoid — this is a WGAN critic, outputs unbounded scores.
    """

    def __init__(self, cfg: StrategyConfig = None):
        super().__init__()
        self.cfg = cfg or StrategyConfig()

        input_per_step = self.cfg.build_action_vocab + 1
        flat_dim = self.cfg.max_build_steps * input_per_step

        layers = []
        prev_dim = flat_dim
        for _ in range(self.cfg.gan_num_layers):
            layers.extend([
                nn.Linear(prev_dim, self.cfg.gan_hidden_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
            ])
            prev_dim = self.cfg.gan_hidden_dim

        layers.append(nn.Linear(self.cfg.gan_hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, build_order: torch.Tensor) -> torch.Tensor:
        """
        Args:
            build_order: (B, max_build_steps, build_action_vocab + 1)
        Returns:
            score: (B, 1) — higher = more real
        """
        x = build_order.flatten(1)
        return self.net(x)


class StrategyEncoder(nn.Module):
    """
    Encodes a build order into a fixed-size strategy embedding vector.
    This is the bridge between the GAN and the policy network.

    Used in two contexts:
        1. Training (IL): encode build orders extracted from replays
        2. Runtime: encode GAN-generated build orders

    The encoding is a learned compression that the policy network
    can condition on — it captures the "gist" of a strategy.
    """

    def __init__(self, cfg: StrategyConfig = None):
        super().__init__()
        self.cfg = cfg or StrategyConfig()

        # Per-step embedding
        step_input = self.cfg.build_action_vocab + 1
        self.step_embed = nn.Linear(step_input, self.cfg.build_embed_dim)

        # Sequence processing with GRU (lighter than transformer for encoding)
        self.gru = nn.GRU(
            input_size=self.cfg.build_embed_dim,
            hidden_size=self.cfg.strategy_embed_dim,
            num_layers=1,
            batch_first=True,
        )

    def forward(self, build_order: torch.Tensor) -> torch.Tensor:
        """
        Args:
            build_order: (B, max_build_steps, build_action_vocab + 1)
        Returns:
            strategy_embed: (B, strategy_embed_dim)
        """
        step_embeds = F.relu(self.step_embed(build_order))
        _, h_n = self.gru(step_embeds)  # h_n: (1, B, strategy_embed_dim)
        return h_n.squeeze(0)

    def encode_from_action_ids(
        self,
        action_ids: torch.Tensor,
        timings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convenience method for encoding build orders from replay data
        where we have discrete action IDs rather than soft distributions.

        Args:
            action_ids: (B, max_build_steps) — integer action indices
            timings:    (B, max_build_steps) — normalized timing values
        Returns:
            strategy_embed: (B, strategy_embed_dim)
        """
        # One-hot encode action IDs
        one_hot = F.one_hot(
            action_ids.long(), num_classes=self.cfg.build_action_vocab
        ).float()
        build_order = torch.cat([one_hot, timings.unsqueeze(-1)], dim=-1)
        return self.forward(build_order)


class StrategyGAN(nn.Module):
    """
    Complete GAN system bundling generator, discriminator, and encoder.
    Provides the full interface needed by both training and runtime.
    """

    def __init__(self, cfg: StrategyConfig = None):
        super().__init__()
        self.cfg = cfg or StrategyConfig()

        self.generator = StrategyGenerator(self.cfg)
        self.discriminator = StrategyDiscriminator(self.cfg)
        self.encoder = StrategyEncoder(self.cfg)

    def generate_strategies(
        self,
        num_strategies: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate build orders AND their strategy embeddings.
        This is the primary runtime interface.

        Returns:
            build_orders:     (N, max_build_steps, build_action_vocab + 1)
            strategy_embeds:  (N, strategy_embed_dim)
        """
        build_orders = self.generator.sample(num_strategies, device)
        strategy_embeds = self.encoder(build_orders)
        return build_orders, strategy_embeds

    def encode_replay_strategy(
        self,
        action_ids: torch.Tensor,
        timings: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a build order from replay data."""
        return self.encoder.encode_from_action_ids(action_ids, timings)
