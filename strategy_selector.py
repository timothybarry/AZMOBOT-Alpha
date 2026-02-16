"""
Strategy Selector
=================
Runtime component that manages strategy selection using the trained GAN.

This is the "all parts moving" integration point:
    1. GAN generator proposes candidate strategies
    2. Strategy encoder converts them to embeddings
    3. Value network scores each candidate given current game state
    4. Best strategy is selected and fed to the policy
    5. During play, value network monitors confidence
    6. If confidence drops below threshold → re-sample from GAN

This creates an adaptive, unpredictable bot that can change its
high-level plan mid-game based on how the game is going.
"""

import logging
import torch
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
from dataclasses import dataclass

from config import StrategyConfig, RuntimeConfig, DEVICE
from models.strategy_gan import StrategyGAN, StrategyGenerator, StrategyEncoder
from models.value_network import ValueNetwork

logger = logging.getLogger(__name__)


@dataclass
class ActiveStrategy:
    """Tracks the currently active strategy during a game."""
    build_order: torch.Tensor       # (max_build_steps, build_action_vocab + 1)
    embedding: torch.Tensor         # (strategy_embed_dim,)
    initial_confidence: float       # value estimate when selected
    steps_active: int = 0           # how long this strategy has been running
    times_resampled: int = 0        # how many times we've changed strategy


class StrategySelector:
    """
    Manages strategy lifecycle during live play.

    Flow per game:
        1. Game start → sample N candidates from GAN → pick best via value network
        2. Each step → check confidence, increment counter
        3. If confidence < threshold OR steps > interval → re-evaluate
        4. Re-evaluation: sample new candidates, compare to current, switch if better
    """

    def __init__(
        self,
        generator: StrategyGenerator,
        encoder: StrategyEncoder,
        value_net: ValueNetwork,
        runtime_cfg: RuntimeConfig = None,
        strategy_cfg: StrategyConfig = None,
    ):
        self.generator = generator
        self.encoder = encoder
        self.value_net = value_net
        self.runtime_cfg = runtime_cfg or RuntimeConfig()
        self.strategy_cfg = strategy_cfg or StrategyConfig()

        self.active_strategy: Optional[ActiveStrategy] = None

    def select_initial_strategy(
        self,
        state_embed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Select the opening strategy at game start.

        Samples multiple candidates from the GAN and picks the one
        the value network is most confident about given the initial state.

        Args:
            state_embed: (state_dim,) initial game state embedding

        Returns:
            strategy_embed: (strategy_embed_dim,) the chosen strategy
        """
        num_candidates = self.runtime_cfg.num_candidate_strategies

        with torch.no_grad():
            # GAN generates candidate build orders
            build_orders, strategy_embeds = self.generator_sample(num_candidates)

            # Value network scores each candidate
            state_expanded = state_embed.unsqueeze(0).expand(num_candidates, -1)
            values = self.value_net(state_expanded, strategy_embeds)

            # Pick the highest-valued strategy
            best_idx = values.argmax().item()

        self.active_strategy = ActiveStrategy(
            build_order=build_orders[best_idx],
            embedding=strategy_embeds[best_idx],
            initial_confidence=values[best_idx].item(),
        )

        logger.info(
            f"Selected initial strategy (confidence: {values[best_idx]:.3f}, "
            f"best of {num_candidates} candidates)"
        )

        return self.active_strategy.embedding

    def step(
        self,
        state_embed: torch.Tensor,
    ) -> Tuple[torch.Tensor, bool]:
        """
        Called every game step. Returns the current strategy embedding
        and whether a strategy change occurred.

        Args:
            state_embed: (state_dim,) current game state

        Returns:
            strategy_embed: (strategy_embed_dim,)
            changed: whether the strategy was re-sampled this step
        """
        if self.active_strategy is None:
            # First call — select initial strategy
            embed = self.select_initial_strategy(state_embed)
            return embed, True

        self.active_strategy.steps_active += 1
        changed = False

        # Check if we should re-evaluate
        should_reeval = (
            self.active_strategy.steps_active
            >= self.runtime_cfg.strategy_reeval_interval
        )

        if should_reeval:
            # Check confidence
            confidence = self._get_confidence(state_embed)

            if confidence < self.runtime_cfg.confidence_threshold:
                # Confidence dropped — try new strategies
                changed = self._maybe_switch_strategy(state_embed)
                self.active_strategy.steps_active = 0  # reset counter

        return self.active_strategy.embedding, changed

    def _maybe_switch_strategy(
        self,
        state_embed: torch.Tensor,
    ) -> bool:
        """
        Sample new candidates and switch if any is significantly better.

        Returns True if the strategy was changed.
        """
        num_candidates = self.runtime_cfg.num_candidate_strategies

        with torch.no_grad():
            # Score current strategy
            current_value = self.value_net(
                state_embed.unsqueeze(0),
                self.active_strategy.embedding.unsqueeze(0),
            ).item()

            # Score new candidates
            build_orders, strategy_embeds = self.generator_sample(num_candidates)
            state_expanded = state_embed.unsqueeze(0).expand(num_candidates, -1)
            values = self.value_net(state_expanded, strategy_embeds)

            best_idx = values.argmax().item()
            best_value = values[best_idx].item()

        # Switch only if the new strategy is meaningfully better
        improvement_threshold = 0.05
        if best_value > current_value + improvement_threshold:
            self.active_strategy = ActiveStrategy(
                build_order=build_orders[best_idx],
                embedding=strategy_embeds[best_idx],
                initial_confidence=best_value,
                times_resampled=self.active_strategy.times_resampled + 1,
            )
            logger.info(
                f"Strategy switch! New confidence: {best_value:.3f} "
                f"(was {current_value:.3f}), "
                f"resampled {self.active_strategy.times_resampled} times"
            )
            return True

        return False

    def _get_confidence(self, state_embed: torch.Tensor) -> float:
        """Get normalized confidence for the current strategy."""
        with torch.no_grad():
            value = self.value_net(
                state_embed.unsqueeze(0),
                self.active_strategy.embedding.unsqueeze(0),
            )
            return torch.sigmoid(value).item()

    def generator_sample(
        self, num_strategies: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample build orders and encode them."""
        with torch.no_grad():
            build_orders = self.generator.sample(num_strategies, DEVICE)
            strategy_embeds = self.encoder(build_orders)
        return build_orders, strategy_embeds

    def reset(self):
        """Reset for a new game."""
        self.active_strategy = None

    def get_status(self) -> Dict:
        """Return current strategy status for debugging."""
        if self.active_strategy is None:
            return {"active": False}
        return {
            "active": True,
            "steps_active": self.active_strategy.steps_active,
            "times_resampled": self.active_strategy.times_resampled,
            "initial_confidence": self.active_strategy.initial_confidence,
        }
