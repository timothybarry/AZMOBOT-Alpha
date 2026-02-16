"""
AZMOBOT — Main Runtime Bot
============================
THE integration point. This is where all parts move together:

    ┌─────────────────────────────────────────────────────┐
    │                    GAME LOOP                         │
    │                                                      │
    │  SC2 Observation                                     │
    │       │                                              │
    │       ▼                                              │
    │  FeatureEncoder  ──→  state_embed                    │
    │                           │                          │
    │                           ├──→ StrategySelector      │
    │                           │        │                 │
    │                           │    GAN Generator         │
    │                           │        │                 │
    │                           │    StrategyEncoder       │
    │                           │        │                 │
    │                           │    strategy_embed        │
    │                           │        │                 │
    │                           │    ValueNetwork          │
    │                           │    (confidence check)    │
    │                           │        │                 │
    │                           ▼        ▼                 │
    │                    PolicyNetwork                     │
    │                    (IL→RL trained)                   │
    │                           │                          │
    │                           ▼                          │
    │                    ActionTranslator                  │
    │                           │                          │
    │                           ▼                          │
    │                    SC2 Action                        │
    └─────────────────────────────────────────────────────┘

At every game step:
    1. Encode the observation (FeatureEncoder)
    2. Get/update strategy (StrategySelector + GAN + ValueNetwork)
    3. Compute action (PolicyNetwork conditioned on state + strategy)
    4. Translate to SC2 API call (ActionTranslator)

The GAN is ACTIVELY generating strategies during the game.
The ValueNetwork is ACTIVELY monitoring confidence.
The PolicyNetwork is making decisions conditioned on GAN output.
This is a fully integrated system, not isolated modules.
"""

import logging
import torch
import numpy as np
from typing import Dict, Optional, Tuple

from config import (
    RuntimeConfig, PolicyConfig, ValueConfig,
    FeatureEncoderConfig, StrategyConfig, DEVICE,
)
from models.feature_encoder import FeatureEncoder
from models.policy_network import PolicyNetwork
from models.value_network import ValueNetwork
from models.strategy_gan import StrategyGenerator, StrategyEncoder

from runtime.strategy_selector import StrategySelector
from runtime.action_translator import ActionTranslator, SC2Action

logger = logging.getLogger(__name__)


class AzmoBot:
    """
    The integrated runtime bot.

    Loads trained weights for all components and runs them
    together in the game loop. All three ML techniques contribute
    to every single action decision:

        - IL: provided the initial weight foundation
        - RL: refined those weights via self-play
        - GAN: generates the strategy conditioning in real-time

    Usage:
        bot = AzmoBot()
        bot.load_checkpoints("checkpoints/rl/best.pt", "checkpoints/gan/best.pt")

        obs = env.reset()
        while not done:
            action = bot.step(obs)
            obs, reward, done, info = env.step(action)
        bot.reset()
    """

    def __init__(
        self,
        runtime_cfg: RuntimeConfig = None,
        policy_cfg: PolicyConfig = None,
        value_cfg: ValueConfig = None,
        encoder_cfg: FeatureEncoderConfig = None,
        strategy_cfg: StrategyConfig = None,
    ):
        self.runtime_cfg = runtime_cfg or RuntimeConfig()
        self.policy_cfg = policy_cfg or PolicyConfig()
        self.value_cfg = value_cfg or ValueConfig()
        self.encoder_cfg = encoder_cfg or FeatureEncoderConfig()
        self.strategy_cfg = strategy_cfg or StrategyConfig()

        # ── Build all components ──
        self.feature_encoder = FeatureEncoder(self.encoder_cfg).to(DEVICE)
        self.policy = PolicyNetwork(self.policy_cfg).to(DEVICE)
        self.value_net = ValueNetwork(self.value_cfg).to(DEVICE)
        self.generator = StrategyGenerator(self.strategy_cfg).to(DEVICE)
        self.strategy_encoder = StrategyEncoder(self.strategy_cfg).to(DEVICE)

        # ── Strategy selector (GAN + value-based re-evaluation) ──
        self.strategy_selector = StrategySelector(
            generator=self.generator,
            encoder=self.strategy_encoder,
            value_net=self.value_net,
            runtime_cfg=self.runtime_cfg,
            strategy_cfg=self.strategy_cfg,
        )

        # ── Action translator ──
        self.action_translator = ActionTranslator(
            spatial_size=self.encoder_cfg.spatial_size
        )

        # ── LSTM state (carried across game steps) ──
        self.lstm_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        # ── Game step counter ──
        self.game_step = 0
        self.loaded = False

    def load_checkpoints(
        self,
        rl_checkpoint: str = None,
        gan_checkpoint: str = None,
    ):
        """
        Load trained weights for all components.

        The RL checkpoint contains: feature_encoder, strategy_encoder, policy, value_net
        The GAN checkpoint contains: generator, encoder (may override strategy_encoder)

        Args:
            rl_checkpoint: path to RL-trained checkpoint
            gan_checkpoint: path to GAN-trained checkpoint
        """
        rl_path = rl_checkpoint or self.runtime_cfg.policy_checkpoint
        gan_path = gan_checkpoint or self.runtime_cfg.gan_checkpoint

        # Load RL checkpoint (contains policy + encoder + value)
        rl_ckpt = torch.load(rl_path, map_location=DEVICE, weights_only=False)
        self.feature_encoder.load_state_dict(rl_ckpt["feature_encoder"])
        self.policy.load_state_dict(rl_ckpt["policy"])
        self.value_net.load_state_dict(rl_ckpt["value_net"])
        logger.info(f"Loaded RL checkpoint: {rl_path}")

        # Load GAN checkpoint (generator + encoder)
        gan_ckpt = torch.load(gan_path, map_location=DEVICE, weights_only=False)
        self.generator.load_state_dict(gan_ckpt["generator"])
        self.strategy_encoder.load_state_dict(gan_ckpt["encoder"])
        logger.info(f"Loaded GAN checkpoint: {gan_path}")

        # Set all to eval mode
        self.feature_encoder.eval()
        self.policy.eval()
        self.value_net.eval()
        self.generator.eval()
        self.strategy_encoder.eval()

        self.loaded = True
        logger.info("AzmoBot fully loaded — all components ready")

    def step(
        self,
        observation: Dict,
        available_actions: list = None,
        deterministic: bool = False,
    ) -> SC2Action:
        """
        Main game step: observation in → SC2 action out.

        This is where ALL THREE ML techniques are active:
            - FeatureEncoder (IL/RL trained) processes the observation
            - StrategySelector (GAN-powered) provides/updates strategy
            - PolicyNetwork (IL→RL trained) selects the action
            - ValueNetwork (RL trained) monitors confidence

        Args:
            observation: dict with screen, minimap, scalars, units, unit_mask
            available_actions: list of valid action IDs in current state
            deterministic: if True, always pick highest-probability action

        Returns:
            SC2Action ready for the environment
        """
        self.game_step += 1

        with torch.no_grad():
            # ── Step 1: Encode observation ──
            state_embed = self._encode_observation(observation)

            # ── Step 2: Get strategy from GAN + value network ──
            strategy_embed, strategy_changed = self.strategy_selector.step(
                state_embed
            )

            if strategy_changed:
                # Reset LSTM when strategy changes — new plan, fresh context
                self.lstm_state = None
                logger.debug(f"Step {self.game_step}: strategy changed, LSTM reset")

            # ── Step 3: Policy network selects action ──
            action_id, spatial, arg_dict, self.lstm_state = self.policy.sample_action(
                state_embed.unsqueeze(0),
                strategy_embed.unsqueeze(0),
                self.lstm_state,
                deterministic=deterministic,
            )

        # ── Step 4: Translate to SC2 action ──
        sc2_action = self.action_translator.translate(
            action_id, spatial, arg_dict, available_actions
        )

        if self.game_step % 100 == 0:
            status = self.strategy_selector.get_status()
            logger.debug(
                f"Step {self.game_step}: action={action_id}, "
                f"spatial={spatial}, strategy_status={status}"
            )

        return sc2_action

    def reset(self):
        """Reset for a new game."""
        self.lstm_state = None
        self.game_step = 0
        self.strategy_selector.reset()
        logger.info("AzmoBot reset for new game")

    def _encode_observation(self, obs: Dict) -> torch.Tensor:
        """Convert raw observation dict to state embedding tensor."""
        screen = torch.tensor(
            obs["screen"], dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)
        minimap = torch.tensor(
            obs["minimap"], dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)
        scalars = torch.tensor(
            obs["scalars"], dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)
        units = torch.tensor(
            obs["units"], dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)
        unit_mask = torch.tensor(
            obs["unit_mask"], dtype=torch.bool
        ).unsqueeze(0).to(DEVICE)

        state_embed = self.feature_encoder(
            screen, minimap, scalars, units, unit_mask
        )
        return state_embed.squeeze(0)  # (state_dim,)

    def get_diagnostics(self) -> Dict:
        """Return runtime diagnostics for monitoring."""
        return {
            "game_step": self.game_step,
            "strategy": self.strategy_selector.get_status(),
            "device": str(DEVICE),
            "loaded": self.loaded,
        }
