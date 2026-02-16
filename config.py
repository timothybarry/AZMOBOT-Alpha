"""
AZMOBOT Configuration
=====================
Single source of truth for all hyperparameters, architecture dimensions,
and training settings. Every module imports from here so nothing drifts.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import torch


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4
SEED = 42

# ---------------------------------------------------------------------------
# SC2 Environment Constants
# ---------------------------------------------------------------------------
SCREEN_SIZE = 64          # spatial resolution for screen features
MINIMAP_SIZE = 64         # spatial resolution for minimap features
NUM_ACTIONS = 573         # total SC2 function IDs (PySC2)
MAX_UNITS = 512           # max units we track per frame
UNIT_FEATURE_DIM = 47     # features per unit (type, health, shield, pos, etc.)
SCALAR_FEATURE_DIM = 21   # player-level scalars (minerals, gas, supply, etc.)
NUM_SCREEN_CHANNELS = 27  # screen feature layers from PySC2
NUM_MINIMAP_CHANNELS = 11 # minimap feature layers from PySC2
MAX_SPATIAL_ARGS = 2      # (x, y) for spatial actions
MAX_SELECTED_UNITS = 64   # max units in a selection group


@dataclass
class FeatureEncoderConfig:
    """Dimensions flowing through the feature encoder."""
    screen_channels: int = NUM_SCREEN_CHANNELS
    minimap_channels: int = NUM_MINIMAP_CHANNELS
    spatial_size: int = SCREEN_SIZE
    scalar_dim: int = SCALAR_FEATURE_DIM
    unit_feature_dim: int = UNIT_FEATURE_DIM
    max_units: int = MAX_UNITS
    # Output embedding sizes per modality
    spatial_embed_dim: int = 256
    scalar_embed_dim: int = 64
    unit_embed_dim: int = 256
    # Final concatenated state embedding
    state_embed_dim: int = 576  # spatial + scalar + unit = 256+64+256


@dataclass
class StrategyConfig:
    """GAN and strategy conditioning dimensions."""
    # Build order representation
    max_build_steps: int = 40          # max build actions in a strategy
    build_action_vocab: int = 120      # distinct buildable unit/structure types
    build_embed_dim: int = 64          # embedding per build step
    # Strategy latent space
    strategy_latent_dim: int = 128     # z dimension for GAN generator
    strategy_embed_dim: int = 128      # conditioning vector fed to policy
    # GAN architecture
    gan_hidden_dim: int = 256
    gan_num_layers: int = 3
    # How often to re-evaluate strategy (game steps)
    strategy_reeval_interval: int = 500
    confidence_threshold: float = 0.3  # re-sample if value drops below


@dataclass
class PolicyConfig:
    """Shared policy network used by both IL and RL."""
    state_dim: int = 576               # from FeatureEncoderConfig.state_embed_dim
    strategy_dim: int = 128            # from StrategyConfig.strategy_embed_dim
    lstm_hidden_dim: int = 384
    lstm_num_layers: int = 2
    num_actions: int = NUM_ACTIONS
    spatial_size: int = SCREEN_SIZE
    # Action head dimensions
    action_embed_dim: int = 256
    spatial_channels: int = 32


@dataclass
class ValueConfig:
    """Value network for PPO critic."""
    state_dim: int = 576
    strategy_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2


# ---------------------------------------------------------------------------
# Training Hyperparameters
# ---------------------------------------------------------------------------
@dataclass
class ILConfig:
    """Imitation learning (behavioral cloning) settings."""
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    action_loss_weight: float = 1.0
    spatial_loss_weight: float = 0.5
    # KL regularization toward uniform to prevent overconfident cloning
    kl_reg_weight: float = 0.01
    replay_dir: str = "data/replays"
    checkpoint_dir: str = "checkpoints/il"
    log_dir: str = "logs/il"
    grad_clip: float = 1.0


@dataclass
class RLConfig:
    """PPO reinforcement learning settings."""
    total_timesteps: int = 5_000_000
    steps_per_rollout: int = 2048
    num_envs: int = 8
    epochs_per_update: int = 4
    batch_size: int = 512
    learning_rate: float = 3e-5
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_loss_coeff: float = 0.5
    entropy_coeff: float = 0.01
    max_grad_norm: float = 0.5
    # IL anchor: KL penalty toward the IL policy to prevent catastrophic forgetting
    il_kl_weight: float = 0.1
    il_kl_decay: float = 0.9999  # anneal the anchor over training
    checkpoint_dir: str = "checkpoints/rl"
    log_dir: str = "logs/rl"
    # Warm start
    il_checkpoint: str = "checkpoints/il/best.pt"


@dataclass
class GANConfig:
    """GAN training for strategy generation."""
    iterations: int = 10_000
    batch_size: int = 128
    lr_generator: float = 2e-4
    lr_discriminator: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    # Wasserstein GP settings
    gp_weight: float = 10.0
    critic_iters: int = 5  # discriminator steps per generator step
    checkpoint_dir: str = "checkpoints/gan"
    log_dir: str = "logs/gan"
    replay_dir: str = "data/replays"


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
@dataclass
class RuntimeConfig:
    """Settings for live play."""
    policy_checkpoint: str = "checkpoints/rl/best.pt"
    gan_checkpoint: str = "checkpoints/gan/best.pt"
    encoder_checkpoint: str = "checkpoints/rl/best.pt"  # bundled with policy
    # Strategy selection
    num_candidate_strategies: int = 8   # GAN samples this many, pick best
    strategy_reeval_interval: int = 500
    confidence_threshold: float = 0.3
    # SC2 connection
    sc2_host: str = "127.0.0.1"
    sc2_port: int = 8168
    race: str = "Protoss"
    map_name: str = "Simple64"
    realtime: bool = False
