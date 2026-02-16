"""
Reinforcement Learning Trainer (PPO)
=====================================
Phase 2: fine-tune the IL-pretrained policy via Proximal Policy Optimization.

Key design decisions:
    1. WARM START: loads IL checkpoint weights into the same PolicyNetwork
    2. KL ANCHOR: penalizes divergence from the IL policy to prevent
       catastrophic forgetting (annealed over training)
    3. STRATEGY CONDITIONING: the GAN (trained in Phase 3) or the
       StrategyEncoder provides the strategy embedding during rollouts
    4. GAE: Generalized Advantage Estimation with the ValueNetwork

The PPO update uses the clipped surrogate objective:
    L_clip = min(r * A, clip(r, 1-ε, 1+ε) * A)
where r = π_new(a|s) / π_old(a|s)
"""

import os
import copy
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

from config import (
    RLConfig, PolicyConfig, ValueConfig,
    FeatureEncoderConfig, StrategyConfig, DEVICE,
)
from models.feature_encoder import FeatureEncoder
from models.policy_network import PolicyNetwork
from models.value_network import ValueNetwork
from models.strategy_gan import StrategyEncoder

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rollout storage
# ---------------------------------------------------------------------------

@dataclass
class RolloutBatch:
    """Stored experience from a single rollout."""
    state_embeds: torch.Tensor       # (T, state_dim)
    strategy_embeds: torch.Tensor    # (T, strategy_dim)
    action_ids: torch.Tensor         # (T,)
    spatial_targets: torch.Tensor    # (T, 2)
    log_probs: torch.Tensor          # (T,) log π_old(a|s)
    values: torch.Tensor             # (T,) V(s)
    rewards: torch.Tensor            # (T,)
    dones: torch.Tensor              # (T,)
    advantages: torch.Tensor         # (T,) — computed after rollout
    returns: torch.Tensor            # (T,) — computed after rollout


class RolloutBuffer:
    """
    Stores rollout data and computes GAE advantages.
    """

    def __init__(self, cfg: RLConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.state_embeds = []
        self.strategy_embeds = []
        self.action_ids = []
        self.spatial_targets = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []

    def add(
        self,
        state_embed: torch.Tensor,
        strategy_embed: torch.Tensor,
        action_id: int,
        spatial_target: Tuple[int, int],
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ):
        self.state_embeds.append(state_embed.detach().cpu())
        self.strategy_embeds.append(strategy_embed.detach().cpu())
        self.action_ids.append(action_id)
        self.spatial_targets.append(spatial_target)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def compute_advantages(self, last_value: float) -> RolloutBatch:
        """
        Compute GAE-lambda advantages and discounted returns.
        """
        T = len(self.rewards)
        advantages = np.zeros(T, dtype=np.float32)
        returns = np.zeros(T, dtype=np.float32)

        gae = 0.0
        next_value = last_value

        for t in reversed(range(T)):
            mask = 1.0 - float(self.dones[t])
            delta = (
                self.rewards[t]
                + self.cfg.gamma * next_value * mask
                - self.values[t]
            )
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae
            advantages[t] = gae
            returns[t] = advantages[t] + self.values[t]
            next_value = self.values[t]

        batch = RolloutBatch(
            state_embeds=torch.stack(self.state_embeds),
            strategy_embeds=torch.stack(self.strategy_embeds),
            action_ids=torch.tensor(self.action_ids, dtype=torch.long),
            spatial_targets=torch.tensor(self.spatial_targets, dtype=torch.long),
            log_probs=torch.tensor(self.log_probs, dtype=torch.float32),
            values=torch.tensor(self.values, dtype=torch.float32),
            rewards=torch.tensor(self.rewards, dtype=torch.float32),
            dones=torch.tensor([float(d) for d in self.dones], dtype=torch.float32),
            advantages=torch.tensor(advantages),
            returns=torch.tensor(returns),
        )

        self.reset()
        return batch


# ---------------------------------------------------------------------------
# PPO Trainer
# ---------------------------------------------------------------------------

class RLTrainer:
    """
    PPO trainer with IL warm start and KL anchor.

    Training flow:
        1. Load IL checkpoint (feature_encoder, strategy_encoder, policy)
        2. Create value network (critic) fresh
        3. Freeze a copy of the IL policy as the KL anchor
        4. Run PPO with rollouts from the SC2 environment
        5. Anneal the KL anchor weight over training

    The trained policy is the SAME architecture as IL — just with
    refined weights. This is what runs at inference time.
    """

    def __init__(
        self,
        rl_cfg: RLConfig = None,
        policy_cfg: PolicyConfig = None,
        value_cfg: ValueConfig = None,
        encoder_cfg: FeatureEncoderConfig = None,
        strategy_cfg: StrategyConfig = None,
    ):
        self.rl_cfg = rl_cfg or RLConfig()
        self.policy_cfg = policy_cfg or PolicyConfig()
        self.value_cfg = value_cfg or ValueConfig()
        self.encoder_cfg = encoder_cfg or FeatureEncoderConfig()
        self.strategy_cfg = strategy_cfg or StrategyConfig()

        # ── Build models ──
        self.feature_encoder = FeatureEncoder(self.encoder_cfg).to(DEVICE)
        self.strategy_encoder = StrategyEncoder(self.strategy_cfg).to(DEVICE)
        self.policy = PolicyNetwork(self.policy_cfg).to(DEVICE)
        self.value_net = ValueNetwork(self.value_cfg).to(DEVICE)

        # ── IL anchor (frozen copy for KL penalty) ──
        self.il_policy: Optional[PolicyNetwork] = None
        self.il_kl_weight = self.rl_cfg.il_kl_weight

        # ── Optimizers ──
        policy_params = (
            list(self.feature_encoder.parameters())
            + list(self.policy.parameters())
        )
        self.policy_optimizer = Adam(
            policy_params, lr=self.rl_cfg.learning_rate
        )
        self.value_optimizer = Adam(
            self.value_net.parameters(), lr=self.rl_cfg.learning_rate
        )

        # ── Rollout buffer ──
        self.rollout_buffer = RolloutBuffer(self.rl_cfg)

        # ── Bookkeeping ──
        self.total_steps = 0
        self.best_reward = -float("inf")
        Path(self.rl_cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def load_il_checkpoint(self, path: str):
        """
        Load IL-pretrained weights and create the frozen KL anchor.
        This is the critical warm-start step.
        """
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

        self.feature_encoder.load_state_dict(ckpt["feature_encoder"])
        self.strategy_encoder.load_state_dict(ckpt["strategy_encoder"])
        self.policy.load_state_dict(ckpt["policy"])

        # Create frozen copy of IL policy for KL anchor
        self.il_policy = PolicyNetwork(self.policy_cfg).to(DEVICE)
        self.il_policy.load_state_dict(ckpt["policy"])
        for param in self.il_policy.parameters():
            param.requires_grad = False
        self.il_policy.eval()

        logger.info(f"Loaded IL checkpoint from {path} (KL anchor created)")

    def train(self, env, num_updates: int = None) -> Dict[str, float]:
        """
        Main RL training loop.

        Args:
            env: SC2 environment (or MockSC2Env) with step/reset interface
            num_updates: number of PPO updates (default: derived from total_timesteps)
        """
        if num_updates is None:
            num_updates = (
                self.rl_cfg.total_timesteps // self.rl_cfg.steps_per_rollout
            )

        logger.info(f"Starting RL training: {num_updates} updates")

        obs = env.reset()
        lstm_state = None
        episode_rewards = []
        current_episode_reward = 0.0

        for update in range(num_updates):
            # ── Collect rollout ──
            rollout_batch, obs, lstm_state, ep_rewards = self._collect_rollout(
                env, obs, lstm_state
            )
            episode_rewards.extend(ep_rewards)

            # ── PPO update ──
            update_metrics = self._ppo_update(rollout_batch)

            # ── Anneal IL KL anchor ──
            self.il_kl_weight *= self.rl_cfg.il_kl_decay

            # ── Logging ──
            if (update + 1) % 10 == 0:
                avg_reward = np.mean(episode_rewards[-100:]) if episode_rewards else 0
                logger.info(
                    f"Update {update+1}/{num_updates} — "
                    f"avg_reward: {avg_reward:.2f}, "
                    f"policy_loss: {update_metrics['policy_loss']:.4f}, "
                    f"value_loss: {update_metrics['value_loss']:.4f}, "
                    f"kl_anchor: {update_metrics.get('kl_anchor', 0):.4f}, "
                    f"il_kl_weight: {self.il_kl_weight:.6f}"
                )

                if avg_reward > self.best_reward:
                    self.best_reward = avg_reward
                    self.save_checkpoint(
                        os.path.join(self.rl_cfg.checkpoint_dir, "best.pt")
                    )

        return {
            "final_avg_reward": np.mean(episode_rewards[-100:]) if episode_rewards else 0,
            "total_episodes": len(episode_rewards),
        }

    def _collect_rollout(self, env, obs, lstm_state):
        """
        Collect self.rl_cfg.steps_per_rollout steps of experience.
        """
        self.feature_encoder.eval()
        self.strategy_encoder.eval()
        self.policy.eval()
        self.value_net.eval()

        episode_rewards = []
        current_episode_reward = 0.0

        # Get a strategy embedding for this rollout
        # (In full system, this comes from the GAN)
        strategy_embed = self._get_strategy_embed(obs)

        for step in range(self.rl_cfg.steps_per_rollout):
            with torch.no_grad():
                state_embed = self._encode_obs(obs)
                strategy_embed_t = strategy_embed.unsqueeze(0) if strategy_embed.dim() == 1 else strategy_embed

                # Get action from policy
                output = self.policy(
                    state_embed.unsqueeze(0),
                    strategy_embed_t,
                    lstm_state,
                )

                action_dist = torch.distributions.Categorical(
                    logits=output.action_logits
                )
                action_id = action_dist.sample()
                action_log_prob = action_dist.log_prob(action_id)

                spatial_dist = torch.distributions.Categorical(
                    logits=output.spatial_logits
                )
                spatial_flat = spatial_dist.sample()
                spatial_log_prob = spatial_dist.log_prob(spatial_flat)

                total_log_prob = action_log_prob + spatial_log_prob

                # Value estimate
                value = self.value_net(
                    state_embed.unsqueeze(0),
                    strategy_embed_t,
                )

                lstm_state = output.lstm_state

            # Convert spatial
            sx = (spatial_flat % self.policy_cfg.spatial_size).item()
            sy = (spatial_flat // self.policy_cfg.spatial_size).item()

            # Step environment
            next_obs, reward, done, info = env.step(action_id.item(), (sx, sy))

            # Store experience
            self.rollout_buffer.add(
                state_embed=state_embed,
                strategy_embed=strategy_embed,
                action_id=action_id.item(),
                spatial_target=(sx, sy),
                log_prob=total_log_prob.item(),
                value=value.item(),
                reward=reward,
                done=done,
            )

            current_episode_reward += reward
            self.total_steps += 1

            if done:
                episode_rewards.append(current_episode_reward)
                current_episode_reward = 0.0
                obs = env.reset()
                lstm_state = None
                strategy_embed = self._get_strategy_embed(obs)
            else:
                obs = next_obs

        # Compute last value for GAE
        with torch.no_grad():
            last_state = self._encode_obs(obs)
            se = strategy_embed.unsqueeze(0) if strategy_embed.dim() == 1 else strategy_embed
            last_value = self.value_net(last_state.unsqueeze(0), se).item()

        batch = self.rollout_buffer.compute_advantages(last_value)
        return batch, obs, lstm_state, episode_rewards

    def _ppo_update(self, batch: RolloutBatch) -> Dict[str, float]:
        """
        PPO clipped surrogate update with IL KL anchor.
        """
        self.feature_encoder.train()
        self.policy.train()
        self.value_net.train()

        # Move batch to device
        state_embeds = batch.state_embeds.to(DEVICE)
        strategy_embeds = batch.strategy_embeds.to(DEVICE)
        action_ids = batch.action_ids.to(DEVICE)
        spatial_targets = batch.spatial_targets.to(DEVICE)
        old_log_probs = batch.log_probs.to(DEVICE)
        advantages = batch.advantages.to(DEVICE)
        returns = batch.returns.to(DEVICE)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl_anchor = 0.0
        num_updates = 0

        T = state_embeds.shape[0]

        for epoch in range(self.rl_cfg.epochs_per_update):
            # Shuffle and create mini-batches
            indices = torch.randperm(T)

            for start in range(0, T, self.rl_cfg.batch_size):
                end = min(start + self.rl_cfg.batch_size, T)
                idx = indices[start:end]

                mb_states = state_embeds[idx]
                mb_strategies = strategy_embeds[idx]
                mb_actions = action_ids[idx]
                mb_spatials = spatial_targets[idx]
                mb_old_log_probs = old_log_probs[idx]
                mb_advantages = advantages[idx]
                mb_returns = returns[idx]

                # ── Forward pass ──
                output = self.policy(
                    mb_states, mb_strategies,
                    action_ids=mb_actions,
                    spatial_targets=mb_spatials,
                )
                new_log_probs = output.action_log_prob + output.spatial_log_prob

                # ── Policy loss (clipped surrogate) ──
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - self.rl_cfg.clip_epsilon,
                        1.0 + self.rl_cfg.clip_epsilon,
                    )
                    * mb_advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                # ── Entropy bonus ──
                entropy_loss = -output.entropy.mean()

                # ── IL KL anchor ──
                kl_anchor = torch.tensor(0.0, device=DEVICE)
                if self.il_policy is not None and self.il_kl_weight > 1e-6:
                    with torch.no_grad():
                        il_output = self.il_policy(
                            mb_states, mb_strategies,
                            action_ids=mb_actions,
                            spatial_targets=mb_spatials,
                        )
                    # KL(new || IL) on action distribution
                    new_probs = F.softmax(output.action_logits, dim=-1)
                    il_probs = F.softmax(il_output.action_logits, dim=-1)
                    kl_anchor = F.kl_div(
                        new_probs.log(), il_probs, reduction="batchmean"
                    )

                # ── Total policy loss ──
                total_loss = (
                    policy_loss
                    + self.rl_cfg.entropy_coeff * entropy_loss
                    + self.il_kl_weight * kl_anchor
                )

                self.policy_optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.feature_encoder.parameters())
                    + list(self.policy.parameters()),
                    self.rl_cfg.max_grad_norm,
                )
                self.policy_optimizer.step()

                # ── Value loss ──
                values = self.value_net(mb_states, mb_strategies)
                value_loss = F.mse_loss(values, mb_returns)

                self.value_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.value_net.parameters(), self.rl_cfg.max_grad_norm
                )
                self.value_optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += output.entropy.mean().item()
                total_kl_anchor += kl_anchor.item()
                num_updates += 1

        return {
            "policy_loss": total_policy_loss / max(num_updates, 1),
            "value_loss": total_value_loss / max(num_updates, 1),
            "entropy": total_entropy / max(num_updates, 1),
            "kl_anchor": total_kl_anchor / max(num_updates, 1),
        }

    def _encode_obs(self, obs: Dict) -> torch.Tensor:
        """Encode a raw observation dict into a state embedding."""
        screen = torch.tensor(obs["screen"], dtype=torch.float32).unsqueeze(0).to(DEVICE)
        minimap = torch.tensor(obs["minimap"], dtype=torch.float32).unsqueeze(0).to(DEVICE)
        scalars = torch.tensor(obs["scalars"], dtype=torch.float32).unsqueeze(0).to(DEVICE)
        units = torch.tensor(obs["units"], dtype=torch.float32).unsqueeze(0).to(DEVICE)
        unit_mask = torch.tensor(obs["unit_mask"], dtype=torch.bool).unsqueeze(0).to(DEVICE)

        state_embed = self.feature_encoder(screen, minimap, scalars, units, unit_mask)
        return state_embed.squeeze(0)

    def _get_strategy_embed(self, obs: Dict) -> torch.Tensor:
        """
        Get a strategy embedding for conditioning the policy.
        During early RL training, uses a random or default strategy.
        Once the GAN is trained, this is replaced by GAN sampling.
        """
        # Default: random strategy embedding (will be replaced by GAN)
        return torch.randn(self.strategy_cfg.strategy_embed_dim, device=DEVICE) * 0.1

    def save_checkpoint(self, path: str):
        """Save all components needed for inference."""
        torch.save({
            "feature_encoder": self.feature_encoder.state_dict(),
            "strategy_encoder": self.strategy_encoder.state_dict(),
            "policy": self.policy.state_dict(),
            "value_net": self.value_net.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
            "total_steps": self.total_steps,
            "best_reward": self.best_reward,
            "il_kl_weight": self.il_kl_weight,
        }, path)
        logger.info(f"Saved RL checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Resume RL training from checkpoint."""
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        self.feature_encoder.load_state_dict(ckpt["feature_encoder"])
        self.strategy_encoder.load_state_dict(ckpt["strategy_encoder"])
        self.policy.load_state_dict(ckpt["policy"])
        self.value_net.load_state_dict(ckpt["value_net"])
        self.total_steps = ckpt.get("total_steps", 0)
        self.best_reward = ckpt.get("best_reward", -float("inf"))
        self.il_kl_weight = ckpt.get("il_kl_weight", self.rl_cfg.il_kl_weight)
        logger.info(f"Loaded RL checkpoint from {path} (step {self.total_steps})")
