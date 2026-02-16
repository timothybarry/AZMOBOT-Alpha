"""
Imitation Learning Trainer (Behavioral Cloning)
================================================
Phase 1 of training: learn a policy by imitating expert replays.

This produces the initial policy weights that RL will later fine-tune.
The key insight: we train the SAME PolicyNetwork architecture that RL
will use, so the warm start is a direct weight transfer.

The strategy conditioning is trained simultaneously — during IL,
the StrategyEncoder learns to compress build orders into embeddings
that the policy can condition on.

Loss = action_CE + spatial_CE + KL_regularization
"""

import os
import time
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from typing import Dict, Optional

from config import ILConfig, PolicyConfig, FeatureEncoderConfig, StrategyConfig, DEVICE
from models.feature_encoder import FeatureEncoder
from models.policy_network import PolicyNetwork
from models.strategy_gan import StrategyEncoder

logger = logging.getLogger(__name__)


class ILTrainer:
    """
    Behavioral cloning trainer.

    Trains three components jointly:
        1. FeatureEncoder: observation → state_embed
        2. StrategyEncoder: build_order → strategy_embed
        3. PolicyNetwork: (state_embed, strategy_embed) → action distribution

    The trained encoder + policy weights become the warm start for RL.
    The trained StrategyEncoder is also used later by the GAN pipeline
    to ensure its embeddings are compatible with the policy.
    """

    def __init__(
        self,
        il_cfg: ILConfig = None,
        policy_cfg: PolicyConfig = None,
        encoder_cfg: FeatureEncoderConfig = None,
        strategy_cfg: StrategyConfig = None,
    ):
        self.il_cfg = il_cfg or ILConfig()
        self.policy_cfg = policy_cfg or PolicyConfig()
        self.encoder_cfg = encoder_cfg or FeatureEncoderConfig()
        self.strategy_cfg = strategy_cfg or StrategyConfig()

        # ── Build models ──
        self.feature_encoder = FeatureEncoder(self.encoder_cfg).to(DEVICE)
        self.strategy_encoder = StrategyEncoder(self.strategy_cfg).to(DEVICE)
        self.policy = PolicyNetwork(self.policy_cfg).to(DEVICE)

        # ── Optimizer: all parameters jointly ──
        all_params = (
            list(self.feature_encoder.parameters())
            + list(self.strategy_encoder.parameters())
            + list(self.policy.parameters())
        )
        self.optimizer = AdamW(
            all_params,
            lr=self.il_cfg.learning_rate,
            weight_decay=self.il_cfg.weight_decay,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=self.il_cfg.epochs, eta_min=1e-6
        )

        # ── Losses ──
        self.action_criterion = nn.CrossEntropyLoss()
        self.spatial_criterion = nn.CrossEntropyLoss()

        # ── Tracking ──
        self.best_loss = float("inf")
        Path(self.il_cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.il_cfg.log_dir).mkdir(parents=True, exist_ok=True)

    def train(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Run the full IL training loop.

        Args:
            dataloader: yields batches from ILDataset

        Returns:
            Dictionary of final metrics
        """
        logger.info(
            f"Starting IL training: {self.il_cfg.epochs} epochs, "
            f"{len(dataloader)} batches/epoch"
        )

        metrics_history = []

        for epoch in range(self.il_cfg.epochs):
            epoch_metrics = self._train_epoch(dataloader, epoch)
            self.scheduler.step()

            metrics_history.append(epoch_metrics)
            avg_loss = epoch_metrics["total_loss"]

            logger.info(
                f"Epoch {epoch+1}/{self.il_cfg.epochs} — "
                f"loss: {avg_loss:.4f}, "
                f"action_loss: {epoch_metrics['action_loss']:.4f}, "
                f"spatial_loss: {epoch_metrics['spatial_loss']:.4f}, "
                f"action_acc: {epoch_metrics['action_accuracy']:.2%}"
            )

            # Checkpoint best model
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint(
                    os.path.join(self.il_cfg.checkpoint_dir, "best.pt")
                )

            # Periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(
                    os.path.join(self.il_cfg.checkpoint_dir, f"epoch_{epoch+1}.pt")
                )

        return metrics_history[-1] if metrics_history else {}

    def _train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Single training epoch."""
        self.feature_encoder.train()
        self.strategy_encoder.train()
        self.policy.train()

        total_loss = 0.0
        total_action_loss = 0.0
        total_spatial_loss = 0.0
        total_correct = 0
        total_samples = 0
        num_batches = 0

        for batch in dataloader:
            # ── Move to device ──
            screen = batch["screen"].to(DEVICE)
            minimap = batch["minimap"].to(DEVICE)
            scalars = batch["scalars"].to(DEVICE)
            units = batch["units"].to(DEVICE)
            unit_mask = batch["unit_mask"].to(DEVICE)
            action_ids = batch["action_id"].to(DEVICE)
            spatial_targets = batch["spatial_target"].to(DEVICE)
            strategy_actions = batch["strategy_actions"].to(DEVICE)
            strategy_timings = batch["strategy_timings"].to(DEVICE)

            # ── Forward pass ──
            state_embed = self.feature_encoder(
                screen, minimap, scalars, units, unit_mask
            )
            strategy_embed = self.strategy_encoder.encode_from_action_ids(
                strategy_actions, strategy_timings
            )
            output = self.policy(
                state_embed, strategy_embed,
                action_ids=action_ids,
                spatial_targets=spatial_targets,
            )

            # ── Compute losses ──
            action_loss = self.action_criterion(output.action_logits, action_ids)

            # Spatial loss: convert (x, y) to flat index
            spatial_flat = (
                spatial_targets[:, 1] * self.policy_cfg.spatial_size
                + spatial_targets[:, 0]
            )
            spatial_loss = self.spatial_criterion(output.spatial_logits, spatial_flat)

            # KL regularization to prevent overconfident predictions
            action_probs = F.softmax(output.action_logits, dim=-1)
            uniform = torch.ones_like(action_probs) / action_probs.shape[-1]
            kl_reg = F.kl_div(
                action_probs.log(), uniform, reduction="batchmean"
            )

            loss = (
                self.il_cfg.action_loss_weight * action_loss
                + self.il_cfg.spatial_loss_weight * spatial_loss
                + self.il_cfg.kl_reg_weight * kl_reg
            )

            # ── Backward pass ──
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.feature_encoder.parameters())
                + list(self.strategy_encoder.parameters())
                + list(self.policy.parameters()),
                self.il_cfg.grad_clip,
            )
            self.optimizer.step()

            # ── Track metrics ──
            batch_size = action_ids.shape[0]
            total_loss += loss.item() * batch_size
            total_action_loss += action_loss.item() * batch_size
            total_spatial_loss += spatial_loss.item() * batch_size
            predicted = output.action_logits.argmax(dim=-1)
            total_correct += (predicted == action_ids).sum().item()
            total_samples += batch_size
            num_batches += 1

        return {
            "total_loss": total_loss / max(total_samples, 1),
            "action_loss": total_action_loss / max(total_samples, 1),
            "spatial_loss": total_spatial_loss / max(total_samples, 1),
            "action_accuracy": total_correct / max(total_samples, 1),
        }

    def save_checkpoint(self, path: str):
        """
        Save all model weights. This checkpoint contains everything
        needed to warm-start RL or run inference.
        """
        torch.save({
            "feature_encoder": self.feature_encoder.state_dict(),
            "strategy_encoder": self.strategy_encoder.state_dict(),
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_loss": self.best_loss,
        }, path)
        logger.info(f"Saved IL checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Load from a previous checkpoint."""
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        self.feature_encoder.load_state_dict(ckpt["feature_encoder"])
        self.strategy_encoder.load_state_dict(ckpt["strategy_encoder"])
        self.policy.load_state_dict(ckpt["policy"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.best_loss = ckpt.get("best_loss", float("inf"))
        logger.info(f"Loaded IL checkpoint from {path}")
