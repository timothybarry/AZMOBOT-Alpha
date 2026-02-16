"""
GAN Trainer (WGAN-GP)
=====================
Phase 3: train the Strategy GAN on build orders from replay data.

Uses Wasserstein GAN with Gradient Penalty for stable training.
The generator learns to produce diverse, realistic build orders.
The encoder learns to compress these into strategy embeddings
compatible with the policy network.

After training, the generator produces novel strategies at runtime
that the policy has never seen during IL/RL — this is what makes
the bot unpredictable.
"""

import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.autograd import grad as torch_grad
from pathlib import Path
from typing import Dict

from config import GANConfig, StrategyConfig, DEVICE
from models.strategy_gan import (
    StrategyGAN,
    StrategyGenerator,
    StrategyDiscriminator,
    StrategyEncoder,
)

logger = logging.getLogger(__name__)


class GANTrainer:
    """
    WGAN-GP trainer for the strategy generator.

    The trained generator + encoder are used at runtime to:
        1. Sample diverse build orders from the generator
        2. Encode them into strategy embeddings via the encoder
        3. Feed those embeddings into the policy network as conditioning

    If a StrategyEncoder was pre-trained during IL, we can optionally
    load those weights to ensure embedding compatibility.
    """

    def __init__(
        self,
        gan_cfg: GANConfig = None,
        strategy_cfg: StrategyConfig = None,
    ):
        self.gan_cfg = gan_cfg or GANConfig()
        self.strategy_cfg = strategy_cfg or StrategyConfig()

        # ── Build GAN ──
        self.gan = StrategyGAN(self.strategy_cfg).to(DEVICE)

        # ── Optimizers (separate for G and D) ──
        self.g_optimizer = Adam(
            self.gan.generator.parameters(),
            lr=self.gan_cfg.lr_generator,
            betas=(self.gan_cfg.beta1, self.gan_cfg.beta2),
        )
        self.d_optimizer = Adam(
            self.gan.discriminator.parameters(),
            lr=self.gan_cfg.lr_discriminator,
            betas=(self.gan_cfg.beta1, self.gan_cfg.beta2),
        )
        # Encoder is trained jointly with the generator
        self.e_optimizer = Adam(
            self.gan.encoder.parameters(),
            lr=self.gan_cfg.lr_generator,
            betas=(self.gan_cfg.beta1, self.gan_cfg.beta2),
        )

        # ── Bookkeeping ──
        self.best_g_loss = float("inf")
        Path(self.gan_cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def load_il_encoder(self, il_checkpoint_path: str):
        """
        Load the StrategyEncoder weights from IL training.
        This ensures that the GAN's encoded strategies live in the
        same embedding space the policy was trained to expect.
        """
        ckpt = torch.load(il_checkpoint_path, map_location=DEVICE, weights_only=False)
        if "strategy_encoder" in ckpt:
            self.gan.encoder.load_state_dict(ckpt["strategy_encoder"])
            logger.info(f"Loaded IL strategy encoder from {il_checkpoint_path}")
        else:
            logger.warning("No strategy_encoder in checkpoint — training from scratch")

    def train(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        WGAN-GP training loop.

        Args:
            dataloader: yields batches from BuildOrderDataset

        Returns:
            Final training metrics
        """
        logger.info(f"Starting GAN training: {self.gan_cfg.iterations} iterations")

        data_iter = iter(dataloader)
        metrics_history = []

        for iteration in range(self.gan_cfg.iterations):
            # ── Train Discriminator (Critic) ──
            d_metrics = self._train_discriminator(data_iter, dataloader)

            # ── Train Generator + Encoder (every critic_iters steps) ──
            g_metrics = {}
            if (iteration + 1) % self.gan_cfg.critic_iters == 0:
                g_metrics = self._train_generator()

            # ── Logging ──
            if (iteration + 1) % 100 == 0:
                all_metrics = {**d_metrics, **g_metrics}
                metrics_history.append(all_metrics)
                logger.info(
                    f"Iter {iteration+1}/{self.gan_cfg.iterations} — "
                    f"d_loss: {d_metrics.get('d_loss', 0):.4f}, "
                    f"g_loss: {g_metrics.get('g_loss', 0):.4f}, "
                    f"gp: {d_metrics.get('gradient_penalty', 0):.4f}, "
                    f"wasserstein: {d_metrics.get('wasserstein_distance', 0):.4f}"
                )

            # ── Checkpoint ──
            if (iteration + 1) % 1000 == 0:
                g_loss = g_metrics.get("g_loss", float("inf"))
                if g_loss < self.best_g_loss:
                    self.best_g_loss = g_loss
                    self.save_checkpoint(
                        os.path.join(self.gan_cfg.checkpoint_dir, "best.pt")
                    )

        # Final save
        self.save_checkpoint(
            os.path.join(self.gan_cfg.checkpoint_dir, "final.pt")
        )
        return metrics_history[-1] if metrics_history else {}

    def _train_discriminator(self, data_iter, dataloader) -> Dict[str, float]:
        """Single discriminator update step."""
        self.gan.discriminator.train()
        self.gan.generator.eval()

        # Get real data
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        real_bo = batch["build_order"].to(DEVICE)
        batch_size = real_bo.shape[0]

        # Generate fake data
        with torch.no_grad():
            fake_bo = self.gan.generator.sample(batch_size, DEVICE)

        # Discriminator scores
        d_real = self.gan.discriminator(real_bo)
        d_fake = self.gan.discriminator(fake_bo)

        # Wasserstein loss: maximize D(real) - D(fake)
        # Equivalently, minimize D(fake) - D(real)
        wasserstein_distance = d_real.mean() - d_fake.mean()
        d_loss = -wasserstein_distance

        # Gradient penalty
        gp = self._gradient_penalty(real_bo, fake_bo)
        d_total = d_loss + self.gan_cfg.gp_weight * gp

        self.d_optimizer.zero_grad()
        d_total.backward()
        self.d_optimizer.step()

        return {
            "d_loss": d_loss.item(),
            "gradient_penalty": gp.item(),
            "wasserstein_distance": wasserstein_distance.item(),
            "d_real_mean": d_real.mean().item(),
            "d_fake_mean": d_fake.mean().item(),
        }

    def _train_generator(self) -> Dict[str, float]:
        """Single generator + encoder update step."""
        self.gan.generator.train()
        self.gan.encoder.train()
        self.gan.discriminator.eval()

        batch_size = self.gan_cfg.batch_size

        # Generate strategies
        z = torch.randn(batch_size, self.strategy_cfg.strategy_latent_dim, device=DEVICE)
        fake_bo = self.gan.generator(z)

        # Generator loss: maximize D(fake) → minimize -D(fake)
        d_fake = self.gan.discriminator(fake_bo)
        g_loss = -d_fake.mean()

        # Encoder reconstruction loss: ensure encoding preserves info
        strategy_embed = self.gan.encoder(fake_bo)
        # The encoder should produce embeddings with reasonable magnitude
        embed_reg = (strategy_embed.norm(dim=-1) - 1.0).pow(2).mean()

        # Diversity loss: encourage different z → different strategies
        z2 = torch.randn_like(z)
        fake_bo2 = self.gan.generator(z2)
        strategy_embed2 = self.gan.encoder(fake_bo2)
        diversity = -(strategy_embed - strategy_embed2).norm(dim=-1).mean()

        total_loss = g_loss + 0.1 * embed_reg + 0.01 * diversity

        self.g_optimizer.zero_grad()
        self.e_optimizer.zero_grad()
        total_loss.backward()
        self.g_optimizer.step()
        self.e_optimizer.step()

        return {
            "g_loss": g_loss.item(),
            "embed_reg": embed_reg.item(),
            "diversity": -diversity.item(),
        }

    def _gradient_penalty(
        self, real: torch.Tensor, fake: torch.Tensor
    ) -> torch.Tensor:
        """WGAN gradient penalty for Lipschitz constraint."""
        batch_size = real.shape[0]
        alpha = torch.rand(batch_size, 1, 1, device=DEVICE)
        interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

        d_interpolated = self.gan.discriminator(interpolated)

        gradients = torch_grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradients = gradients.flatten(1)
        gradient_norm = gradients.norm(2, dim=1)
        penalty = ((gradient_norm - 1.0) ** 2).mean()
        return penalty

    def save_checkpoint(self, path: str):
        """Save complete GAN state."""
        torch.save({
            "generator": self.gan.generator.state_dict(),
            "discriminator": self.gan.discriminator.state_dict(),
            "encoder": self.gan.encoder.state_dict(),
            "g_optimizer": self.g_optimizer.state_dict(),
            "d_optimizer": self.d_optimizer.state_dict(),
            "e_optimizer": self.e_optimizer.state_dict(),
            "best_g_loss": self.best_g_loss,
        }, path)
        logger.info(f"Saved GAN checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Resume GAN training from checkpoint."""
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        self.gan.generator.load_state_dict(ckpt["generator"])
        self.gan.discriminator.load_state_dict(ckpt["discriminator"])
        self.gan.encoder.load_state_dict(ckpt["encoder"])
        self.best_g_loss = ckpt.get("best_g_loss", float("inf"))
        logger.info(f"Loaded GAN checkpoint from {path}")
