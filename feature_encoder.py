"""
Feature Encoder
===============
Converts raw SC2 observations (spatial features, scalar stats, unit lists)
into a single state embedding vector. This is the shared perception layer
used by both the policy and value networks.

Architecture:
    Spatial (screen + minimap) → ResNet blocks → spatial_embed (256)
    Scalars (minerals, gas, etc.) → MLP → scalar_embed (64)
    Units (variable-length list) → Transformer → unit_embed (256)
    ─────────────────────────────────────────────────────
    Concatenate → state_embed (576)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from config import FeatureEncoderConfig


class ResBlock(nn.Module):
    """Residual block for spatial feature processing."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class SpatialEncoder(nn.Module):
    """Encodes screen and minimap feature planes into a flat vector."""

    def __init__(self, cfg: FeatureEncoderConfig):
        super().__init__()
        in_channels = cfg.screen_channels + cfg.minimap_channels  # concat screen+minimap

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.res_blocks = nn.Sequential(
            ResBlock(64),
            ResBlock(64),
        )
        self.pool = nn.AdaptiveAvgPool2d(4)  # 64×H×W → 64×4×4 = 1024
        self.fc = nn.Linear(64 * 4 * 4, cfg.spatial_embed_dim)

    def forward(self, screen: torch.Tensor, minimap: torch.Tensor) -> torch.Tensor:
        """
        Args:
            screen:  (B, screen_channels, H, W)
            minimap: (B, minimap_channels, H, W)
        Returns:
            (B, spatial_embed_dim)
        """
        x = torch.cat([screen, minimap], dim=1)
        x = self.stem(x)
        x = self.res_blocks(x)
        x = self.pool(x)
        x = x.flatten(1)
        return F.relu(self.fc(x))


class ScalarEncoder(nn.Module):
    """Encodes player-level scalar features (minerals, gas, supply, etc.)."""

    def __init__(self, cfg: FeatureEncoderConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.scalar_dim, 128),
            nn.ReLU(),
            nn.Linear(128, cfg.scalar_embed_dim),
            nn.ReLU(),
        )

    def forward(self, scalars: torch.Tensor) -> torch.Tensor:
        """
        Args:
            scalars: (B, scalar_dim)
        Returns:
            (B, scalar_embed_dim)
        """
        return self.net(scalars)


class UnitEncoder(nn.Module):
    """
    Encodes a variable-length set of units using multi-head attention.
    Permutation-invariant over units, handles variable counts via masking.
    """

    def __init__(self, cfg: FeatureEncoderConfig):
        super().__init__()
        self.embed_dim = 128
        self.unit_proj = nn.Linear(cfg.unit_feature_dim, self.embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.pool_fc = nn.Linear(self.embed_dim, cfg.unit_embed_dim)

    def forward(self, units: torch.Tensor, unit_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            units:     (B, max_units, unit_feature_dim)
            unit_mask: (B, max_units) — True where unit exists, False for padding
        Returns:
            (B, unit_embed_dim)
        """
        x = F.relu(self.unit_proj(units))  # (B, max_units, embed_dim)

        # Transformer expects mask where True = IGNORE
        attn_mask = ~unit_mask  # invert: True → padding positions
        x = self.transformer(x, src_key_padding_mask=attn_mask)

        # Masked mean pooling over units
        mask_expanded = unit_mask.unsqueeze(-1).float()  # (B, max_units, 1)
        x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)

        return F.relu(self.pool_fc(x))


class FeatureEncoder(nn.Module):
    """
    Full encoder: spatial + scalar + units → unified state embedding.

    This is the shared perception backbone. Both the policy network and
    the value network receive its output.
    """

    def __init__(self, cfg: FeatureEncoderConfig = None):
        super().__init__()
        self.cfg = cfg or FeatureEncoderConfig()

        self.spatial_encoder = SpatialEncoder(self.cfg)
        self.scalar_encoder = ScalarEncoder(self.cfg)
        self.unit_encoder = UnitEncoder(self.cfg)

        # Verify dimensions add up
        expected = (
            self.cfg.spatial_embed_dim
            + self.cfg.scalar_embed_dim
            + self.cfg.unit_embed_dim
        )
        assert expected == self.cfg.state_embed_dim, (
            f"Embedding dims {expected} != state_embed_dim {self.cfg.state_embed_dim}"
        )

    def forward(
        self,
        screen: torch.Tensor,
        minimap: torch.Tensor,
        scalars: torch.Tensor,
        units: torch.Tensor,
        unit_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            screen:    (B, screen_ch, H, W)
            minimap:   (B, minimap_ch, H, W)
            scalars:   (B, scalar_dim)
            units:     (B, max_units, unit_feature_dim)
            unit_mask: (B, max_units)
        Returns:
            state_embed: (B, state_embed_dim)
        """
        spatial = self.spatial_encoder(screen, minimap)
        scalar = self.scalar_encoder(scalars)
        unit = self.unit_encoder(units, unit_mask)
        return torch.cat([spatial, scalar, unit], dim=-1)

    @property
    def output_dim(self) -> int:
        return self.cfg.state_embed_dim
