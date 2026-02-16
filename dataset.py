"""
Datasets
========
PyTorch Dataset classes for loading parsed replay data.

    ILDataset:      frame-level (observation, action) pairs for behavioral cloning
    BuildOrderDataset: build order sequences for GAN training
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from config import StrategyConfig, FeatureEncoderConfig

NUM_BUILD_ACTIONS = 120  # from replay_parser


class ILDataset(Dataset):
    """
    Dataset for imitation learning (behavioral cloning).

    Each item is a single game step containing:
        - Observation: screen, minimap, scalars, units
        - Action: action_id, spatial_target
        - Strategy context: build order up to this point (for conditioning)

    Loads from .npz files produced by ReplayParser.
    """

    def __init__(
        self,
        data_dir: str,
        strategy_cfg: StrategyConfig = None,
        encoder_cfg: FeatureEncoderConfig = None,
    ):
        self.data_dir = Path(data_dir)
        self.strategy_cfg = strategy_cfg or StrategyConfig()
        self.encoder_cfg = encoder_cfg or FeatureEncoderConfig()

        # Index all frames across all replay files
        self.frame_index: List[Tuple[str, int]] = []  # (file_path, frame_idx)
        self._build_index()

    def _build_index(self):
        """Scan all parsed replay files and index individual frames."""
        npz_files = sorted(self.data_dir.glob("replay_*.npz"))
        for npz_path in npz_files:
            try:
                with np.load(str(npz_path), allow_pickle=True) as data:
                    num_frames = int(data["num_frames"])
                    for i in range(num_frames):
                        self.frame_index.append((str(npz_path), i))
            except Exception as e:
                print(f"Warning: could not index {npz_path}: {e}")

        print(f"ILDataset: indexed {len(self.frame_index)} frames "
              f"from {len(set(p for p, _ in self.frame_index))} replays")

    def __len__(self) -> int:
        return len(self.frame_index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        file_path, frame_idx = self.frame_index[idx]
        prefix = f"frame_{frame_idx:05d}"

        with np.load(file_path, allow_pickle=True) as data:
            screen = torch.tensor(data[f"{prefix}_screen"], dtype=torch.float32)
            minimap = torch.tensor(data[f"{prefix}_minimap"], dtype=torch.float32)
            scalars = torch.tensor(data[f"{prefix}_scalar"], dtype=torch.float32)
            units = torch.tensor(data[f"{prefix}_units"], dtype=torch.float32)
            unit_mask = torch.tensor(data[f"{prefix}_unit_mask"], dtype=torch.bool)
            action_id = torch.tensor(int(data[f"{prefix}_action_id"]), dtype=torch.long)
            spatial = torch.tensor(data[f"{prefix}_spatial"], dtype=torch.long)

            # Build order context for strategy conditioning
            bo_actions = data.get("bo_actions", np.array([]))
            bo_timings = data.get("bo_timings", np.array([]))

            # Pad build order to max_build_steps
            strategy_actions, strategy_timings = self._pad_build_order(
                bo_actions, bo_timings
            )

        return {
            "screen": screen,
            "minimap": minimap,
            "scalars": scalars,
            "units": units,
            "unit_mask": unit_mask,
            "action_id": action_id,
            "spatial_target": spatial,
            "strategy_actions": strategy_actions,
            "strategy_timings": strategy_timings,
        }

    def _pad_build_order(
        self, actions: np.ndarray, timings: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pad/truncate build order to fixed length for batching."""
        max_steps = self.strategy_cfg.max_build_steps
        vocab_size = self.strategy_cfg.build_action_vocab

        padded_actions = np.zeros(max_steps, dtype=np.int64)
        padded_timings = np.zeros(max_steps, dtype=np.float32)

        n = min(len(actions), max_steps)
        if n > 0:
            padded_actions[:n] = np.clip(actions[:n], 0, vocab_size - 1)
            padded_timings[:n] = timings[:n]

        return (
            torch.tensor(padded_actions, dtype=torch.long),
            torch.tensor(padded_timings, dtype=torch.float32),
        )


class BuildOrderDataset(Dataset):
    """
    Dataset for GAN training.

    Each item is a complete build order represented as:
        - actions: (max_build_steps,) integer action IDs
        - timings: (max_build_steps,) normalized timing values
        - one_hot: (max_build_steps, build_action_vocab + 1) soft representation
    """

    def __init__(
        self,
        data_dir: str,
        strategy_cfg: StrategyConfig = None,
        filter_race: Optional[str] = None,
        filter_result: Optional[str] = None,
    ):
        self.data_dir = Path(data_dir)
        self.strategy_cfg = strategy_cfg or StrategyConfig()
        self.filter_race = filter_race
        self.filter_result = filter_result

        self.build_orders: List[Dict] = []
        self._load_build_orders()

    def _load_build_orders(self):
        """Load all build order JSON files."""
        json_files = list(self.data_dir.glob("bo_*.json"))

        for json_path in json_files:
            try:
                with open(json_path) as f:
                    bo = json.load(f)

                # Apply filters
                if self.filter_race and bo.get("race") != self.filter_race:
                    continue
                if self.filter_result and bo.get("result") != self.filter_result:
                    continue

                self.build_orders.append(bo)
            except Exception as e:
                print(f"Warning: could not load {json_path}: {e}")

        print(f"BuildOrderDataset: loaded {len(self.build_orders)} build orders")

    def __len__(self) -> int:
        return len(self.build_orders)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        bo = self.build_orders[idx]
        max_steps = self.strategy_cfg.max_build_steps
        vocab_size = self.strategy_cfg.build_action_vocab

        # Pad actions and timings
        actions = np.zeros(max_steps, dtype=np.int64)
        timings = np.zeros(max_steps, dtype=np.float32)

        n = min(len(bo["actions"]), max_steps)
        if n > 0:
            actions[:n] = np.clip(bo["actions"][:n], 0, vocab_size - 1)
            timings[:n] = bo["timings"][:n]

        # Create the one-hot + timing representation used by the GAN
        one_hot = np.zeros((max_steps, vocab_size), dtype=np.float32)
        for i in range(n):
            one_hot[i, actions[i]] = 1.0

        # Combine into (max_steps, vocab + 1) — last dim is timing
        combined = np.concatenate([one_hot, timings[:, None]], axis=-1)

        return {
            "actions": torch.tensor(actions, dtype=torch.long),
            "timings": torch.tensor(timings, dtype=torch.float32),
            "build_order": torch.tensor(combined, dtype=torch.float32),
        }


class MockILDataset(Dataset):
    """
    In-memory synthetic dataset for testing the IL pipeline
    without requiring actual replay files.
    """

    def __init__(self, num_samples: int = 10000, cfg: FeatureEncoderConfig = None):
        self.num_samples = num_samples
        self.cfg = cfg or FeatureEncoderConfig()
        self.strategy_cfg = StrategyConfig()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        scfg = self.strategy_cfg

        num_units = np.random.randint(5, cfg.max_units)
        units = torch.zeros(cfg.max_units, cfg.unit_feature_dim)
        units[:num_units] = torch.randn(num_units, cfg.unit_feature_dim)
        unit_mask = torch.zeros(cfg.max_units, dtype=torch.bool)
        unit_mask[:num_units] = True

        n_bo = np.random.randint(5, scfg.max_build_steps)
        bo_actions = torch.zeros(scfg.max_build_steps, dtype=torch.long)
        bo_actions[:n_bo] = torch.randint(0, scfg.build_action_vocab, (n_bo,))
        bo_timings = torch.zeros(scfg.max_build_steps)
        bo_timings[:n_bo] = torch.sort(torch.rand(n_bo))[0]

        return {
            "screen": torch.randn(cfg.screen_channels, cfg.spatial_size, cfg.spatial_size),
            "minimap": torch.randn(cfg.minimap_channels, cfg.spatial_size, cfg.spatial_size),
            "scalars": torch.randn(cfg.scalar_dim),
            "units": units,
            "unit_mask": unit_mask,
            "action_id": torch.randint(0, 573, (1,)).squeeze(),
            "spatial_target": torch.randint(0, cfg.spatial_size, (2,)),
            "strategy_actions": bo_actions,
            "strategy_timings": bo_timings,
        }


class MockBuildOrderDataset(Dataset):
    """In-memory synthetic build orders for testing the GAN pipeline."""

    def __init__(self, num_samples: int = 5000, cfg: StrategyConfig = None):
        self.num_samples = num_samples
        self.cfg = cfg or StrategyConfig()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        n = np.random.randint(8, cfg.max_build_steps)

        actions = torch.zeros(cfg.max_build_steps, dtype=torch.long)
        timings = torch.zeros(cfg.max_build_steps, dtype=torch.float32)
        actions[:n] = torch.randint(0, cfg.build_action_vocab, (n,))
        timings[:n] = torch.sort(torch.rand(n))[0]

        one_hot = torch.zeros(cfg.max_build_steps, cfg.build_action_vocab)
        for i in range(n):
            one_hot[i, actions[i]] = 1.0

        combined = torch.cat([one_hot, timings.unsqueeze(-1)], dim=-1)

        return {
            "actions": actions,
            "timings": timings,
            "build_order": combined,
        }
