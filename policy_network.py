"""
Policy Network
==============
The single policy network used across all training phases:
  - IL (behavioral cloning): trained to imitate human replays
  - RL (PPO): fine-tuned via self-play, warm-started from IL weights
  - Runtime: executes actions conditioned on GAN-generated strategies

Key design: the policy is CONDITIONED on a strategy embedding vector.
During IL, this vector is extracted from replay build orders.
During RL/runtime, the GAN generates it.

Architecture:
    [state_embed ⊕ strategy_embed] → LSTM → action_head → P(action_id)
                                           → spatial_head → P(x, y)
                                           → argument_heads → P(arg_i)

The LSTM provides temporal context across game steps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Dict, Tuple, Optional, NamedTuple
from config import PolicyConfig, FeatureEncoderConfig, StrategyConfig


class PolicyOutput(NamedTuple):
    """Structured output from the policy network."""
    action_logits: torch.Tensor       # (B, num_actions) — logits over function IDs
    spatial_logits: torch.Tensor      # (B, spatial_size * spatial_size)
    action_log_prob: Optional[torch.Tensor]   # (B,) if actions provided
    spatial_log_prob: Optional[torch.Tensor]  # (B,) if spatial targets provided
    entropy: torch.Tensor             # (B,) action entropy for exploration
    lstm_state: Tuple[torch.Tensor, torch.Tensor]


class PolicyNetwork(nn.Module):
    """
    Strategy-conditioned policy with LSTM temporal core.

    This is THE network that runs at inference time. IL trains it,
    RL fine-tunes it, and the GAN's output feeds into it as conditioning.
    """

    def __init__(self, cfg: PolicyConfig = None):
        super().__init__()
        self.cfg = cfg or PolicyConfig()

        input_dim = self.cfg.state_dim + self.cfg.strategy_dim

        # ── Fusion layer: merge state + strategy ──
        self.fusion = nn.Sequential(
            nn.Linear(input_dim, self.cfg.action_embed_dim),
            nn.ReLU(),
            nn.Linear(self.cfg.action_embed_dim, self.cfg.action_embed_dim),
            nn.ReLU(),
        )

        # ── Temporal core: LSTM ──
        self.lstm = nn.LSTM(
            input_size=self.cfg.action_embed_dim,
            hidden_size=self.cfg.lstm_hidden_dim,
            num_layers=self.cfg.lstm_num_layers,
            batch_first=True,
            dropout=0.1 if self.cfg.lstm_num_layers > 1 else 0.0,
        )

        # ── Action ID head ──
        self.action_head = nn.Sequential(
            nn.Linear(self.cfg.lstm_hidden_dim, self.cfg.action_embed_dim),
            nn.ReLU(),
            nn.Linear(self.cfg.action_embed_dim, self.cfg.num_actions),
        )

        # ── Spatial argument head (for target location) ──
        # Predicts a probability map over spatial_size × spatial_size
        self.spatial_head = nn.Sequential(
            nn.Linear(self.cfg.lstm_hidden_dim, self.cfg.spatial_channels * 4 * 4),
            nn.ReLU(),
        )
        self.spatial_deconv = nn.Sequential(
            nn.ConvTranspose2d(self.cfg.spatial_channels, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(8, 4, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(4, 1, 4, stride=2, padding=1),
            # 4→8→16→32→64 when spatial_size=64
        )

        # ── Non-spatial argument heads (select unit, queued, etc.) ──
        # SC2 has ~13 argument types; we use a shared MLP + per-arg linear
        self.arg_shared = nn.Sequential(
            nn.Linear(self.cfg.lstm_hidden_dim, 128),
            nn.ReLU(),
        )
        # Common argument sizes in SC2
        self.arg_heads = nn.ModuleDict({
            "queued": nn.Linear(128, 2),          # queue or immediate
            "select_add": nn.Linear(128, 2),      # add to selection
            "select_unit_id": nn.Linear(128, 500), # unit selection
            "control_group_act": nn.Linear(128, 5),
            "control_group_id": nn.Linear(128, 10),
            "unload_id": nn.Linear(128, 500),
            "build_queue_id": nn.Linear(128, 10),
        })

    def forward(
        self,
        state_embed: torch.Tensor,
        strategy_embed: torch.Tensor,
        lstm_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        action_ids: Optional[torch.Tensor] = None,
        spatial_targets: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        """
        Forward pass through the policy.

        Args:
            state_embed:    (B, state_dim) from FeatureEncoder
            strategy_embed: (B, strategy_dim) from GAN or replay extraction
            lstm_state:     optional (h, c) each (num_layers, B, hidden_dim)
            action_ids:     (B,) ground truth actions for log_prob computation
            spatial_targets: (B, 2) ground truth (x, y) for spatial log_prob

        Returns:
            PolicyOutput with logits, log_probs, entropy, and new LSTM state
        """
        B = state_embed.shape[0]

        # ── Fuse state + strategy ──
        fused = self.fusion(torch.cat([state_embed, strategy_embed], dim=-1))

        # ── LSTM temporal step ──
        # Add time dimension: (B, embed) → (B, 1, embed)
        lstm_in = fused.unsqueeze(1)

        if lstm_state is None:
            lstm_state = self._init_lstm_state(B, state_embed.device)

        lstm_out, new_lstm_state = self.lstm(lstm_in, lstm_state)
        lstm_out = lstm_out.squeeze(1)  # (B, lstm_hidden_dim)

        # ── Action ID logits ──
        action_logits = self.action_head(lstm_out)  # (B, num_actions)

        # ── Spatial logits ──
        spatial_flat = self.spatial_head(lstm_out)  # (B, channels*4*4)
        spatial_map = spatial_flat.view(B, self.cfg.spatial_channels, 4, 4)
        spatial_map = self.spatial_deconv(spatial_map)  # (B, 1, 64, 64)
        spatial_logits = spatial_map.view(B, -1)  # (B, 4096)

        # ── Compute log probs if ground truth provided ──
        action_log_prob = None
        spatial_log_prob = None

        if action_ids is not None:
            action_dist = Categorical(logits=action_logits)
            action_log_prob = action_dist.log_prob(action_ids)

        if spatial_targets is not None:
            spatial_dist = Categorical(logits=spatial_logits)
            # Convert (x, y) to flat index
            flat_idx = (
                spatial_targets[:, 1] * self.cfg.spatial_size + spatial_targets[:, 0]
            )
            spatial_log_prob = spatial_dist.log_prob(flat_idx)

        # ── Entropy for exploration bonus ──
        action_dist = Categorical(logits=action_logits)
        entropy = action_dist.entropy()

        return PolicyOutput(
            action_logits=action_logits,
            spatial_logits=spatial_logits,
            action_log_prob=action_log_prob,
            spatial_log_prob=spatial_log_prob,
            entropy=entropy,
            lstm_state=new_lstm_state,
        )

    def sample_action(
        self,
        state_embed: torch.Tensor,
        strategy_embed: torch.Tensor,
        lstm_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, Tuple[int, int], dict, Tuple]:
        """
        Sample a single action for live play or rollout collection.

        Returns:
            action_id:   integer function ID
            spatial_arg: (x, y) tuple
            arg_dict:    dictionary of non-spatial arguments
            lstm_state:  updated LSTM state for next step
        """
        with torch.no_grad():
            output = self.forward(state_embed, strategy_embed, lstm_state)

        # Sample or argmax action ID
        action_dist = Categorical(logits=output.action_logits)
        if deterministic:
            action_id = output.action_logits.argmax(dim=-1)
        else:
            action_id = action_dist.sample()

        # Sample spatial argument
        spatial_dist = Categorical(logits=output.spatial_logits)
        if deterministic:
            spatial_flat = output.spatial_logits.argmax(dim=-1)
        else:
            spatial_flat = spatial_dist.sample()

        x = (spatial_flat % self.cfg.spatial_size).item()
        y = (spatial_flat // self.cfg.spatial_size).item()

        # Sample non-spatial arguments
        lstm_out_for_args = output.lstm_state[0][-1]  # last layer hidden
        arg_features = self.arg_shared(lstm_out_for_args)
        arg_dict = {}
        for name, head in self.arg_heads.items():
            logits = head(arg_features)
            if deterministic:
                arg_dict[name] = logits.argmax(dim=-1).item()
            else:
                arg_dict[name] = Categorical(logits=logits).sample().item()

        return action_id.item(), (x, y), arg_dict, output.lstm_state

    def _init_lstm_state(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create zero-initialized LSTM hidden state."""
        h = torch.zeros(
            self.cfg.lstm_num_layers, batch_size, self.cfg.lstm_hidden_dim,
            device=device,
        )
        c = torch.zeros_like(h)
        return (h, c)

    def get_action_log_probs_and_entropy(
        self,
        state_embeds: torch.Tensor,
        strategy_embeds: torch.Tensor,
        action_ids: torch.Tensor,
        spatial_targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Batch computation for PPO update — no LSTM state carried across
        (we re-process the whole rollout each epoch).

        Returns:
            total_log_prob: (B,) combined action + spatial log prob
            entropy:        (B,) action entropy
        """
        output = self.forward(
            state_embeds, strategy_embeds,
            action_ids=action_ids,
            spatial_targets=spatial_targets,
        )
        total_log_prob = output.action_log_prob + output.spatial_log_prob
        return total_log_prob, output.entropy
