# AZMOBOT — Integrated Multi-Technique StarCraft II AI
 
An "all parts moving" StarCraft II bot where Imitation Learning, Reinforcement Learning, and GANs work together at runtime — not in isolation.

## Architecture: How IL + RL + GAN Stitch Together

The answer is **none of the four common patterns in isolation**. It's a hybrid of options 2 and 4:

- **IL warm-starts RL** (the policy network is identical across both phases)
- **Only the RL-refined policy runs at inference** (IL doesn't execute separately)
- **The GAN is active at runtime**, generating strategy conditioning vectors that the policy network consumes every game step
- **The value network monitors confidence** and triggers GAN re-sampling mid-game

### Runtime Data Flow (Every Game Step)

```
SC2 Observation
      │
      ▼
FeatureEncoder (IL→RL trained)
      │
      ├──────────────────────────┐
      ▼                          ▼
 state_embed              StrategySelector
      │                     ┌────┴────┐
      │                     │  GAN    │  ← generates candidate strategies
      │                     │Generator│
      │                     └────┬────┘
      │                          │
      │                     ┌────┴─────┐
      │                     │ Strategy │  ← encodes into embedding
      │                     │ Encoder  │
      │                     └────┬─────┘
      │                          │
      │                     ┌────┴─────┐
      │                     │  Value   │  ← scores confidence
      │                     │ Network  │
      │                     └────┬─────┘
      │                          │
      │                   strategy_embed
      │                          │
      ▼                          ▼
    PolicyNetwork (IL→RL trained, conditioned on strategy)
         │
         ▼
    ActionTranslator → SC2 Action
```

All three ML techniques contribute to every action:
- **IL** provided the foundation weights
- **RL** refined those weights via self-play (with KL anchor to IL to prevent forgetting)
- **GAN** generates the strategy conditioning that shapes what the policy does right now

### Training Pipeline

```
Phase 1: IL (Behavioral Cloning)
  ├── Input: Human replay (observation, action) pairs
  ├── Trains: FeatureEncoder + StrategyEncoder + PolicyNetwork
  ├── Output: Warm-start checkpoint
  └── Expected level: Bronze-Silver

Phase 2: RL (PPO with IL Warm Start)
  ├── Input: Self-play in SC2 environment
  ├── Loads: IL checkpoint weights
  ├── Creates: Frozen IL policy copy (KL anchor)
  ├── Trains: FeatureEncoder + PolicyNetwork + ValueNetwork
  ├── KL anchor anneals: starts strong, decays to zero
  ├── Output: Refined policy + value checkpoint
  └── Expected level: Gold-Platinum

Phase 3: GAN (WGAN-GP)
  ├── Input: Build orders from replay data
  ├── Loads: StrategyEncoder from IL (shared embedding space)
  ├── Trains: Generator + Discriminator + Encoder
  ├── Output: Strategy generation checkpoint
  └── Effect: Unpredictable openings, adaptive mid-game plans
```

### Why This Design?

**Why not pure IL at inference?** IL alone produces a policy that imitates the average human, not the best response. RL finds novel strategies IL never saw.

**Why not discard IL entirely?** SC2's action space is enormous (~10²⁶ possible actions per step). Without IL bootstrapping, RL would never find anything useful — it would be stuck performing random actions for eternity.

**Why condition on GAN output instead of a fixed strategy?** Without the GAN, the policy converges to a single dominant strategy that opponents can counter-build against. The GAN samples from the full distribution of viable strategies, making the bot unpredictable. And because the value network scores candidates, it picks strategies appropriate for the current game state.

**Why re-evaluate mid-game?** Strategies that start well can fail if the opponent adapts. The value network detects declining confidence and triggers the GAN to propose alternatives. This is adaptive planning, not blind execution.

## Project Structure

```
azmobot/
├── config.py                      # All hyperparameters (single source of truth)
├── models/
│   ├── feature_encoder.py         # SC2 obs → state embedding (CNN + Transformer)
│   ├── policy_network.py          # Strategy-conditioned LSTM policy
│   ├── value_network.py           # PPO critic + runtime confidence
│   └── strategy_gan.py            # WGAN-GP generator + encoder
├── training/
│   ├── replay_parser.py           # SC2 replay → training data
│   ├── dataset.py                 # PyTorch datasets + mock data
│   ├── il_trainer.py              # Behavioral cloning (Phase 1)
│   ├── rl_trainer.py              # PPO with IL anchor (Phase 2)
│   └── gan_trainer.py             # WGAN-GP training (Phase 3)
├── runtime/
│   ├── bot.py                     # AzmoBot — the integrated runtime
│   ├── strategy_selector.py       # GAN + value-based strategy management
│   └── action_translator.py       # Policy output → SC2 API calls
└── tests/
    ├── mock_env.py                # Mock SC2 for testing without the game
    └── test_integration.py        # End-to-end verification
```

## Quick Start

```bash
pip install -r requirements.txt

# Verify everything integrates
python tests/test_integration.py

# Train (with replays)
python -c "
from training.il_trainer import ILTrainer
from training.dataset import ILDataset
from torch.utils.data import DataLoader

trainer = ILTrainer()
dataset = ILDataset('data/parsed')
loader = DataLoader(dataset, batch_size=256, shuffle=True)
trainer.train(loader)
"

# Run the bot (with SC2 installed)
python -c "
from runtime.bot import AzmoBot
from tests.mock_env import MockSC2Env

bot = AzmoBot()
bot.load_checkpoints('checkpoints/rl/best.pt', 'checkpoints/gan/best.pt')

env = MockSC2Env()  # Replace with real SC2 env
obs = env.reset()
while True:
    action = bot.step(obs)
    obs, reward, done, info = env.step(action.function_id, action.spatial)
    if done:
        break
bot.reset()
"
```

## Key Design Details

### Strategy Conditioning

The policy network receives `state_embed ⊕ strategy_embed` as input. The strategy embedding comes from the GAN's encoder, which compresses a build order (sequence of what-to-build and when) into a fixed-size vector. This means the same policy network can execute different strategies simply by changing the conditioning vector — no separate policy per strategy needed.

### KL Anchor (Preventing Catastrophic Forgetting)

During RL training, we keep a frozen copy of the IL-trained policy and add a KL divergence penalty:

```
L_total = L_PPO + λ · KL(π_RL || π_IL)
```

λ starts at 0.1 and decays by 0.9999× per step. Early in RL training, the policy stays close to the IL baseline. As training progresses, the anchor fades and RL is free to discover novel strategies. This follows the AlphaStar approach.

### Value-Based Strategy Re-evaluation

During live play, the value network provides confidence estimates:

```python
confidence = sigmoid(V(state, strategy))
if confidence < threshold:
    # GAN generates new candidates
    # Value network scores each
    # Switch to highest-scoring strategy
```

This creates an adaptive bot that can change its high-level plan mid-game — for example, switching from an aggressive rush to a defensive macro game if the rush is failing.
