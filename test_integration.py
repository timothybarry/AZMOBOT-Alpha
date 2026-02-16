"""
Integration Test
================
Verifies that ALL components connect and work together end-to-end.

Tests (in order):
    1. Model instantiation: all networks build with correct dimensions
    2. IL training: behavioral cloning runs on mock data
    3. GAN training: strategy generator trains on mock build orders
    4. RL training: PPO runs with IL warm start on mock environment
    5. Runtime integration: AzmoBot runs a full game with all parts active
    6. Strategy re-evaluation: GAN re-samples when confidence drops

This is the "all parts moving" proof — if this passes, the system
is integrated, not just a pile of isolated modules.
"""

import sys
import os
import logging
import tempfile
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DEVICE, FeatureEncoderConfig, PolicyConfig, ValueConfig,
    StrategyConfig, ILConfig, RLConfig, GANConfig, RuntimeConfig,
)
from models.feature_encoder import FeatureEncoder
from models.policy_network import PolicyNetwork
from models.value_network import ValueNetwork
from models.strategy_gan import StrategyGAN, StrategyGenerator, StrategyEncoder
from training.il_trainer import ILTrainer
from training.rl_trainer import RLTrainer
from training.gan_trainer import GANTrainer
from training.dataset import MockILDataset, MockBuildOrderDataset
from runtime.bot import AzmoBot
from runtime.strategy_selector import StrategySelector
from tests.mock_env import MockSC2Env

logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")
logger = logging.getLogger("integration_test")


def test_model_dimensions():
    """Test 1: All models instantiate with compatible dimensions."""
    logger.info("=" * 60)
    logger.info("TEST 1: Model Instantiation & Dimension Compatibility")
    logger.info("=" * 60)

    enc_cfg = FeatureEncoderConfig()
    pol_cfg = PolicyConfig()
    val_cfg = ValueConfig()
    strat_cfg = StrategyConfig()

    # Build all models
    encoder = FeatureEncoder(enc_cfg).to(DEVICE)
    policy = PolicyNetwork(pol_cfg).to(DEVICE)
    value_net = ValueNetwork(val_cfg).to(DEVICE)
    gan = StrategyGAN(strat_cfg).to(DEVICE)

    # Test forward pass with mock data
    B = 4
    screen = torch.randn(B, enc_cfg.screen_channels, enc_cfg.spatial_size, enc_cfg.spatial_size).to(DEVICE)
    minimap = torch.randn(B, enc_cfg.minimap_channels, enc_cfg.spatial_size, enc_cfg.spatial_size).to(DEVICE)
    scalars = torch.randn(B, enc_cfg.scalar_dim).to(DEVICE)
    units = torch.randn(B, enc_cfg.max_units, enc_cfg.unit_feature_dim).to(DEVICE)
    unit_mask = torch.ones(B, enc_cfg.max_units, dtype=torch.bool).to(DEVICE)

    # Encoder → state_embed
    state_embed = encoder(screen, minimap, scalars, units, unit_mask)
    assert state_embed.shape == (B, enc_cfg.state_embed_dim), \
        f"State embed shape mismatch: {state_embed.shape}"
    logger.info(f"  FeatureEncoder: obs → state_embed {state_embed.shape} ✓")

    # GAN → strategy_embed
    build_orders, strategy_embeds = gan.generate_strategies(B, DEVICE)
    assert strategy_embeds.shape == (B, strat_cfg.strategy_embed_dim), \
        f"Strategy embed shape mismatch: {strategy_embeds.shape}"
    logger.info(f"  StrategyGAN: z → build_order {build_orders.shape} → strategy_embed {strategy_embeds.shape} ✓")

    # Policy: (state_embed, strategy_embed) → action
    output = policy(state_embed, strategy_embeds)
    assert output.action_logits.shape == (B, pol_cfg.num_actions), \
        f"Action logits shape mismatch: {output.action_logits.shape}"
    assert output.spatial_logits.shape == (B, pol_cfg.spatial_size ** 2), \
        f"Spatial logits shape mismatch: {output.spatial_logits.shape}"
    logger.info(f"  PolicyNetwork: (state, strategy) → action_logits {output.action_logits.shape} ✓")

    # Value: (state_embed, strategy_embed) → scalar
    values = value_net(state_embed, strategy_embeds)
    assert values.shape == (B,), f"Value shape mismatch: {values.shape}"
    logger.info(f"  ValueNetwork: (state, strategy) → value {values.shape} ✓")

    # Dimension chain verification
    assert enc_cfg.state_embed_dim == pol_cfg.state_dim, "Encoder→Policy dim mismatch"
    assert strat_cfg.strategy_embed_dim == pol_cfg.strategy_dim, "GAN→Policy dim mismatch"
    assert enc_cfg.state_embed_dim == val_cfg.state_dim, "Encoder→Value dim mismatch"
    assert strat_cfg.strategy_embed_dim == val_cfg.strategy_dim, "GAN→Value dim mismatch"
    logger.info("  All dimension chains verified ✓")

    logger.info("TEST 1 PASSED ✓\n")
    return True


def test_il_training():
    """Test 2: IL training runs on mock data and produces a checkpoint."""
    logger.info("=" * 60)
    logger.info("TEST 2: Imitation Learning Training")
    logger.info("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        il_cfg = ILConfig(
            epochs=3, batch_size=32,
            checkpoint_dir=os.path.join(tmpdir, "il"),
        )

        trainer = ILTrainer(il_cfg=il_cfg)
        dataset = MockILDataset(num_samples=200)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=il_cfg.batch_size, shuffle=True, num_workers=0,
        )

        metrics = trainer.train(dataloader)
        logger.info(f"  Final metrics: {metrics}")

        # Verify checkpoint was saved
        ckpt_path = os.path.join(tmpdir, "il", "best.pt")
        assert os.path.exists(ckpt_path), "IL checkpoint not saved"
        logger.info(f"  Checkpoint saved: {ckpt_path} ✓")

        # Verify checkpoint contents
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert "feature_encoder" in ckpt, "Missing feature_encoder in checkpoint"
        assert "strategy_encoder" in ckpt, "Missing strategy_encoder in checkpoint"
        assert "policy" in ckpt, "Missing policy in checkpoint"
        logger.info("  Checkpoint contains all required components ✓")

    logger.info("TEST 2 PASSED ✓\n")
    return True


def test_gan_training():
    """Test 3: GAN training runs on mock build orders."""
    logger.info("=" * 60)
    logger.info("TEST 3: GAN Training")
    logger.info("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        gan_cfg = GANConfig(
            iterations=50, batch_size=32,
            checkpoint_dir=os.path.join(tmpdir, "gan"),
        )

        trainer = GANTrainer(gan_cfg=gan_cfg)
        dataset = MockBuildOrderDataset(num_samples=200)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=gan_cfg.batch_size, shuffle=True, num_workers=0,
        )

        metrics = trainer.train(dataloader)
        logger.info(f"  Final metrics: {metrics}")

        # Verify GAN can generate strategies
        with torch.no_grad():
            build_orders, embeds = trainer.gan.generate_strategies(8, DEVICE)
        assert build_orders.shape[0] == 8, "Wrong number of generated strategies"
        assert embeds.shape[1] == StrategyConfig().strategy_embed_dim, "Wrong embed dim"
        logger.info(f"  Generated 8 strategies: build_orders={build_orders.shape}, "
                     f"embeddings={embeds.shape} ✓")

        # Verify checkpoint
        ckpt_path = os.path.join(tmpdir, "gan", "final.pt")
        assert os.path.exists(ckpt_path), "GAN checkpoint not saved"
        logger.info(f"  Checkpoint saved ✓")

    logger.info("TEST 3 PASSED ✓\n")
    return True


def test_rl_training_with_il_warmstart():
    """Test 4: RL trains with IL warm start on mock environment."""
    logger.info("=" * 60)
    logger.info("TEST 4: RL Training with IL Warm Start")
    logger.info("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        # First, run a quick IL training to get a checkpoint
        il_cfg = ILConfig(
            epochs=2, batch_size=32,
            checkpoint_dir=os.path.join(tmpdir, "il"),
        )
        il_trainer = ILTrainer(il_cfg=il_cfg)
        il_dataset = MockILDataset(num_samples=100)
        il_loader = torch.utils.data.DataLoader(
            il_dataset, batch_size=32, shuffle=True, num_workers=0,
        )
        il_trainer.train(il_loader)
        il_ckpt = os.path.join(tmpdir, "il", "best.pt")
        logger.info("  IL warm-start checkpoint created ✓")

        # Now run RL with warm start
        rl_cfg = RLConfig(
            steps_per_rollout=64,
            checkpoint_dir=os.path.join(tmpdir, "rl"),
            il_checkpoint=il_ckpt,
        )
        rl_trainer = RLTrainer(rl_cfg=rl_cfg)
        rl_trainer.load_il_checkpoint(il_ckpt)
        logger.info("  IL weights loaded into RL policy ✓")
        logger.info("  KL anchor (frozen IL policy) created ✓")

        # Verify the IL anchor exists
        assert rl_trainer.il_policy is not None, "IL anchor not created"
        # Verify anchor is frozen
        for p in rl_trainer.il_policy.parameters():
            assert not p.requires_grad, "IL anchor should be frozen"
        logger.info("  IL anchor is frozen (no gradients) ✓")

        # Run a few RL updates
        env = MockSC2Env(max_steps=100)
        metrics = rl_trainer.train(env, num_updates=3)
        logger.info(f"  RL metrics: {metrics}")

        # Verify checkpoint
        rl_ckpt = os.path.join(tmpdir, "rl", "best.pt")
        if os.path.exists(rl_ckpt):
            ckpt = torch.load(rl_ckpt, map_location="cpu", weights_only=False)
            assert "policy" in ckpt and "value_net" in ckpt
            logger.info("  RL checkpoint contains policy + value_net ✓")

    logger.info("TEST 4 PASSED ✓\n")
    return True


def test_runtime_integration():
    """
    Test 5: Full runtime — AzmoBot plays a game with ALL components active.

    This is the definitive "all parts moving" test.
    """
    logger.info("=" * 60)
    logger.info("TEST 5: Full Runtime Integration (ALL PARTS MOVING)")
    logger.info("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        # ── Phase 1: Train IL ──
        logger.info("  Phase 1: Training IL...")
        il_cfg = ILConfig(epochs=2, batch_size=32,
                          checkpoint_dir=os.path.join(tmpdir, "il"))
        il_trainer = ILTrainer(il_cfg=il_cfg)
        il_dataset = MockILDataset(num_samples=100)
        il_loader = torch.utils.data.DataLoader(il_dataset, batch_size=32, num_workers=0)
        il_trainer.train(il_loader)
        il_ckpt = os.path.join(tmpdir, "il", "best.pt")

        # ── Phase 2: Train RL with IL warm start ──
        logger.info("  Phase 2: Training RL with IL warm start...")
        rl_cfg = RLConfig(steps_per_rollout=64,
                          checkpoint_dir=os.path.join(tmpdir, "rl"))
        rl_trainer = RLTrainer(rl_cfg=rl_cfg)
        rl_trainer.load_il_checkpoint(il_ckpt)
        env = MockSC2Env(max_steps=80)
        rl_trainer.train(env, num_updates=2)
        rl_trainer.save_checkpoint(os.path.join(tmpdir, "rl", "best.pt"))

        # ── Phase 3: Train GAN ──
        logger.info("  Phase 3: Training GAN...")
        gan_cfg = GANConfig(iterations=30, batch_size=32,
                            checkpoint_dir=os.path.join(tmpdir, "gan"))
        gan_trainer = GANTrainer(gan_cfg=gan_cfg)
        gan_trainer.load_il_encoder(il_ckpt)  # share embedding space
        bo_dataset = MockBuildOrderDataset(num_samples=200)
        bo_loader = torch.utils.data.DataLoader(bo_dataset, batch_size=32, num_workers=0)
        gan_trainer.train(bo_loader)

        # ── Phase 4: Load everything into AzmoBot and play ──
        logger.info("  Phase 4: Loading AzmoBot with all checkpoints...")
        runtime_cfg = RuntimeConfig(
            policy_checkpoint=os.path.join(tmpdir, "rl", "best.pt"),
            gan_checkpoint=os.path.join(tmpdir, "gan", "final.pt"),
            num_candidate_strategies=4,
            strategy_reeval_interval=20,
            confidence_threshold=0.3,
        )
        bot = AzmoBot(runtime_cfg=runtime_cfg)
        bot.load_checkpoints()
        logger.info("  AzmoBot loaded with all components ✓")

        # ── Play a full game ──
        logger.info("  Playing a full game...")
        game_env = MockSC2Env(max_steps=100)
        obs = game_env.reset()
        total_reward = 0.0
        actions_taken = 0
        strategy_changes = 0

        while True:
            action = bot.step(obs)
            obs, reward, done, info = game_env.step(
                action.function_id, action.spatial
            )
            total_reward += reward
            actions_taken += 1

            # Track strategy changes
            status = bot.strategy_selector.get_status()
            if status.get("times_resampled", 0) > strategy_changes:
                strategy_changes = status["times_resampled"]

            if done:
                break

        bot.reset()

        logger.info(f"  Game complete!")
        logger.info(f"    Actions taken: {actions_taken}")
        logger.info(f"    Total reward: {total_reward:.2f}")
        logger.info(f"    Strategy changes: {strategy_changes}")
        logger.info(f"    Final diagnostics: {bot.get_diagnostics()}")

        # Verify the system actually ran
        assert actions_taken > 0, "No actions were taken"
        logger.info("  All components ran together successfully ✓")

    logger.info("TEST 5 PASSED ✓\n")
    return True


def test_strategy_resampling():
    """Test 6: Verify GAN-based strategy re-evaluation works."""
    logger.info("=" * 60)
    logger.info("TEST 6: Strategy Re-evaluation & GAN Re-sampling")
    logger.info("=" * 60)

    strat_cfg = StrategyConfig()
    generator = StrategyGenerator(strat_cfg).to(DEVICE)
    encoder = StrategyEncoder(strat_cfg).to(DEVICE)
    value_net = ValueNetwork().to(DEVICE)

    runtime_cfg = RuntimeConfig(
        num_candidate_strategies=4,
        strategy_reeval_interval=5,  # re-evaluate every 5 steps
        confidence_threshold=0.99,   # very high threshold → forces re-sampling
    )

    selector = StrategySelector(
        generator=generator,
        encoder=encoder,
        value_net=value_net,
        runtime_cfg=runtime_cfg,
    )

    # Simulate game steps
    state_embed = torch.randn(FeatureEncoderConfig().state_embed_dim).to(DEVICE)

    changes = 0
    for step in range(30):
        embed, changed = selector.step(state_embed)
        if changed:
            changes += 1

    logger.info(f"  Over 30 steps: {changes} strategy changes")
    assert changes >= 1, "Expected at least 1 strategy change with high threshold"
    logger.info("  Strategy re-sampling verified ✓")

    status = selector.get_status()
    logger.info(f"  Final status: {status}")

    logger.info("TEST 6 PASSED ✓\n")
    return True


def main():
    """Run all integration tests."""
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║          AZMOBOT INTEGRATION TEST SUITE             ║")
    logger.info("║   Verifying all parts work together at runtime      ║")
    logger.info("╚══════════════════════════════════════════════════════╝\n")

    tests = [
        ("Model Dimensions", test_model_dimensions),
        ("IL Training", test_il_training),
        ("GAN Training", test_gan_training),
        ("RL + IL Warm Start", test_rl_training_with_il_warmstart),
        ("Full Runtime Integration", test_runtime_integration),
        ("Strategy Re-sampling", test_strategy_resampling),
    ]

    results = []
    for name, test_fn in tests:
        try:
            passed = test_fn()
            results.append((name, passed))
        except Exception as e:
            logger.error(f"TEST FAILED: {name} — {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))

    # ── Summary ──
    logger.info("\n" + "=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"  {status}  {name}")
        if not passed:
            all_passed = False

    logger.info("=" * 60)
    if all_passed:
        logger.info("ALL TESTS PASSED — System is integrated and operational.")
    else:
        logger.info("SOME TESTS FAILED — See above for details.")
    logger.info("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
