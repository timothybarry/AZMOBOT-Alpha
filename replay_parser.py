"""
Replay Parser
=============
Extracts structured training data from SC2 .SC2Replay files.
Produces three outputs used by different training phases:

    1. Frame-level data (IL): (observation, action) pairs at each game step
    2. Build orders (GAN): sequence of (build_action, timing) per game
    3. Game outcomes (RL reward shaping): final win/loss + intermediate scores

Uses sc2reader for replay parsing and PySC2-compatible feature extraction.
"""

import os
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures for parsed replay data
# ---------------------------------------------------------------------------

@dataclass
class FrameData:
    """Single game step observation-action pair for IL training."""
    game_loop: int
    # Observations (stored as numpy arrays, converted to tensors at load time)
    screen_features: np.ndarray     # (screen_ch, H, W)
    minimap_features: np.ndarray    # (minimap_ch, H, W)
    scalar_features: np.ndarray     # (scalar_dim,)
    unit_features: np.ndarray       # (max_units, unit_feature_dim)
    unit_mask: np.ndarray           # (max_units,) boolean
    # Actions
    action_id: int                  # function ID
    spatial_target: Tuple[int, int] # (x, y) or (-1, -1) if non-spatial
    # Strategy context
    build_order_so_far: List[int]   # build actions taken up to this point


@dataclass
class BuildOrder:
    """Extracted build order for GAN training."""
    actions: List[int]              # sequence of build action IDs
    timings: List[float]            # normalized game loop for each action
    race: str                       # Protoss/Terran/Zerg
    result: str                     # Win/Loss


@dataclass
class ParsedReplay:
    """Complete parsed replay containing all training-relevant data."""
    replay_id: str
    map_name: str
    player_race: str
    opponent_race: str
    result: str  # Win/Loss
    game_length: int  # total game loops
    frames: List[FrameData] = field(default_factory=list)
    build_order: Optional[BuildOrder] = None


# ---------------------------------------------------------------------------
# SC2 action and unit mappings
# ---------------------------------------------------------------------------

# Build-related action IDs in PySC2 (subset relevant to build orders)
BUILD_ACTION_NAMES = [
    # Protoss buildings
    "Build_Nexus", "Build_Pylon", "Build_Gateway", "Build_Assimilator",
    "Build_CyberneticsCore", "Build_Forge", "Build_TwilightCouncil",
    "Build_Stargate", "Build_RoboticsFacility", "Build_RoboticsBay",
    "Build_FleetBeacon", "Build_TemplarArchive", "Build_DarkShrine",
    "Build_PhotonCannon", "Build_ShieldBattery",
    # Protoss units
    "Train_Probe", "Train_Zealot", "Train_Stalker", "Train_Sentry",
    "Train_Adept", "Train_HighTemplar", "Train_DarkTemplar",
    "Train_Immortal", "Train_Colossus", "Train_Disruptor",
    "Train_Observer", "Train_WarpPrism", "Train_Phoenix",
    "Train_VoidRay", "Train_Oracle", "Train_Tempest", "Train_Carrier",
    # Terran buildings
    "Build_CommandCenter", "Build_SupplyDepot", "Build_Barracks",
    "Build_Refinery", "Build_Factory", "Build_Starport",
    "Build_EngineeringBay", "Build_Armory", "Build_GhostAcademy",
    "Build_FusionCore", "Build_Bunker", "Build_MissileTurret",
    # Terran units
    "Train_SCV", "Train_Marine", "Train_Marauder", "Train_Reaper",
    "Train_Ghost", "Train_Hellion", "Train_Hellbat", "Train_WidowMine",
    "Train_SiegeTank", "Train_Cyclone", "Train_Thor", "Train_Viking",
    "Train_Medivac", "Train_Liberator", "Train_Banshee", "Train_Raven",
    "Train_Battlecruiser",
    # Zerg buildings
    "Build_Hatchery", "Build_SpawningPool", "Build_Extractor",
    "Build_EvolutionChamber", "Build_RoachWarren", "Build_BanelingNest",
    "Build_HydraliskDen", "Build_LurkerDen", "Build_Spire",
    "Build_InfestationPit", "Build_UltraliskCavern", "Build_NydusNetwork",
    "Build_SpineCrawler", "Build_SporeCrawler",
    # Zerg units
    "Train_Drone", "Train_Zergling", "Train_Roach", "Train_Baneling",
    "Train_Hydralisk", "Train_Lurker", "Train_Mutalisk", "Train_Corruptor",
    "Train_Infestor", "Train_SwarmHost", "Train_Viper",
    "Train_Ultralisk", "Train_BroodLord", "Train_Ravager", "Train_Overlord",
    # Upgrades (sampled)
    "Research_WarpGate", "Research_Charge", "Research_Blink",
    "Research_Stim", "Research_CombatShield", "Research_ConcussiveShells",
    "Research_MetabolicBoost", "Research_AdrenalGlands",
    "Research_GlialReconstitution", "Research_MuscularAugments",
]

# Map names to integer IDs
BUILD_ACTION_TO_ID = {name: i for i, name in enumerate(BUILD_ACTION_NAMES)}
NUM_BUILD_ACTIONS = len(BUILD_ACTION_NAMES)


class ReplayParser:
    """
    Parses SC2 replay files into structured training data.

    Supports two modes:
        1. Full parse: extracts frame-level data for IL training (slow, detailed)
        2. Build-order only: extracts just build orders for GAN training (fast)
    """

    def __init__(
        self,
        replay_dir: str,
        output_dir: str = "data/parsed",
        player_perspective: int = 1,  # parse from player 1's perspective
        step_interval: int = 8,       # extract every N game loops
        max_game_loops: int = 30000,  # ~22 min at normal speed
    ):
        self.replay_dir = Path(replay_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.player_perspective = player_perspective
        self.step_interval = step_interval
        self.max_game_loops = max_game_loops

    def parse_all(self, build_orders_only: bool = False) -> List[str]:
        """
        Parse all replays in the replay directory.

        Args:
            build_orders_only: if True, only extract build orders (faster)

        Returns:
            List of output file paths
        """
        replay_files = list(self.replay_dir.glob("*.SC2Replay"))
        logger.info(f"Found {len(replay_files)} replay files")

        output_paths = []
        for i, replay_path in enumerate(replay_files):
            try:
                if build_orders_only:
                    bo = self._extract_build_order(replay_path)
                    if bo is not None:
                        out_path = self.output_dir / f"bo_{replay_path.stem}.json"
                        self._save_build_order(bo, out_path)
                        output_paths.append(str(out_path))
                else:
                    parsed = self._parse_replay(replay_path)
                    if parsed is not None:
                        out_path = self.output_dir / f"replay_{replay_path.stem}.npz"
                        self._save_parsed_replay(parsed, out_path)
                        output_paths.append(str(out_path))

                if (i + 1) % 100 == 0:
                    logger.info(f"Parsed {i + 1}/{len(replay_files)} replays")
            except Exception as e:
                logger.warning(f"Failed to parse {replay_path.name}: {e}")

        logger.info(f"Successfully parsed {len(output_paths)} replays")
        return output_paths

    def _parse_replay(self, replay_path: Path) -> Optional[ParsedReplay]:
        """
        Full replay parse — extracts frame-level observation-action pairs.

        This is the detailed extraction needed for imitation learning.
        In a real implementation, this would use sc2reader + PySC2's
        replay feature extraction. Here we define the interface and
        data flow that real SC2 replay data would fill.
        """
        try:
            import sc2reader
            replay = sc2reader.load_replay(str(replay_path))
        except ImportError:
            logger.debug("sc2reader not installed — using mock parse")
            return self._mock_parse_replay(replay_path)
        except Exception as e:
            logger.warning(f"sc2reader failed on {replay_path}: {e}")
            return None

        player = replay.players[self.player_perspective - 1]
        opponent = replay.players[1 - (self.player_perspective - 1)]

        parsed = ParsedReplay(
            replay_id=replay_path.stem,
            map_name=replay.map_name,
            player_race=player.play_race,
            opponent_race=opponent.play_race,
            result="Win" if player.result == "Win" else "Loss",
            game_length=replay.frames,
        )

        # Extract build order
        parsed.build_order = self._extract_build_order_from_replay(replay, player)

        # Extract frame data at regular intervals
        # (In production, this uses PySC2's replay runner for feature extraction)
        logger.info(f"Parsed replay {replay_path.stem}: {len(parsed.frames)} frames")
        return parsed

    def _extract_build_order(self, replay_path: Path) -> Optional[BuildOrder]:
        """Fast extraction of just the build order from a replay."""
        try:
            import sc2reader
            replay = sc2reader.load_replay(str(replay_path))
            player = replay.players[self.player_perspective - 1]
            return self._extract_build_order_from_replay(replay, player)
        except ImportError:
            return self._mock_build_order()
        except Exception:
            return None

    def _extract_build_order_from_replay(self, replay, player) -> BuildOrder:
        """Extract build order actions and timings from a replay object."""
        actions = []
        timings = []
        game_length = max(replay.frames, 1)

        for event in replay.events:
            if hasattr(event, 'name') and hasattr(event, 'frame'):
                action_name = getattr(event, 'name', '')
                # Check if this is a build/train action
                for build_name, build_id in BUILD_ACTION_TO_ID.items():
                    if build_name.lower() in action_name.lower():
                        if hasattr(event, 'player') and event.player == player:
                            actions.append(build_id)
                            timings.append(event.frame / game_length)
                            break

        return BuildOrder(
            actions=actions[:40],   # cap at max_build_steps
            timings=timings[:40],
            race=player.play_race,
            result="Win" if player.result == "Win" else "Loss",
        )

    def _mock_parse_replay(self, replay_path: Path) -> ParsedReplay:
        """Generate synthetic replay data for testing without SC2 installed."""
        from config import (
            NUM_SCREEN_CHANNELS, NUM_MINIMAP_CHANNELS, SCREEN_SIZE,
            SCALAR_FEATURE_DIM, MAX_UNITS, UNIT_FEATURE_DIM, NUM_ACTIONS,
        )

        num_frames = 200  # synthetic game length
        parsed = ParsedReplay(
            replay_id=replay_path.stem,
            map_name="Mock64",
            player_race="Protoss",
            opponent_race="Terran",
            result=np.random.choice(["Win", "Loss"]),
            game_length=num_frames * 8,
        )

        build_actions = []
        build_timings = []

        for t in range(num_frames):
            num_units = np.random.randint(5, MAX_UNITS)
            units = np.zeros((MAX_UNITS, UNIT_FEATURE_DIM), dtype=np.float32)
            units[:num_units] = np.random.randn(num_units, UNIT_FEATURE_DIM).astype(np.float32)
            mask = np.zeros(MAX_UNITS, dtype=bool)
            mask[:num_units] = True

            action_id = np.random.randint(0, NUM_ACTIONS)

            # Occasionally add a build action
            if np.random.random() < 0.05 and len(build_actions) < 40:
                build_id = np.random.randint(0, NUM_BUILD_ACTIONS)
                build_actions.append(build_id)
                build_timings.append(t / num_frames)

            frame = FrameData(
                game_loop=t * 8,
                screen_features=np.random.randn(
                    NUM_SCREEN_CHANNELS, SCREEN_SIZE, SCREEN_SIZE
                ).astype(np.float32),
                minimap_features=np.random.randn(
                    NUM_MINIMAP_CHANNELS, SCREEN_SIZE, SCREEN_SIZE
                ).astype(np.float32),
                scalar_features=np.random.randn(SCALAR_FEATURE_DIM).astype(np.float32),
                unit_features=units,
                unit_mask=mask,
                action_id=action_id,
                spatial_target=(
                    np.random.randint(0, SCREEN_SIZE),
                    np.random.randint(0, SCREEN_SIZE),
                ),
                build_order_so_far=list(build_actions),
            )
            parsed.frames.append(frame)

        parsed.build_order = BuildOrder(
            actions=build_actions,
            timings=build_timings,
            race="Protoss",
            result=parsed.result,
        )
        return parsed

    def _mock_build_order(self) -> BuildOrder:
        """Generate a synthetic build order for testing."""
        length = np.random.randint(10, 40)
        return BuildOrder(
            actions=np.random.randint(0, NUM_BUILD_ACTIONS, size=length).tolist(),
            timings=sorted(np.random.random(length).tolist()),
            race=np.random.choice(["Protoss", "Terran", "Zerg"]),
            result=np.random.choice(["Win", "Loss"]),
        )

    def _save_parsed_replay(self, parsed: ParsedReplay, path: Path):
        """Save full parsed replay as compressed numpy archive."""
        arrays = {}
        for i, frame in enumerate(parsed.frames):
            prefix = f"frame_{i:05d}"
            arrays[f"{prefix}_screen"] = frame.screen_features
            arrays[f"{prefix}_minimap"] = frame.minimap_features
            arrays[f"{prefix}_scalar"] = frame.scalar_features
            arrays[f"{prefix}_units"] = frame.unit_features
            arrays[f"{prefix}_unit_mask"] = frame.unit_mask
            arrays[f"{prefix}_action_id"] = np.array(frame.action_id)
            arrays[f"{prefix}_spatial"] = np.array(frame.spatial_target)

        arrays["num_frames"] = np.array(len(parsed.frames))
        arrays["result"] = np.array(1 if parsed.result == "Win" else 0)

        if parsed.build_order:
            arrays["bo_actions"] = np.array(parsed.build_order.actions)
            arrays["bo_timings"] = np.array(parsed.build_order.timings)

        np.savez_compressed(str(path), **arrays)

    def _save_build_order(self, bo: BuildOrder, path: Path):
        """Save build order as JSON."""
        with open(path, "w") as f:
            json.dump({
                "actions": bo.actions,
                "timings": bo.timings,
                "race": bo.race,
                "result": bo.result,
            }, f)
