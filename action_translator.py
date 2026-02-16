"""
Action Translator
=================
Converts policy network outputs (action_id, spatial, args) into
actual SC2 API function calls via PySC2.

Handles:
    - Mapping action IDs to PySC2 function IDs
    - Filtering available actions (can't build what you can't build)
    - Spatial coordinate scaling
    - Argument type matching
"""

import logging
from typing import Dict, Tuple, List, Optional

logger = logging.getLogger(__name__)

# PySC2 action type categories
SPATIAL_ACTIONS = set()  # populated at runtime from pysc2.lib.actions
NON_SPATIAL_ACTIONS = set()


class ActionTranslator:
    """
    Translates neural network outputs to SC2 game actions.

    At each step:
        1. Receives (action_id, spatial_target, args) from policy
        2. Checks if the action is available in current game state
        3. Falls back to no-op if the action isn't available
        4. Formats the action for the SC2 API
    """

    def __init__(self, spatial_size: int = 64):
        self.spatial_size = spatial_size
        self._action_spec = None

        # Try to load PySC2 action definitions
        try:
            from pysc2.lib import actions as sc2_actions
            self._sc2_actions = sc2_actions
            self._action_spec = sc2_actions.FUNCTIONS
            self._build_action_sets()
            logger.info(
                f"Loaded {len(self._action_spec)} SC2 actions"
            )
        except ImportError:
            self._sc2_actions = None
            logger.info("PySC2 not available — using mock action translation")

    def _build_action_sets(self):
        """Categorize actions by their argument types."""
        global SPATIAL_ACTIONS, NON_SPATIAL_ACTIONS
        if self._action_spec is None:
            return
        for func in self._action_spec:
            has_spatial = any(
                arg.name in ("screen", "minimap", "screen2")
                for arg in func.args
            )
            if has_spatial:
                SPATIAL_ACTIONS.add(func.id)
            else:
                NON_SPATIAL_ACTIONS.add(func.id)

    def translate(
        self,
        action_id: int,
        spatial_target: Tuple[int, int],
        arg_dict: Dict[str, int],
        available_actions: Optional[List[int]] = None,
    ) -> "SC2Action":
        """
        Convert policy output to an SC2 action.

        Args:
            action_id: function ID from policy network
            spatial_target: (x, y) coordinates
            arg_dict: non-spatial arguments
            available_actions: list of currently valid action IDs

        Returns:
            SC2Action object ready for the environment
        """
        # Filter to available actions
        if available_actions is not None:
            if action_id not in available_actions:
                # Fall back to no-op (action 0 in PySC2)
                action_id = 0

        # Clamp spatial coordinates
        x = max(0, min(spatial_target[0], self.spatial_size - 1))
        y = max(0, min(spatial_target[1], self.spatial_size - 1))

        if self._sc2_actions is not None:
            return self._translate_pysc2(action_id, (x, y), arg_dict)
        else:
            return SC2Action(
                function_id=action_id,
                spatial=(x, y),
                args=arg_dict,
            )

    def _translate_pysc2(
        self,
        action_id: int,
        spatial: Tuple[int, int],
        arg_dict: Dict[str, int],
    ) -> "SC2Action":
        """Build a PySC2-compatible action."""
        func = self._action_spec[action_id]
        args = []

        for arg_spec in func.args:
            if arg_spec.name in ("screen", "minimap", "screen2"):
                args.append(list(spatial))
            elif arg_spec.name == "queued":
                args.append([arg_dict.get("queued", 0)])
            elif arg_spec.name == "select_add":
                args.append([arg_dict.get("select_add", 0)])
            elif arg_spec.name == "select_unit_id":
                args.append([arg_dict.get("select_unit_id", 0)])
            elif arg_spec.name == "control_group_act":
                args.append([arg_dict.get("control_group_act", 0)])
            elif arg_spec.name == "control_group_id":
                args.append([arg_dict.get("control_group_id", 0)])
            elif arg_spec.name == "unload_id":
                args.append([arg_dict.get("unload_id", 0)])
            elif arg_spec.name == "build_queue_id":
                args.append([arg_dict.get("build_queue_id", 0)])
            else:
                # Default: first valid value
                args.append([0])

        return SC2Action(
            function_id=action_id,
            spatial=spatial,
            args=arg_dict,
            pysc2_args=args,
        )

    def get_no_op(self) -> "SC2Action":
        """Return a no-op action."""
        return SC2Action(function_id=0, spatial=(0, 0), args={})


class SC2Action:
    """Structured action ready for the SC2 environment."""

    def __init__(
        self,
        function_id: int,
        spatial: Tuple[int, int],
        args: Dict[str, int],
        pysc2_args: Optional[List] = None,
    ):
        self.function_id = function_id
        self.spatial = spatial
        self.args = args
        self.pysc2_args = pysc2_args

    def to_pysc2(self):
        """Convert to PySC2 FunctionCall format."""
        try:
            from pysc2.lib import actions as sc2_actions
            if self.pysc2_args is not None:
                return sc2_actions.FunctionCall(
                    self.function_id, self.pysc2_args
                )
            return sc2_actions.FunctionCall(0, [])  # no-op
        except ImportError:
            return self

    def __repr__(self):
        return (
            f"SC2Action(fn={self.function_id}, "
            f"spatial={self.spatial}, args={self.args})"
        )
