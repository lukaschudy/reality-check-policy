"""Policy /act entrypoint for Reality Check (UR12e + Robotiq 2F-140 @ 20 Hz).

Swap `_predict_chunk` with your trained pi0.5 / FLUX 3 Action / GR00T N1.7 / SmolVLA
model loaded offline from `/weights`. Keeps `goal_image` + 3 cameras (`wrist`,
`left`, `right`) first-class and tracks the 60s `/act` budget per repetition.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from policy.runtime import ActionSmoother, SafetyFilter, SafetyLimits

REQUIRED_CAMERAS = ("wrist", "left", "right")


@dataclass
class PolicyInput:
    """Single step observation handed to /act by the evaluator."""

    instruction: str
    goal_image: np.ndarray  # HxWx3 uint8 target scene photo
    images: dict[str, np.ndarray]  # keys: wrist, left, right
    joint_state: np.ndarray  # shape (7,) float32 (6 UR12e joints + 1 gripper)


class PolicyServer:
    """Offline policy wrapper with chunk smoothing, safety filter, and /act budget tracking."""

    def __init__(
        self,
        weights_dir: str | Path = "/weights",
        *,
        execute_steps: int = 8,
        blend_steps: int = 3,
        is_delta_action: bool = True,
        safety_limits: SafetyLimits | None = None,
        chunk_fn: Callable[[PolicyInput], np.ndarray] | None = None,
    ) -> None:
        # Force offline Hub mode inside eval container
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        self.weights_dir = Path(weights_dir)
        self.is_delta_action = is_delta_action
        self.smoother = ActionSmoother(execute_steps=execute_steps, blend_steps=blend_steps)
        self.safety = SafetyFilter(safety_limits)
        self._chunk_fn = chunk_fn
        self.cumulative_act_s: float = 0.0
        self.step_count: int = 0

    def reset(self) -> None:
        self.smoother.reset()
        self.safety.reset()
        self.cumulative_act_s = 0.0
        self.step_count = 0

    def _validate(self, obs: PolicyInput) -> None:
        for cam in REQUIRED_CAMERAS:
            if cam not in obs.images:
                raise KeyError(f"Missing required camera '{cam}'")
        if obs.goal_image is None or np.asarray(obs.goal_image).ndim != 3:
            raise ValueError("goal_image must be an HxWx3 RGB array")
        if np.asarray(obs.joint_state).shape != (7,):
            raise ValueError(f"Expected 7D joint_state, got {np.asarray(obs.joint_state).shape}")

    def _predict_chunk(self, obs: PolicyInput) -> np.ndarray:
        """Replace with real offline model forward pass loaded from `self.weights_dir`."""
        if self._chunk_fn is not None:
            return self._chunk_fn(obs)
        # Safe zero-delta baseline chunk (shape: 16 x 7)
        return np.zeros((16, 7), dtype=np.float32)

    def act(self, obs: PolicyInput) -> np.ndarray:
        """Return safe 7D action (6 UR12e joint moves + 1 Robotiq 2F-140 gripper)."""
        t0 = time.perf_counter()
        self._validate(obs)

        if self.smoother.needs_replan():
            chunk = self._predict_chunk(obs)
            self.smoother.push_chunk(chunk)

        raw_action = self.smoother.pop_action()
        safe_action = self.safety.filter(raw_action, is_delta=self.is_delta_action)

        self.cumulative_act_s += time.perf_counter() - t0
        self.step_count += 1
        return safe_action
