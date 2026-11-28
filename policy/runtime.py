"""Lightweight action-chunk smoothing and UR12e + Robotiq 2F-140 safety filtering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SafetyLimits:
    """Per-step safety envelope for 6 UR12e joints + 1 Robotiq 2F-140 gripper at 20 Hz."""

    action_dim: int = 7
    gripper_idx: int = 6
    max_joint_step_rad: float = 0.15  # ~170 deg/s ceiling @ 20 Hz (UR12e max 120-180 deg/s)
    max_joint_accel_rad: float = 0.08
    gripper_min: float = 0.0
    gripper_max: float = 1.0


class SafetyFilter:
    """Guards real and simulated arms against NaN/Inf explosions and violent joint jumps."""

    def __init__(self, limits: SafetyLimits | None = None) -> None:
        self.limits = limits or SafetyLimits()
        self._prev_action: np.ndarray | None = None
        self._prev_delta: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_action = None
        self._prev_delta = None

    def filter(self, action: np.ndarray, *, is_delta: bool = True) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float32).copy()
        if arr.shape != (self.limits.action_dim,):
            raise ValueError(f"Expected shape ({self.limits.action_dim},), got {arr.shape}")

        # Quarantine NaN / Inf with safe hold or zero delta
        if not np.all(np.isfinite(arr)):
            if self._prev_action is not None and not is_delta:
                return self._prev_action.copy()
            safe = np.zeros(self.limits.action_dim, dtype=np.float32)
            if self._prev_action is not None:
                safe[self.limits.gripper_idx] = self._prev_action[self.limits.gripper_idx]
            return safe

        g = self.limits.gripper_idx
        joint_mask = np.arange(self.limits.action_dim) != g

        if is_delta:
            arr[joint_mask] = np.clip(
                arr[joint_mask],
                -self.limits.max_joint_step_rad,
                self.limits.max_joint_step_rad,
            )
            if self._prev_delta is not None:
                dd = arr[joint_mask] - self._prev_delta[joint_mask]
                dd = np.clip(dd, -self.limits.max_joint_accel_rad, self.limits.max_joint_accel_rad)
                arr[joint_mask] = self._prev_delta[joint_mask] + dd
            self._prev_delta = arr.copy()
        else:
            if self._prev_action is not None:
                step = arr[joint_mask] - self._prev_action[joint_mask]
                step = np.clip(step, -self.limits.max_joint_step_rad, self.limits.max_joint_step_rad)
                if self._prev_delta is not None:
                    dd = step - self._prev_delta[joint_mask]
                    dd = np.clip(dd, -self.limits.max_joint_accel_rad, self.limits.max_joint_accel_rad)
                    step = self._prev_delta[joint_mask] + dd
                arr[joint_mask] = self._prev_action[joint_mask] + step
                delta = np.zeros_like(arr)
                delta[joint_mask] = step
                self._prev_delta = delta

        arr[g] = float(np.clip(arr[g], self.limits.gripper_min, self.limits.gripper_max))
        self._prev_action = arr.copy()
        return arr


class ActionSmoother:
    """Chunk queue with cosine cross-fade across chunk boundaries (RTC-lite)."""

    def __init__(self, *, execute_steps: int = 8, blend_steps: int = 3) -> None:
        if execute_steps < 1:
            raise ValueError("execute_steps must be >= 1")
        self.execute_steps = execute_steps
        self.blend_steps = min(blend_steps, execute_steps)
        self._queue: list[np.ndarray] = []
        self._tail: list[np.ndarray] = []

    def reset(self) -> None:
        self._queue.clear()
        self._tail.clear()

    def needs_replan(self) -> bool:
        return len(self._queue) == 0

    def push_chunk(self, chunk: np.ndarray, *, delay_steps: int = 0) -> None:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        start = min(max(delay_steps, 0), arr.shape[0] - 1)
        trimmed = arr[start:]
        active = trimmed[: self.execute_steps].copy()

        # Smooth cosine blend against residual tail of prior chunk
        n_blend = min(self.blend_steps, len(self._tail), active.shape[0])
        for i in range(n_blend):
            alpha = 0.5 * (1.0 - np.cos(np.pi * (i + 1) / (n_blend + 1)))
            active[i] = (1.0 - alpha) * self._tail[i] + alpha * active[i]

        self._queue = [active[i] for i in range(active.shape[0])]
        self._tail = [trimmed[i].copy() for i in range(active.shape[0], trimmed.shape[0])]

    def pop_action(self) -> np.ndarray:
        if not self._queue:
            raise RuntimeError("Action queue is empty; call push_chunk first.")
        return self._queue.pop(0)
