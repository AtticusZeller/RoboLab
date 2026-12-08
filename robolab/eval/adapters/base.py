# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot adapter protocol and camera-convention helpers for robolab.sim.v1."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

CAMERA_CONVENTIONS: frozenset[str] = frozenset({"opengl", "ros", "world"})


def resolve_camera_sensor_cfg(cfg: Any, env: Any, camera: str) -> Any:
    scene_cfg = getattr(cfg, "scene", None)
    sensor_cfg = getattr(scene_cfg, camera, None) if scene_cfg is not None else None
    if sensor_cfg is not None:
        return sensor_cfg
    scene = getattr(env, "scene", None)
    sensors = getattr(scene, "sensors", None)
    if isinstance(sensors, dict) and camera in sensors:
        return getattr(sensors[camera], "cfg", None)
    return None


def resolve_camera_convention(cfg: Any, env: Any, camera: str, *, default: str = "opengl") -> str:
    sensor_cfg = resolve_camera_sensor_cfg(cfg, env, camera)
    offset = getattr(sensor_cfg, "offset", None) if sensor_cfg is not None else None
    convention = getattr(offset, "convention", None) if offset is not None else None
    if convention is None:
        convention = default
    if not isinstance(convention, str) or convention not in CAMERA_CONVENTIONS:
        raise ValueError(f"Unsupported camera offset convention for {camera}: {convention!r}")
    return convention


@runtime_checkable
class RobotAdapter(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def arm_joints(self) -> Sequence[str]: ...

    @property
    def default_camera_preset(self) -> str: ...

    @property
    def control_hz(self) -> float: ...

    @property
    def step_dt(self) -> float: ...

    def action_spec(self) -> dict[str, Any]: ...

    def resolve_camera_preset(self, camera_preset: str) -> list[Any]: ...

    def register_envs(
        self,
        *,
        task_dirs: list[str],
        task: str,
        cameras: Sequence[Any],
        include_depth: bool = False,
    ) -> list[Any]: ...

    def enable_robot_mounted_camera_depth(
        self,
        cfg: Any,
        cameras: Sequence[Any],
    ) -> None: ...

    def camera_convention(self, cfg: Any, env: Any, camera: str) -> str: ...
