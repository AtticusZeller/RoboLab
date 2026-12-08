# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot adapter registry for robolab.sim.v1."""

from __future__ import annotations

from robolab.eval.adapters.base import (
    CAMERA_CONVENTIONS,
    RobotAdapter,
    resolve_camera_convention,
    resolve_camera_sensor_cfg,
)
from robolab.eval.adapters.droid import DROID_ARM_JOINTS, DroidRobotAdapter

_ADAPTERS: dict[str, RobotAdapter] = {}


def register_robot_adapter(adapter: RobotAdapter, *, replace: bool = False) -> None:
    if not isinstance(adapter.name, str) or not adapter.name:
        raise ValueError("RobotAdapter.name must be a non-empty string")
    if not replace and adapter.name in _ADAPTERS:
        raise ValueError(f"Robot adapter already registered: {adapter.name!r}")
    _ADAPTERS[adapter.name] = adapter


def unregister_robot_adapter(robot: str) -> None:
    _ADAPTERS.pop(robot, None)


def get_robot_adapter(robot: str) -> RobotAdapter:
    if not isinstance(robot, str) or robot not in _ADAPTERS:
        known = ", ".join(sorted(_ADAPTERS))
        raise ValueError(f"Unknown robot adapter: {robot!r} (registered: {known})")
    return _ADAPTERS[robot]


def registered_robots() -> tuple[str, ...]:
    return tuple(sorted(_ADAPTERS))


register_robot_adapter(DroidRobotAdapter())

__all__ = [
    "CAMERA_CONVENTIONS",
    "DROID_ARM_JOINTS",
    "DroidRobotAdapter",
    "RobotAdapter",
    "get_robot_adapter",
    "register_robot_adapter",
    "registered_robots",
    "resolve_camera_convention",
    "resolve_camera_sensor_cfg",
    "unregister_robot_adapter",
]
