# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DROID robot adapter for robolab.sim.v1."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from robolab.eval.adapters.base import resolve_camera_convention

DROID_ARM_JOINTS: tuple[str, ...] = tuple(f"panda_joint{i}" for i in range(1, 8))


class DroidRobotAdapter:
    name: str = "droid"
    arm_joints: Sequence[str] = DROID_ARM_JOINTS
    default_camera_preset: str = "WRIST_LEFT_RIGHT"
    control_hz: float = 15.0
    step_dt: float = 1 / 15

    def action_spec(self) -> dict[str, Any]:
        return {
            "mode": "joint_position",
            "dim": 8,
            "arm_dof": 7,
            "gripper_dim": 1,
            "gripper_threshold": 0.5,
            "joint_names": list(self.arm_joints),
        }

    def resolve_camera_preset(self, camera_preset: str) -> list[Any]:
        from robolab.registrations.droid import camera_presets

        if (
            not isinstance(camera_preset, str)
            or not camera_preset.isupper()
            or not isinstance(cameras := getattr(camera_presets, camera_preset, None), list)
        ):
            raise ValueError(f"Unknown DROID camera preset: {camera_preset!r}")
        return list(cameras)

    def register_envs(
        self,
        *,
        task_dirs: list[str],
        task: str,
        cameras: Sequence[Any],
        include_depth: bool = False,
    ) -> list[Any]:
        from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs

        registered = list(cameras)
        register_kwargs: dict[str, Any] = {}
        if include_depth:
            from robolab.variations.camera import with_depth

            registered = [with_depth(cam) for cam in registered]
            register_kwargs["lazy_sensor_update"] = False
        auto_register_droid_envs(task_dirs=task_dirs, task=task, cameras=registered, **register_kwargs)
        return registered

    def enable_robot_mounted_camera_depth(
        self,
        cfg: Any,
        cameras: Sequence[Any],
    ) -> None:
        from robolab.variations.camera import is_robot_mounted_camera_cfg, robot_mounted_camera_names

        robot_mounted_cameras = list(
            dict.fromkeys(
                name
                for cam in cameras
                if is_robot_mounted_camera_cfg(cam)
                for name in robot_mounted_camera_names(cam)
            )
        )
        if not robot_mounted_cameras:
            return

        from robolab.core.observations.observation_utils import generate_image_obs_from_cameras

        for cam_name in robot_mounted_cameras:
            sensor_cfg = getattr(cfg.scene, cam_name, None)
            if sensor_cfg is not None and "depth" not in sensor_cfg.data_types:
                sensor_cfg = copy.deepcopy(sensor_cfg)
                sensor_cfg.data_types = [*sensor_cfg.data_types, "depth"]
                setattr(cfg.scene, cam_name, sensor_cfg)
        cfg.observations.image_obs = generate_image_obs_from_cameras(list(cameras))()

    def camera_convention(self, cfg: Any, env: Any, camera: str) -> str:
        return resolve_camera_convention(cfg, env, camera)
