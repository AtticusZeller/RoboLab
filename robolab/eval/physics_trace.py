# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import os
import secrets
from itertools import combinations, product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

LOG = logging.getLogger(__name__)
MAX_STEPS = 10_000
MAX_BYTES = 64 * 1024 * 1024


def _sensor_index(scene, cfg):
    objects = cfg.contact_object_list or []
    grippers = {k: v for k, v in (cfg.contact_gripper or {}).items() if isinstance(v, str)}
    pairs = [*product(grippers, objects), *combinations(objects, 2)]
    sensors = []
    names = []
    for first, second in pairs:
        name = f"{first}__{second}"
        if name not in scene.sensors and f"{second}__{first}" in scene.sensors:
            name = f"{second}__{first}"
        names.append(name)
        sensors.append(scene.sensors.get(name))
    return names, sensors, grippers


def _row_dtype(bodies, pairs, action_dim):
    return np.dtype(
        [
            ("step_idx", np.int64),
            ("action", np.float32, (action_dim,)),
            ("terminated", np.bool_),
            ("truncated", np.bool_),
            ("discontinuity", np.bool_),
            ("pos", np.float32, (bodies, 3)),
            ("quat", np.float32, (bodies, 4)),
            ("vel", np.float32, (bodies, 6)),
            ("eef_frame", np.float32, (7,)),
            ("gripper_pos", np.float32),
            ("force_max_abs", np.float32, (pairs,)),
            ("force_valid", np.bool_, (pairs,)),
        ]
    )


class PhysicsTrace:
    @classmethod
    def start(cls, *args, **kwargs):
        try:
            return cls(*args, **kwargs)
        except Exception:
            return None

    def __init__(self, env, cfg, task, seed, run_idx, adapter, *, max_steps=MAX_STEPS, max_bytes=MAX_BYTES):
        self.env = env
        scene = env.scene
        self.bodies = list(scene.rigid_objects.values())
        self.frames = scene.sensors["frames"]
        self.eef_idx = self.frames.data.target_frame_names.index("eef_frame")
        sensor_names, self.sensors, grippers = _sensor_index(scene, cfg)
        spec = adapter.action_spec()
        dtype = _row_dtype(len(self.bodies), len(self.sensors), spec["dim"])
        self.rows = np.empty(min(max_steps + 1, max_bytes // dtype.itemsize), dtype=dtype)
        self.count = self.dropped = 0
        self.header = dict(
            schema_version=1,
            task=task,
            seed=seed,
            run_idx=run_idx,
            robot=adapter.name,
            action_spec=spec,
            step_dt=float(env.step_dt),
            body_names=list(scene.rigid_objects),
            sensor_names=sensor_names,
            gripper_sensor_prims=grippers,
            coverage="DROID left_inner_finger only" if adapter.name == "droid" else "configured gripper prims only",
            sampling="post-control-step; step 0 is reset (NaN action); no substep history",
            position="env-local xyz (m)",
            quaternion="world wxyz",
            velocity="world xyz linear (m/s), xyz angular (rad/s)",
            eef_frame="env-local xyz (m), world wxyz",
            gripper_pos="measured closedness (0 open, 1 closed)",
            force_max_abs="max(abs(force_matrix_w)) (N); NaN when invalid",
        )

    def _forces(self, reference):
        import torch

        from robolab.core.utils.isaaclab_compat import as_torch

        groups = {}
        result = reference.new_full((len(self.sensors),), float("nan"))
        for index, sensor in enumerate(self.sensors):
            if sensor is None:
                continue
            try:
                value = sensor.data.force_matrix_w
                if value is None:
                    continue
                matrix = as_torch(value)
                if matrix.ndim != 4 or matrix.shape[-1] != 3 or not matrix.numel():
                    continue
                indices, values = groups.setdefault(matrix.shape, ([], []))
                indices.append(index)
                values.append(matrix[0])
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
                continue
        for indices, values in groups.values():
            maxima = torch.stack(values).abs().flatten(1).amax(dim=1)
            if len(indices) == len(self.sensors):
                return maxima
            result[indices] = maxima
        return result

    def _snapshot(self, row, obs):
        import torch

        from robolab.core.utils.isaaclab_compat import as_torch, quat_isaaclab_to_wxyz

        origin = as_torch(self.env.scene.env_origins)[0]
        frames = self.frames.data
        fields = [
            as_torch(frames.target_pos_w)[0, self.eef_idx] - origin,
            quat_isaaclab_to_wxyz(as_torch(frames.target_quat_w)[0, self.eef_idx]),
            as_torch(obs["proprio_obs"]["gripper_pos"])[0].reshape(1),
            as_torch(self.env.episode_length_buf)[:1],
        ]
        for body in self.bodies:
            data = body.data
            fields.extend(
                (
                    as_torch(data.root_pos_w)[0] - origin,
                    quat_isaaclab_to_wxyz(as_torch(data.root_quat_w)[0]),
                    as_torch(data.root_vel_w)[0],
                )
            )
        fields.append(self._forces(origin))
        values = torch.cat(fields).detach().cpu().numpy()
        row["eef_frame"] = values[:7]
        row["gripper_pos"] = values[7]
        row["discontinuity"] = row["step_idx"] > 0 and values[8] == 0
        stop = 9 + len(self.bodies) * 13
        bodies = values[9:stop].reshape(-1, 13)
        row["pos"], row["quat"], row["vel"] = bodies[:, :3], bodies[:, 3:7], bodies[:, 7:]
        forces = values[stop:]
        row["force_valid"] = np.isfinite(forces)
        row["force_max_abs"] = np.where(row["force_valid"], forces, np.nan)

    def sample(self, step_idx, obs, action=None, terminated=False, truncated=False):
        if step_idx >= len(self.rows) or self.count == len(self.rows):
            self.dropped += 1
            return
        try:
            row = self.rows[self.count]
            row["step_idx"] = step_idx
            row["action"] = np.nan if action is None else action
            row["terminated"] = terminated
            row["truncated"] = truncated
            self._snapshot(row, obs)
            self.count += 1
        except Exception:
            self.dropped += 1

    def seal(self, directory, output_dir):
        try:
            root = Path(directory).expanduser().resolve()
            output = Path(output_dir).resolve()
            if root.is_relative_to(output) or output.is_relative_to(root):
                raise ValueError("Overlapping output directories")
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            stat = root.stat()
            if stat.st_uid != os.geteuid() or stat.st_mode & 0o077:
                raise PermissionError("Expected owner-only directory")
            identifier = secrets.token_hex(16)
            header = dict(self.header, physics_trace_id=identifier, dropped=self.dropped)
            arrays = {key: self.rows[key][: self.count] for key in self.rows.dtype.names}
            with NamedTemporaryFile(dir=root) as file:
                np.savez(file, header=json.dumps(header), **arrays)
                file.flush()
                os.fsync(file.fileno())
                os.link(file.name, root / f"{identifier}.npz")
            return identifier
        except Exception:
            LOG.warning("Could not seal episode physics trace")
            return None
