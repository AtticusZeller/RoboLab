# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    import torch

_SUPPORTED_CONVENTIONS = ("opengl", "ros")


def is_camera(sensor) -> bool:
    """Recognize public and backend-factory Isaac Lab camera sensors."""
    from isaaclab.sensors import Camera, CameraCfg

    return isinstance(sensor, Camera) or isinstance(getattr(sensor, "cfg", None), CameraCfg)


def get_cameras(scene):
    """Return all camera sensors registered in ``scene.sensors``."""
    return {name: sensor for name, sensor in scene.sensors.items() if is_camera(sensor)}


def _coerce_matrix4x4(raw_matrix: Any) -> np.ndarray:
    if isinstance(raw_matrix, np.ndarray):
        return raw_matrix.astype(np.float64, copy=False)
    try:
        arr = np.asarray(raw_matrix, dtype=np.float64)
        if arr.shape == (4, 4):
            return arr
    except (TypeError, ValueError):
        pass
    if hasattr(raw_matrix, "GetRow"):
        return np.array(
            [[float(raw_matrix.GetRow(r)[c]) for c in range(4)] for r in range(4)],
            dtype=np.float64,
        )
    return np.array(
        [[float(raw_matrix[r][c]) for c in range(4)] for r in range(4)],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 column-vector rotation matrix to a unit ``(w, x, y, z)`` quaternion."""
    r = np.asarray(rot, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got shape {r.shape}")

    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    quat = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("Failed to compute unit quaternion from rotation matrix")
    quat /= norm
    if quat[0] < 0.0:
        quat = -quat
    return quat


def fabric_matrix_to_camera_pose(
    matrix: Any,
    convention: Literal["opengl", "ros"] = "opengl",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract world position and ``(w, x, y, z)`` orientation from a row-vector 4x4 USD/Fabric matrix."""
    if convention not in _SUPPORTED_CONVENTIONS:
        raise ValueError(f"Unsupported camera pose convention: {convention!r}")

    mat = _coerce_matrix4x4(matrix)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"Expected finite (4, 4) transform matrix, got shape {mat.shape}")

    pos = mat[3, :3].copy()
    linear = mat[:3, :3].T
    u, singular_values, vt = np.linalg.svd(linear)
    if float(singular_values[-1]) <= 1e-9:
        raise ValueError("Transform matrix rotation block is singular")
    rot = u @ vt
    if float(np.linalg.det(rot)) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    if convention == "ros":
        rot = rot.copy()
        rot[:, 1] *= -1.0
        rot[:, 2] *= -1.0
    return pos, rotmat_to_quat_wxyz(rot)


def _normalize_env_ids(env_ids: Any, num_envs: int) -> list[int]:
    if isinstance(env_ids, slice):
        return list(range(*env_ids.indices(num_envs)))
    if hasattr(env_ids, "detach") and hasattr(env_ids, "cpu"):
        import torch

        if env_ids.dtype == torch.bool:
            return [int(i) for i in torch.nonzero(env_ids, as_tuple=False).flatten().detach().cpu().tolist()]
        values = env_ids.detach().cpu().tolist()
        return [int(values)] if isinstance(values, int) else [int(i) for i in values]
    if isinstance(env_ids, np.ndarray):
        if env_ids.dtype == np.bool_:
            return [int(i) for i in np.flatnonzero(env_ids).tolist()]
        values = env_ids.tolist()
        return [int(values)] if isinstance(values, int) else [int(i) for i in values]
    return [int(i) for i in env_ids]


def _is_fabric_enabled(env: Any) -> bool:
    if env is None:
        return True
    for sim_cfg in (
        getattr(getattr(env, "sim", None), "cfg", None),
        getattr(getattr(env, "cfg", None), "sim", None),
    ):
        use_fabric = getattr(sim_cfg, "use_fabric", None)
        if isinstance(use_fabric, bool):
            return use_fabric
    return True


def _sensor_prim_paths(sensor: Any) -> list[str]:
    view_paths = getattr(getattr(sensor, "_view", None), "prim_paths", None)
    if view_paths:
        return [str(p) for p in view_paths]
    sensor_prims = getattr(sensor, "_sensor_prims", None)
    if sensor_prims:
        paths = [str(prim.GetPath()) for prim in sensor_prims if hasattr(prim, "GetPath")]
        if paths:
            return paths
    return []


def _query_fabric_world_matrices(prim_paths: Sequence[str]) -> list[np.ndarray] | None:
    try:
        import omni.usd
        import usdrt
    except ImportError:
        return None

    try:
        context = omni.usd.get_context()
        if context is None:
            return None
        stage_id = context.get_stage_id()
        if not stage_id:
            return None
        rt_stage = usdrt.Usd.Stage.Attach(stage_id)
        if rt_stage is None:
            return None

        hierarchy = None
        hierarchy_cls = getattr(getattr(usdrt, "hierarchy", None), "IFabricHierarchy", None)
        if hierarchy_cls is not None:
            hierarchy = hierarchy_cls().get_fabric_hierarchy(rt_stage.GetFabricId(), stage_id)

        matrices: list[np.ndarray] = []
        for prim_path in prim_paths:
            rt_prim = rt_stage.GetPrimAtPath(prim_path)
            if rt_prim is None or not rt_prim.IsValid():
                return None
            raw_mat = None
            if hierarchy is not None:
                raw_mat = hierarchy.get_world_xform(usdrt.Sdf.Path(prim_path))
            if raw_mat is None:
                attr = rt_prim.GetAttribute("omni:fabric:worldMatrix")
                if attr is not None and attr.IsValid():
                    raw_mat = attr.Get()
            if raw_mat is None:
                return None
            mat = _coerce_matrix4x4(raw_mat)
            if mat.shape != (4, 4) or not np.isfinite(mat).all():
                return None
            matrices.append(mat)
        return matrices
    except Exception:
        return None


def get_camera_world_pose(
    sensor: Any,
    *,
    env: Any = None,
    convention: Literal["opengl", "ros"] = "opengl",
    env_ids: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return live world ``(pos_w, quat_wxyz)`` for a camera sensor.

    Reads the live Fabric world transform when ``update_latest_camera_pose=True`` and
    Fabric is active, falling back to ``sensor.data`` otherwise.
    """
    if convention not in _SUPPORTED_CONVENTIONS:
        raise ValueError(f"Unsupported camera pose convention: {convention!r}")

    import torch

    from robolab.core.utils.isaaclab_compat import as_torch, quat_isaaclab_to_wxyz

    pos_data = as_torch(sensor.data.pos_w)

    def _from_sensor_data() -> tuple[torch.Tensor, torch.Tensor]:
        quat_attr = "quat_w_opengl" if convention == "opengl" else "quat_w_ros"
        quat_data = quat_isaaclab_to_wxyz(as_torch(getattr(sensor.data, quat_attr)))
        if env_ids is not None:
            return pos_data[env_ids], quat_data[env_ids]
        return pos_data, quat_data

    cfg = getattr(sensor, "cfg", None)
    if not bool(getattr(cfg, "update_latest_camera_pose", False)) or not _is_fabric_enabled(env):
        return _from_sensor_data()

    prim_paths = _sensor_prim_paths(sensor)
    num_envs = int(pos_data.shape[0])
    if len(prim_paths) != num_envs:
        return _from_sensor_data()

    if env_ids is not None:
        indices = _normalize_env_ids(env_ids, num_envs)
        if not indices:
            empty_pos = torch.empty((0, 3), device=pos_data.device, dtype=pos_data.dtype)
            empty_quat = torch.empty((0, 4), device=pos_data.device, dtype=pos_data.dtype)
            return empty_pos, empty_quat
        selected_paths = [prim_paths[i] for i in indices]
    else:
        selected_paths = prim_paths

    matrices = _query_fabric_world_matrices(selected_paths)
    if matrices is None:
        return _from_sensor_data()

    try:
        poses = [fabric_matrix_to_camera_pose(mat, convention=convention) for mat in matrices]
    except (TypeError, ValueError):
        return _from_sensor_data()

    positions = np.stack([p for p, _ in poses], axis=0)
    quats = np.stack([q for _, q in poses], axis=0)
    return (
        torch.as_tensor(positions, device=pos_data.device, dtype=pos_data.dtype),
        torch.as_tensor(quats, device=pos_data.device, dtype=pos_data.dtype),
    )
