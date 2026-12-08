# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-controller robolab.sim.v1 service. Only the main loop owns the simulator."""

import copy
import inspect
import logging
import re
import threading
from concurrent.futures import Future
from pathlib import Path
from queue import Empty, Queue

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from robolab.eval.websocket_transport import MsgPackNumpy

LOG = logging.getLogger(__name__)
OPS = {
    "ping",
    "load_task",
    "get_env_meta",
    "reset",
    "step_trajectory",
    "get_state",
    "finalize_episode",
    "close_task",
    "get_scene_meshes",
}
PRIVILEGED_OPS = {"get_scene_meshes"}
PRIVILEGED_FLAGS = {"include_privileged", "include_geometry", "include_subtask"}
BOOL_FLAGS = PRIVILEGED_FLAGS | {
    "include_images",
    "include_depth",
    "include_camera_info",
    "record",
    "save_per_camera_videos",
    "save_viewport_video",
    "stop_on_terminate",
}
CAMERA_AUX_SUFFIXES = ("_depth", "_pos", "_quat", "_K")
CAMERA_CONVENTIONS = frozenset({"opengl", "ros", "world"})
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
INIT_POSE_EVENT_NAME = "randomize_init_pose"
DEFAULT_MAX_FACES = 4000
BOX_FACES = np.array(
    [
        [0, 2, 3],
        [0, 3, 1],
        [4, 5, 7],
        [4, 7, 6],
        [0, 1, 5],
        [0, 5, 4],
        [2, 6, 7],
        [2, 7, 3],
        [0, 4, 6],
        [0, 6, 2],
        [1, 3, 7],
        [1, 7, 5],
    ],
    dtype=np.int32,
)


class RequestError(Exception):
    def __init__(self, message, code="INVALID_REQUEST"):
        super().__init__(message)
        self.code = code


def error(request_id, code, message):
    return {"id": request_id, "ok": False, "error": {"code": code, "message": message, "details": {}}}


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _rgb_cameras(terms):
    return [name for name in terms if not name.endswith(CAMERA_AUX_SUFFIXES)]


def _run_index(index):
    if type(index) is not int or index < 0:
        raise RequestError("run_idx must be a nonnegative integer")
    return index


def _seed(value):
    if type(value) is not int or value < 0:
        raise RequestError("seed must be a nonnegative integer")
    return value


def _triangulate_faces(face_vertex_counts, face_vertex_indices, num_vertices):
    counts = np.asarray(face_vertex_counts, dtype=np.int64).ravel()
    indices = np.asarray(face_vertex_indices, dtype=np.int64).ravel()
    if counts.size == 0 or indices.size == 0 or num_vertices <= 0:
        return np.empty((0, 3), dtype=np.int32)
    if int(counts.sum()) > indices.size:
        raise ValueError("face_vertex_indices shorter than sum(face_vertex_counts)")
    if np.all(counts == 3):
        tris = indices[: counts.size * 3].reshape(-1, 3)
    elif np.all(counts == 4):
        quads = indices[: counts.size * 4].reshape(-1, 4)
        tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=0)
    else:
        offsets = np.cumsum(counts) - counts
        chunks = []
        for count in np.unique(counts):
            if count < 3:
                continue
            starts = offsets[counts == count]
            poly = indices[starts[:, None] + np.arange(int(count))[None, :]]
            for k in range(1, int(count) - 1):
                chunks.append(poly[:, [0, k, k + 1]])
        tris = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 3), dtype=np.int64)
    if tris.size == 0:
        return np.empty((0, 3), dtype=np.int32)
    valid = (
        (tris >= 0).all(axis=1)
        & (tris < num_vertices).all(axis=1)
        & (tris[:, 0] != tris[:, 1])
        & (tris[:, 1] != tris[:, 2])
        & (tris[:, 2] != tris[:, 0])
    )
    return np.ascontiguousarray(tris[valid], dtype=np.int32)


def _compact_mesh(vertices, faces):
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(verts) == 0 or len(tris) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    finite_verts = np.isfinite(verts).all(axis=1)
    valid = (
        (tris >= 0).all(axis=1)
        & (tris < len(verts)).all(axis=1)
        & (tris[:, 0] != tris[:, 1])
        & (tris[:, 1] != tris[:, 2])
        & (tris[:, 2] != tris[:, 0])
    )
    tris = tris[valid]
    if len(tris) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    tris = tris[finite_verts[tris].all(axis=1)]
    if len(tris) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    used, inverse = np.unique(tris.ravel(), return_inverse=True)
    return (
        np.ascontiguousarray(verts[used], dtype=np.float32),
        np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int32),
    )


def _cluster_mesh(vertices, faces, grid_res):
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    extent = np.maximum(vmax - vmin, 1e-9)
    normed = (vertices - vmin) / extent
    cell = np.clip(np.floor(normed * grid_res).astype(np.int64), 0, grid_res - 1)
    keys = (cell[:, 0] * grid_res + cell[:, 1]) * grid_res + cell[:, 2]
    _, inverse = np.unique(keys, return_inverse=True)
    mapped = inverse[faces]
    valid = (mapped[:, 0] != mapped[:, 1]) & (mapped[:, 1] != mapped[:, 2]) & (mapped[:, 2] != mapped[:, 0])
    mapped = mapped[valid]
    if len(mapped) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    sorted_tri = np.sort(mapped, axis=1)
    _, first_idx = np.unique(sorted_tri, axis=0, return_index=True)
    kept_faces = mapped[np.sort(first_idx)]

    num_clusters = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=num_clusters).astype(np.float64)
    rep = np.empty((num_clusters, 3), dtype=np.float64)
    for axis in range(3):
        rep[:, axis] = np.bincount(inverse, weights=vertices[:, axis], minlength=num_clusters) / counts
        min_clusters = np.unique(inverse[vertices[:, axis] <= vmin[axis] + 1e-7])
        max_clusters = np.unique(inverse[vertices[:, axis] >= vmax[axis] - 1e-7])
        rep[min_clusters, axis] = vmin[axis]
        rep[max_clusters, axis] = vmax[axis]
    return _compact_mesh(rep, kept_faces)


def _select_face_subset(vertices, faces, max_faces):
    extremal_verts = set()
    for axis in range(3):
        extremal_verts.add(int(np.argmin(vertices[:, axis])))
        extremal_verts.add(int(np.argmax(vertices[:, axis])))
    pinned = []
    pinned_set = set()
    for v_idx in sorted(extremal_verts):
        hits = np.flatnonzero((faces == v_idx).any(axis=1))
        if len(hits):
            f_idx = int(hits[0])
            if f_idx not in pinned_set:
                pinned.append(f_idx)
                pinned_set.add(f_idx)
                if len(pinned) >= max_faces:
                    break
    if len(pinned) < max_faces:
        remaining = np.array([i for i in range(len(faces)) if i not in pinned_set], dtype=np.int64)
        need = min(max_faces - len(pinned), len(remaining))
        if need > 0:
            picks = np.linspace(0, len(remaining) - 1, need, dtype=np.int64)
            selected = np.concatenate([np.array(pinned, dtype=np.int64), remaining[picks]])
        else:
            selected = np.array(pinned, dtype=np.int64)
    else:
        selected = np.array(pinned[:max_faces], dtype=np.int64)
    selected.sort()
    return _compact_mesh(vertices, faces[selected])


def _decimate_mesh(vertices, faces, max_faces):
    verts, tris = _compact_mesh(vertices, faces)
    if len(tris) <= max_faces:
        return verts, tris
    verts64 = verts.astype(np.float64)
    tris64 = tris.astype(np.int64)
    hi = min(512, max(8, int(np.ceil(np.sqrt(len(tris64)))) * 2))
    lo = 2
    best = None
    fallback_candidate = (verts64, tris64)
    while lo <= hi:
        mid = (lo + hi) // 2
        c_verts, c_faces = _cluster_mesh(verts64, tris64, mid)
        count = len(c_faces)
        if 0 < count <= max_faces:
            best = (c_verts, c_faces)
            lo = mid + 1
        elif count == 0:
            lo = mid + 1
        else:
            if count < len(fallback_candidate[1]):
                fallback_candidate = (c_verts.astype(np.float64), c_faces.astype(np.int64))
            hi = mid - 1
    if best is not None:
        return best
    return _select_face_subset(fallback_candidate[0], fallback_candidate[1], max_faces)


def _extract_com_local(body):
    data = getattr(body, "data", None)
    com = getattr(data, "body_com_pos_b", None) if data is not None else None
    if com is None:
        return None
    arr = np.asarray(_array(com[0]), dtype=np.float32)
    if arr.ndim == 2 and arr.shape == (1, 3):
        arr = arr[0]
    if arr.shape != (3,) or not np.isfinite(arr).all():
        return None
    return np.ascontiguousarray(arr, dtype=np.float32)


class SimService:
    def __init__(self, device="cuda:0", privileged=False):
        self.device = device
        self.privileged = privileged
        self.task = self.env = self.raw_obs = self.cfg = self.gt = None
        self.seed = 0
        self.init_pose_noise = 0.0
        self.init_pose_yaw_deg = None
        self.include_depth = False
        self._mesh_cache = {}
        self.writers = {}

    def handshake(self):
        return dict(
            protocol_version="robolab.sim.v1",
            server="robolab-sim-service",
            privileged=self.privileged,
            robot="droid",
            action_space="joint_position",
            action_dim=8,
            control_hz=15.0,
            step_dt=1 / 15,
            loaded_task=self.task,
        )

    def request(self, request):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Simulator requests must execute on the main thread")
        request_id = ""
        try:
            if not isinstance(request, dict) or not isinstance(request.get("id"), str):
                raise RequestError("Expected an envelope with a string id")
            request_id = request["id"]
            op, params = request.get("op"), request.get("params")
            if not isinstance(params, dict) or not isinstance(op, str):
                raise RequestError("Expected a string op and map params")
            if not self.privileged and (op in PRIVILEGED_OPS or any(params.get(k) is True for k in PRIVILEGED_FLAGS)):
                raise RequestError(
                    "Start the service with --privileged to request privileged data", "PRIVILEGED_DISABLED"
                )
            if op not in OPS:
                raise RequestError(f"Unknown operation: {op}", "UNKNOWN_OP")
            if any(type(params[k]) is not bool for k in BOOL_FLAGS.intersection(params)):
                raise RequestError("Flags must be booleans")
            method = getattr(self, op)
            try:
                inspect.signature(method).bind(**params)
            except TypeError as exc:
                raise RequestError(str(exc)) from exc
            if self.env is None and op not in {"ping", "load_task", "close_task"}:
                raise RequestError("Load a task first", "NO_TASK_LOADED")
            if self.raw_obs is None and op in {"step_trajectory", "get_state", "finalize_episode"}:
                raise RequestError("Reset an episode first", "NO_ACTIVE_EPISODE")
            return {"id": request_id, "ok": True, "data": method(**params)}
        except RequestError as exc:
            return error(request_id, exc.code, str(exc))
        except Exception:
            LOG.exception("Simulator request failed")
            return error(request_id, "INTERNAL_ERROR", "Simulator request failed; inspect the server log")

    def ping(self):
        return dict(
            status="ok", loaded_task=self.task, privileged=self.privileged, episode_active=self.raw_obs is not None
        )

    def load_task(
        self,
        task,
        camera_preset="WRIST_LEFT_RIGHT",
        output_dir=None,
        task_dirs=None,
        init_pose_noise=0.0,
        record=True,
        save_per_camera_videos=True,
        save_viewport_video=False,
        seed=0,
        init_pose_yaw_deg=None,
        init_pose_objects=None,
        init_pose_workspace=None,
        include_depth=False,
    ):
        from isaaclab.managers import DatasetExportMode, RecorderTermCfg

        from robolab import constants
        from robolab.core.environments.config import parse_env_cfg
        from robolab.core.environments.runtime import create_env
        from robolab.core.events.reset_pose import make_init_pose_event
        from robolab.core.task.instruction import primary_instruction
        from robolab.registrations.droid import camera_presets
        from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs

        if not isinstance(task, str) or not task.isidentifier():
            raise RequestError("task must be a registered task class name")
        if (
            not isinstance(camera_preset, str)
            or not camera_preset.isupper()
            or not isinstance(cameras := getattr(camera_presets, camera_preset, None), list)
        ):
            raise RequestError("Unknown DROID camera preset")
        if task_dirs is None:
            task_dirs = constants.DEFAULT_TASK_SUBFOLDERS
        if not isinstance(task_dirs, list) or not all(
            isinstance(d, str) and d and not Path(d).is_absolute() and ".." not in Path(d).parts for d in task_dirs
        ):
            raise RequestError("task_dirs must list task subdirectories")
        if output_dir is not None and not isinstance(output_dir, str):
            raise RequestError("output_dir must be a path string")
        seed = _seed(seed)
        if type(init_pose_noise) not in (int, float) or not np.isfinite(init_pose_noise) or init_pose_noise < 0:
            raise RequestError("init_pose_noise must be finite and nonnegative")
        if init_pose_yaw_deg is not None and (
            type(init_pose_yaw_deg) not in (int, float)
            or not np.isfinite(init_pose_yaw_deg)
            or not 0.0 <= init_pose_yaw_deg <= 180.0
        ):
            raise RequestError("init_pose_yaw_deg must be finite and in [0, 180]")
        if init_pose_objects is not None and (
            not isinstance(init_pose_objects, list)
            or not all(isinstance(name, str) and name for name in init_pose_objects)
        ):
            raise RequestError("init_pose_objects must be a list of object names")
        if init_pose_workspace is not None:
            if (
                not isinstance(init_pose_workspace, (list, tuple))
                or len(init_pose_workspace) != 4
                or not all(type(v) in (int, float) and np.isfinite(v) for v in init_pose_workspace)
                or not (
                    init_pose_workspace[0] < init_pose_workspace[1]
                    and init_pose_workspace[2] < init_pose_workspace[3]
                )
            ):
                raise RequestError("init_pose_workspace must be [x_min, x_max, y_min, y_max] with min < max")
        self.close_task()
        self.root = Path(output_dir or Path(constants.DEFAULT_OUTPUT_DIR) / constants.get_timestamp()).resolve()
        self.directory = self.root / task
        constants.set_output_dir(str(self.directory))
        constants.ENABLE_SUBTASK_PROGRESS_CHECKING = self.privileged
        register_kwargs = {}
        depth_cameras = None
        robot_mounted_cameras = []
        if include_depth:
            from robolab.variations.camera import (
                is_robot_mounted_camera_cfg,
                robot_mounted_camera_names,
                with_depth,
            )

            depth_cameras = [with_depth(cam) for cam in cameras]
            robot_mounted_cameras = list(
                dict.fromkeys(
                    name
                    for cam in cameras
                    if is_robot_mounted_camera_cfg(cam)
                    for name in robot_mounted_camera_names(cam)
                )
            )
            cameras = depth_cameras
            register_kwargs["lazy_sensor_update"] = False
        auto_register_droid_envs(task_dirs=task_dirs, task=task, cameras=cameras, **register_kwargs)
        cfg = parse_env_cfg(task, device=self.device, seed=seed, num_envs=1)
        if include_depth and robot_mounted_cameras:
            from robolab.core.observations.observation_utils import generate_image_obs_from_cameras

            for cam_name in robot_mounted_cameras:
                sensor_cfg = getattr(cfg.scene, cam_name, None)
                if sensor_cfg is not None and "depth" not in sensor_cfg.data_types:
                    sensor_cfg = copy.deepcopy(sensor_cfg)
                    sensor_cfg.data_types = [*sensor_cfg.data_types, "depth"]
                    setattr(cfg.scene, cam_name, sensor_cfg)
            cfg.observations.image_obs = generate_image_obs_from_cameras(depth_cameras)()
        if not self.privileged:
            cfg.recorders.record_bbox = None
            cfg.recorders.record_subtask_completion = None
        if not record:
            cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_NONE
            for name, term in vars(cfg.recorders).items():
                if isinstance(term, RecorderTermCfg) and name != "record_subtask_completion":
                    setattr(cfg.recorders, name, None)
        events = (
            make_init_pose_event(
                noise_m=float(init_pose_noise),
                yaw_range_deg=float(init_pose_yaw_deg) if init_pose_yaw_deg is not None else None,
                objects=list(init_pose_objects) if init_pose_objects is not None else None,
                workspace=tuple(float(v) for v in init_pose_workspace) if init_pose_workspace is not None else None,
            )
            if init_pose_noise > 0
            else None
        )
        self.env, self.cfg = create_env(
            cfg,
            seed=seed,
            policy="sim_service",
            instruction_type="default",
            events=events,
        )
        self.task = task
        self.seed = seed
        self.init_pose_noise = float(init_pose_noise)
        self.init_pose_yaw_deg = float(init_pose_yaw_deg) if init_pose_yaw_deg is not None else None
        self.record = record
        self.per_camera = save_per_camera_videos
        self.viewport = save_viewport_video
        self.include_depth = include_depth
        self.cameras = _rgb_cameras(self.env.observation_manager.active_terms["image_obs"])
        _, self.instruction = primary_instruction(self.cfg.instruction)
        return self.get_env_meta()

    def get_env_meta(self):
        meta = dict(
            self.handshake(),
            instruction=self.instruction,
            cameras=self.cameras,
            output_dir=str(self.root),
            max_episode_steps=int(self.env.max_episode_length),
            step_dt=float(self.env.step_dt),
            seed=self.seed,
            init_pose_noise=self.init_pose_noise,
            init_pose_yaw_deg=self.init_pose_yaw_deg,
            include_depth=self.include_depth,
            action_spec=dict(
                mode="joint_position", dim=8, arm_dof=7, gripper_dim=1, gripper_threshold=0.5, joint_names=ARM_JOINTS
            ),
        )
        if self.privileged:
            meta["scene_usd_path"] = str(self.cfg.scene.scene.spawn.usd_path)
        return meta

    def _init_pose_noise_scale(self):
        if not self.init_pose_noise:
            return None
        event_manager = getattr(self.env, "event_manager", None)
        if event_manager is None or not hasattr(event_manager, "get_term_cfg"):
            return None
        try:
            term_cfg = event_manager.get_term_cfg(INIT_POSE_EVENT_NAME)
        except (KeyError, ValueError):
            return None
        term = getattr(term_cfg, "func", None)
        scales = getattr(term, "last_noise_scales", None)
        if isinstance(scales, dict) and 0 in scales:
            return float(scales[0])
        return None

    def reset(
        self,
        run_idx=0,
        seed=None,
        include_images=True,
        include_privileged=False,
        include_depth=False,
        include_camera_info=False,
    ):
        if self.raw_obs is not None:
            raise RequestError("Finalize or close the active episode first")
        self._require_depth(include_depth, include_camera_info)
        run_idx = _run_index(run_idx)
        if seed is not None:
            seed = _seed(seed)
            self.seed = seed
            if getattr(self.env, "cfg", None) is not None:
                self.env.cfg.seed = seed
            if self.cfg is not None:
                self.cfg.seed = seed
        elif getattr(self.env, "cfg", None) is not None and type(getattr(self.env.cfg, "seed", None)) is int:
            self.seed = self.env.cfg.seed
        self.env.run_index = self.run_idx = run_idx
        self.env.reset_eval_state()
        self.env.reset(seed=seed)
        recorder = self.env.recorder_manager
        if recorder.active_terms:
            recorder.clear()
        self.raw_obs, _ = self.env.reset()
        if self.record:
            recorder.set_hdf5_file(f"run_{run_idx}.hdf5")
            recorder.set_episode_index(0)
        self.steps = 0
        self.success = self.terminated = self.truncated = False
        self.gt = None
        self.video_paths = {}
        slug = re.sub(r"[^\w\s]", "", self.instruction).replace(" ", "_")
        prefix = self.directory / f"{slug}_{run_idx}_env0"
        for cam in self.cameras if self.per_camera else ():
            self.video_paths[cam] = f"{prefix}__{cam}.mp4"
        if self.viewport:
            self.video_paths["viewport"] = f"{prefix}_viewport.mp4"
        for name, path in self.video_paths.items():
            self.writers[name] = self._video_writer(path)
        return dict(
            self.get_state(
                include_images=include_images,
                include_privileged=include_privileged,
                include_depth=include_depth,
                include_camera_info=include_camera_info,
            ),
            seed=self.seed,
            init_pose_noise_scale=self._init_pose_noise_scale(),
        )

    @staticmethod
    def _video_writer(path):
        from robolab.core.utils.video_utils import VideoWriter

        return VideoWriter(path, 15)

    def _require_depth(self, include_depth, include_camera_info):
        if (include_depth or include_camera_info) and not self.include_depth:
            raise RequestError(
                "Load the task with include_depth=True to request depth or camera info", "DEPTH_NOT_ENABLED"
            )

    def _image(self, camera):
        return _array(self.raw_obs["image_obs"][camera][0])[..., :3]

    def _depth(self, camera):
        depth = np.asarray(_array(self.raw_obs["image_obs"][f"{camera}_depth"][0]), dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        return np.ascontiguousarray(depth, dtype=np.float32)

    def _camera_sensor_cfg(self, camera):
        scene_cfg = getattr(self.cfg, "scene", None)
        sensor_cfg = getattr(scene_cfg, camera, None) if scene_cfg is not None else None
        if sensor_cfg is not None:
            return sensor_cfg
        scene = getattr(self.env, "scene", None)
        sensors = getattr(scene, "sensors", None)
        if isinstance(sensors, dict) and camera in sensors:
            return getattr(sensors[camera], "cfg", None)
        return None

    def _camera_convention(self, camera):
        sensor_cfg = self._camera_sensor_cfg(camera)
        offset = getattr(sensor_cfg, "offset", None) if sensor_cfg is not None else None
        convention = getattr(offset, "convention", None) if offset is not None else None
        if convention is None:
            return "opengl"
        if not isinstance(convention, str) or convention not in CAMERA_CONVENTIONS:
            raise ValueError(f"Unsupported camera offset convention for {camera}: {convention!r}")
        return convention

    def _camera_info(self, camera):
        image_obs = self.raw_obs["image_obs"]
        height, width = image_obs[camera][0].shape[:2]
        return dict(
            K=np.ascontiguousarray(_array(image_obs[f"{camera}_K"][0]), dtype=np.float32),
            pos=np.ascontiguousarray(_array(image_obs[f"{camera}_pos"][0]), dtype=np.float32),
            quat_wxyz=np.ascontiguousarray(_array(image_obs[f"{camera}_quat"][0]), dtype=np.float32),
            frame="env-local",
            convention=self._camera_convention(camera),
            height=int(height),
            width=int(width),
        )

    def _write_frames(self):
        for camera, writer in self.writers.items():
            if camera == "viewport":
                from robolab.core.observations.observation_utils import unpack_viewport_cams

                frame = unpack_viewport_cams(self.raw_obs)["combined_image"]
            else:
                frame = self._image(camera)
            writer.write(frame)

    def _advance(self, action):
        import torch

        obs, _, term, trunc, _ = self.env.step(torch.as_tensor(action[None], device=self.env.device))
        return obs, bool(term[0]), bool(trunc[0])

    def step_trajectory(
        self,
        actions,
        stop_on_terminate=True,
        include_images=False,
        include_privileged=False,
        include_depth=False,
        include_camera_info=False,
    ):
        self._require_depth(include_depth, include_camera_info)
        if not (
            isinstance(actions, np.ndarray)
            and actions.dtype == np.float32
            and actions.ndim == 2
            and actions.shape[1] == 8
            and len(actions)
            and np.isfinite(actions).all()
        ):
            raise RequestError("actions must be a finite float32 array of shape (H, 8), H > 0", "INVALID_ACTION_SHAPE")
        start = self.steps
        for action in actions:
            if self.env.all_terminated or (stop_on_terminate and (self.terminated or self.truncated)):
                break
            self.raw_obs, term, trunc = self._advance(action)
            self.steps += 1
            self._write_frames()
            self.terminated |= term
            self.truncated |= trunc
            self.success |= bool(self.env.termination_manager.terminated[0])
        return dict(
            self.get_state(
                include_images=include_images,
                include_privileged=include_privileged,
                include_depth=include_depth,
                include_camera_info=include_camera_info,
            ),
            steps_executed=self.steps - start,
            total_steps=self.steps,
            termination_reason="success"
            if self.success
            else "truncated"
            if self.truncated
            else "terminated"
            if self.terminated
            else None,
        )

    def get_state(
        self,
        include_images=True,
        include_privileged=False,
        include_geometry=False,
        include_subtask=False,
        include_depth=False,
        include_camera_info=False,
    ):
        self._require_depth(include_depth, include_camera_info)
        obs = {"proprio": {key: _array(value[0]) for key, value in self.raw_obs["proprio_obs"].items()}}
        if include_images:
            obs["images"] = {camera: self._image(camera) for camera in self.cameras}
        if include_depth:
            obs["depths"] = {camera: self._depth(camera) for camera in self.cameras}
        if include_camera_info:
            obs["camera_info"] = {camera: self._camera_info(camera) for camera in self.cameras}
        data = dict(
            obs=obs, step_idx=self.steps, terminated=self.terminated, truncated=self.truncated, success=self.success
        )
        if include_privileged or include_geometry or include_subtask:
            data["privileged"] = self._privileged(include_privileged, include_geometry, include_subtask)
        return data

    def _privileged(self, state, geometry, subtask):
        from robolab.core.world.world_state import get_world
        from robolab.eval.gt_state import GroundTruthStateExporter

        if self.gt is None:
            self.gt = GroundTruthStateExporter(self.env, self.cfg)
        result = {}
        if state or geometry:
            world = get_world(self.env)
            names = [n for n in self.cfg.contact_object_list if n != "robot" and n in world.entities]
        if state:
            objects = self.gt._export_objects(0)
            for name in names:
                if name not in objects:
                    pos, quat = world.get_pose(name, env_id=0)
                    objects[name] = dict(
                        pos=_array(pos), quat=_array(quat), vel=_array(world.get_velocity(name, env_id=0))
                    )
            robot = self.gt._export_robot(0)
            pos, quat = world.get_frame_pose("eef_frame", env_id=0)
            robot.update(
                eef_pos=_array(pos - self.env.scene.env_origins[0]),
                eef_quat=_array(quat),
                arm_joint_pos=_array(self.raw_obs["proprio_obs"]["arm_joint_pos"][0]),
                gripper_pos=float(robot.pop("gripper_closedness")),
            )
            result.update(objects=objects, robot=robot)
        if geometry:
            result["geometry"] = {}
            for name in names:
                lower, upper = world.get_aabb(name)
                corners, center = world.get_bbox(name, env_id=0)
                result["geometry"][name] = dict(
                    dimensions=world.get_dimensions(name),
                    aabb_min=lower,
                    aabb_max=upper,
                    obb_corners=np.asarray(corners, dtype=np.float32),
                    obb_center=center,
                    is_fixture=name in self.gt.FIXTURE_NAMES or name in world.extras,
                    mesh=None,
                )
        if subtask:
            result["subtask"] = self.gt._export_subtask(0)
        return result

    @staticmethod
    def _extract_prim_mesh(prim, max_faces):
        from pxr import Usd, UsdGeom

        from robolab.core.utils import usd_utils

        time_code = Usd.TimeCode.Default()
        xform_cache = UsdGeom.XformCache(time_code)
        root_to_world = xform_cache.GetLocalToWorldTransform(prim)
        world_to_root_rigid = root_to_world.RemoveScaleShear().GetInverse()

        def collect(include_hidden):
            all_vertices = []
            all_faces = []
            vertex_offset = 0
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
                if not child.IsA(UsdGeom.Mesh):
                    continue
                if not include_hidden:
                    imageable = UsdGeom.Imageable(child)
                    if imageable.ComputeVisibility(time_code) == UsdGeom.Tokens.invisible:
                        continue
                    if imageable.ComputePurpose() == UsdGeom.Tokens.guide:
                        continue
                mesh = UsdGeom.Mesh(child)
                points = mesh.GetPointsAttr().Get(time_code)
                counts = mesh.GetFaceVertexCountsAttr().Get(time_code)
                indices = mesh.GetFaceVertexIndicesAttr().Get(time_code)
                if points is None or counts is None or indices is None or len(points) == 0 or len(counts) == 0:
                    continue
                pts = np.asarray(points, dtype=np.float64)
                if pts.ndim != 2 or pts.shape[1] != 3:
                    continue
                tris = _triangulate_faces(counts, indices, len(pts))
                if len(tris) == 0:
                    continue
                child_to_world = xform_cache.GetLocalToWorldTransform(child)
                rel = np.asarray(child_to_world * world_to_root_rigid, dtype=np.float64)
                local_pts = pts @ rel[:3, :3] + rel[3, :3]
                if np.linalg.det(rel[:3, :3]) < 0.0:
                    tris = tris[:, [0, 2, 1]]
                all_vertices.append(local_pts)
                all_faces.append(tris + vertex_offset)
                vertex_offset += len(local_pts)
            return all_vertices, all_faces

        all_vertices, all_faces = collect(include_hidden=False)
        if not all_vertices:
            all_vertices, all_faces = collect(include_hidden=True)
        if not all_vertices:
            corners, _ = usd_utils.get_bbox(prim)
            box_verts = np.asarray([[c[0], c[1], c[2]] for c in corners], dtype=np.float64)
            return _decimate_mesh(box_verts, BOX_FACES, max_faces)
        vertices = np.concatenate(all_vertices, axis=0)
        faces = np.concatenate(all_faces, axis=0)
        return _decimate_mesh(vertices, faces, max_faces)

    def _build_scene_meshes(self, max_faces):
        from robolab.core.world.world_state import get_world
        from robolab.eval.gt_state import GroundTruthStateExporter

        world = get_world(self.env)
        fixture_names = GroundTruthStateExporter.FIXTURE_NAMES
        names = [n for n in self.cfg.contact_object_list if n != "robot" and n in world.entities]
        meshes = {}
        for name in names:
            prim = world._get_prim(name, env_id=0)
            vertices, faces = self._extract_prim_mesh(prim, max_faces)
            is_fixture = name in fixture_names or name in world.extras
            com_local = _extract_com_local(world.objects[name]) if name in world.objects else None
            meshes[name] = dict(
                vertices=vertices,
                faces=faces,
                com_local=com_local,
                is_fixture=bool(is_fixture),
            )
        return meshes

    def get_scene_meshes(self, max_faces=DEFAULT_MAX_FACES):
        if type(max_faces) is not int or max_faces <= 0:
            raise RequestError("max_faces must be a positive integer")
        cache_key = (self.task, max_faces)
        if cache_key not in self._mesh_cache:
            self._mesh_cache[cache_key] = self._build_scene_meshes(max_faces)
        return {"meshes": self._mesh_cache[cache_key]}

    def _release_videos(self):
        for writer in self.writers.values():
            writer.release()
        self.writers.clear()

    def _export_episode(self):
        import torch

        recorder = self.env.recorder_manager
        recorder.set_success_to_episodes([0], torch.tensor([self.success], device=self.env.device))
        recorder.export_episodes(env_ids=[0])

    def _summarize(self, include_subtask):
        from robolab.core.logging.results import init_experiment
        from robolab.eval.summarize import summarize_run

        results_file, results = init_experiment(str(self.root))
        summarize_run(
            env_results=[dict(env_id=0, success=self.success, step=self.steps)],
            msgs=[],
            env=self.env,
            env_cfg=self.cfg,
            num_envs=1,
            run_idx=self.run_idx,
            run_name=f"{self.task}_{self.run_idx}",
            task_env=self.task,
            scene_output_dir=str(self.directory),
            policy="sim_service",
            episode_results=results,
            episode_results_file=results_file,
            enable_subtask_progress=include_subtask,
        )

    def finalize_episode(self, run_idx=0, include_subtask=False):
        if _run_index(run_idx) != self.run_idx:
            raise RequestError("run_idx must match the active episode")
        data = dict(
            run_idx=run_idx,
            success=self.success,
            steps=self.steps,
            hdf5_path=str(self.directory / f"run_{run_idx}.hdf5") if self.record else None,
            summary_path=str(self.directory / f"log_{run_idx}_env0.json"),
            video_paths=self.video_paths if self.steps else {},
        )
        if include_subtask:
            data.update(self._privileged(False, False, True))
        try:
            if self.record and not self.env.all_terminated:
                self._export_episode()
        finally:
            self._release_videos()
        self._summarize(include_subtask)
        self.raw_obs = self.gt = None
        return data

    def close_task(self):
        if self.env is not None:
            from robolab.core.world.world_state import clear_world_cache

            try:
                self._release_videos()
                self.env.close()
            finally:
                clear_world_cache()
                self.task = self.env = self.raw_obs = self.cfg = self.gt = None
                self.seed = 0
                self.init_pose_noise = 0.0
                self.init_pose_yaw_deg = None
                self.include_depth = False
                self._mesh_cache.clear()
        return {}


def serve_sim(service, host, port, is_running):
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Run serve_sim on the main thread")
    requests = Queue()
    control = threading.Lock()
    codec = MsgPackNumpy()

    def submit(fn, *args):
        reply = Future()
        requests.put((reply, fn, args))
        return reply.result()

    def session(ws):
        if not control.acquire(blocking=False):
            ws.send(codec.pack(error("", "INVALID_REQUEST", "There is already an active controller")))
            return
        try:
            ws.send(codec.pack(submit(service.handshake)))
            for frame in ws:
                try:
                    request = codec.unpack(frame)
                except Exception:
                    response = error("", "INVALID_REQUEST", "Expected a binary MsgPack request")
                else:
                    response = submit(service.request, request)
                ws.send(codec.pack(response))
        except ConnectionClosed:
            pass
        finally:
            control.release()

    try:
        with serve(session, host, port, compression=None) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            print(f"robolab.sim.v1 listening on {host}:{server.socket.getsockname()[1]}", flush=True)
            try:
                while is_running():
                    try:
                        reply, fn, args = requests.get(timeout=0.1)
                    except Empty:
                        continue
                    reply.set_result(fn(*args))
            finally:
                server.shutdown()
                thread.join()
    finally:
        service.close_task()
