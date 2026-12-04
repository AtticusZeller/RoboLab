# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-controller robolab.sim.v1 service. Only the main loop owns the simulator."""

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
OPS = {"ping", "load_task", "get_env_meta", "reset", "step_trajectory", "get_state", "finalize_episode", "close_task"}
PRIVILEGED_FLAGS = {"include_privileged", "include_geometry", "include_subtask"}
BOOL_FLAGS = PRIVILEGED_FLAGS | {
    "include_images",
    "record",
    "save_per_camera_videos",
    "save_viewport_video",
    "stop_on_terminate",
}
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]


class RequestError(Exception):
    def __init__(self, message, code="INVALID_REQUEST"):
        super().__init__(message)
        self.code = code


def error(request_id, code, message):
    return {"id": request_id, "ok": False, "error": {"code": code, "message": message, "details": {}}}


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _run_index(index):
    if type(index) is not int or index < 0:
        raise RequestError("run_idx must be a nonnegative integer")
    return index


class SimService:
    def __init__(self, device="cuda:0", privileged=False):
        self.device = device
        self.privileged = privileged
        self.task = self.env = self.raw_obs = self.gt = None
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
            if not self.privileged and any(params.get(k) is True for k in PRIVILEGED_FLAGS):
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
        if type(init_pose_noise) not in (int, float) or not np.isfinite(init_pose_noise) or init_pose_noise < 0:
            raise RequestError("init_pose_noise must be finite and nonnegative")
        self.close_task()
        self.root = Path(output_dir or Path(constants.DEFAULT_OUTPUT_DIR) / constants.get_timestamp()).resolve()
        self.directory = self.root / task
        constants.set_output_dir(str(self.directory))
        constants.ENABLE_SUBTASK_PROGRESS_CHECKING = self.privileged
        auto_register_droid_envs(task_dirs=task_dirs, task=task, cameras=cameras)
        cfg = parse_env_cfg(task, device=self.device, seed=0, num_envs=1)
        if not self.privileged:
            cfg.recorders.record_bbox = None
            cfg.recorders.record_subtask_completion = None
        if not record:
            cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_NONE
            for name, term in vars(cfg.recorders).items():
                if isinstance(term, RecorderTermCfg) and name != "record_subtask_completion":
                    setattr(cfg.recorders, name, None)
        self.env, self.cfg = create_env(
            cfg,
            policy="sim_service",
            instruction_type="default",
            events=make_init_pose_event(init_pose_noise) if init_pose_noise else None,
        )
        self.task = task
        self.record = record
        self.per_camera = save_per_camera_videos
        self.viewport = save_viewport_video
        self.cameras = list(self.env.observation_manager.active_terms["image_obs"])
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
            action_spec=dict(
                mode="joint_position", dim=8, arm_dof=7, gripper_dim=1, gripper_threshold=0.5, joint_names=ARM_JOINTS
            ),
        )
        if self.privileged:
            meta["scene_usd_path"] = str(self.cfg.scene.scene.spawn.usd_path)
        return meta

    def reset(self, run_idx=0, seed=None, include_images=True, include_privileged=False):
        if self.raw_obs is not None:
            raise RequestError("Finalize or close the active episode first")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise RequestError("seed must be a nonnegative integer")
        self.env.run_index = self.run_idx = _run_index(run_idx)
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
        return self.get_state(include_images, include_privileged)

    @staticmethod
    def _video_writer(path):
        from robolab.core.utils.video_utils import VideoWriter

        return VideoWriter(path, 15)

    def _image(self, camera):
        return _array(self.raw_obs["image_obs"][camera][0])[..., :3]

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

    def step_trajectory(self, actions, stop_on_terminate=True, include_images=False, include_privileged=False):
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
            if stop_on_terminate and (self.terminated or self.truncated):
                break
            was_frozen = self.env.all_terminated
            self.raw_obs, term, trunc = self._advance(action)
            self.steps += 1
            if not was_frozen:
                self._write_frames()
                self.terminated |= term
                self.truncated |= trunc
                self.success |= bool(self.env.termination_manager.terminated[0])
        return dict(
            self.get_state(include_images, include_privileged),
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

    def get_state(self, include_images=True, include_privileged=False, include_geometry=False, include_subtask=False):
        obs = {"proprio": {key: _array(value[0]) for key, value in self.raw_obs["proprio_obs"].items()}}
        if include_images:
            obs["images"] = {camera: self._image(camera) for camera in self.cameras}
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
