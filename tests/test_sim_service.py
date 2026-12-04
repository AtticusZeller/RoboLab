# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from websockets.sync.client import connect

from robolab.eval import sim_service
from robolab.eval.sim_service import SimService
from robolab.eval.websocket_transport import MsgPackNumpy


def rpc(service, op, **params):
    return service.request(dict(id="test", op=op, params=params))


@pytest.fixture
def loaded(tmp_path):
    svc = SimService()
    svc.task = "BananaInBowlTask"
    svc.cameras = ["wrist_cam", "over_shoulder_left_camera", "over_shoulder_right_camera"]
    raw = dict(
        proprio_obs={"arm_joint_pos": np.zeros((1, 7), np.float32)},
        image_obs={name: np.arange(24, dtype=np.uint8).reshape(1, 2, 4, 3) for name in svc.cameras},
        object_state_obs={"secret": True},
    )
    svc.env = Mock(all_terminated=False, max_episode_length=3, step_dt=1 / 15)
    svc.env.reset.return_value = raw, {}
    svc.env.termination_manager.terminated = [False]
    svc.root = svc.directory = tmp_path
    svc.instruction = "Pick up the banana!"
    svc.record = svc.per_camera = True
    svc.viewport = False
    svc._advance = Mock(return_value=(raw, False, False))
    svc._summarize = Mock()
    svc._export_episode = Mock()
    svc._video_writer = Mock(side_effect=lambda path: Mock())
    svc._privileged = Mock(
        side_effect=lambda state, geometry, subtask: {
            k: {}
            for k, flag in [("robot", state), ("objects", state), ("geometry", geometry), ("subtask", subtask)]
            if flag
        }
    )
    return svc


def test_protocol_and_errors(loaded):
    svc = SimService()
    assert svc.handshake() == dict(
        protocol_version="robolab.sim.v1",
        server="robolab-sim-service",
        privileged=False,
        robot="droid",
        action_space="joint_position",
        action_dim=8,
        control_hz=15.0,
        step_dt=1 / 15,
        loaded_task=None,
    )
    assert rpc(svc, "ping")["data"] == dict(status="ok", loaded_task=None, privileged=False, episode_active=False)
    assert svc.request({"id": "bad"})["error"]["code"] == "INVALID_REQUEST"
    assert rpc(svc, "__init__")["error"]["code"] == "UNKNOWN_OP"
    assert rpc(svc, "reset")["error"]["code"] == "NO_TASK_LOADED"
    assert rpc(loaded, "get_state")["error"]["code"] == "NO_ACTIVE_EPISODE"
    loaded.env.reset.side_effect = RuntimeError("private error detail")
    assert rpc(loaded, "reset")["error"] == dict(
        code="INTERNAL_ERROR", message="Simulator request failed; inspect the server log", details={}
    )


@pytest.mark.parametrize("op", sorted(sim_service.OPS))
@pytest.mark.parametrize("flag", sorted(sim_service.PRIVILEGED_FLAGS))
def test_privilege_gate_precedes_validation_and_sim_access(op, flag):
    svc = SimService()
    result = rpc(svc, op, **{flag: True})
    assert result["id"] == "test" and result["ok"] is False
    assert result["error"]["code"] == "PRIVILEGED_DISABLED"
    assert svc.env is svc.gt is None


def test_episode_and_exporter(loaded):
    from robolab.core.export.lerobot_exporter import LeRobotExporter

    svc = loaded
    meta = rpc(svc, "get_env_meta")["data"]
    assert "scene_usd_path" not in meta
    assert meta["action_spec"]["joint_names"] == [f"panda_joint{i}" for i in range(1, 8)]
    initial = rpc(svc, "reset", seed=13, run_idx=7)["data"]
    assert svc.env.reset.call_count == 2
    svc.env.recorder_manager.set_hdf5_file.assert_called_once_with("run_7.hdf5")
    assert initial["step_idx"] == 0 and set(initial["obs"]) == {"proprio", "images"}
    assert rpc(svc, "reset")["error"]["code"] == "INVALID_REQUEST"
    codec = MsgPackNumpy()
    actions = np.ones((2, 8), np.float32)
    request = codec.unpack(codec.pack(dict(op="step_trajectory", id="test", params=dict(actions=actions))))
    data = svc.request(request)["data"]
    assert data["steps_executed"] == data["total_steps"] == 2 and set(data["obs"]) == {"proprio"}
    state = codec.unpack(codec.pack(rpc(svc, "get_state")["data"]))
    assert state["step_idx"] == 2 and svc._advance.call_count == 2
    np.testing.assert_array_equal(state["obs"]["images"]["wrist_cam"], initial["obs"]["images"]["wrist_cam"])
    assert rpc(svc, "finalize_episode", run_idx=8)["error"]["code"] == "INVALID_REQUEST"
    writers = svc.writers.copy()
    data = rpc(svc, "finalize_episode", run_idx=7)["data"]
    for cam, path in data["video_paths"].items():
        writers[cam].release.assert_called_once()
        assert writers[cam].write.call_count == 2
        assert Path(path).name == f"Pick_up_the_banana_7_env0__{cam}.mp4"
        Path(path).touch()
    exporter = LeRobotExporter.__new__(LeRobotExporter)
    exporter.fps = 15
    exporter._camera_info_cache = {str(svc.directory): {cam: {"width": 4, "height": 2} for cam in svc.cameras}}
    exporter._video_files, exporter._video_features = [], {}
    exporter._find_episode_videos(svc.directory, 0, "demo_0", run_idx=7)
    assert set(exporter._video_features) == {f"observation.images.{name}" for name in svc.cameras}
    svc._export_episode.assert_called_once()
    svc._privileged.assert_not_called()
    assert rpc(svc, "step_trajectory", actions=actions)["error"]["code"] == "NO_ACTIVE_EPISODE"


@pytest.mark.parametrize(
    "actions",
    [
        np.zeros((0, 8), np.float32),
        np.zeros(8, np.float32),
        np.zeros((1, 7), np.float32),
        np.zeros((1, 8), np.float64),
        np.full((2, 8), np.nan, np.float32),
        [[1] * 8],
    ],
)
def test_bad_actions_never_step(loaded, actions):
    assert rpc(loaded, "reset")["ok"]
    assert rpc(loaded, "step_trajectory", actions=actions)["error"]["code"] == "INVALID_ACTION_SHAPE"
    loaded._advance.assert_not_called()


@pytest.mark.parametrize("stop_on_terminate", [False, True])
@pytest.mark.parametrize("timeout", [False, True], ids=["success", "timeout"])
def test_frozen_episode_stops_counting_and_recording(loaded, stop_on_terminate, timeout):
    svc = loaded
    assert rpc(svc, "reset")["ok"]
    actions = np.arange(40, dtype=np.float32).reshape(5, 8)
    recorded = []

    def advance(action):
        assert not svc.env.all_terminated, "A frozen env cannot execute another episode action"
        recorded.append(action)
        svc.env.all_terminated = len(recorded) == 3
        terminated = svc.env.all_terminated and not timeout
        svc.env.termination_manager.terminated = [terminated]
        return svc.raw_obs, terminated, svc.env.all_terminated and timeout

    svc._advance.side_effect = advance
    result = rpc(svc, "step_trajectory", actions=actions, stop_on_terminate=stop_on_terminate)["data"]
    assert result["terminated"] is not timeout and result["truncated"] is timeout
    assert result["steps_executed"] == result["total_steps"] == result["step_idx"] == 3
    repeat = rpc(svc, "step_trajectory", actions=actions, stop_on_terminate=False)["data"]
    assert repeat["steps_executed"] == 0 and repeat["total_steps"] == 3
    np.testing.assert_array_equal(recorded, actions[:3])
    for writer in svc.writers.values():
        assert writer.write.call_count == len(recorded)
    assert rpc(svc, "finalize_episode")["data"]["steps"] == len(recorded)
    svc._export_episode.assert_not_called()


def test_terminal_and_subtask_isolation(loaded):
    svc = loaded
    svc.privileged = True
    svc.cfg = SimpleNamespace(
        scene=SimpleNamespace(scene=SimpleNamespace(spawn=SimpleNamespace(usd_path="scene.usda")))
    )
    assert rpc(svc, "get_env_meta")["data"]["scene_usd_path"] == "scene.usda"
    assert rpc(svc, "reset")["ok"]
    svc._advance.return_value = svc.raw_obs, False, True
    resp = rpc(svc, "step_trajectory", actions=np.ones((3, 8), np.float32), include_privileged=True)["data"]
    assert resp["steps_executed"] == 1 and resp["termination_reason"] == "truncated"
    assert set(resp["privileged"]) == {"objects", "robot"}
    assert rpc(svc, "get_state", include_geometry=True)["data"]["privileged"] == {"geometry": {}}
    assert rpc(svc, "get_state", include_subtask=True)["data"]["privileged"] == {"subtask": {}}
    svc.env.all_terminated = True
    assert rpc(svc, "finalize_episode", include_subtask=True)["data"]["subtask"] == {}
    svc._export_episode.assert_not_called()
    svc._summarize.assert_called_once_with(True)


def test_websocket_single_controller_and_main_thread(monkeypatch):
    listening = threading.Event()
    finished = threading.Event()
    address = []
    serve = sim_service.serve

    def listen(*args, **kwargs):
        server = serve(*args, **kwargs)
        address.append(f"ws://127.0.0.1:{server.socket.getsockname()[1]}")
        listening.set()
        return server

    def client():
        try:
            assert listening.wait(5)
            codec = MsgPackNumpy()
            with connect(address[0]) as ws:
                assert codec.unpack(ws.recv(timeout=5)) == SimService().handshake()
                with connect(address[0]) as second:
                    assert codec.unpack(second.recv(timeout=5))["error"]["code"] == "INVALID_REQUEST"
                ws.send("not binary")
                assert codec.unpack(ws.recv(timeout=5))["error"]["code"] == "INVALID_REQUEST"
                ws.send(codec.pack(dict(id="1", op="ping", params={})))
                assert codec.unpack(ws.recv(timeout=5))["data"]["status"] == "ok"
        finally:
            finished.set()

    monkeypatch.setattr(sim_service, "serve", listen)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client)
        sim_service.serve_sim(SimService(), "127.0.0.1", 0, lambda: not finished.is_set())
        future.result()


def _install_fake_load_task_deps(monkeypatch, tmp_path):
    calls = {}
    fake_cfg = SimpleNamespace(
        seed=None,
        instruction={"default": "Put the banana in the bowl"},
        recorders=SimpleNamespace(record_bbox=object(), record_subtask_completion=object(), dataset_export_mode=None),
        scene=SimpleNamespace(scene=SimpleNamespace(spawn=SimpleNamespace(usd_path="scene.usda"))),
    )
    fake_env = SimpleNamespace(
        max_episode_length=50,
        step_dt=1 / 15,
        cfg=fake_cfg,
        observation_manager=SimpleNamespace(active_terms={"image_obs": {"wrist_cam": None}}),
        close=Mock(),
    )

    def parse_env_cfg(task, device, seed, num_envs):
        calls["parse_env_cfg"] = dict(task=task, device=device, seed=seed, num_envs=num_envs)
        fake_cfg.seed = seed
        return fake_cfg

    def make_init_pose_event(**kwargs):
        calls["make_init_pose_event"] = kwargs
        return {"randomize_init_pose": kwargs}

    def create_env(cfg, **kwargs):
        calls["create_env"] = dict(cfg=cfg, **kwargs)
        return fake_env, cfg

    def register_module(name, attrs):
        mod = ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)

    register_module("isaaclab", {})
    register_module(
        "isaaclab.managers",
        {"DatasetExportMode": SimpleNamespace(EXPORT_NONE="none"), "RecorderTermCfg": type("RecorderTermCfg", (), {})},
    )
    register_module(
        "robolab.constants",
        {
            "DEFAULT_TASK_SUBFOLDERS": ["benchmark"],
            "DEFAULT_OUTPUT_DIR": str(tmp_path),
            "ENABLE_SUBTASK_PROGRESS_CHECKING": False,
            "get_timestamp": lambda: "ts",
            "set_output_dir": lambda path: calls.setdefault("output_dir", path),
        },
    )
    register_module("robolab.core.environments.config", {"parse_env_cfg": parse_env_cfg})
    register_module("robolab.core.environments.runtime", {"create_env": create_env})
    register_module("robolab.core.events.reset_pose", {"make_init_pose_event": make_init_pose_event})
    register_module("robolab.core.task.instruction", {"primary_instruction": lambda instr: ("default", instr["default"])})
    register_module("robolab.core.world.world_state", {"clear_world_cache": Mock()})
    register_module("robolab.registrations.droid.camera_presets", {"WRIST_LEFT_RIGHT": ["wrist_cam"]})
    register_module(
        "robolab.registrations.droid.auto_env_registrations_jointpos",
        {"auto_register_droid_envs": lambda **kwargs: calls.setdefault("register", kwargs)},
    )
    return calls, fake_cfg


@pytest.mark.parametrize(
    "bad_params",
    [
        dict(seed=-1),
        dict(seed=True),
        dict(seed=1.5),
        dict(init_pose_yaw_deg=-1.0),
        dict(init_pose_yaw_deg=181.0),
        dict(init_pose_yaw_deg=float("nan")),
        dict(init_pose_yaw_deg=True),
        dict(init_pose_objects="banana"),
        dict(init_pose_objects=[""]),
        dict(init_pose_objects=[123]),
        dict(init_pose_workspace=[0.0, 1.0, 0.0]),
        dict(init_pose_workspace=[1.0, 0.0, 0.0, 1.0]),
        dict(init_pose_workspace=[0.0, 1.0, 1.0, 1.0]),
        dict(init_pose_workspace=[0.0, float("nan"), 0.0, 1.0]),
    ],
)
def test_load_task_validates_randomization_params(monkeypatch, tmp_path, bad_params):
    calls, _ = _install_fake_load_task_deps(monkeypatch, tmp_path)
    svc = SimService()
    resp = rpc(svc, "load_task", task="BananaThenRubiksCubeTask", **bad_params)
    assert resp["ok"] is False and resp["error"]["code"] == "INVALID_REQUEST"
    assert "create_env" not in calls


def test_load_task_forwards_seed_and_init_pose_params(monkeypatch, tmp_path):
    calls, fake_cfg = _install_fake_load_task_deps(monkeypatch, tmp_path)
    svc = SimService()
    resp = rpc(
        svc,
        "load_task",
        task="BananaThenRubiksCubeTask",
        output_dir=str(tmp_path),
        seed=100,
        init_pose_noise=0.1,
        init_pose_yaw_deg=180,
        init_pose_objects=["banana", "bowl"],
        init_pose_workspace=[0.2, 0.8, -0.4, 0.4],
    )
    assert resp["ok"] is True
    assert calls["parse_env_cfg"]["seed"] == 100
    assert calls["create_env"]["seed"] == 100
    assert fake_cfg.seed == 100
    assert calls["make_init_pose_event"] == dict(
        noise_m=0.1,
        yaw_range_deg=180.0,
        objects=["banana", "bowl"],
        workspace=(0.2, 0.8, -0.4, 0.4),
    )
    meta = resp["data"]
    assert meta["seed"] == 100
    assert meta["init_pose_noise"] == 0.1
    assert meta["init_pose_yaw_deg"] == 180.0
    assert rpc(svc, "get_env_meta")["data"]["seed"] == 100

    calls.clear()
    resp_default = rpc(svc, "load_task", task="BananaInBowlTask", output_dir=str(tmp_path))
    assert resp_default["ok"] is True
    assert calls["parse_env_cfg"]["seed"] == 0
    assert calls["create_env"]["seed"] == 0
    assert calls["create_env"]["events"] is None
    assert "make_init_pose_event" not in calls
    assert resp_default["data"]["seed"] == 0
    assert resp_default["data"]["init_pose_noise"] == 0.0
    assert resp_default["data"]["init_pose_yaw_deg"] is None


def test_reset_syncs_seed_and_reports_noise_scale(loaded):
    svc = loaded
    svc.cfg = SimpleNamespace(seed=100)
    svc.env.cfg = svc.cfg
    svc.seed = 100
    svc.init_pose_noise = 0.1
    term = SimpleNamespace(last_noise_scales={0: 0.75})
    svc.env.event_manager.get_term_cfg.return_value = SimpleNamespace(func=term)
    observed_seeds = []

    def fake_reset(seed=None):
        observed_seeds.append((svc.env.cfg.seed, seed))
        return svc.env.reset.return_value

    svc.env.reset.side_effect = fake_reset

    bad = rpc(svc, "reset", run_idx=-1, seed=202)
    assert bad["ok"] is False and bad["error"]["code"] == "INVALID_REQUEST"
    assert svc.seed == 100 and svc.env.cfg.seed == 100

    res = rpc(svc, "reset", run_idx=2, seed=101)
    assert res["ok"] is True
    assert observed_seeds == [(101, 101), (101, None)]
    assert svc.env.cfg.seed == 101
    assert res["data"]["seed"] == 101
    assert res["data"]["init_pose_noise_scale"] == 0.75
    assert rpc(svc, "get_env_meta")["data"]["seed"] == 101

    svc.raw_obs = None
    svc.init_pose_noise = 0.0
    res_no_noise = rpc(svc, "reset", run_idx=3)
    assert res_no_noise["ok"] is True
    assert res_no_noise["data"]["seed"] == 101
    assert res_no_noise["data"]["init_pose_noise_scale"] is None


def test_get_scene_meshes_privilege_validation_and_cache(loaded, monkeypatch):
    unpriv = SimService(privileged=False)
    denied = rpc(unpriv, "get_scene_meshes", max_faces=-1)
    assert denied["ok"] is False and denied["error"]["code"] == "PRIVILEGED_DISABLED"

    priv_empty = SimService(privileged=True)
    assert rpc(priv_empty, "get_scene_meshes")["error"]["code"] == "NO_TASK_LOADED"

    svc = loaded
    svc.privileged = True
    for bad in (0, -10, True, 1.5, "4000"):
        assert rpc(svc, "get_scene_meshes", max_faces=bad)["error"]["code"] == "INVALID_REQUEST"

    sample = {
        "banana": dict(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
            com_local=np.array([0.1, 0.2, 0.3], dtype=np.float32),
            is_fixture=False,
        ),
        "table": dict(
            vertices=np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
            com_local=None,
            is_fixture=True,
        ),
    }
    build_mock = Mock(return_value=sample)
    svc._build_scene_meshes = build_mock

    first = rpc(svc, "get_scene_meshes")
    second = rpc(svc, "get_scene_meshes", max_faces=4000)
    third = rpc(svc, "get_scene_meshes", max_faces=2000)
    assert first["ok"] and second["ok"] and third["ok"]
    assert build_mock.call_count == 2

    codec = MsgPackNumpy()
    unpacked = codec.unpack(codec.pack(first["data"]))
    assert set(unpacked["meshes"]) == {"banana", "table"}
    assert unpacked["meshes"]["banana"]["vertices"].dtype == np.float32
    assert unpacked["meshes"]["banana"]["faces"].dtype == np.int32
    assert unpacked["meshes"]["banana"]["com_local"].shape == (3,)
    assert unpacked["meshes"]["table"]["com_local"] is None
    assert unpacked["meshes"]["table"]["is_fixture"] is True

    monkeypatch.setitem(sys.modules, "robolab.core.world.world_state", SimpleNamespace(clear_world_cache=Mock()))
    svc.close_task()
    assert svc._mesh_cache == {}


def test_mesh_triangulation_decimation_and_com_helpers():
    # Mixed triangle, quad, pentagon, degenerate 2-gon, and out-of-range face
    counts = [3, 4, 5, 2, 3]
    indices = [0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 0, 1, 99]
    tris = sim_service._triangulate_faces(counts, indices, num_vertices=5)
    assert tris.dtype == np.int32
    assert tris.shape == (6, 3)
    assert int(tris.min()) >= 0 and int(tris.max()) < 5

    # Build a dense deterministic grid surface with 2 * 40 * 40 = 3200 triangles
    nx, ny = 41, 41
    xs = np.linspace(-0.15, 0.25, nx)
    ys = np.linspace(-0.10, 0.30, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = 0.05 * np.sin(10.0 * gx) * np.cos(10.0 * gy)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)
    idx = np.arange(nx * ny, dtype=np.int32).reshape(nx, ny)
    q0 = idx[:-1, :-1].ravel()
    q1 = idx[1:, :-1].ravel()
    q2 = idx[1:, 1:].ravel()
    q3 = idx[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([q0, q1, q2], axis=1), np.stack([q0, q2, q3], axis=1)], axis=0)

    v1, f1 = sim_service._decimate_mesh(verts, faces, max_faces=400)
    v2, f2 = sim_service._decimate_mesh(verts, faces, max_faces=400)
    assert v1.dtype == np.float32 and f1.dtype == np.int32
    assert 0 < len(f1) <= 400
    assert np.isfinite(v1).all()
    assert int(f1.min()) >= 0 and int(f1.max()) < len(v1)
    assert np.array_equal(v1, v2) and np.array_equal(f1, f2)
    np.testing.assert_allclose(v1.min(axis=0), verts.min(axis=0), atol=1e-4)
    np.testing.assert_allclose(v1.max(axis=0), verts.max(axis=0), atol=1e-4)

    # Extreme tiny budget still produces valid bounded mesh
    vt, ft = sim_service._decimate_mesh(verts, faces, max_faces=4)
    assert 0 < len(ft) <= 4 and np.isfinite(vt).all()
    assert int(ft.min()) >= 0 and int(ft.max()) < len(vt)

    # COM extraction handles (N, 1, 3), (N, 3), missing, and NaN
    body_3d = SimpleNamespace(data=SimpleNamespace(body_com_pos_b=np.array([[[0.01, -0.02, 0.03]]], np.float32)))
    np.testing.assert_allclose(sim_service._extract_com_local(body_3d), [0.01, -0.02, 0.03], atol=1e-6)
    body_2d = SimpleNamespace(data=SimpleNamespace(body_com_pos_b=np.array([[0.1, 0.2, 0.3]], np.float32)))
    np.testing.assert_allclose(sim_service._extract_com_local(body_2d), [0.1, 0.2, 0.3], atol=1e-6)
    assert sim_service._extract_com_local(SimpleNamespace(data=SimpleNamespace())) is None
    body_nan = SimpleNamespace(data=SimpleNamespace(body_com_pos_b=np.array([[[np.nan, 0.0, 0.0]]], np.float32)))
    assert sim_service._extract_com_local(body_nan) is None
