# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import importlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from websockets.sync.client import connect

from robolab.eval import grasp_annotations, sim_service
from robolab.eval.adapters import (
    CAMERA_CONVENTIONS,
    DroidRobotAdapter,
    RobotAdapter,
    get_robot_adapter,
    register_robot_adapter,
    resolve_camera_convention,
    unregister_robot_adapter,
)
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
    assert meta["include_depth"] is False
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
            asset_id="objects/ycb/banana.usd",
        ),
        "table": dict(
            vertices=np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
            com_local=None,
            is_fixture=True,
            asset_id=None,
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
    assert unpacked["meshes"]["banana"]["asset_id"] == "objects/ycb/banana.usd"
    assert unpacked["meshes"]["table"]["com_local"] is None
    assert unpacked["meshes"]["table"]["is_fixture"] is True
    assert unpacked["meshes"]["table"]["asset_id"] is None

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


def test_normalize_asset_id_paths_and_symlinks(tmp_path):
    real_assets = tmp_path / "real_assets"
    (real_assets / "scenes" / "marble").mkdir(parents=True)
    (real_assets / "objects" / "ycb").mkdir(parents=True)
    (real_assets / "objects" / "hot3d").mkdir(parents=True)
    external_vomp = tmp_path / "external_vomp"
    (external_vomp / "spatula_01").mkdir(parents=True)
    (real_assets / "objects" / "vomp").symlink_to(external_vomp)

    staged_assets = tmp_path / "staged" / "assets"
    staged_assets.parent.mkdir(parents=True)
    staged_assets.symlink_to(real_assets)

    scene_path = staged_assets / "scenes" / "wire_shelf_mugs_plate_spatula.usda"
    nested_scene = staged_assets / "scenes" / "marble" / "marble3.usda"

    assert (
        sim_service.normalize_asset_id("../objects/ycb/mug.usd", scene_usd_path=scene_path, assets_dir=staged_assets)
        == "objects/ycb/mug.usd"
    )
    assert (
        sim_service.normalize_asset_id(
            "../objects/vomp/spatula_01/spatula_01.usd", scene_usd_path=scene_path, assets_dir=staged_assets
        )
        == "objects/vomp/spatula_01/spatula_01.usd"
    )
    assert (
        sim_service.normalize_asset_id(
            "../objects/hot3d/mug.usd",
            scene_usd_path=real_assets / "scenes" / "wire_shelf_mugs_plate_spatula.usda",
            assets_dir=staged_assets,
        )
        == "objects/hot3d/mug.usd"
    )
    assert (
        sim_service.normalize_asset_id(
            "../../objects/ycb/banana.usd", scene_usd_path=nested_scene, assets_dir=staged_assets
        )
        == "objects/ycb/banana.usd"
    )
    assert (
        sim_service.normalize_asset_id(
            "..\\fixtures//table_oak.usd", scene_usd_path=scene_path, assets_dir=staged_assets
        )
        == "fixtures/table_oak.usd"
    )
    assert (
        sim_service.normalize_asset_id(
            str(real_assets / "objects" / "ycb" / "mug.usd"), assets_dir=staged_assets
        )
        == "objects/ycb/mug.usd"
    )
    assert (
        sim_service.normalize_asset_id(
            f"file://{(real_assets / 'objects' / 'ycb' / 'mug.usd').as_posix()}", assets_dir=staged_assets
        )
        == "objects/ycb/mug.usd"
    )
    assert (
        sim_service.normalize_asset_id(
            "../objects/ycb/mug.usd", scene_usd_path="assets/scenes/wire_shelf.usda", assets_dir=staged_assets
        )
        == "objects/ycb/mug.usd"
    )
    assert sim_service.normalize_asset_id("objects/ycb/mug.usd") == "objects/ycb/mug.usd"
    assert sim_service.normalize_asset_id("assets/objects/ycb/mug.usd") == "objects/ycb/mug.usd"

    for invalid in (
        None,
        "",
        "   ",
        "../objects/ycb/",
        "//cdn.example.com/mug.usd",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/small_KLT.usd",
        "omniverse://localhost/Projects/mug.usd",
        "../../../exe/src/exe/assets/usd/white_void.usd",
        "/outside/assets/objects/ycb/mug.usd",
    ):
        assert sim_service.normalize_asset_id(invalid, scene_usd_path=scene_path, assets_dir=staged_assets) is None
    assert sim_service.normalize_asset_id("../objects/ycb/mug.usd", scene_usd_path=None, assets_dir=staged_assets) is None


def test_build_scene_meshes_extracts_canonical_asset_id_and_preserves_privilege_gate(loaded, monkeypatch, tmp_path):
    assets_dir = tmp_path / "assets"
    scene_path = assets_dir / "scenes" / "wire_shelf_mugs_plate_spatula.usda"
    nested_layer = assets_dir / "scenes" / "marble" / "sub.usda"

    payload_by_prim = {
        "red_mug": ["../objects/ycb/mug.usd"],
        "mug": ["../objects/hot3d/mug.usd"],
        "mug_01": ["../objects/ycb/mug.usd"],
        "spatula_01": ["../objects/vomp/spatula_01/spatula_01.usd"],
        "nested_banana": ["../../objects/ycb/banana.usd"],
        "table": ["../fixtures//table_oak.usd"],
        "procedural_block": [],
    }

    def make_prim(name, layer_path=None):
        if layer_path is None:
            return SimpleNamespace(name=name)
        spec = SimpleNamespace(
            payloadList=SimpleNamespace(
                prependedItems=[SimpleNamespace(assetPath=p) for p in payload_by_prim[name]]
            ),
            layer=SimpleNamespace(realPath=str(layer_path), identifier=str(layer_path)),
        )
        return SimpleNamespace(name=name, GetPrimStack=lambda: [spec])

    prims = {
        name: make_prim(name, nested_layer if name == "nested_banana" else None)
        for name in payload_by_prim
    }

    get_prim_payload = Mock(side_effect=lambda prim, as_string=True: list(payload_by_prim[prim.name]))
    monkeypatch.setitem(sys.modules, "robolab.core.utils.usd_utils", SimpleNamespace(get_prim_payload=get_prim_payload))
    monkeypatch.setitem(
        sys.modules,
        "robolab.eval.gt_state",
        SimpleNamespace(GroundTruthStateExporter=SimpleNamespace(FIXTURE_NAMES={"table"})),
    )

    body_with_com = SimpleNamespace(data=SimpleNamespace(body_com_pos_b=np.array([[[0.01, 0.02, 0.03]]], np.float32)))
    world = SimpleNamespace(
        entities=dict(prims),
        objects={k: body_with_com for k in ("red_mug", "mug", "mug_01", "spatula_01", "nested_banana", "procedural_block")},
        extras={"table": object()},
        _get_prim=lambda name, env_id=0: prims[name],
    )
    monkeypatch.setitem(
        sys.modules,
        "robolab.core.world.world_state",
        SimpleNamespace(get_world=lambda env: world, clear_world_cache=Mock()),
    )
    monkeypatch.setattr(sys.modules.get("robolab.constants") or importlib.import_module("robolab.constants"), "ASSET_DIR", str(assets_dir))

    svc = loaded
    svc.privileged = False
    svc.cfg = SimpleNamespace(
        contact_object_list=["robot", *payload_by_prim.keys()],
        scene=SimpleNamespace(scene=SimpleNamespace(spawn=SimpleNamespace(usd_path=str(scene_path)))),
    )
    svc._extract_prim_mesh = Mock(
        return_value=(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.int32),
        )
    )

    assert rpc(svc, "get_scene_meshes")["error"]["code"] == "PRIVILEGED_DISABLED"
    assert rpc(svc, "reset")["ok"] is True
    state = rpc(svc, "get_state")["data"]
    assert "privileged" not in state
    state_json = json.dumps(state, default=str)
    assert "asset_id" not in state_json
    assert "local_grasps" not in state_json

    svc.privileged = True
    resp = rpc(svc, "get_scene_meshes")
    assert resp["ok"] is True
    meshes = resp["data"]["meshes"]
    assert set(meshes) == set(payload_by_prim)
    assert meshes["red_mug"]["asset_id"] == "objects/ycb/mug.usd"
    assert meshes["mug"]["asset_id"] == "objects/hot3d/mug.usd"
    assert meshes["mug_01"]["asset_id"] == "objects/ycb/mug.usd"
    assert meshes["spatula_01"]["asset_id"] == "objects/vomp/spatula_01/spatula_01.usd"
    assert meshes["nested_banana"]["asset_id"] == "objects/ycb/banana.usd"
    assert meshes["table"]["asset_id"] == "fixtures/table_oak.usd"
    assert meshes["procedural_block"]["asset_id"] is None

    for name, entry in meshes.items():
        assert set(entry) == {"vertices", "faces", "com_local", "is_fixture", "asset_id", "local_grasps"}
        assert entry["vertices"].dtype == np.float32
        assert entry["faces"].dtype == np.int32
        assert entry["is_fixture"] is (name == "table")
        assert entry["local_grasps"] == []
        if name == "table":
            assert entry["com_local"] is None
        else:
            np.testing.assert_allclose(entry["com_local"], [0.01, 0.02, 0.03], atol=1e-6)

    assert get_prim_payload.call_count == len(payload_by_prim)
    cached_resp = rpc(svc, "get_scene_meshes")
    assert cached_resp["ok"] is True
    assert get_prim_payload.call_count == len(payload_by_prim)
    assert cached_resp["data"]["meshes"]["red_mug"]["asset_id"] == "objects/ycb/mug.usd"

    assert sim_service.extract_prim_asset_id(None, scene_usd_path=scene_path, assets_dir=assets_dir) is None
    mock_prim = Mock()
    get_prim_payload.side_effect = lambda prim, as_string=True: ["", "  ", "../objects/ycb/mug.usd"]
    assert (
        sim_service.extract_prim_asset_id(mock_prim, scene_usd_path=scene_path, assets_dir=assets_dir)
        == "objects/ycb/mug.usd"
    )


def test_depth_flags_are_unprivileged_booleans(loaded):
    assert {"include_depth", "include_camera_info"} <= sim_service.BOOL_FLAGS
    assert not ({"include_depth", "include_camera_info"} & sim_service.PRIVILEGED_FLAGS)
    for bad in (1, "true", None):
        assert (
            rpc(loaded, "load_task", task="BananaInBowlTask", include_depth=bad)["error"]["code"] == "INVALID_REQUEST"
        )
        assert rpc(loaded, "reset", include_depth=bad)["error"]["code"] == "INVALID_REQUEST"
        assert rpc(loaded, "reset", include_camera_info=bad)["error"]["code"] == "INVALID_REQUEST"
    assert rpc(loaded, "reset")["ok"]
    actions = np.zeros((1, 8), np.float32)
    for bad in (1, "true", None):
        assert rpc(loaded, "get_state", include_depth=bad)["error"]["code"] == "INVALID_REQUEST"
        assert rpc(loaded, "get_state", include_camera_info=bad)["error"]["code"] == "INVALID_REQUEST"
        assert (
            rpc(loaded, "step_trajectory", actions=actions, include_depth=bad)["error"]["code"] == "INVALID_REQUEST"
        )
        assert (
            rpc(loaded, "step_trajectory", actions=actions, include_camera_info=bad)["error"]["code"]
            == "INVALID_REQUEST"
        )


def _import_real_camera_variation_module(monkeypatch):
    class FakeOffsetCfg:
        def __init__(self, pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"):
            self.pos = pos
            self.rot = rot
            self.convention = convention

    class FakeCameraCfg:
        OffsetCfg = FakeOffsetCfg

        def __init__(self, prim_path="", height=720, width=1280, data_types=None, spawn=None, offset=None):
            self.prim_path = prim_path
            self.height = height
            self.width = width
            self.data_types = list(data_types) if data_types is not None else ["rgb"]
            self.spawn = spawn
            self.offset = offset

    class FakeTiledCameraCfg(FakeCameraCfg):
        pass

    sim_mod = ModuleType("isaaclab.sim")
    sim_mod.PinholeCameraCfg = lambda **kwargs: SimpleNamespace(**kwargs)
    sensors_mod = ModuleType("isaaclab.sensors")
    sensors_mod.CameraCfg = FakeCameraCfg
    sensors_mod.TiledCameraCfg = FakeTiledCameraCfg
    utils_mod = ModuleType("isaaclab.utils")
    utils_mod.configclass = lambda cls: cls
    isaaclab_mod = ModuleType("isaaclab")
    isaaclab_mod.sim = sim_mod
    isaaclab_mod.sensors = sensors_mod
    isaaclab_mod.utils = utils_mod

    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.sensors", sensors_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.utils", utils_mod)
    monkeypatch.delitem(sys.modules, "robolab.variations.camera", raising=False)
    camera_mod = importlib.import_module("robolab.variations.camera")
    return camera_mod, FakeCameraCfg, FakeTiledCameraCfg


def test_robot_mounted_camera_cfg_detection_and_with_depth(monkeypatch):
    camera_mod, FakeCameraCfg, FakeTiledCameraCfg = _import_real_camera_variation_module(monkeypatch)

    class DroidStyleWristCamCfg:
        wrist_cam = FakeTiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/robot/Gripper/Robotiq_2F_85/base_link/wrist_cam",
            data_types=["rgb"],
            offset=FakeTiledCameraCfg.OffsetCfg(convention="opengl"),
        )

    class KinovaStyleWristCamCfg:
        wrist_cam = FakeTiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/robot/bracelet_link/wrist_cam",
            data_types=["rgb"],
            offset=FakeTiledCameraCfg.OffsetCfg(convention="world"),
        )

    class CustomHandCamCfg:
        hand_cam = FakeCameraCfg(
            prim_path="{ENV_REGEX_NS}/robot/flange/hand_cam",
            data_types=["rgb"],
            offset=FakeCameraCfg.OffsetCfg(convention="ros"),
        )

    class DualHandCamCfg:
        left_hand_cam = FakeTiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/robot/left_flange/left_hand_cam",
            data_types=["rgb"],
        )
        right_hand_cam = FakeTiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/robot/right_flange/right_hand_cam",
            data_types=["rgb"],
        )

    class StandLookalikeCamCfg:
        stand_cam = FakeTiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/robot_stand/stand_cam",
            data_types=["rgb"],
        )

    for scene_cls in (
        camera_mod.OverShoulderLeftCameraCfg,
        camera_mod.OverShoulderRightCameraCfg,
        camera_mod.HeadCameraCfg,
        StandLookalikeCamCfg,
    ):
        assert camera_mod.is_robot_mounted_camera_cfg(scene_cls) is False
        assert camera_mod.robot_mounted_camera_names(scene_cls) == []
        wrapped = camera_mod.with_depth(scene_cls)
        assert camera_mod.is_robot_mounted_camera_cfg(wrapped) is False

    for mounted_cls, expected_names in (
        (DroidStyleWristCamCfg, ["wrist_cam"]),
        (KinovaStyleWristCamCfg, ["wrist_cam"]),
        (CustomHandCamCfg, ["hand_cam"]),
        (DualHandCamCfg, ["left_hand_cam", "right_hand_cam"]),
    ):
        assert camera_mod.is_robot_mounted_camera_cfg(mounted_cls) is True
        assert camera_mod.robot_mounted_camera_names(mounted_cls) == expected_names
        wrapped = camera_mod.with_depth(mounted_cls)
        assert camera_mod.is_robot_mounted_camera_cfg(wrapped) is True
        assert camera_mod.robot_mounted_camera_names(wrapped) == expected_names
        for attr in expected_names:
            assert getattr(mounted_cls(), attr).data_types == ["rgb"]
            assert getattr(wrapped(), attr).data_types == ["rgb", "depth"]


def test_load_task_include_depth_cameras_and_filter(monkeypatch, tmp_path):
    calls, fake_cfg = _install_fake_load_task_deps(monkeypatch, tmp_path)
    camera_mod, _, FakeTiledCameraCfg = _import_real_camera_variation_module(monkeypatch)
    original_wrist_cam = FakeTiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/robot/Gripper/Robotiq_2F_85/base_link/wrist_cam",
        data_types=["rgb"],
        offset=FakeTiledCameraCfg.OffsetCfg(convention="opengl"),
    )
    fake_cfg.scene.wrist_cam = original_wrist_cam
    fake_cfg.observations = SimpleNamespace(image_obs="initial")

    class FakeWristCam:
        wrist_cam = original_wrist_cam

    def fake_generate_image_obs(cams):
        calls["generate_image_obs"] = list(cams)
        return lambda: ("rebuilt_image_obs", list(cams))

    monkeypatch.setitem(
        sys.modules,
        "robolab.registrations.droid.camera_presets",
        SimpleNamespace(
            WRIST_LEFT_RIGHT=[
                camera_mod.OverShoulderLeftCameraCfg,
                camera_mod.OverShoulderRightCameraCfg,
                FakeWristCam,
            ],
            LEFT_RIGHT=[
                camera_mod.OverShoulderLeftCameraCfg,
                camera_mod.OverShoulderRightCameraCfg,
            ],
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "robolab.core.observations.observation_utils",
        SimpleNamespace(generate_image_obs_from_cameras=fake_generate_image_obs),
    )

    rgb_cams = ["over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam"]
    depth_terms = []
    for cam in rgb_cams:
        depth_terms.extend([cam, f"{cam}_depth", f"{cam}_pos", f"{cam}_quat", f"{cam}_K"])
    orig_create_env = sys.modules["robolab.core.environments.runtime"].create_env

    def create_env_with_terms(cfg, **kwargs):
        env, out_cfg = orig_create_env(cfg, **kwargs)
        env.observation_manager.active_terms["image_obs"] = (
            list(depth_terms) if calls["register"].get("lazy_sensor_update") is False else list(rgb_cams)
        )
        return env, out_cfg

    monkeypatch.setattr(sys.modules["robolab.core.environments.runtime"], "create_env", create_env_with_terms)

    svc = SimService()
    resp_default = rpc(svc, "load_task", task="BananaInBowlTask", output_dir=str(tmp_path))
    assert resp_default["ok"] is True
    assert resp_default["data"]["include_depth"] is False
    assert resp_default["data"]["cameras"] == rgb_cams
    assert calls["register"]["cameras"] == [
        camera_mod.OverShoulderLeftCameraCfg,
        camera_mod.OverShoulderRightCameraCfg,
        FakeWristCam,
    ]
    assert "lazy_sensor_update" not in calls["register"]
    assert "generate_image_obs" not in calls
    assert original_wrist_cam.data_types == ["rgb"]

    calls.clear()
    resp_depth = rpc(svc, "load_task", task="BananaInBowlTask", output_dir=str(tmp_path), include_depth=True)
    assert resp_depth["ok"] is True
    assert svc.include_depth is True
    assert resp_depth["data"]["include_depth"] is True
    assert rpc(svc, "get_env_meta")["data"]["include_depth"] is True
    assert resp_depth["data"]["cameras"] == rgb_cams
    assert svc.cameras == rgb_cams
    registered_cams = calls["register"]["cameras"]
    assert [c.__name__ for c in registered_cams] == [
        "OverShoulderLeftCameraCfgWithDepth",
        "OverShoulderRightCameraCfgWithDepth",
        "FakeWristCamWithDepth",
    ]
    scene_filtered = [c for c in registered_cams if not camera_mod.is_robot_mounted_camera_cfg(c)]
    assert [c.__name__ for c in scene_filtered] == [
        "OverShoulderLeftCameraCfgWithDepth",
        "OverShoulderRightCameraCfgWithDepth",
    ]
    assert calls["register"]["lazy_sensor_update"] is False
    assert original_wrist_cam.data_types == ["rgb"]
    assert fake_cfg.scene.wrist_cam is not original_wrist_cam
    assert fake_cfg.scene.wrist_cam.data_types == ["rgb", "depth"]
    assert calls["generate_image_obs"] == registered_cams
    assert fake_cfg.observations.image_obs == ("rebuilt_image_obs", registered_cams)

    calls.clear()
    fake_cfg.observations.image_obs = "initial"
    resp_no_wrist = rpc(
        svc,
        "load_task",
        task="BananaInBowlTask",
        camera_preset="LEFT_RIGHT",
        output_dir=str(tmp_path),
        include_depth=True,
    )
    assert resp_no_wrist["ok"] is True
    assert [c.__name__ for c in calls["register"]["cameras"]] == [
        "OverShoulderLeftCameraCfgWithDepth",
        "OverShoulderRightCameraCfgWithDepth",
    ]
    assert calls["register"]["lazy_sensor_update"] is False
    assert "generate_image_obs" not in calls

    assert rpc(svc, "close_task")["ok"] is True
    assert svc.include_depth is False


def test_load_task_include_depth_non_droid_robot_mounted_cameras(monkeypatch, tmp_path):
    calls, fake_cfg = _install_fake_load_task_deps(monkeypatch, tmp_path)
    camera_mod, FakeCameraCfg, FakeTiledCameraCfg = _import_real_camera_variation_module(monkeypatch)
    original_kinova_cam = FakeTiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/robot/bracelet_link/wrist_cam",
        data_types=["rgb"],
        offset=FakeTiledCameraCfg.OffsetCfg(convention="world"),
    )
    original_hand_cam = FakeCameraCfg(
        prim_path="{ENV_REGEX_NS}/robot/flange/hand_cam",
        data_types=["rgb"],
        offset=FakeCameraCfg.OffsetCfg(convention="ros"),
    )
    fake_cfg.scene.wrist_cam = original_kinova_cam
    fake_cfg.scene.hand_cam = original_hand_cam
    fake_cfg.observations = SimpleNamespace(image_obs="initial")

    class KinovaWristCameraCfg:
        wrist_cam = original_kinova_cam

    class CustomHandCameraCfg:
        hand_cam = original_hand_cam

    def fake_generate_image_obs(cams):
        calls["generate_image_obs"] = list(cams)
        return lambda: ("rebuilt_image_obs", list(cams))

    monkeypatch.setitem(
        sys.modules,
        "robolab.registrations.droid.camera_presets",
        SimpleNamespace(
            KINOVA_CUSTOM=[camera_mod.OverShoulderLeftCameraCfg, KinovaWristCameraCfg, CustomHandCameraCfg]
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "robolab.core.observations.observation_utils",
        SimpleNamespace(generate_image_obs_from_cameras=fake_generate_image_obs),
    )

    rgb_cams = ["over_shoulder_left_camera", "wrist_cam", "hand_cam"]
    depth_terms = []
    for cam in rgb_cams:
        depth_terms.extend([cam, f"{cam}_depth", f"{cam}_pos", f"{cam}_quat", f"{cam}_K"])
    orig_create_env = sys.modules["robolab.core.environments.runtime"].create_env

    def create_env_with_terms(cfg, **kwargs):
        env, out_cfg = orig_create_env(cfg, **kwargs)
        env.observation_manager.active_terms["image_obs"] = list(depth_terms)
        return env, out_cfg

    monkeypatch.setattr(sys.modules["robolab.core.environments.runtime"], "create_env", create_env_with_terms)

    svc = SimService()
    resp = rpc(
        svc,
        "load_task",
        task="BananaInBowlTask",
        camera_preset="KINOVA_CUSTOM",
        output_dir=str(tmp_path),
        include_depth=True,
    )
    assert resp["ok"] is True
    assert resp["data"]["cameras"] == rgb_cams
    registered = calls["register"]["cameras"]
    assert [c.__name__ for c in registered] == [
        "OverShoulderLeftCameraCfgWithDepth",
        "KinovaWristCameraCfgWithDepth",
        "CustomHandCameraCfgWithDepth",
    ]
    assert [c.__name__ for c in registered if not camera_mod.is_robot_mounted_camera_cfg(c)] == [
        "OverShoulderLeftCameraCfgWithDepth"
    ]
    assert original_kinova_cam.data_types == ["rgb"]
    assert original_hand_cam.data_types == ["rgb"]
    assert fake_cfg.scene.wrist_cam is not original_kinova_cam
    assert fake_cfg.scene.hand_cam is not original_hand_cam
    assert fake_cfg.scene.wrist_cam.data_types == ["rgb", "depth"]
    assert fake_cfg.scene.hand_cam.data_types == ["rgb", "depth"]
    assert calls["generate_image_obs"] == registered


def test_camera_info_reads_offset_convention_and_validates(loaded):
    svc = loaded
    svc.include_depth = True
    svc.cameras = ["wrist_cam", "hand_cam", "fallback_cam", "sensor_fallback_cam"]
    image_obs = {}
    for cam in svc.cameras:
        image_obs[cam] = np.zeros((1, 2, 4, 3), dtype=np.uint8)
        image_obs[f"{cam}_depth"] = np.ones((1, 2, 4, 1), dtype=np.float32)
        image_obs[f"{cam}_K"] = np.eye(3, dtype=np.float32)[None]
        image_obs[f"{cam}_pos"] = np.zeros((1, 3), dtype=np.float32)
        image_obs[f"{cam}_quat"] = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    raw = dict(
        proprio_obs={"arm_joint_pos": np.zeros((1, 7), np.float32)},
        image_obs=image_obs,
    )
    svc.env.reset.return_value = raw, {}
    svc.cfg = SimpleNamespace(
        scene=SimpleNamespace(
            wrist_cam=SimpleNamespace(offset=SimpleNamespace(convention="world")),
            hand_cam=SimpleNamespace(offset=SimpleNamespace(convention="ros")),
            fallback_cam=SimpleNamespace(offset=None),
        )
    )
    svc.env.scene = SimpleNamespace(
        sensors={
            "sensor_fallback_cam": SimpleNamespace(
                cfg=SimpleNamespace(offset=SimpleNamespace(convention="opengl"))
            )
        }
    )

    resp = rpc(svc, "reset", include_images=False, include_camera_info=True)
    assert resp["ok"] is True
    infos = resp["data"]["obs"]["camera_info"]
    assert infos["wrist_cam"]["convention"] == "world"
    assert infos["hand_cam"]["convention"] == "ros"
    assert infos["fallback_cam"]["convention"] == "opengl"
    assert infos["sensor_fallback_cam"]["convention"] == "opengl"
    assert all(infos[cam]["frame"] == "env-local" for cam in svc.cameras)

    svc.cfg.scene.hand_cam = SimpleNamespace(offset=SimpleNamespace(convention="opencv"))
    with pytest.raises(ValueError, match="Unsupported camera offset convention"):
        svc._camera_info("hand_cam")
    bad_resp = rpc(svc, "get_state", include_images=False, include_camera_info=True)
    assert bad_resp["ok"] is False and bad_resp["error"]["code"] == "INTERNAL_ERROR"


def test_depth_not_enabled_error_has_no_side_effects(loaded):
    svc = loaded
    assert svc.include_depth is False
    for flag in ("include_depth", "include_camera_info"):
        resp = rpc(svc, "reset", **{flag: True})
        assert resp["ok"] is False and resp["error"]["code"] == "DEPTH_NOT_ENABLED"
    assert svc.env.reset.call_count == 0
    assert svc.raw_obs is None

    assert rpc(svc, "reset")["ok"] is True
    actions = np.ones((2, 8), np.float32)
    for flag in ("include_depth", "include_camera_info"):
        assert rpc(svc, "get_state", **{flag: True})["error"]["code"] == "DEPTH_NOT_ENABLED"
        assert rpc(svc, "step_trajectory", actions=actions, **{flag: True})["error"]["code"] == "DEPTH_NOT_ENABLED"
    assert svc._advance.call_count == 0
    assert svc.steps == 0


def test_unprivileged_depth_and_camera_info_contract(loaded):
    svc = loaded
    svc.privileged = False
    svc.include_depth = True
    height, width = 2, 4
    image_obs = {}
    expected_depths = {}
    expected_infos = {}
    for idx, cam in enumerate(svc.cameras):
        image_obs[cam] = np.full((1, height, width, 4), idx + 1, dtype=np.uint8)
        depth_hw = np.full((height, width), 0.5 + 0.25 * idx, dtype=np.float32)
        image_obs[f"{cam}_depth"] = depth_hw[None, :, :, None]
        k_mat = np.array([[500.0 + idx, 0.0, 2.0], [0.0, 500.0 + idx, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        pos = np.array([0.1 * idx, -0.2, 0.7], dtype=np.float32)
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        image_obs[f"{cam}_K"] = k_mat[None]
        image_obs[f"{cam}_pos"] = pos[None]
        image_obs[f"{cam}_quat"] = quat[None]
        expected_depths[cam] = depth_hw
        expected_infos[cam] = dict(K=k_mat, pos=pos, quat_wxyz=quat)

    raw = dict(
        proprio_obs={"arm_joint_pos": np.zeros((1, 7), np.float32)},
        image_obs=image_obs,
        object_state_obs={"secret": True},
    )
    svc.env.reset.return_value = raw, {}
    svc._advance.return_value = raw, False, False

    reset_resp = rpc(svc, "reset", include_images=True, include_depth=True, include_camera_info=True)
    assert reset_resp["ok"] is True
    reset_data = reset_resp["data"]
    assert "privileged" not in reset_data
    assert set(reset_data["obs"]) == {"proprio", "images", "depths", "camera_info"}
    assert set(reset_data["obs"]["images"]) == set(svc.cameras)
    assert set(reset_data["obs"]["depths"]) == set(svc.cameras)
    assert set(reset_data["obs"]["camera_info"]) == set(svc.cameras)
    assert set(svc.writers) == set(svc.cameras)

    actions = np.ones((2, 8), np.float32)
    step_resp = rpc(
        svc,
        "step_trajectory",
        actions=actions,
        include_images=False,
        include_depth=True,
        include_camera_info=True,
    )
    assert step_resp["ok"] is True
    step_data = step_resp["data"]
    assert "privileged" not in step_data
    assert set(step_data["obs"]) == {"proprio", "depths", "camera_info"}
    for cam in svc.cameras:
        assert svc.writers[cam].write.call_count == 2
        written_frame = svc.writers[cam].write.call_args.args[0]
        assert written_frame.shape == (height, width, 3) and written_frame.dtype == np.uint8

    state_resp = rpc(svc, "get_state", include_images=True, include_depth=True, include_camera_info=True)
    assert state_resp["ok"] is True
    assert "privileged" not in state_resp["data"]
    codec = MsgPackNumpy()
    roundtrip = codec.unpack(codec.pack(state_resp["data"]))
    for cam in svc.cameras:
        rgb = roundtrip["obs"]["images"][cam]
        assert rgb.shape == (height, width, 3) and rgb.dtype == np.uint8
        depth = roundtrip["obs"]["depths"][cam]
        assert depth.shape == (height, width) and depth.dtype == np.float32
        np.testing.assert_array_equal(depth, expected_depths[cam])
        info = roundtrip["obs"]["camera_info"][cam]
        assert set(info) == {"K", "pos", "quat_wxyz", "frame", "convention", "height", "width"}
        assert info["K"].shape == (3, 3) and info["K"].dtype == np.float32
        assert info["pos"].shape == (3,) and info["pos"].dtype == np.float32
        assert info["quat_wxyz"].shape == (4,) and info["quat_wxyz"].dtype == np.float32
        np.testing.assert_array_equal(info["K"], expected_infos[cam]["K"])
        np.testing.assert_array_equal(info["pos"], expected_infos[cam]["pos"])
        np.testing.assert_array_equal(info["quat_wxyz"], expected_infos[cam]["quat_wxyz"])
        assert info["frame"] == "env-local"
        assert info["convention"] == "opengl"
        assert type(info["height"]) is int and info["height"] == height
        assert type(info["width"]) is int and info["width"] == width

    assert set(rpc(svc, "get_state", include_images=False, include_depth=True)["data"]["obs"]) == {"proprio", "depths"}
    assert set(rpc(svc, "get_state", include_images=False, include_camera_info=True)["data"]["obs"]) == {
        "proprio",
        "camera_info",
    }
    assert set(rpc(svc, "get_state")["data"]["obs"]) == {"proprio", "images"}
    svc._privileged.assert_not_called()


def test_robot_adapter_registry_and_validation():
    droid = get_robot_adapter("droid")
    assert isinstance(droid, DroidRobotAdapter)
    assert isinstance(droid, RobotAdapter)
    assert droid.name == "droid"
    assert list(droid.arm_joints) == [f"panda_joint{i}" for i in range(1, 8)]
    assert droid.action_spec()["dim"] == 8

    with pytest.raises(ValueError, match="Unknown robot adapter"):
        get_robot_adapter("nonexistent_robot")
    with pytest.raises(ValueError, match="Unknown robot adapter"):
        SimService(robot="nonexistent_robot")
    with pytest.raises(ValueError, match="already registered"):
        register_robot_adapter(DroidRobotAdapter())


def test_custom_robot_adapter_dispatches_hand_cam_and_non_opengl_conventions(monkeypatch, tmp_path):
    calls, fake_cfg = _install_fake_load_task_deps(monkeypatch, tmp_path)
    camera_mod, FakeCameraCfg, FakeTiledCameraCfg = _import_real_camera_variation_module(monkeypatch)
    monkeypatch.setitem(sys.modules, "robolab.registrations.droid.camera_presets", None)
    monkeypatch.setitem(sys.modules, "robolab.registrations.droid.auto_env_registrations_jointpos", None)
    monkeypatch.setitem(sys.modules, "robolab.robots.droid", None)

    original_hand_cam = FakeCameraCfg(
        prim_path="{ENV_REGEX_NS}/robot/flange/hand_cam",
        data_types=["rgb"],
        offset=FakeCameraCfg.OffsetCfg(convention="ros"),
    )
    original_top_cam = FakeTiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/top_cam",
        data_types=["rgb"],
        offset=FakeTiledCameraCfg.OffsetCfg(convention="world"),
    )
    fake_cfg.scene.hand_cam = original_hand_cam
    fake_cfg.scene.top_cam = original_top_cam
    fake_cfg.observations = SimpleNamespace(image_obs="initial")

    class CustomHandCamCfg:
        hand_cam = original_hand_cam

    class CustomTopCamCfg:
        top_cam = original_top_cam

    adapter_calls = {}

    class CustomFlexivMockAdapter:
        name = "custom_arm"
        arm_joints = tuple(f"arm_joint{i}" for i in range(1, 7))
        default_camera_preset = "HAND_TOP"
        control_hz = 20.0
        step_dt = 0.05

        def action_spec(self):
            return {
                "mode": "joint_position",
                "dim": 7,
                "arm_dof": 6,
                "gripper_dim": 1,
                "gripper_threshold": 0.5,
                "joint_names": list(self.arm_joints),
            }

        def resolve_camera_preset(self, camera_preset):
            adapter_calls["preset"] = camera_preset
            if camera_preset != "HAND_TOP":
                raise ValueError(f"Unknown custom_arm camera preset: {camera_preset!r}")
            return [CustomHandCamCfg, CustomTopCamCfg]

        def register_envs(self, *, task_dirs, task, cameras, include_depth=False):
            registered = [camera_mod.with_depth(cam) for cam in cameras] if include_depth else list(cameras)
            adapter_calls["register_envs"] = dict(
                task_dirs=task_dirs, task=task, cameras=registered, include_depth=include_depth
            )
            return registered

        def enable_robot_mounted_camera_depth(self, cfg, cameras):
            mounted = [
                name
                for cam in cameras
                if camera_mod.is_robot_mounted_camera_cfg(cam)
                for name in camera_mod.robot_mounted_camera_names(cam)
            ]
            adapter_calls["mounted_depth"] = list(mounted)
            for cam_name in mounted:
                sensor_cfg = copy.deepcopy(getattr(cfg.scene, cam_name))
                if "depth" not in sensor_cfg.data_types:
                    sensor_cfg.data_types = [*sensor_cfg.data_types, "depth"]
                setattr(cfg.scene, cam_name, sensor_cfg)
            cfg.observations.image_obs = ("custom_image_obs", list(cameras))

        def camera_convention(self, cfg, env, camera):
            return resolve_camera_convention(cfg, env, camera)

    cams = ["hand_cam", "top_cam"]
    height, width = 2, 4
    expected_depths = {
        "hand_cam": np.full((height, width), 0.42, dtype=np.float32),
        "top_cam": np.full((height, width), 1.25, dtype=np.float32),
    }
    image_obs = {}
    for cam in cams:
        image_obs[cam] = np.zeros((1, height, width, 3), dtype=np.uint8)
        image_obs[f"{cam}_depth"] = expected_depths[cam][None, :, :, None]
        image_obs[f"{cam}_K"] = np.eye(3, dtype=np.float32)[None]
        image_obs[f"{cam}_pos"] = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
        image_obs[f"{cam}_quat"] = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    raw = dict(proprio_obs={"arm_joint_pos": np.zeros((1, 6), np.float32)}, image_obs=image_obs)

    orig_create_env = sys.modules["robolab.core.environments.runtime"].create_env

    def create_custom_env(cfg, **kwargs):
        env, out_cfg = orig_create_env(cfg, **kwargs)
        env.observation_manager.active_terms["image_obs"] = [
            "hand_cam",
            "hand_cam_depth",
            "hand_cam_pos",
            "hand_cam_quat",
            "hand_cam_K",
            "top_cam",
            "top_cam_depth",
            "top_cam_pos",
            "top_cam_quat",
            "top_cam_K",
        ]
        env.all_terminated = False
        env.termination_manager = SimpleNamespace(terminated=[False])
        env.recorder_manager = Mock(active_terms=[])
        env.reset_eval_state = Mock()
        env.reset = Mock(return_value=(raw, {}))
        return env, out_cfg

    monkeypatch.setattr(sys.modules["robolab.core.environments.runtime"], "create_env", create_custom_env)

    adapter = CustomFlexivMockAdapter()
    assert isinstance(adapter, RobotAdapter)
    register_robot_adapter(adapter)
    try:
        svc = SimService(robot="custom_arm")
        svc._advance = Mock(return_value=(raw, False, False))
        svc._video_writer = Mock(side_effect=lambda path: Mock())

        hs = svc.handshake()
        assert hs["robot"] == "custom_arm"
        assert hs["action_dim"] == 7
        assert hs["control_hz"] == 20.0
        assert hs["step_dt"] == 0.05

        bad_preset = rpc(svc, "load_task", task="CustomBenchTask", camera_preset="WRIST_LEFT_RIGHT")
        assert bad_preset["ok"] is False and bad_preset["error"]["code"] == "INVALID_REQUEST"

        load_resp = rpc(svc, "load_task", task="CustomBenchTask", output_dir=str(tmp_path), include_depth=True)
        assert load_resp["ok"] is True
        assert adapter_calls["preset"] == "HAND_TOP"
        assert adapter_calls["mounted_depth"] == ["hand_cam"]
        assert original_hand_cam.data_types == ["rgb"]
        assert fake_cfg.scene.hand_cam.data_types == ["rgb", "depth"]
        assert load_resp["data"]["cameras"] == cams
        assert load_resp["data"]["action_spec"]["dim"] == 7
        assert load_resp["data"]["action_spec"]["joint_names"] == [f"arm_joint{i}" for i in range(1, 7)]

        reset_resp = rpc(svc, "reset", include_images=True, include_depth=True, include_camera_info=True)
        assert reset_resp["ok"] is True
        obs = reset_resp["data"]["obs"]
        np.testing.assert_array_equal(obs["depths"]["hand_cam"], expected_depths["hand_cam"])
        np.testing.assert_array_equal(obs["depths"]["top_cam"], expected_depths["top_cam"])
        assert obs["camera_info"]["hand_cam"]["convention"] == "ros"
        assert obs["camera_info"]["top_cam"]["convention"] == "world"
        assert obs["camera_info"]["hand_cam"]["frame"] == "env-local"
        assert obs["camera_info"]["top_cam"]["frame"] == "env-local"

        bad_step = rpc(svc, "step_trajectory", actions=np.zeros((2, 8), np.float32))
        assert bad_step["ok"] is False and bad_step["error"]["code"] == "INVALID_ACTION_SHAPE"
        svc._advance.assert_not_called()

        ok_step = rpc(
            svc,
            "step_trajectory",
            actions=np.zeros((2, 7), np.float32),
            include_depth=True,
            include_camera_info=True,
        )
        assert ok_step["ok"] is True
        assert ok_step["data"]["steps_executed"] == 2
        assert ok_step["data"]["obs"]["camera_info"]["hand_cam"]["convention"] == "ros"
        assert ok_step["data"]["obs"]["camera_info"]["top_cam"]["convention"] == "world"
    finally:
        unregister_robot_adapter("custom_arm")


def test_eval_module_line_count_ratchet():
    eval_dir = Path(sim_service.__file__).resolve().parent
    sim_service_lines = len((eval_dir / "sim_service.py").read_text(encoding="utf-8").splitlines())
    assert sim_service_lines <= 903, (
        f"robolab/eval/sim_service.py grew to {sim_service_lines} lines (ratchet ceiling: 903); "
        "extract new responsibilities into dedicated robolab/eval/ modules"
    )
    for py_file in sorted(eval_dir.rglob("*.py")):
        if py_file.name == "sim_service.py":
            continue
        line_count = len(py_file.read_text(encoding="utf-8").splitlines())
        rel = py_file.relative_to(eval_dir)
        assert line_count <= 450, f"robolab/eval/{rel} has {line_count} lines (ceiling: 450)"


def _quat_wxyz_to_rotmat(quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _camera_rotmat_to_ros(quat_wxyz, convention):
    rot = _quat_wxyz_to_rotmat(quat_wxyz)
    if convention == "ros":
        return rot
    if convention == "opengl":
        return rot @ np.diag([1.0, -1.0, -1.0])
    if convention == "world":
        r_ros_in_world = np.array(
            [
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        return rot @ r_ros_in_world
    raise AssertionError(f"Unexpected convention: {convention}")


def test_sim_v1_get_state_fixture_schema_and_convention_variants():
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "sim_v1_get_state_sample.json"
    raw_text = fixture_path.read_text(encoding="utf-8")
    assert len(raw_text) < 64_000
    payload = json.loads(raw_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON: {c}")))

    assert payload["provenance"]["protocol_version"] == "robolab.sim.v1"
    assert payload["provenance"]["robot"] == "droid"
    assert payload["provenance"]["task"] == "BananaInBowlTask"

    handshake = payload["handshake"]
    assert handshake == SimService().handshake()

    env_meta = payload["env_meta"]
    assert env_meta["privileged"] is False
    assert "scene_usd_path" not in env_meta
    assert env_meta["include_depth"] is True
    assert env_meta["action_spec"] == DroidRobotAdapter().action_spec()
    cameras = env_meta["cameras"]
    assert cameras == ["over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam"]

    get_state = payload["get_state"]
    assert get_state["ok"] is True
    data = get_state["data"]
    assert "privileged" not in data
    obs = data["obs"]
    assert set(obs) == {"proprio", "images", "depths", "camera_info"}
    assert "arm_joint_pos" in obs["proprio"]
    assert obs["proprio"]["arm_joint_pos"]["shape"] == [7]
    assert obs["proprio"]["arm_joint_pos"]["dtype"] == "float32"

    expected_ci_keys = {"K", "pos", "quat_wxyz", "frame", "convention", "height", "width"}
    for cam in cameras:
        img = np.asarray(obs["images"][cam]["data"], dtype=np.uint8)
        assert img.shape == tuple(obs["images"][cam]["shape"]) and img.ndim == 3 and img.shape[2] == 3
        depth = np.asarray(obs["depths"][cam]["data"], dtype=np.float32)
        assert depth.shape == tuple(obs["depths"][cam]["shape"]) and depth.ndim == 2
        assert np.isfinite(depth).all() and float(depth.min()) > 0.0
        ci = obs["camera_info"][cam]
        assert set(ci) == expected_ci_keys
        assert ci["frame"] == "env-local"
        assert ci["convention"] == "opengl"
        assert np.asarray(ci["K"]).shape == (3, 3)
        assert np.asarray(ci["pos"]).shape == (3,)
        quat = np.asarray(ci["quat_wxyz"], dtype=np.float64)
        assert quat.shape == (4,)
        np.testing.assert_allclose(np.linalg.norm(quat), 1.0, atol=1e-5)

    variant = payload["non_default_convention_variant"]
    variant_ci = variant["camera_info"]
    assert "hand_cam" in variant_ci
    assert variant_ci["hand_cam"]["convention"] == "ros"
    assert variant_ci["over_shoulder_left_camera"]["convention"] == "world"
    assert variant_ci["over_shoulder_right_camera"]["convention"] == "ros"
    for alias, base_cam in variant["camera_mapping"].items():
        v_ci = variant_ci[alias]
        b_ci = obs["camera_info"][base_cam]
        assert set(v_ci) == expected_ci_keys
        assert v_ci["convention"] in CAMERA_CONVENTIONS and v_ci["convention"] != "opengl"
        assert v_ci["frame"] == b_ci["frame"] == "env-local"
        assert v_ci["pos"] == b_ci["pos"]
        assert v_ci["K"] == b_ci["K"]
        r_variant = _camera_rotmat_to_ros(v_ci["quat_wxyz"], v_ci["convention"])
        r_base = _camera_rotmat_to_ros(b_ci["quat_wxyz"], b_ci["convention"])
        np.testing.assert_allclose(r_variant, r_base, atol=1e-5)


def test_grasp_annotations_schema_templates_and_normalization(tmp_path):
    yaml_text = """
schema_version: 1
templates:
  basic_block_47mm:
    grasps:
      - grasp_point_local: [0.0, 0.0, 0.0]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [0.0, 1.0, 0.0]
        width_m: 0.047
        score: 0.9
        tags: ["top", "y_axis"]
      - grasp_point_local: [0.0, 0.0, 0.0]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.047
        pregrasp_offset_m: 0.09
        score: 1.0
        symmetric_180: true
        tags: ["top", "x_axis"]
assets:
  objects/basic/red_block.usd:
    template: basic_block_47mm
  objects/basic/blue_block.usd:
    template: basic_block_47mm
    grasps:
      - grasp_point_local: [0.0, 0.0, 0.01]
        approach_dir_local: [0.7071, 0.0, -0.7071]
        closing_axis_local: [0.0, 1.0, 0.0]
        width_m: 0.047
        score: 0.95
        symmetric_180: false
        tags: ["angled"]
  objects/ycb/mug.usd:
    grasps:
      - grasp_point_local: [0.04, 0.0, 0.03]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.014
"""
    ann_file = tmp_path / "grasp_annotations.yaml"
    ann_file.write_text(yaml_text, encoding="utf-8")

    lib = grasp_annotations.load_grasp_annotations(ann_file)
    assert len(lib) == 3
    assert "objects/basic/red_block.usd" in lib
    assert "objects/ycb/unknown.usd" not in lib

    red = lib.get_local_grasps("objects/basic/red_block.usd")
    assert [g["score"] for g in red] == [1.0, 0.9]
    assert red[0]["pregrasp_offset_m"] == pytest.approx(0.09)
    assert red[1]["pregrasp_offset_m"] == pytest.approx(grasp_annotations.DEFAULT_PREGRASP_OFFSET_M)
    assert red[0]["tags"] == ["top", "x_axis"]

    blue = lib.get_local_grasps("objects/basic/blue_block.usd")
    assert [g["score"] for g in blue] == [1.0, 0.95, 0.9]
    angled = blue[1]
    assert angled["symmetric_180"] is False
    approach = np.asarray(angled["approach_dir_local"], dtype=np.float64)
    closing = np.asarray(angled["closing_axis_local"], dtype=np.float64)
    np.testing.assert_allclose(np.linalg.norm(approach), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(closing), 1.0, atol=1e-12)
    assert abs(float(np.dot(approach, closing))) < 1e-12

    mug = lib.get_local_grasps("objects/ycb/mug.usd")
    assert len(mug) == 1
    assert mug[0]["pregrasp_offset_m"] == pytest.approx(0.08)
    assert mug[0]["score"] == pytest.approx(1.0)
    assert mug[0]["symmetric_180"] is True
    assert mug[0]["tags"] == []

    mug[0]["grasp_point_local"][0] = 999.0
    mug[0]["tags"].append("mutated")
    fresh = lib.get_local_grasps("objects/ycb/mug.usd")
    assert fresh[0]["grasp_point_local"][0] == pytest.approx(0.04)
    assert fresh[0]["tags"] == []

    assert lib.get_local_grasps(None) == []
    assert lib.get_local_grasps("") == []
    assert lib.get_local_grasps("objects/unannotated.usd") == []

    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        grasp_annotations.load_grasp_annotations(missing)
    empty = grasp_annotations.load_grasp_annotations(missing, allow_missing=True)
    assert len(empty) == 0
    assert empty.get_local_grasps("objects/ycb/mug.usd") == []


@pytest.mark.parametrize(
    "raw_doc",
    [
        {"schema_version": 2, "assets": {}},
        {"schema_version": True, "assets": {}},
        {"schema_version": 1, "extra_root": {}},
        {"schema_version": 1, "templates": {"t": {"grasps": []}}},
        {"schema_version": 1, "assets": {"assets/objects/ycb/mug.usd": {"grasps": []}}},
        {"schema_version": 1, "assets": {"../objects/ycb/mug.usd": {"grasps": []}}},
        {"schema_version": 1, "assets": {"objects\\ycb\\mug.usd": {"grasps": []}}},
        {"schema_version": 1, "assets": {"objects/ycb/mug.usd": {}}},
        {"schema_version": 1, "assets": {"objects/ycb/mug.usd": {"template": "missing"}}},
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [0.0, 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -1.0],
                            "closing_axis_local": [1.0, 0.0, 0.0],
                            "width_m": 0.02,
                            "unexpected_key": 1,
                        }
                    ]
                }
            },
        },
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [float("nan"), 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -1.0],
                            "closing_axis_local": [1.0, 0.0, 0.0],
                            "width_m": 0.02,
                        }
                    ]
                }
            },
        },
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [0.0, 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -2.0],
                            "closing_axis_local": [1.0, 0.0, 0.0],
                            "width_m": 0.02,
                        }
                    ]
                }
            },
        },
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [0.0, 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -1.0],
                            "closing_axis_local": [0.99995, 0.0, -0.01],
                            "width_m": 0.02,
                        }
                    ]
                }
            },
        },
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [0.0, 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -1.0],
                            "closing_axis_local": [1.0, 0.0, 0.0],
                            "width_m": 0.0,
                        }
                    ]
                }
            },
        },
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [0.0, 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -1.0],
                            "closing_axis_local": [1.0, 0.0, 0.0],
                            "width_m": True,
                        }
                    ]
                }
            },
        },
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [0.0, 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -1.0],
                            "closing_axis_local": [1.0, 0.0, 0.0],
                            "width_m": 0.02,
                            "pregrasp_offset_m": -0.01,
                        }
                    ]
                }
            },
        },
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [0.0, 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -1.0],
                            "closing_axis_local": [1.0, 0.0, 0.0],
                            "width_m": 0.02,
                            "symmetric_180": 1,
                        }
                    ]
                }
            },
        },
        {
            "schema_version": 1,
            "assets": {
                "objects/ycb/mug.usd": {
                    "grasps": [
                        {
                            "grasp_point_local": [0.0, 0.0, 0.0],
                            "approach_dir_local": [0.0, 0.0, -1.0],
                            "closing_axis_local": [1.0, 0.0, 0.0],
                            "width_m": 0.02,
                            "tags": [" ok "],
                        }
                    ]
                }
            },
        },
    ],
)
def test_grasp_annotations_rejects_invalid_entries(raw_doc):
    with pytest.raises(ValueError):
        grasp_annotations.parse_grasp_annotations(raw_doc)


def test_grasp_annotations_rejects_duplicate_yaml_keys(tmp_path):
    dup_file = tmp_path / "dup.yaml"
    dup_file.write_text(
        """
schema_version: 1
assets:
  objects/ycb/mug.usd:
    grasps:
      - grasp_point_local: [0.0, 0.0, 0.0]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.02
  objects/ycb/mug.usd:
    grasps:
      - grasp_point_local: [0.0, 0.0, 0.0]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.03
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        grasp_annotations.load_grasp_annotations(dup_file)


def test_build_scene_meshes_attaches_local_grasps_and_msgpack_roundtrip(loaded, monkeypatch, tmp_path):
    assets_dir = tmp_path / "assets"
    ann_path = assets_dir / "objects" / "grasp_annotations.yaml"
    ann_path.parent.mkdir(parents=True)
    ann_path.write_text(
        """
schema_version: 1
templates:
  basic_block_47mm:
    grasps:
      - grasp_point_local: [0.0, 0.0, 0.0]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.047
        pregrasp_offset_m: 0.08
        score: 1.0
        symmetric_180: true
        tags: ["top", "x_axis"]
assets:
  objects/basic/red_block.usd:
    template: basic_block_47mm
  objects/basic/blue_block.usd:
    template: basic_block_47mm
  objects/ycb/mug.usd:
    grasps:
      - grasp_point_local: [0.04, 0.0, 0.03]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.015
        pregrasp_offset_m: 0.08
        score: 0.8
        symmetric_180: true
        tags: ["rim", "top"]
      - grasp_point_local: [-0.04, 0.0, -0.02]
        approach_dir_local: [0.0, 0.0, 1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.015
        pregrasp_offset_m: 0.08
        score: 0.95
        symmetric_180: true
        tags: ["inverted_rim"]
""",
        encoding="utf-8",
    )

    scene_path = assets_dir / "scenes" / "test_scene.usda"
    payload_by_prim = {
        "red_mug": ["../objects/ycb/mug.usd"],
        "mug_01": ["../objects/ycb/mug.usd"],
        "red_block": ["../objects/basic/red_block.usd"],
        "blue_block": ["../objects/basic/blue_block.usd"],
        "banana": ["../objects/ycb/banana.usd"],
        "table": ["../fixtures/table_oak.usd"],
    }
    prims = {name: SimpleNamespace(name=name) for name in payload_by_prim}
    get_prim_payload = Mock(side_effect=lambda prim, as_string=True: list(payload_by_prim[prim.name]))
    monkeypatch.setitem(sys.modules, "robolab.core.utils.usd_utils", SimpleNamespace(get_prim_payload=get_prim_payload))
    monkeypatch.setitem(
        sys.modules,
        "robolab.eval.gt_state",
        SimpleNamespace(GroundTruthStateExporter=SimpleNamespace(FIXTURE_NAMES={"table"})),
    )
    body = SimpleNamespace(data=SimpleNamespace(body_com_pos_b=np.array([[[0.0, 0.0, 0.0]]], np.float32)))
    world = SimpleNamespace(
        entities=dict(prims),
        objects={k: body for k in payload_by_prim if k != "table"},
        extras={"table": object()},
        _get_prim=lambda name, env_id=0: prims[name],
    )
    monkeypatch.setitem(
        sys.modules,
        "robolab.core.world.world_state",
        SimpleNamespace(get_world=lambda env: world, clear_world_cache=Mock()),
    )
    monkeypatch.setattr(
        sys.modules.get("robolab.constants") or importlib.import_module("robolab.constants"),
        "ASSET_DIR",
        str(assets_dir),
    )

    svc = loaded
    svc.privileged = False
    svc.cfg = SimpleNamespace(
        contact_object_list=["robot", *payload_by_prim.keys()],
        scene=SimpleNamespace(scene=SimpleNamespace(spawn=SimpleNamespace(usd_path=str(scene_path)))),
    )
    svc._extract_prim_mesh = Mock(
        return_value=(
            np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]], dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.int32),
        )
    )

    assert rpc(svc, "get_scene_meshes")["error"]["code"] == "PRIVILEGED_DISABLED"
    assert rpc(svc, "reset")["ok"] is True
    state_blob = json.dumps(rpc(svc, "get_state")["data"], default=str)
    assert "local_grasps" not in state_blob and "asset_id" not in state_blob

    svc.privileged = True
    resp = rpc(svc, "get_scene_meshes")
    assert resp["ok"] is True

    codec = MsgPackNumpy()
    unpacked = codec.unpack(codec.pack(resp["data"]))
    meshes = unpacked["meshes"]

    assert [g["score"] for g in meshes["red_mug"]["local_grasps"]] == [0.95, 0.8]
    assert meshes["mug_01"]["local_grasps"] == meshes["red_mug"]["local_grasps"]
    assert meshes["red_block"]["local_grasps"] == meshes["blue_block"]["local_grasps"]
    assert len(meshes["red_block"]["local_grasps"]) == 1
    assert meshes["red_block"]["local_grasps"][0]["tags"] == ["top", "x_axis"]
    assert meshes["banana"]["local_grasps"] == []
    assert meshes["table"]["local_grasps"] == []
    json.dumps(meshes["red_mug"]["local_grasps"])

    assert rpc(svc, "get_scene_meshes")["data"]["meshes"] is resp["data"]["meshes"]
    svc.close_task()
    assert svc._mesh_cache == {}
    assert svc._grasp_library_cache == {}


def test_validate_grasp_annotations_cli_check_and_render(tmp_path):
    script_path = Path(sim_service.__file__).resolve().parents[2] / "scripts" / "validate_grasp_annotations.py"
    spec = importlib.util.spec_from_file_location("validate_grasp_annotations", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    half = 0.0235
    corners = np.array(
        [[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)],
        dtype=np.float32,
    )
    meshes_dir = tmp_path / "meshes"
    mod.save_mesh_npz(
        meshes_dir / f"{mod.asset_id_to_stem('objects/basic/red_block.usd')}.npz",
        asset_id="objects/basic/red_block.usd",
        vertices=corners,
        faces=sim_service.BOX_FACES,
        com_local=np.zeros(3, dtype=np.float32),
    )

    ann_path = tmp_path / "grasp_annotations.yaml"
    ann_path.write_text(
        """
schema_version: 1
assets:
  objects/basic/red_block.usd:
    grasps:
      - grasp_point_local: [0.0, 0.0, 0.0]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.047
        pregrasp_offset_m: 0.08
        score: 1.0
        symmetric_180: true
        tags: ["top", "x_axis"]
""",
        encoding="utf-8",
    )

    assert mod.main(["check", "--annotations", str(ann_path), "--meshes-dir", str(meshes_dir), "--strict-geometry"]) == 0

    out_dir = tmp_path / "renders"
    assert (
        mod.main(["render", "--annotations", str(ann_path), "--meshes-dir", str(meshes_dir), "--out-dir", str(out_dir)])
        == 0
    )
    png_path = out_dir / "objects__basic__red_block.png"
    assert png_path.exists() and png_path.stat().st_size > 1000


def test_transform_local_grasps_and_override_paths(loaded, monkeypatch, tmp_path):
    grasp = grasp_annotations.LocalGrasp(
        grasp_point_local=(0.04, 0.0, 0.03),
        approach_dir_local=(0.0, 0.0, -1.0),
        closing_axis_local=(1.0, 0.0, 0.0),
        width_m=0.012,
        pregrasp_offset_m=0.08,
        score=0.95,
        symmetric_180=True,
        tags=("rim", "top"),
    )

    mat_shift_rot_scale = np.array(
        [
            [0.0, -0.5, 0.0, 0.00513],
            [0.5, 0.0, 0.0, 0.01246],
            [0.0, 0.0, 0.5, -0.00527],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    transformed = grasp_annotations.transform_local_grasp(grasp, mat_shift_rot_scale)
    np.testing.assert_allclose(transformed.grasp_point_local, [0.00513, 0.03246, 0.00973], atol=1e-6)
    np.testing.assert_allclose(transformed.approach_dir_local, [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(transformed.closing_axis_local, [0.0, 1.0, 0.0], atol=1e-12)
    assert transformed.width_m == pytest.approx(0.006)
    assert transformed.pregrasp_offset_m == pytest.approx(0.08)
    assert transformed.tags == ("rim", "top")

    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        """
schema_version: 1
assets:
  objects/ycb/banana.usd:
    grasps:
      - grasp_point_local: [0.0, 0.0, 0.0]
        approach_dir_local: [0.0, 0.0, -1.0]
        closing_axis_local: [1.0, 0.0, 0.0]
        width_m: 0.038
        tags: ["custom"]
""",
        encoding="utf-8",
    )
    monkeypatch.setenv(grasp_annotations.GRASP_ANNOTATIONS_ENV_VAR, str(custom_yaml))
    svc_env = SimService(privileged=True)
    lib_env = svc_env._get_grasp_library(tmp_path / "unused_assets")
    assert lib_env.get_local_grasps("objects/ycb/banana.usd")[0]["tags"] == ["custom"]

    missing_yaml = tmp_path / "missing.yaml"
    svc_explicit = SimService(privileged=True, grasp_annotations_path=missing_yaml)
    with pytest.raises(FileNotFoundError):
        svc_explicit._get_grasp_library(tmp_path / "unused_assets")


def test_repo_grasp_annotations_yaml_covers_benchmark_assets():
    repo_root = Path(sim_service.__file__).resolve().parents[2]
    ann_path = repo_root / "assets" / "objects" / "grasp_annotations.yaml"
    lib = grasp_annotations.load_grasp_annotations(ann_path)

    expected_assets = {
        "objects/ycb/banana.usd",
        "objects/basic/red_block.usd",
        "objects/basic/blue_block.usd",
        "objects/basic/green_block.usd",
        "objects/basic/yellow_block.usd",
        "objects/hot3d/ceramic_mug.usd",
        "objects/hot3d/mug.usd",
        "objects/ycb/mug.usd",
        "objects/vomp/spatula_01/spatula_01.usd",
        "objects/vomp/spoon_big/spoon_big.usd",
        "objects/ycb/mustard.usd",
        "objects/ycb/sugar_box.usd",
        "objects/ycb/cheez_it.usd",
    }
    assert expected_assets <= set(lib.asset_ids())
    assert "basic_block_47mm" in lib.templates

    block_grasps = lib.get_local_grasps("objects/basic/red_block.usd")
    for color in ("blue", "green", "yellow"):
        assert lib.get_local_grasps(f"objects/basic/{color}_block.usd") == block_grasps

    for asset_id in expected_assets:
        grasps = lib.get_local_grasps(asset_id)
        assert len(grasps) >= 5, f"{asset_id} should have multiple grasp candidates"
        for grasp in grasps:
            assert 0.0 < grasp["width_m"] < 0.080
            assert grasp["pregrasp_offset_m"] > 0.0
            a = np.asarray(grasp["approach_dir_local"], dtype=np.float64)
            c = np.asarray(grasp["closing_axis_local"], dtype=np.float64)
            np.testing.assert_allclose(np.linalg.norm(a), 1.0, atol=1e-9)
            np.testing.assert_allclose(np.linalg.norm(c), 1.0, atol=1e-9)
            assert abs(float(np.dot(a, c))) < 1e-9

    ycb_mug_tags = {tag for g in lib.get_local_grasps("objects/ycb/mug.usd") for tag in g["tags"]}
    assert {"rim", "handle", "inverted_handle", "inverted_rim"} <= ycb_mug_tags
    assert "handle" in {tag for g in lib.get_local_grasps("objects/vomp/spatula_01/spatula_01.usd") for tag in g["tags"]}
    assert "handle" in {tag for g in lib.get_local_grasps("objects/vomp/spoon_big/spoon_big.usd") for tag in g["tags"]}


@pytest.fixture
def trace_service(loaded, tmp_path):
    svc = loaded
    svc._physics_trace_dir = tmp_path / "private-evidence"
    svc.directory = svc.root = tmp_path / "public"
    svc.cfg = SimpleNamespace(
        scene=SimpleNamespace(scene=SimpleNamespace(spawn=SimpleNamespace(usd_path="scene.usda"))),
        contact_object_list=[],
        contact_gripper={},
    )
    frames = SimpleNamespace(
        target_frame_names=["eef_frame"],
        target_pos_w=np.zeros((1, 1, 3), np.float32),
        target_quat_w=np.array([[[1, 0, 0, 0]]], np.float32),
    )
    svc.env.scene = SimpleNamespace(
        rigid_objects={},
        env_origins=np.zeros((1, 3), np.float32),
        sensors={"frames": SimpleNamespace(data=frames)},
    )
    svc.env.episode_length_buf = np.zeros(1, np.int64)
    svc.env.reset.return_value[0]["proprio_obs"]["gripper_pos"] = np.array([[0.25]], np.float32)
    return svc


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("privileged", [False, True])
@pytest.mark.parametrize("record", [False, True])
def test_physics_trace_rpc_isolation(trace_service, enabled, privileged, record, caplog, monkeypatch):
    svc = trace_service
    private = svc._physics_trace_dir
    if not enabled:
        svc._physics_trace_dir = None
        monkeypatch.setattr(sim_service.PhysicsTrace, "start", lambda *args: pytest.fail("disabled trace"))
    svc.privileged = privileged
    svc.record = record
    svc._build_scene_meshes = Mock(return_value={})
    assert svc.handshake() == SimService(privileged=privileged).handshake() | {"loaded_task": svc.task}
    assert rpc(svc, "load_task", task="Task", physics_trace_dir="ignored")["error"]["code"] == "INVALID_REQUEST"
    assert rpc(svc, "reset", run_idx=-1)["error"]["code"] == "INVALID_REQUEST"
    assert svc.env.reset.call_count == 0 and svc._trace is None
    responses = [
        rpc(svc, "reset", run_idx=3, seed=5),
        rpc(svc, "get_env_meta"),
        rpc(svc, "ping"),
        rpc(svc, "step_trajectory", actions=np.ones((1, 8), np.float32)),
        rpc(svc, "get_state"),
    ]
    assert all(r["ok"] for r in responses)
    for r in responses:
        assert "privileged" not in r["data"] or r["data"]["privileged"] is privileged
    for r in (rpc(svc, "get_state", include_privileged=True, include_subtask=True), rpc(svc, "get_scene_meshes")):
        assert r["ok"] is privileged
        if not privileged:
            assert r["error"]["code"] == "PRIVILEGED_DISABLED"
        responses.append(r)
    for invalid in (0, -1, True, "3"):
        error = rpc(svc, "finalize_episode", run_idx=invalid)
        assert error["error"]["code"] == "INVALID_REQUEST" and not error["error"]["details"]
        responses.append(error)
    assert not private.exists() and svc.raw_obs is not None
    wire = MsgPackNumpy().pack(responses).replace(str(svc.root).encode(), b"client-output")
    for key in (b"trace", b"force_matrix_w", b"force_max_abs", str(private).encode()):
        assert key not in wire and key not in caplog.text.encode()
    if enabled:
        original = svc._trace.seal

        def check_inactive(*args):
            assert svc.raw_obs is svc._trace is None
            return original(*args)

        monkeypatch.setattr(svc._trace, "seal", check_inactive)
    final = rpc(svc, "finalize_episode", run_idx=3)["data"]
    assert set(final) == {"run_idx", "success", "steps", "hdf5_path", "summary_path", "video_paths"} | (
        {"physics_trace_id"} if enabled else set()
    )
    assert private.exists() is enabled
    if enabled:
        identifier = final["physics_trace_id"]
        assert len(bytes.fromhex(identifier)) == 16
        assert list(private.iterdir()) == [private / f"{identifier}.npz"]
        assert rpc(svc, "get_physics_trace", identifier=identifier)["error"]["code"] == "UNKNOWN_OP"
    assert rpc(svc, "finalize_episode", run_idx=3)["error"]["code"] == "NO_ACTIVE_EPISODE"
    assert svc._export_episode.call_count == int(record)
    assert svc._advance.call_count == 1
    svc._summarize.assert_called_once_with(False)
    if not privileged:
        svc._privileged.assert_not_called()


@pytest.mark.parametrize("timeout", [False, True])
def test_physics_trace_freeze_and_reuse(trace_service, timeout):
    svc = trace_service
    private = svc._physics_trace_dir
    raw = svc.env.reset.return_value[0]
    baseline = copy.deepcopy(raw)
    baseline["proprio_obs"]["gripper_pos"][0, 0] = 0.625
    svc.env.reset.side_effect = [(raw, {}), (baseline, {}), (raw, {}), (raw, {})]
    actions = np.arange(40, dtype=np.float32).reshape(5, 8)

    def advance(action):
        idx = svc._advance.call_count
        svc.env.episode_length_buf[0] = idx
        svc.env.all_terminated = idx == 3
        svc.env.termination_manager.terminated = [idx == 3 and not timeout]
        return raw, idx == 3 and not timeout, idx == 3 and timeout

    svc._advance.side_effect = advance
    assert rpc(svc, "reset", seed=1)["ok"]
    for chunk, count in [(actions[:2], 2), (actions[2:], 1), (actions, 0)]:
        result = rpc(svc, "step_trajectory", actions=chunk, stop_on_terminate=False)["data"]
        assert result["steps_executed"] == count
        assert not private.exists()
    assert svc._advance.call_count == 3
    first = rpc(svc, "finalize_episode")["data"]
    svc._export_episode.assert_not_called()
    svc.env.all_terminated = False
    assert rpc(svc, "reset", seed=1)["ok"]
    second = rpc(svc, "finalize_episode")["data"]
    assert first["physics_trace_id"] != second["physics_trace_id"] and len(list(private.iterdir())) == 2
    for result, steps in [(first, 3), (second, 0)]:
        assert result["steps"] == steps
        path = private / (result["physics_trace_id"] + ".npz")
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["step_idx"], np.arange(steps + 1))
            np.testing.assert_array_equal(data["action"][1:], actions[:steps])
            assert data["gripper_pos"][0] == (0.625 if steps else 0.25)
            assert not data["discontinuity"].any()
            if steps:
                np.testing.assert_array_equal(data["terminated"], [False] * 3 + [not timeout])
                np.testing.assert_array_equal(data["truncated"], [False] * 3 + [timeout])


def test_physics_trace_failure_cannot_retry_or_change_actions(trace_service, monkeypatch, caplog):
    svc = trace_service
    assert rpc(svc, "reset")["ok"]
    failure = OSError(str(svc._physics_trace_dir))
    monkeypatch.setattr(svc._trace, "_snapshot", Mock(side_effect=failure))
    monkeypatch.setattr(np, "savez", Mock(side_effect=failure))
    actions = np.arange(24, dtype=np.float32).reshape(3, 8)
    assert rpc(svc, "step_trajectory", actions=actions)["data"]["steps_executed"] == 3
    assert svc._trace.dropped == 3 and svc._trace.count == 1
    assert not caplog.records
    final = rpc(svc, "finalize_episode")["data"]
    assert final["steps"] == 3 and "physics_trace_id" not in final
    assert not list(svc._physics_trace_dir.iterdir()) and str(svc._physics_trace_dir) not in caplog.text
    np.testing.assert_array_equal([call.args[0] for call in svc._advance.call_args_list], actions)
    assert svc._trace is svc.raw_obs is None
    assert rpc(svc, "finalize_episode")["error"]["code"] == "NO_ACTIVE_EPISODE"
    svc._export_episode.assert_called_once()


@pytest.mark.parametrize("close", ["close_task", "close"])
def test_close_discards_unsealed_trace(trace_service, monkeypatch, close):
    svc = trace_service
    monkeypatch.setitem(sys.modules, "robolab.core.world.world_state", SimpleNamespace(clear_world_cache=Mock()))
    assert rpc(svc, "reset")["ok"] and svc._trace.count == 1
    getattr(svc, close)()
    assert svc._trace is svc.env is svc.raw_obs is None
    assert not svc._physics_trace_dir.exists()


@pytest.mark.parametrize("privileged", [False, True])
def test_load_task_trace_does_not_grant_privileges_or_require_recording(monkeypatch, tmp_path, privileged):
    _, cfg = _install_fake_load_task_deps(monkeypatch, tmp_path)
    private = tmp_path / "evidence"
    svc = SimService(privileged=privileged, physics_trace_dir=private)
    meta = rpc(svc, "load_task", task="BananaInBowlTask", output_dir=str(tmp_path / "output"), record=False)["data"]
    assert meta["privileged"] is privileged and ("scene_usd_path" in meta) is privileged
    assert str(private) not in str(meta) and "physics_trace" not in meta
    assert not private.exists() and cfg.recorders.dataset_export_mode == "none"
    assert (cfg.recorders.record_subtask_completion is not None) is privileged
    assert (cfg.recorders.record_bbox is not None) is privileged
    assert rpc(svc, "close_task")["ok"]


def test_trace_setup_failure_is_isolated_until_finalize(trace_service, caplog):
    svc = trace_service
    svc.env.scene.sensors.clear()
    assert rpc(svc, "reset")["ok"]
    assert rpc(svc, "step_trajectory", actions=np.ones((1, 8), np.float32))["data"]["total_steps"] == 1
    assert not caplog.records
    assert "physics_trace_id" not in rpc(svc, "finalize_episode")["data"]
    assert not svc._physics_trace_dir.exists() and str(svc._physics_trace_dir) not in caplog.text
