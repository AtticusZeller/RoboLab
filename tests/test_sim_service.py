# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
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
