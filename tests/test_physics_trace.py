# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from robolab.core.utils.isaaclab_compat import quat_wxyz_to_isaaclab
from robolab.eval import physics_trace
from robolab.eval.adapters import DroidRobotAdapter
from robolab.eval.physics_trace import PhysicsTrace


def sensor(**kwargs):
    return SimpleNamespace(data=SimpleNamespace(**kwargs))


@pytest.fixture
def scene():
    quat = quat_wxyz_to_isaaclab(torch.tensor([[0.5, 0.5, -0.5, 0.5]]))
    return SimpleNamespace(
        env_origins=torch.tensor([[1.0, 2.0, 3.0]]),
        rigid_objects={
            "box": sensor(
                root_pos_w=torch.tensor([[4.0, 6.0, 8.0]]),
                root_quat_w=quat,
                root_vel_w=torch.arange(6, dtype=torch.float32)[None],
            )
        },
        sensors={
            "frames": sensor(
                target_frame_names=["irrelevant", "eef_frame"],
                target_pos_w=torch.tensor([[[0.0, 0.0, 0.0], [1.0, 3.0, 5.0]]]),
                target_quat_w=quat[:, None].repeat(1, 2, 1),
            ),
            "gripper__box": sensor(force_matrix_w=torch.tensor([[[[1.0, -4.0, 2.0], [3.0, 0.0, 0.0]]]])),
            "gripper__all_objs": sensor(force_matrix_w=torch.full((1, 1, 1, 3), 1000.0)),
            "table__box": sensor(force_matrix_w=torch.zeros((1, 1, 1, 3))),
        },
    )


def trace_for(scene, **kwargs):
    cfg = SimpleNamespace(
        contact_object_list=["box", "table"],
        contact_gripper={"gripper": "/robot/left_inner_finger"},
    )
    env = SimpleNamespace(scene=scene, step_dt=1 / 15, episode_length_buf=torch.tensor([0]))
    return PhysicsTrace(env, cfg, "Task", 3, 4, DroidRobotAdapter(), **kwargs)


OBS = {"proprio_obs": {"gripper_pos": torch.tensor([[0.75]])}}


def test_trace_round_trip_snapshot_and_pair_contract(scene, tmp_path, monkeypatch):
    trace = trace_for(scene)
    sensor_data = scene.sensors["gripper__box"].data
    del scene.sensors["gripper__box"]
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "item", lambda *_: pytest.fail("per-sensor sync"))
        trace.sample(0, OBS)
        scene.rigid_objects["box"].data.root_pos_w += 1
        sensor_data.force_matrix_w.zero_()
        trace.sample(1, OBS, np.ones(8), True, False)
        trace.env.episode_length_buf[0] = 1
        sensor_data.force_matrix_w.fill_(torch.inf)
        trace.sample(2, OBS, np.zeros(8), False, True)
    private = tmp_path / "private"
    identifier = trace.seal(private, tmp_path / "client")
    file = private / f"{identifier}.npz"
    assert file.stat().st_mode & 0o077 == private.stat().st_mode & 0o077 == 0
    assert list(private.iterdir()) == [file]
    with np.load(file, allow_pickle=False) as data:
        assert not any(data[k].dtype.hasobject for k in data.files)
        header = json.loads(data["header"].item())
        assert header["physics_trace_id"] == identifier and header["schema_version"] == 1
        assert header["task"] == "Task" and header["seed"] == 3 and header["run_idx"] == 4
        assert header["step_dt"] == 1 / 15 and header["dropped"] == 0
        assert "left_inner_finger only" in header["coverage"]
        assert header["body_names"] == ["box"]
        assert header["sensor_names"] == ["gripper__box", "gripper__table", "table__box"]
        np.testing.assert_array_equal(data["step_idx"], [0, 1, 2])
        np.testing.assert_array_equal(data["terminated"], [False, True, False])
        np.testing.assert_array_equal(data["truncated"], [False, False, True])
        np.testing.assert_array_equal(data["discontinuity"], [False, True, False])
        np.testing.assert_array_equal(data["pos"][:, 0], [[3, 4, 5], [4, 5, 6], [4, 5, 6]])
        np.testing.assert_array_equal(data["quat"][0, 0], [0.5, 0.5, -0.5, 0.5])
        np.testing.assert_array_equal(data["vel"][0, 0], np.arange(6))
        np.testing.assert_array_equal(data["eef_frame"][0], [0, 1, 2, 0.5, 0.5, -0.5, 0.5])
        np.testing.assert_array_equal(data["gripper_pos"], [0.75] * 3)
        np.testing.assert_array_equal(data["force_valid"], [[1, 0, 1], [1, 0, 1], [0, 0, 1]])
        np.testing.assert_array_equal(data["force_max_abs"], [[4, np.nan, 0], [0, np.nan, 0], [np.nan, np.nan, 0]])
        assert np.isnan(data["action"][0]).all()


@pytest.mark.parametrize("missing", [None, torch.empty(1, 0, 1, 3), torch.ones(3), torch.full((1, 1, 1, 3), torch.nan)])
def test_unknown_force_is_not_zero(scene, missing):
    scene.sensors["gripper__box"].data.force_matrix_w = missing
    trace = trace_for(scene)
    trace.sample(0, OBS)
    assert trace.count == 1
    assert not trace.rows[0]["force_valid"][0]
    assert np.isnan(trace.rows[0]["force_max_abs"][0])


@pytest.mark.parametrize("max_steps, rows, retained", [(1, 5, 2), (3, 1, 1), (3, 0, 0)])
def test_capacity_and_dropped_counts(scene, tmp_path, max_steps, rows, retained):
    row_bytes = trace_for(scene, max_steps=0).rows.nbytes
    budget = row_bytes * (rows + 1) - 1
    trace = trace_for(scene, max_steps=max_steps, max_bytes=budget)
    for idx in range(5):
        trace.sample(idx, OBS)
    assert trace.rows.nbytes <= budget
    assert trace.count == retained
    identifier = trace.seal(tmp_path / "private", tmp_path / "client")
    with np.load(tmp_path / "private" / f"{identifier}.npz", allow_pickle=False) as data:
        assert json.loads(data["header"].item())["dropped"] == 5 - retained
        np.testing.assert_array_equal(data["step_idx"], np.arange(retained))


def test_partial_write_and_id_collision_never_publish_or_replace(scene, tmp_path, monkeypatch):
    trace = trace_for(scene)
    trace.sample(0, OBS)
    private, output = tmp_path / "private", tmp_path / "client"
    assert trace.seal(output / "private", output) is None
    assert not output.exists()

    def fail(file, **kwargs):
        file.write(b"partial")
        assert not list(private.glob("*.npz"))
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(np, "savez", fail)
        assert trace.seal(private, output) is None
    assert not list(private.iterdir())
    private.chmod(0o755)
    assert trace.seal(private, output) is None
    private.chmod(0o700)
    monkeypatch.setattr(physics_trace.secrets, "token_hex", lambda _: "collision")
    existing = private / "collision.npz"
    existing.write_bytes(b"preserve")
    assert trace.seal(private, output) is None
    assert list(private.iterdir()) == [existing] and existing.read_bytes() == b"preserve"
