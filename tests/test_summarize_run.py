# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest

from robolab.core.logging.results import init_experiment
from robolab.eval import summarize
from robolab.eval.sim_service import SimService
from robolab.eval.summarize import summarize_run


def _make_env_cfg():
    return SimpleNamespace(
        _task_name="PickSugarBox",
        instruction="Pick up the sugar box.",
        _task_attributes=["manipulation"],
        sim=SimpleNamespace(dt=1 / 60),
        decimation=4,
    )


def _make_env(events=None, final_infos=None):
    term = SimpleNamespace(
        subtask_state_machines=[object()],
        get_events=lambda: events if events is not None else [[]],
        get_final_info=lambda env_id=None: final_infos,
    )
    return SimpleNamespace(
        all_terminated=True,
        recorder_manager=SimpleNamespace(_terms={"subtask": term}),
    )


def _write_demo_hdf5(path: Path, score: float = 0.85) -> None:
    steps = 5
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    with h5py.File(path, "w") as f:
        demo = f.create_group("data/demo_0")
        demo.create_dataset("actions", data=np.zeros((steps, 8), dtype=np.float32))
        robot = demo.create_group("states/articulation/robot")
        robot.create_dataset("joint_position", data=np.zeros((steps, 8), dtype=np.float32))
        robot.create_dataset("joint_velocity", data=np.full((steps, 8), 0.1, dtype=np.float32))
        ee = demo.create_group("ee_pose")
        ee.create_dataset("position", data=np.stack([t, np.zeros_like(t), np.zeros_like(t)], axis=1))
        ee.create_dataset("orientation", data=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (steps, 1)))
        subtask = demo.create_group("subtask")
        subtask.create_dataset("score", data=np.linspace(0.0, score, steps, dtype=np.float32))


def test_summarize_run_record_false_skips_hdf5_and_preserves_summary(tmp_path, monkeypatch, capsys):
    load_spy = Mock(wraps=summarize.load_demo_data)
    score_spy = Mock(wraps=summarize._read_final_score_from_hdf5)
    monkeypatch.setattr(summarize, "load_demo_data", load_spy)
    monkeypatch.setattr(summarize, "_read_final_score_from_hdf5", score_spy)

    events = [[{"step": 4, "code": 100, "name": "SUBTASK_COMPLETED", "info": "Grasped box", "score": 0.5}]]
    final_infos = [{"status": 200, "info": "Did not place box", "score": 0.5}]
    results_file, results = init_experiment(str(tmp_path))

    updated = summarize_run(
        env_results=[{"env_id": 0, "success": False, "step": 12}],
        msgs=[],
        env=_make_env(events=events, final_infos=final_infos),
        env_cfg=_make_env_cfg(),
        num_envs=1,
        run_idx=0,
        run_name="PickSugarBox_0",
        task_env="PickSugarBox",
        scene_output_dir=str(tmp_path),
        policy="sim_service",
        episode_results=results,
        episode_results_file=results_file,
        enable_subtask_progress=True,
        record=False,
    )

    captured = capsys.readouterr()
    assert "Error loading" not in captured.out
    assert captured.err == ""
    load_spy.assert_not_called()
    score_spy.assert_not_called()

    assert len(updated) == 1
    summary = updated[0]
    assert summary["success"] is False
    assert summary["episode_step"] == 12
    assert summary["metrics"] == {}
    assert summary["score"] == 0.5
    assert summary["reason"] == "Did not place box"

    log_data = json.loads((tmp_path / "log_0_env0.json").read_text())
    assert log_data["schema_version"] == 2
    assert log_data["final_step"] == 12
    assert log_data["events"] == events[0]


def test_summarize_run_record_false_ignores_stale_hdf5_and_uses_final_info_score(tmp_path, capsys):
    _write_demo_hdf5(tmp_path / "run_0.hdf5", score=0.95)
    final_infos = [{"status": 200, "info": "Timed out", "score": 0.35}]
    results_file, results = init_experiment(str(tmp_path))

    updated = summarize_run(
        env_results=[{"env_id": 0, "success": False, "step": 20}],
        msgs=[],
        env=_make_env(events=[[]], final_infos=final_infos),
        env_cfg=_make_env_cfg(),
        num_envs=1,
        run_idx=0,
        run_name="PickSugarBox_0",
        task_env="PickSugarBox",
        scene_output_dir=str(tmp_path),
        policy="sim_service",
        episode_results=results,
        episode_results_file=results_file,
        enable_subtask_progress=True,
        record=False,
    )

    captured = capsys.readouterr()
    assert "Error loading" not in captured.out
    assert updated[0]["metrics"] == {}
    assert updated[0]["score"] == 0.35
    assert updated[0]["reason"] == "Timed out"


@pytest.mark.parametrize("pass_record", [False, True])
def test_summarize_run_record_true_missing_hdf5_preserves_error_reporting(tmp_path, capsys, pass_record):
    results_file, results = init_experiment(str(tmp_path))
    kwargs = {}
    if pass_record:
        kwargs["record"] = True

    updated = summarize_run(
        env_results=[{"env_id": 0, "success": True, "step": 5}],
        msgs=[],
        env=_make_env(),
        env_cfg=_make_env_cfg(),
        num_envs=1,
        run_idx=0,
        run_name="PickSugarBox_0",
        task_env="PickSugarBox",
        scene_output_dir=str(tmp_path),
        policy="sim_service",
        episode_results=results,
        episode_results_file=results_file,
        enable_subtask_progress=True,
        **kwargs,
    )

    captured = capsys.readouterr()
    assert "Error loading" in captured.out
    assert "run_0.hdf5/demo_0" in captured.out
    assert updated[0]["success"] is True
    assert updated[0]["metrics"] == {}
    assert updated[0]["score"] is None


@pytest.mark.parametrize("pass_record", [False, True])
def test_summarize_run_record_true_reads_hdf5_metrics_and_score(tmp_path, capsys, pass_record):
    _write_demo_hdf5(tmp_path / "run_0.hdf5", score=0.9)
    events = [[{"step": 2, "code": 100, "name": "SUBTASK_COMPLETED", "info": "Done", "score": 0.4}]]
    results_file, results = init_experiment(str(tmp_path))
    kwargs = {}
    if pass_record:
        kwargs["record"] = True

    updated = summarize_run(
        env_results=[{"env_id": 0, "success": True, "step": 5}],
        msgs=[],
        env=_make_env(events=events),
        env_cfg=_make_env_cfg(),
        num_envs=1,
        run_idx=0,
        run_name="PickSugarBox_0",
        task_env="PickSugarBox",
        scene_output_dir=str(tmp_path),
        policy="sim_service",
        episode_results=results,
        episode_results_file=results_file,
        enable_subtask_progress=True,
        **kwargs,
    )

    captured = capsys.readouterr()
    assert "Error loading" not in captured.out
    assert updated[0]["metrics"]
    assert "ee_path_length" in updated[0]["metrics"]
    assert updated[0]["score"] == pytest.approx(0.9)


@pytest.mark.parametrize("record", [False, True])
def test_sim_service_finalize_episode_forwards_record_flag(tmp_path, capsys, record):
    svc = SimService()
    svc.task = "PickSugarBox"
    svc.root = svc.directory = tmp_path
    svc.cfg = _make_env_cfg()
    svc.env = _make_env()
    svc.raw_obs = {"proprio_obs": {}}
    svc.run_idx = 0
    svc.success = True
    svc.steps = 7
    svc.record = record
    svc.video_paths = {}

    reply = svc.request(dict(id="fin", op="finalize_episode", params=dict(run_idx=0, include_subtask=False)))
    assert reply["ok"] is True
    data = reply["data"]

    captured = capsys.readouterr()
    if record:
        assert data["hdf5_path"] == str(tmp_path / "run_0.hdf5")
        assert "Error loading" in captured.out
    else:
        assert data["hdf5_path"] is None
        assert "Error loading" not in captured.out
        assert captured.err == ""

    log_data = json.loads((tmp_path / "log_0_env0.json").read_text())
    assert log_data["success"] is True
    assert log_data["final_step"] == 7
    saved_lines = (tmp_path / "episode_results.jsonl").read_text().strip().splitlines()
    assert len(saved_lines) == 1
    saved = json.loads(saved_lines[0])
    assert saved["success"] is True
    assert saved["episode_step"] == 7
    assert saved["metrics"] == {}
