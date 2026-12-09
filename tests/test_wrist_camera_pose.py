# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

ROBOT_PRIM_PATH_PREFIX = "{ENV_REGEX_NS}/robot/"
CAMERA_CFG_NAMES = {"CameraCfg", "TiledCameraCfg"}


def _extract_prim_path_prefix(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (
        isinstance(node, ast.JoinedStr)
        and node.values
        and isinstance(node.values[0], ast.Constant)
        and isinstance(node.values[0].value, str)
    ):
        return node.values[0].value
    return None


def _quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_rotate_wxyz(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return _quat_wxyz_to_rotmat(quat_wxyz) @ np.asarray(vec, dtype=np.float64)


def _rotmat_angle_rad(r0: np.ndarray, r1: np.ndarray) -> float:
    rel = np.asarray(r0, dtype=np.float64).T @ np.asarray(r1, dtype=np.float64)
    cos_val = (float(np.trace(rel)) - 1.0) * 0.5
    return float(np.arccos(np.clip(cos_val, -1.0, 1.0)))


def _quat_angle_rad(q0: np.ndarray, q1: np.ndarray) -> float:
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    dot = abs(float(np.dot(a, b))) / (float(np.linalg.norm(a)) * float(np.linalg.norm(b)))
    return float(2.0 * np.arccos(np.clip(dot, -1.0, 1.0)))


def _make_row_vector_transform(pos: np.ndarray, rot: np.ndarray, scale: float = 1.0) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = (np.asarray(rot, dtype=np.float64) * scale).T
    mat[3, :3] = np.asarray(pos, dtype=np.float64)
    return mat


def _install_fake_fabric(monkeypatch, matrix_by_path: dict[str, object], *, use_hierarchy: bool = True):
    class _FakePath:
        def __init__(self, value: str):
            self.value = value

    class _FakeAttr:
        def __init__(self, value):
            self._value = value

        def IsValid(self):
            return self._value is not None

        def Get(self):
            return self._value

    class _FakePrim:
        def __init__(self, path: str):
            self._path = path

        def IsValid(self):
            return self._path in matrix_by_path

        def GetAttribute(self, name: str):
            if name == "omni:fabric:worldMatrix" and self._path in matrix_by_path:
                return _FakeAttr(matrix_by_path[self._path])
            return _FakeAttr(None)

    class _FakeStage:
        def GetFabricId(self):
            return 7

        def GetPrimAtPath(self, path: str):
            return _FakePrim(path)

    class _FakeHierarchy:
        def get_fabric_hierarchy(self, fabric_id, stage_id):
            return self

        def get_world_xform(self, sdf_path: _FakePath):
            return matrix_by_path.get(sdf_path.value)

    omni_mod = ModuleType("omni")
    omni_usd_mod = ModuleType("omni.usd")
    omni_usd_mod.get_context = lambda: SimpleNamespace(get_stage_id=lambda: 42)
    omni_mod.usd = omni_usd_mod

    usdrt_mod = ModuleType("usdrt")
    usdrt_mod.Usd = SimpleNamespace(Stage=SimpleNamespace(Attach=lambda stage_id: _FakeStage()))
    usdrt_mod.Sdf = SimpleNamespace(Path=_FakePath)
    if use_hierarchy:
        usdrt_mod.hierarchy = SimpleNamespace(IFabricHierarchy=_FakeHierarchy)

    monkeypatch.setitem(sys.modules, "omni", omni_mod)
    monkeypatch.setitem(sys.modules, "omni.usd", omni_usd_mod)
    monkeypatch.setitem(sys.modules, "usdrt", usdrt_mod)


def test_robot_mounted_cameras_enable_update_latest_camera_pose():
    root = Path(__file__).resolve().parents[1]
    checked_files: set[str] = set()
    missing: list[str] = []

    for path in sorted((root / "robolab").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            if name not in CAMERA_CFG_NAMES:
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            prim_path = _extract_prim_path_prefix(keywords["prim_path"]) if "prim_path" in keywords else None
            if prim_path is None or not prim_path.startswith(ROBOT_PRIM_PATH_PREFIX):
                continue
            checked_files.add(rel)
            flag = keywords.get("update_latest_camera_pose")
            if not (isinstance(flag, ast.Constant) and flag.value is True):
                missing.append(f"{rel}:{node.lineno}: {name}({prim_path!r}) requires update_latest_camera_pose=True")

    assert {"robolab/robots/droid.py", "robolab/robots/kinova_gen3.py"}.issubset(checked_files)
    assert not missing, "Robot-mounted cameras missing update_latest_camera_pose=True:\n" + "\n".join(missing)


def test_rotmat_to_quat_wxyz_all_shepperd_branches():
    from robolab.core.sensors.camera_utils import rotmat_to_quat_wxyz

    rotations = [
        np.eye(3, dtype=np.float64),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
        _quat_wxyz_to_rotmat(np.array([0.7041807, -0.1138814, -0.1101916, 0.6921116])),
        _quat_wxyz_to_rotmat(np.array([0.3, -0.5, 0.4, -0.7])),
    ]
    for rot in rotations:
        quat = rotmat_to_quat_wxyz(rot)
        assert quat.shape == (4,)
        assert np.isclose(np.linalg.norm(quat), 1.0, atol=1e-12)
        assert quat[0] >= 0.0
        np.testing.assert_allclose(_quat_wxyz_to_rotmat(quat), rot, atol=1e-12)


def test_fabric_matrix_to_camera_pose_opengl_and_ros():
    from robolab.core.sensors.camera_utils import fabric_matrix_to_camera_pose

    class _GetRowMatrix:
        def __init__(self, arr: np.ndarray):
            self._arr = arr

        def GetRow(self, idx: int):
            return tuple(float(v) for v in self._arr[idx])

    target_pos = np.array([0.305638, 0.0781833, 0.513556], dtype=np.float64)
    target_rot_gl = _quat_wxyz_to_rotmat(np.array([0.55, -0.35, 0.45, 0.61]))
    raw_mat = _make_row_vector_transform(target_pos, target_rot_gl, scale=1.25)

    for candidate in (raw_mat, _GetRowMatrix(raw_mat)):
        pos_gl, quat_gl = fabric_matrix_to_camera_pose(candidate, convention="opengl")
        pos_ros, quat_ros = fabric_matrix_to_camera_pose(candidate, convention="ros")

        np.testing.assert_allclose(pos_gl, target_pos, atol=1e-12)
        np.testing.assert_allclose(pos_ros, target_pos, atol=1e-12)
        np.testing.assert_allclose(_quat_wxyz_to_rotmat(quat_gl), target_rot_gl, atol=1e-12)
        np.testing.assert_allclose(
            _quat_wxyz_to_rotmat(quat_ros),
            target_rot_gl @ np.diag([1.0, -1.0, -1.0]),
            atol=1e-12,
        )

    with pytest.raises(ValueError):
        fabric_matrix_to_camera_pose(np.zeros((4, 4), dtype=np.float64))
    with pytest.raises(ValueError):
        fabric_matrix_to_camera_pose(raw_mat, convention="world")


@pytest.mark.parametrize("use_hierarchy", [True, False])
def test_get_camera_world_pose_reads_fabric_for_dynamic_cameras(monkeypatch, use_hierarchy):
    torch = pytest.importorskip("torch")
    from robolab.core.sensors.camera_utils import get_camera_world_pose

    paths = [
        "/World/envs/env_0/robot/Gripper/Robotiq_2F_85/base_link/wrist_cam",
        "/World/envs/env_1/robot/Gripper/Robotiq_2F_85/base_link/wrist_cam",
    ]
    pos0 = np.array([0.31, 0.08, 0.51], dtype=np.float64)
    pos1 = np.array([1.31, -0.12, 0.49], dtype=np.float64)
    rot0 = _quat_wxyz_to_rotmat(np.array([0.65, -0.25, 0.15, 0.70]))
    rot1 = _quat_wxyz_to_rotmat(np.array([0.40, 0.50, -0.60, 0.48]))
    _install_fake_fabric(
        monkeypatch,
        {
            paths[0]: _make_row_vector_transform(pos0, rot0),
            paths[1]: _make_row_vector_transform(pos1, rot1),
        },
        use_hierarchy=use_hierarchy,
    )

    sensor = SimpleNamespace(
        cfg=SimpleNamespace(update_latest_camera_pose=True),
        _view=SimpleNamespace(prim_paths=paths),
        data=SimpleNamespace(
            pos_w=torch.zeros((2, 3), dtype=torch.float32),
            quat_w_opengl=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=torch.float32),
            quat_w_ros=torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 2, dtype=torch.float32),
        ),
    )
    env = SimpleNamespace(sim=SimpleNamespace(cfg=SimpleNamespace(use_fabric=True)))

    pos_gl, quat_gl = get_camera_world_pose(sensor, env=env, convention="opengl")
    assert pos_gl.dtype == torch.float32
    assert quat_gl.dtype == torch.float32
    np.testing.assert_allclose(pos_gl.numpy(), np.stack([pos0, pos1]), atol=1e-6)
    np.testing.assert_allclose(_quat_wxyz_to_rotmat(quat_gl[0].numpy()), rot0, atol=1e-6)
    np.testing.assert_allclose(_quat_wxyz_to_rotmat(quat_gl[1].numpy()), rot1, atol=1e-6)

    pos_ros, quat_ros = get_camera_world_pose(sensor, env=env, convention="ros", env_ids=torch.tensor([1, 0]))
    np.testing.assert_allclose(pos_ros.numpy(), np.stack([pos1, pos0]), atol=1e-6)
    np.testing.assert_allclose(_quat_wxyz_to_rotmat(quat_ros[0].numpy()), rot1 @ np.diag([1.0, -1.0, -1.0]), atol=1e-6)
    np.testing.assert_allclose(_quat_wxyz_to_rotmat(quat_ros[1].numpy()), rot0 @ np.diag([1.0, -1.0, -1.0]), atol=1e-6)

    pos_slice, quat_slice = get_camera_world_pose(sensor, env=env, convention="ros", env_ids=slice(1, 2))
    assert pos_slice.shape == (1, 3)
    assert quat_slice.shape == (1, 4)
    np.testing.assert_allclose(pos_slice[0].numpy(), pos1, atol=1e-6)

    pos_empty, quat_empty = get_camera_world_pose(sensor, env=env, convention="opengl", env_ids=[])
    assert pos_empty.shape == (0, 3)
    assert quat_empty.shape == (0, 4)


@pytest.mark.parametrize("uses_xyzw", [False, True])
@pytest.mark.parametrize("reason", ["static_camera", "fabric_disabled", "fabric_unavailable", "missing_prim"])
def test_get_camera_world_pose_fallbacks_preserve_sensor_data(monkeypatch, uses_xyzw, reason):
    torch = pytest.importorskip("torch")
    from robolab.core.sensors import camera_utils
    from robolab.core.utils import isaaclab_compat

    monkeypatch.setattr(isaaclab_compat, "ISAACLAB_USES_XYZW", uses_xyzw)
    expected_gl = np.array([[0.70418, -0.11388, -0.11019, 0.69211]], dtype=np.float32)
    expected_ros = np.array([[0.11388, 0.70418, 0.69211, 0.11019]], dtype=np.float32)
    stored_gl = expected_gl[:, [1, 2, 3, 0]] if uses_xyzw else expected_gl
    stored_ros = expected_ros[:, [1, 2, 3, 0]] if uses_xyzw else expected_ros
    stored_pos = torch.tensor([[0.05, 0.57, 0.66]], dtype=torch.float32)

    query_called = False

    def _spy_query(paths):
        nonlocal query_called
        query_called = True
        if reason == "fabric_unavailable":
            return None
        return [np.zeros((4, 4), dtype=np.float64)]

    monkeypatch.setattr(camera_utils, "_query_fabric_world_matrices", _spy_query)

    sensor = SimpleNamespace(
        cfg=SimpleNamespace(update_latest_camera_pose=(reason != "static_camera")),
        _view=SimpleNamespace(prim_paths=[] if reason == "missing_prim" else ["/World/envs/env_0/cam"]),
        data=SimpleNamespace(
            pos_w=stored_pos,
            quat_w_opengl=torch.tensor(stored_gl, dtype=torch.float32),
            quat_w_ros=torch.tensor(stored_ros, dtype=torch.float32),
        ),
    )
    env = SimpleNamespace(sim=SimpleNamespace(cfg=SimpleNamespace(use_fabric=(reason != "fabric_disabled"))))

    pos_gl, quat_gl = camera_utils.get_camera_world_pose(sensor, env=env, convention="opengl")
    pos_ros, quat_ros = camera_utils.get_camera_world_pose(sensor, env=env, convention="ros", env_ids=[0])

    torch.testing.assert_close(pos_gl, stored_pos)
    torch.testing.assert_close(pos_ros, stored_pos)
    np.testing.assert_allclose(quat_gl.numpy(), expected_gl, atol=1e-6)
    np.testing.assert_allclose(quat_ros.numpy(), expected_ros, atol=1e-6)
    if reason in ("static_camera", "fabric_disabled", "missing_prim"):
        assert query_called is False
    else:
        assert query_called is True


def test_wrist_camera_cfgs_enable_update_latest_camera_pose():
    pytest.importorskip("isaaclab.sensors")

    from robolab.robots.droid import DroidCfg, WristCameraCfg
    from robolab.robots.kinova_gen3 import KinovaGen3Cfg, KinovaWristCameraCfg
    from robolab.variations.camera import OverShoulderLeftCameraCfg, with_depth

    assert DroidCfg().wrist_cam.update_latest_camera_pose is True
    assert WristCameraCfg().wrist_cam.update_latest_camera_pose is True
    assert with_depth(WristCameraCfg)().wrist_cam.update_latest_camera_pose is True
    assert KinovaGen3Cfg().wrist_cam.update_latest_camera_pose is True
    assert KinovaWristCameraCfg().wrist_cam.update_latest_camera_pose is True
    assert with_depth(KinovaWristCameraCfg)().wrist_cam.update_latest_camera_pose is True
    assert OverShoulderLeftCameraCfg().over_shoulder_left_camera.update_latest_camera_pose is False


def test_wrist_cam_camera_info_tracks_eef_after_joint_motion(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for wrist camera pose tracking test")
    try:
        import omni.kit.app

        if omni.kit.app.get_app() is None:
            pytest.skip("Isaac Sim AppLauncher required for wrist camera pose tracking test")
    except Exception:
        pytest.skip("Isaac Sim AppLauncher required for wrist camera pose tracking test")

    from robolab.core.events.basic_recorders import (
        InitialCameraExtrinsicsRecorder,
        InitialCameraExtrinsicsRecorderCfg,
        InitialStateRecorder,
        InitialStateRecorderCfg,
    )
    from robolab.eval.sim_service import SimService
    from robolab.robots.droid import _WRIST_CAM

    service = SimService(device="cuda:0", privileged=False, robot="droid")
    try:
        service.load_task(
            task="BananaInBowlTask",
            output_dir=str(tmp_path),
            record=False,
            save_per_camera_videos=False,
            save_viewport_video=False,
            include_depth=True,
        )
        initial = service.reset(
            run_idx=0,
            seed=0,
            include_images=True,
            include_depth=True,
            include_camera_info=True,
        )

        proprio0 = initial["obs"]["proprio"]
        q0 = np.asarray(proprio0["arm_joint_pos"], dtype=np.float32)
        eef_pos0 = np.asarray(proprio0["eef_pos"], dtype=np.float32)
        ee_pos0 = np.asarray(proprio0["ee_pos"], dtype=np.float32)
        ee_quat0 = np.asarray(proprio0["ee_quat"], dtype=np.float32)
        cam_info0 = initial["obs"]["camera_info"]
        wrist_pos0 = np.asarray(cam_info0["wrist_cam"]["pos"], dtype=np.float32)
        wrist_quat0 = np.asarray(cam_info0["wrist_cam"]["quat_wxyz"], dtype=np.float32)
        left_pos0 = np.asarray(cam_info0["over_shoulder_left_camera"]["pos"], dtype=np.float32)
        left_quat0 = np.asarray(cam_info0["over_shoulder_left_camera"]["quat_wxyz"], dtype=np.float32)
        right_pos0 = np.asarray(cam_info0["over_shoulder_right_camera"]["pos"], dtype=np.float32)

        q_delta = np.array([0.35, 0.15, 0.0, 0.25, 0.0, -0.25, 0.0], dtype=np.float32)
        q_target = q0 + q_delta
        interp = np.linspace(0.0, 1.0, 20, dtype=np.float32)[:, None] * q_delta[None, :] + q0[None, :]
        hold = np.repeat(q_target[None, :], 10, axis=0)
        arm_traj = np.concatenate([interp, hold], axis=0)
        actions = np.concatenate([arm_traj, np.zeros((len(arm_traj), 1), dtype=np.float32)], axis=1)

        moved = service.step_trajectory(
            actions,
            include_images=True,
            include_depth=True,
            include_camera_info=True,
        )

        proprio1 = moved["obs"]["proprio"]
        eef_pos1 = np.asarray(proprio1["eef_pos"], dtype=np.float32)
        ee_pos1 = np.asarray(proprio1["ee_pos"], dtype=np.float32)
        ee_quat1 = np.asarray(proprio1["ee_quat"], dtype=np.float32)
        cam_info1 = moved["obs"]["camera_info"]
        wrist_pos1 = np.asarray(cam_info1["wrist_cam"]["pos"], dtype=np.float32)
        wrist_quat1 = np.asarray(cam_info1["wrist_cam"]["quat_wxyz"], dtype=np.float32)
        left_pos1 = np.asarray(cam_info1["over_shoulder_left_camera"]["pos"], dtype=np.float32)
        left_quat1 = np.asarray(cam_info1["over_shoulder_left_camera"]["quat_wxyz"], dtype=np.float32)
        right_pos1 = np.asarray(cam_info1["over_shoulder_right_camera"]["pos"], dtype=np.float32)

        assert float(np.linalg.norm(eef_pos1 - eef_pos0)) > 0.05
        assert float(np.linalg.norm(wrist_pos1 - wrist_pos0)) > 0.05

        offset_pos = np.asarray(_WRIST_CAM.offset.pos, dtype=np.float64)
        offset_rot = _quat_wxyz_to_rotmat(np.asarray(_WRIST_CAM.offset.rot, dtype=np.float64))
        expected_wrist_pos0 = ee_pos0 + _quat_rotate_wxyz(ee_quat0, offset_pos)
        expected_wrist_pos1 = ee_pos1 + _quat_rotate_wxyz(ee_quat1, offset_pos)
        np.testing.assert_allclose(wrist_pos0, expected_wrist_pos0, atol=1e-3)
        np.testing.assert_allclose(wrist_pos1, expected_wrist_pos1, atol=1e-3)

        expected_rot0 = _quat_wxyz_to_rotmat(ee_quat0) @ offset_rot
        expected_rot1 = _quat_wxyz_to_rotmat(ee_quat1) @ offset_rot
        assert _rotmat_angle_rad(_quat_wxyz_to_rotmat(wrist_quat0), expected_rot0) < np.deg2rad(0.5)
        assert _rotmat_angle_rad(_quat_wxyz_to_rotmat(wrist_quat1), expected_rot1) < np.deg2rad(0.5)
        assert _quat_angle_rad(wrist_quat0, wrist_quat1) > 0.1

        np.testing.assert_allclose(left_pos1, left_pos0, atol=1e-5)
        assert _quat_angle_rad(left_quat0, left_quat1) < 1e-4
        np.testing.assert_allclose(right_pos1, right_pos0, atol=1e-5)

        expected_ros_rot1 = _quat_wxyz_to_rotmat(wrist_quat1) @ np.diag([1.0, -1.0, -1.0])
        for recorder in (
            InitialStateRecorder(InitialStateRecorderCfg(), service.env),
            InitialCameraExtrinsicsRecorder(InitialCameraExtrinsicsRecorderCfg(), service.env),
        ):
            recorder._init_cameras()
            for env_ids in (None, [0]):
                poses = recorder._get_camera_poses(env_ids)
                rec_pos = poses["wrist_cam"]["position"][0].detach().cpu().numpy()
                rec_quat = poses["wrist_cam"]["orientation"][0].detach().cpu().numpy()
                np.testing.assert_allclose(rec_pos, wrist_pos1, atol=1e-5)
                assert _rotmat_angle_rad(_quat_wxyz_to_rotmat(rec_quat), expected_ros_rot1) < 1e-4
                rec_left = poses["over_shoulder_left_camera"]["position"][0].detach().cpu().numpy()
                np.testing.assert_allclose(rec_left, left_pos1, atol=1e-5)
    finally:
        service.close_task()
