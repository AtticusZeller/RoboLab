# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline validator, multi-view mesh+grasp visualizer, and live SimService verifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from robolab.eval.grasp_annotations import (
    DEFAULT_GRASP_ANNOTATIONS_RELPATH,
    GraspAnnotationLibrary,
    LocalGrasp,
    load_grasp_annotations,
)

DEFAULT_BENCHMARK_TASKS = (
    "ReorientRedMugTask",
    "PutTwoMugsOnShelfTask",
    "SpoonInMugTask",
    "FoodPacking2BoxesTask",
    "BlockStackingSpecifiedOrderTask",
    "BananaInBowlTask",
)

GRASP_COLORS = (
    "#e6194b",
    "#3cb44b",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#42d4f4",
    "#f032e6",
    "#9a6324",
    "#008080",
    "#800000",
)


def asset_id_to_stem(asset_id: str) -> str:
    stem = asset_id.replace("/", "__")
    for suffix in (".usd", ".usda", ".usdc", ".usdz"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def save_mesh_npz(
    path: Path,
    *,
    asset_id: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    com_local: np.ndarray | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    com_arr = (
        np.asarray(com_local, dtype=np.float32).reshape(3)
        if com_local is not None
        else np.full((3,), np.nan, dtype=np.float32)
    )
    np.savez_compressed(
        path,
        asset_id=np.asarray(asset_id),
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        com_local=com_arr,
    )


def load_mesh_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        asset_id = str(data["asset_id"].item())
        vertices = np.asarray(data["vertices"], dtype=np.float32)
        faces = np.asarray(data["faces"], dtype=np.int32)
        com_raw = np.asarray(data["com_local"], dtype=np.float32)
        com_local = com_raw if com_raw.shape == (3,) and np.isfinite(com_raw).all() else None
    return {
        "asset_id": asset_id,
        "vertices": vertices,
        "faces": faces,
        "com_local": com_local,
    }


def _sample_surface_points(vertices: np.ndarray, faces: np.ndarray, max_points: int = 12000) -> np.ndarray:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(verts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(tris) == 0:
        return verts
    tri_pts = verts[tris]
    centroids = tri_pts.mean(axis=1)
    edge_mids = np.concatenate(
        [
            0.5 * (tri_pts[:, 0] + tri_pts[:, 1]),
            0.5 * (tri_pts[:, 1] + tri_pts[:, 2]),
            0.5 * (tri_pts[:, 2] + tri_pts[:, 0]),
        ],
        axis=0,
    )
    combined = np.concatenate([verts, centroids, edge_mids], axis=0)
    if len(combined) > max_points:
        step = np.linspace(0, len(combined) - 1, max_points, dtype=np.int64)
        combined = combined[step]
    return combined


def audit_grasp_against_mesh(grasp: LocalGrasp, vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    pts = _sample_surface_points(vertices, faces)
    point = np.asarray(grasp.grasp_point_local, dtype=np.float64)
    approach = np.asarray(grasp.approach_dir_local, dtype=np.float64)
    closing = np.asarray(grasp.closing_axis_local, dtype=np.float64)
    binormal = np.cross(approach, closing)
    binormal /= float(np.linalg.norm(binormal))

    vmin = vertices.min(axis=0).astype(np.float64)
    vmax = vertices.max(axis=0).astype(np.float64)
    aabb_margin = float(np.maximum(np.maximum(vmin - point, point - vmax), 0.0).max())
    nearest_dist = float(np.linalg.norm(pts - point, axis=1).min()) if len(pts) else float("inf")

    rel = pts - point
    u_a = rel @ approach
    u_c = rel @ closing
    u_b = rel @ binormal

    half_w = 0.5 * grasp.width_m
    between_mask = (np.abs(u_a) <= 0.015) & (np.abs(u_b) <= 0.014) & (np.abs(u_c) <= half_w + 0.008)
    between_u_c = u_c[between_mask]
    measured_span = float(between_u_c.max() - between_u_c.min()) if len(between_u_c) >= 2 else 0.0

    corridor_mask = (
        (u_a >= -grasp.pregrasp_offset_m)
        & (u_a <= -0.045)
        & (np.abs(u_c) <= max(half_w, 0.025))
        & (np.abs(u_b) <= 0.018)
    )
    corridor_hits = int(corridor_mask.sum())

    open_half_w = half_w + 0.012
    pad_hit_mask = (
        (u_a >= -0.025)
        & (u_a <= 0.010)
        & (np.abs(u_b) <= 0.010)
        & (np.abs(np.abs(u_c) - open_half_w) <= 0.004)
    )
    open_pad_hits = int(pad_hit_mask.sum())

    warnings: list[str] = []
    if aabb_margin > 0.025:
        warnings.append(f"grasp_point_local is {aabb_margin * 1e3:.1f}mm outside mesh AABB")
    if len(between_u_c) == 0:
        warnings.append("no mesh points found inside fingertip jaw span")
    elif measured_span > grasp.width_m + 0.012:
        warnings.append(f"local jaw span {measured_span * 1e3:.1f}mm exceeds width_m {grasp.width_m * 1e3:.1f}mm")
    if corridor_hits > 0:
        warnings.append(f"{corridor_hits} mesh samples intersect wrist approach corridor")
    if open_pad_hits > 0:
        warnings.append(f"{open_pad_hits} mesh samples intersect open finger pads")

    return {
        "nearest_surface_dist_m": nearest_dist,
        "aabb_outside_margin_m": aabb_margin,
        "between_jaw_samples": int(len(between_u_c)),
        "measured_span_m": measured_span,
        "corridor_hits": corridor_hits,
        "open_pad_hits": open_pad_hits,
        "warnings": warnings,
    }


def _default_annotations_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    return repo_root / "assets" / DEFAULT_GRASP_ANNOTATIONS_RELPATH


def _load_mesh_map(meshes_dir: Path) -> dict[str, dict[str, Any]]:
    mesh_map: dict[str, dict[str, Any]] = {}
    for npz_path in sorted(meshes_dir.glob("*.npz")):
        loaded = load_mesh_npz(npz_path)
        mesh_map[loaded["asset_id"]] = loaded
    return mesh_map


def cmd_check(args: argparse.Namespace) -> int:
    annotations_path = Path(args.annotations) if args.annotations else _default_annotations_path()
    library = load_grasp_annotations(annotations_path)
    print(
        f"Schema OK: {annotations_path} "
        f"({len(library.templates)} templates, {len(library)} assets)"
    )

    mesh_map = _load_mesh_map(Path(args.meshes_dir)) if args.meshes_dir else {}
    warning_count = 0
    for asset_id in library.asset_ids():
        grasps = library.get_grasps(asset_id)
        widths_mm = [g.width_m * 1e3 for g in grasps]
        scores = [g.score for g in grasps]
        print(
            f"  {asset_id}: {len(grasps)} grasps | "
            f"width=[{min(widths_mm):.1f}, {max(widths_mm):.1f}]mm | "
            f"score=[{min(scores):.2f}, {max(scores):.2f}]"
        )
        if args.max_width_m is not None:
            for idx, grasp in enumerate(grasps):
                if grasp.width_m > args.max_width_m:
                    warning_count += 1
                    print(
                        f"    [WARN] grasp[{idx}] width_m={grasp.width_m:.4f} > max_width_m={args.max_width_m:.4f}"
                    )
        if asset_id in mesh_map:
            mesh = mesh_map[asset_id]
            for idx, grasp in enumerate(grasps):
                report = audit_grasp_against_mesh(grasp, mesh["vertices"], mesh["faces"])
                tag_str = ",".join(grasp.tags)
                print(
                    f"    #{idx} [{tag_str}] w={grasp.width_m * 1e3:.1f}mm "
                    f"span={report['measured_span_m'] * 1e3:.1f}mm "
                    f"samples={report['between_jaw_samples']} "
                    f"corridor_hits={report['corridor_hits']} "
                    f"pad_hits={report['open_pad_hits']}"
                )
                for msg in report["warnings"]:
                    warning_count += 1
                    print(f"      [WARN] #{idx}: {msg}")

    if args.strict_geometry and warning_count > 0:
        print(f"Geometry audit failed with {warning_count} warning(s).", file=sys.stderr)
        return 1
    return 0


def _draw_grasp_2d(
    ax: Any,
    grasp: LocalGrasp,
    i_axis: int,
    j_axis: int,
    color: str,
    label: str | None = None,
) -> None:
    p = np.asarray(grasp.grasp_point_local, dtype=np.float64)
    a = np.asarray(grasp.approach_dir_local, dtype=np.float64)
    c = np.asarray(grasp.closing_axis_local, dtype=np.float64)
    half_w = 0.5 * grasp.width_m
    open_half_w = half_w + 0.012
    fork_depth = min(0.038, 0.5 * grasp.pregrasp_offset_m)
    tip_ext = 0.008

    pre = p - grasp.pregrasp_offset_m * a
    jaw_l = p - half_w * c
    jaw_r = p + half_w * c

    palm_l = p - open_half_w * c - fork_depth * a
    palm_r = p + open_half_w * c - fork_depth * a
    tip_l = p - open_half_w * c + tip_ext * a
    tip_r = p + open_half_w * c + tip_ext * a

    ax.plot(
        [tip_l[i_axis], palm_l[i_axis], palm_r[i_axis], tip_r[i_axis]],
        [tip_l[j_axis], palm_l[j_axis], palm_r[j_axis], tip_r[j_axis]],
        linestyle="--",
        linewidth=1.1,
        color=color,
        alpha=0.65,
    )
    ax.plot(
        [jaw_l[i_axis], jaw_r[i_axis]],
        [jaw_l[j_axis], jaw_r[j_axis]],
        linewidth=2.6,
        color=color,
        solid_capstyle="round",
    )
    ax.annotate(
        "",
        xy=(p[i_axis], p[j_axis]),
        xytext=(pre[i_axis], pre[j_axis]),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "mutation_scale": 11},
    )
    ax.scatter([p[i_axis]], [p[j_axis]], color=color, s=32, zorder=6, edgecolors="black", linewidths=0.5, label=label)


def render_asset_figure(
    *,
    asset_id: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    com_local: np.ndarray | None,
    grasps: tuple[LocalGrasp, ...],
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    dims = vmax - vmin
    center = 0.5 * (vmin + vmax)
    max_pre = max((g.pregrasp_offset_m for g in grasps), default=0.06)
    half_span = max(float(dims.max()) * 0.55 + max_pre * 0.65, 0.08)

    fig = plt.figure(figsize=(13.5, 11.5), dpi=150)
    ortho_specs = [
        (221, 0, 1, "XY (Top-Down, +Z out)", "X (m)", "Y (m)"),
        (222, 0, 2, "XZ (Front, -Y view)", "X (m)", "Z (m)"),
        (223, 1, 2, "YZ (Side, +X view)", "Y (m)", "Z (m)"),
    ]

    edge_indices = np.empty((0, 2), dtype=np.int64)
    if len(tris) > 0:
        edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
        if len(edges) > 2500:
            step = np.linspace(0, len(edges) - 1, 2500, dtype=np.int64)
            edges = edges[step]
        edge_indices = edges

    axis_len = max(float(dims.max()) * 0.35, 0.03)
    axis_colors = ("#d62728", "#2ca02c", "#1f77b4")

    for subplot_idx, i_axis, j_axis, title, xlabel, ylabel in ortho_specs:
        ax = fig.add_subplot(subplot_idx)
        if len(edge_indices) > 0:
            segs = np.stack(
                [verts[edge_indices[:, 0]][:, [i_axis, j_axis]], verts[edge_indices[:, 1]][:, [i_axis, j_axis]]],
                axis=1,
            )
            ax.add_collection(LineCollection(segs, colors="#7a8b99", linewidths=0.35, alpha=0.32, zorder=1))
        ax.scatter(verts[:, i_axis], verts[:, j_axis], s=2.2, color="#394b59", alpha=0.45, zorder=2)

        for axis_id, axis_color in enumerate(axis_colors):
            vec = np.zeros(3, dtype=np.float64)
            vec[axis_id] = axis_len
            if abs(vec[i_axis]) > 0 or abs(vec[j_axis]) > 0:
                ax.plot([0.0, vec[i_axis]], [0.0, vec[j_axis]], color=axis_color, lw=1.4, alpha=0.85, zorder=3)

        if com_local is not None:
            ax.scatter(
                [com_local[i_axis]],
                [com_local[j_axis]],
                marker="x",
                s=55,
                linewidths=1.8,
                color="black",
                zorder=5,
                label="com_local" if subplot_idx == 221 else None,
            )

        for g_idx, grasp in enumerate(grasps):
            color = GRASP_COLORS[g_idx % len(GRASP_COLORS)]
            lbl = (
                f"#{g_idx} s={grasp.score:.2f} w={grasp.width_m * 1e3:.0f}mm [{'/'.join(grasp.tags)}]"
                if subplot_idx == 221
                else None
            )
            _draw_grasp_2d(ax, grasp, i_axis, j_axis, color, label=lbl)

        ax.set_xlim(center[i_axis] - half_span, center[i_axis] + half_span)
        ax.set_ylim(center[j_axis] - half_span, center[j_axis] + half_span)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)

    ax3d = fig.add_subplot(224, projection="3d")
    if len(tris) > 0:
        tri_sub = tris[np.linspace(0, len(tris) - 1, min(len(tris), 1200), dtype=np.int64)]
        ax3d.plot_trisurf(
            verts[:, 0],
            verts[:, 1],
            verts[:, 2],
            triangles=tri_sub,
            color="#9fb3c8",
            alpha=0.28,
            edgecolor="#52606d",
            linewidth=0.2,
        )
    else:
        ax3d.scatter(verts[:, 0], verts[:, 1], verts[:, 2], s=3, color="#52606d", alpha=0.45)

    for axis_id, axis_color in enumerate(axis_colors):
        vec = np.zeros(3, dtype=np.float64)
        vec[axis_id] = axis_len
        ax3d.plot([0.0, vec[0]], [0.0, vec[1]], [0.0, vec[2]], color=axis_color, lw=1.6)

    if com_local is not None:
        ax3d.scatter([com_local[0]], [com_local[1]], [com_local[2]], marker="x", s=50, color="black")

    for g_idx, grasp in enumerate(grasps):
        color = GRASP_COLORS[g_idx % len(GRASP_COLORS)]
        p = np.asarray(grasp.grasp_point_local, dtype=np.float64)
        a = np.asarray(grasp.approach_dir_local, dtype=np.float64)
        c = np.asarray(grasp.closing_axis_local, dtype=np.float64)
        pre = p - grasp.pregrasp_offset_m * a
        jaw_l = p - 0.5 * grasp.width_m * c
        jaw_r = p + 0.5 * grasp.width_m * c
        ax3d.plot([pre[0], p[0]], [pre[1], p[1]], [pre[2], p[2]], color=color, lw=1.6)
        ax3d.plot([jaw_l[0], jaw_r[0]], [jaw_l[1], jaw_r[1]], [jaw_l[2], jaw_r[2]], color=color, lw=2.6)
        ax3d.scatter([p[0]], [p[1]], [p[2]], color=color, s=28)

    ax3d.set_xlim(center[0] - half_span, center[0] + half_span)
    ax3d.set_ylim(center[1] - half_span, center[1] + half_span)
    ax3d.set_zlim(center[2] - half_span, center[2] + half_span)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.view_init(elev=26, azim=38)
    ax3d.set_title("3D Isometric", fontsize=10, fontweight="bold")
    ax3d.set_xlabel("X (m)", fontsize=8)
    ax3d.set_ylabel("Y (m)", fontsize=8)
    ax3d.set_zlabel("Z (m)", fontsize=8)

    com_str = (
        f"[{com_local[0] * 1e3:.1f}, {com_local[1] * 1e3:.1f}, {com_local[2] * 1e3:.1f}]mm"
        if com_local is not None
        else "None"
    )
    fig.suptitle(
        f"{asset_id}  |  dims=[{dims[0] * 1e3:.1f}, {dims[1] * 1e3:.1f}, {dims[2] * 1e3:.1f}]mm  |  "
        f"aabb=[{vmin[0] * 1e3:.1f}..{vmax[0] * 1e3:.1f}, "
        f"{vmin[1] * 1e3:.1f}..{vmax[1] * 1e3:.1f}, "
        f"{vmin[2] * 1e3:.1f}..{vmax[2] * 1e3:.1f}]mm  |  com={com_str}  |  grasps={len(grasps)}",
        fontsize=10.5,
        fontweight="bold",
        y=0.985,
    )

    handles, labels = fig.axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(3, max(1, len(labels))),
            fontsize=8.5,
            frameon=True,
            bbox_to_anchor=(0.5, 0.005),
        )
    fig.tight_layout(rect=(0.0, 0.08 if handles else 0.01, 1.0, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def cmd_render(args: argparse.Namespace) -> int:
    annotations_path = Path(args.annotations) if args.annotations else _default_annotations_path()
    library = load_grasp_annotations(annotations_path, allow_missing=bool(args.include_unannotated))
    mesh_map = _load_mesh_map(Path(args.meshes_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_assets = list(args.assets) if args.assets else sorted(mesh_map.keys())
    rendered = 0
    for asset_id in target_assets:
        if asset_id not in mesh_map:
            print(f"[SKIP] mesh not found for {asset_id}", file=sys.stderr)
            continue
        grasps = library.get_grasps(asset_id)
        if not grasps and not args.include_unannotated:
            continue
        mesh = mesh_map[asset_id]
        out_path = out_dir / f"{asset_id_to_stem(asset_id)}.png"
        render_asset_figure(
            asset_id=asset_id,
            vertices=mesh["vertices"],
            faces=mesh["faces"],
            com_local=mesh["com_local"],
            grasps=grasps,
            out_path=out_path,
        )
        rendered += 1
        print(f"Rendered {out_path} ({len(grasps)} grasps)")

    if rendered == 0:
        print("No figures rendered.", file=sys.stderr)
        return 1
    return 0


def _quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _boot_headless_app(device: str):
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    import cv2  # noqa: F401
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=True,
        device=device,
        enable_cameras=True,
        carb_settings={
            "/log/level": "warn",
            "/log/outputStreamLevel": "warn",
            "/log/fileLogLevel": "warn",
        },
    )
    return launcher.app


def cmd_extract_meshes(args: argparse.Namespace) -> int:
    app = _boot_headless_app(args.device)
    try:
        from robolab.eval.sim_service import SimService

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        svc = SimService(device=args.device, privileged=True)
        summary: dict[str, Any] = {"tasks": {}, "assets": {}}
        try:
            for task in args.tasks:
                load_resp = svc.request(
                    {
                        "id": f"load-{task}",
                        "op": "load_task",
                        "params": {
                            "task": task,
                            "record": False,
                            "save_per_camera_videos": False,
                            "save_viewport_video": False,
                            "output_dir": str(out_dir / "_sim_out"),
                        },
                    }
                )
                if not load_resp["ok"]:
                    raise RuntimeError(f"load_task({task}) failed: {load_resp}")
                reset_resp = svc.request(
                    {
                        "id": f"reset-{task}",
                        "op": "reset",
                        "params": {"run_idx": 0, "include_images": False, "include_privileged": True},
                    }
                )
                if not reset_resp["ok"]:
                    raise RuntimeError(f"reset({task}) failed: {reset_resp}")
                mesh_resp = svc.request(
                    {
                        "id": f"meshes-{task}",
                        "op": "get_scene_meshes",
                        "params": {"max_faces": int(args.max_faces)},
                    }
                )
                if not mesh_resp["ok"]:
                    raise RuntimeError(f"get_scene_meshes({task}) failed: {mesh_resp}")

                priv_objects = reset_resp["data"]["privileged"]["objects"]
                meshes = mesh_resp["data"]["meshes"]
                task_entries: dict[str, Any] = {}
                for prim_name, entry in sorted(meshes.items()):
                    asset_id = entry["asset_id"]
                    verts = np.asarray(entry["vertices"], dtype=np.float32)
                    faces = np.asarray(entry["faces"], dtype=np.int32)
                    com_local = entry["com_local"]
                    vmin = verts.min(axis=0).tolist() if len(verts) else None
                    vmax = verts.max(axis=0).tolist() if len(verts) else None
                    dims = (verts.max(axis=0) - verts.min(axis=0)).tolist() if len(verts) else None

                    pose_info: dict[str, Any] | None = None
                    if prim_name in priv_objects:
                        pos = np.asarray(priv_objects[prim_name]["pos"], dtype=np.float64)
                        quat = np.asarray(priv_objects[prim_name]["quat"], dtype=np.float64)
                        rot = _quat_wxyz_to_rotmat(quat)
                        pose_info = {
                            "pos_world": np.round(pos, 5).tolist(),
                            "quat_wxyz": np.round(quat, 5).tolist(),
                            "local_x_in_world": np.round(rot[:, 0], 4).tolist(),
                            "local_y_in_world": np.round(rot[:, 1], 4).tolist(),
                            "local_z_in_world": np.round(rot[:, 2], 4).tolist(),
                        }

                    task_entries[prim_name] = {
                        "asset_id": asset_id,
                        "is_fixture": bool(entry["is_fixture"]),
                        "num_vertices": int(len(verts)),
                        "num_faces": int(len(faces)),
                        "pose": pose_info,
                    }

                    if asset_id and (args.include_fixtures or not entry["is_fixture"]):
                        if asset_id not in summary["assets"]:
                            npz_path = out_dir / f"{asset_id_to_stem(asset_id)}.npz"
                            save_mesh_npz(
                                npz_path,
                                asset_id=asset_id,
                                vertices=verts,
                                faces=faces,
                                com_local=com_local,
                            )
                            summary["assets"][asset_id] = {
                                "npz": npz_path.name,
                                "is_fixture": bool(entry["is_fixture"]),
                                "num_vertices": int(len(verts)),
                                "num_faces": int(len(faces)),
                                "aabb_min": vmin,
                                "aabb_max": vmax,
                                "dims": dims,
                                "com_local": com_local.tolist() if com_local is not None else None,
                                "instances": [],
                            }
                        summary["assets"][asset_id]["instances"].append(
                            {
                                "task": task,
                                "prim_name": prim_name,
                                "aabb_min": vmin,
                                "aabb_max": vmax,
                                "com_local": com_local.tolist() if com_local is not None else None,
                                "pose": pose_info,
                            }
                        )
                summary["tasks"][task] = task_entries
                print(f"[extract-meshes] {task}: {len(meshes)} prims extracted", flush=True)
                svc.request({"id": f"close-{task}", "op": "close_task", "params": {}})
        finally:
            svc.close_task()

        summary_path = out_dir / "mesh_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Extracted {len(summary['assets'])} unique assets across {len(args.tasks)} tasks -> {summary_path}", flush=True)
        return 0
    finally:
        try:
            app.close()
        except SystemExit:
            pass


def cmd_verify_live(args: argparse.Namespace) -> int:
    annotations_path = Path(args.annotations) if args.annotations else _default_annotations_path()
    library: GraspAnnotationLibrary = load_grasp_annotations(annotations_path)
    app = _boot_headless_app(args.device)
    try:
        from robolab.eval.sim_service import SimService
        from robolab.eval.websocket_transport import MsgPackNumpy

        codec = MsgPackNumpy()
        out_root = Path(args.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        unpriv = SimService(device=args.device, privileged=False, grasp_annotations_path=annotations_path)
        try:
            denied = unpriv.request({"id": "unpriv-meshes", "op": "get_scene_meshes", "params": {}})
            if denied["ok"] or denied["error"]["code"] != "PRIVILEGED_DISABLED":
                raise AssertionError(f"Expected PRIVILEGED_DISABLED, got {denied}")
            first_task = args.tasks[0]
            load_u = unpriv.request(
                {
                    "id": "unpriv-load",
                    "op": "load_task",
                    "params": {
                        "task": first_task,
                        "record": False,
                        "save_per_camera_videos": False,
                        "save_viewport_video": False,
                        "output_dir": str(out_root / "_unpriv"),
                    },
                }
            )
            if not load_u["ok"]:
                raise AssertionError(f"Unprivileged load_task failed: {load_u}")
            denied_loaded = unpriv.request({"id": "unpriv-meshes-loaded", "op": "get_scene_meshes", "params": {}})
            if denied_loaded["ok"] or denied_loaded["error"]["code"] != "PRIVILEGED_DISABLED":
                raise AssertionError(f"Expected PRIVILEGED_DISABLED after load_task, got {denied_loaded}")
            reset_u = unpriv.request(
                {"id": "unpriv-reset", "op": "reset", "params": {"run_idx": 0, "include_images": False}}
            )
            if not reset_u["ok"]:
                raise AssertionError(f"Unprivileged reset failed: {reset_u}")
            state_u = unpriv.request({"id": "unpriv-state", "op": "get_state", "params": {"include_images": False}})
            if not state_u["ok"] or "privileged" in state_u["data"]:
                raise AssertionError(f"Unexpected privileged leak in get_state: {state_u}")
            state_blob = json.dumps(state_u["data"], default=str)
            if "local_grasps" in state_blob or "asset_id" in state_blob:
                raise AssertionError("Privileged metadata leaked into non-privileged get_state payload")
            print(f"[PASS] Non-privileged isolation verified on {first_task} (PRIVILEGED_DISABLED, zero leak)", flush=True)
        finally:
            unpriv.close_task()

        priv = SimService(device=args.device, privileged=True, grasp_annotations_path=annotations_path)
        seen_annotated: set[str] = set()
        try:
            for task in args.tasks:
                load_p = priv.request(
                    {
                        "id": f"load-{task}",
                        "op": "load_task",
                        "params": {
                            "task": task,
                            "record": False,
                            "save_per_camera_videos": False,
                            "save_viewport_video": False,
                            "output_dir": str(out_root / "_priv"),
                        },
                    }
                )
                if not load_p["ok"]:
                    raise AssertionError(f"load_task({task}) failed: {load_p}")
                resp1 = priv.request({"id": f"meshes1-{task}", "op": "get_scene_meshes", "params": {}})
                resp2 = priv.request({"id": f"meshes2-{task}", "op": "get_scene_meshes", "params": {}})
                if not resp1["ok"] or not resp2["ok"]:
                    raise AssertionError(f"get_scene_meshes({task}) failed")
                unpacked = codec.unpack(codec.pack(resp1["data"]))
                meshes = unpacked["meshes"]
                if resp2["data"]["meshes"] is not resp1["data"]["meshes"]:
                    raise AssertionError(f"Expected cached meshes object on second call for {task}")

                task_summary: list[str] = []
                for prim_name, entry in sorted(meshes.items()):
                    asset_id = entry["asset_id"]
                    grasps = entry["local_grasps"]
                    expected = library.get_local_grasps(asset_id)
                    if len(grasps) != len(expected):
                        raise AssertionError(
                            f"{task}.{prim_name} ({asset_id}) local_grasps count mismatch: "
                            f"got {len(grasps)}, expected {len(expected)}"
                        )
                    if expected:
                        seen_annotated.add(asset_id)
                        verts = np.asarray(entry["vertices"], dtype=np.float32)
                        faces = np.asarray(entry["faces"], dtype=np.int32)
                        for idx, (got_g, exp_g) in enumerate(zip(grasps, expected)):
                            if got_g["tags"] != exp_g["tags"] or got_g["score"] != exp_g["score"]:
                                raise AssertionError(f"{task}.{prim_name} grasp[{idx}] metadata mismatch")
                            parsed_g = LocalGrasp(
                                grasp_point_local=tuple(got_g["grasp_point_local"]),
                                approach_dir_local=tuple(got_g["approach_dir_local"]),
                                closing_axis_local=tuple(got_g["closing_axis_local"]),
                                width_m=float(got_g["width_m"]),
                                pregrasp_offset_m=float(got_g["pregrasp_offset_m"]),
                                score=float(got_g["score"]),
                                symmetric_180=bool(got_g["symmetric_180"]),
                                tags=tuple(got_g["tags"]),
                            )
                            audit = audit_grasp_against_mesh(parsed_g, verts, faces)
                            if audit["between_jaw_samples"] == 0:
                                raise AssertionError(
                                    f"{task}.{prim_name} ({asset_id}) grasp[{idx}] missed mesh geometry: {audit}"
                                )
                    task_summary.append(f"{prim_name}({asset_id})={len(grasps)}")
                print(f"[PASS] {task}: " + ", ".join(task_summary), flush=True)
                priv.request({"id": f"close-{task}", "op": "close_task", "params": {}})
        finally:
            priv.close_task()

        missing = sorted(set(library.asset_ids()) - seen_annotated)
        print(f"Verified annotated assets across tasks: {len(seen_annotated)}/{len(library)} (unseen={missing})", flush=True)
        sys.stdout.flush()
        if missing:
            raise AssertionError(f"Annotated assets not seen across verified tasks: {missing}")
        return 0
    finally:
        try:
            app.close()
        except SystemExit:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate, visualize, and live-verify RoboLab grasp annotations.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Validate YAML schema and optional geometry against extracted meshes.")
    p_check.add_argument("--annotations", type=str, default=None, help="Path to grasp_annotations.yaml.")
    p_check.add_argument("--meshes-dir", type=str, default=None, help="Directory of extracted .npz mesh dumps.")
    p_check.add_argument("--max-width-m", type=float, default=None, help="Optional jaw-width warning threshold (m).")
    p_check.add_argument("--strict-geometry", action="store_true", help="Exit non-zero on any geometry warning.")
    p_check.set_defaults(func=cmd_check)

    p_render = sub.add_parser("render", help="Render 4-view mesh + grasp overlay PNGs from extracted .npz meshes.")
    p_render.add_argument("--annotations", type=str, default=None, help="Path to grasp_annotations.yaml.")
    p_render.add_argument("--meshes-dir", type=str, required=True, help="Directory of extracted .npz mesh dumps.")
    p_render.add_argument("--out-dir", type=str, required=True, help="Output directory for PNG visualizations.")
    p_render.add_argument("--assets", nargs="*", default=None, help="Optional asset_id subset to render.")
    p_render.add_argument("--include-unannotated", action="store_true", help="Also render meshes without grasps.")
    p_render.set_defaults(func=cmd_render)

    p_extract = sub.add_parser("extract-meshes", help="Extract ground-truth local meshes via live SimService.")
    p_extract.add_argument("--out-dir", type=str, required=True, help="Output directory for .npz meshes & summary.")
    p_extract.add_argument("--tasks", nargs="+", default=list(DEFAULT_BENCHMARK_TASKS), help="Benchmark task names.")
    p_extract.add_argument("--max-faces", type=int, default=4000, help="Max faces passed to get_scene_meshes.")
    p_extract.add_argument("--device", type=str, default="cuda:0", help="Isaac Sim device.")
    p_extract.add_argument("--include-fixtures", action="store_true", help="Also save fixture meshes.")
    p_extract.set_defaults(func=cmd_extract_meshes)

    p_verify = sub.add_parser("verify-live", help="Verify live SimService local_grasps & non-privileged isolation.")
    p_verify.add_argument("--annotations", type=str, default=None, help="Path to grasp_annotations.yaml.")
    p_verify.add_argument("--tasks", nargs="+", default=list(DEFAULT_BENCHMARK_TASKS), help="Benchmark task names.")
    p_verify.add_argument("--output-dir", type=str, default="/tmp/robolab_verify_live", help="Scratch sim output dir.")
    p_verify.add_argument("--device", type=str, default="cuda:0", help="Isaac Sim device.")
    p_verify.set_defaults(func=cmd_verify_live)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
