# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Privileged scene mesh and canonical USD asset_id extraction for robolab.sim.v1."""

from __future__ import annotations

import posixpath
import re
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

from robolab.eval.grasp_annotations import (
    GraspAnnotationLibrary,
    resolve_prim_grasp_transform,
    transform_local_grasps,
)

DEFAULT_MAX_FACES = 4000
BOX_FACES = np.array(
    [
        [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6],
        [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
        [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5],
    ],
    dtype=np.int32,
)
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _as_numpy(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _triangulate_faces(face_vertex_counts: Any, face_vertex_indices: Any, num_vertices: int) -> np.ndarray:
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


def _compact_mesh(vertices: Any, faces: Any) -> tuple[np.ndarray, np.ndarray]:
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


def _cluster_mesh(vertices: np.ndarray, faces: np.ndarray, grid_res: int) -> tuple[np.ndarray, np.ndarray]:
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


def _select_face_subset(vertices: np.ndarray, faces: np.ndarray, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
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


def _decimate_mesh(vertices: Any, faces: Any, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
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


def _extract_com_local(body: Any) -> np.ndarray | None:
    data = getattr(body, "data", None)
    com = getattr(data, "body_com_pos_b", None) if data is not None else None
    if com is None:
        return None
    arr = np.asarray(_as_numpy(com[0]), dtype=np.float32)
    if arr.ndim == 2 and arr.shape == (1, 3):
        arr = arr[0]
    if arr.shape != (3,) or not np.isfinite(arr).all():
        return None
    return np.ascontiguousarray(arr, dtype=np.float32)


def extract_prim_mesh(prim: Any, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    from pxr import Usd, UsdGeom

    from robolab.core.utils import usd_utils

    time_code = Usd.TimeCode.Default()
    xform_cache = UsdGeom.XformCache(time_code)
    root_to_world = xform_cache.GetLocalToWorldTransform(prim)
    world_to_root_rigid = root_to_world.RemoveScaleShear().GetInverse()

    def collect(include_hidden: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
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


def _relative_to_assets(candidate_posix: str, assets_roots: list[str]) -> str | None:
    norm_candidate = posixpath.normpath(candidate_posix)
    for root in assets_roots:
        norm_root = posixpath.normpath(root)
        try:
            rel = PurePosixPath(norm_candidate).relative_to(PurePosixPath(norm_root))
        except ValueError:
            continue
        rel_str = rel.as_posix()
        if rel_str and rel_str not in (".", "/") and not rel_str.startswith(".."):
            return rel_str
    return None


def _assets_root_candidates(assets_dir: str | Path | None) -> list[str]:
    if assets_dir is None:
        from robolab import constants

        assets_dir = constants.ASSET_DIR
    assets_path = Path(assets_dir)
    roots = [posixpath.normpath(assets_path.as_posix())]
    resolved = posixpath.normpath(assets_path.resolve().as_posix())
    if resolved not in roots:
        roots.append(resolved)
    return roots


def normalize_asset_id(
    payload_path: str | None,
    scene_usd_path: str | Path | None = None,
    assets_dir: str | Path | None = None,
) -> str | None:
    if not isinstance(payload_path, str):
        return None
    raw = payload_path.strip().replace("\\", "/")
    if not raw or raw.endswith("/") or raw.startswith("//"):
        return None
    if _URI_SCHEME_RE.match(raw):
        if raw.lower().startswith("file://"):
            raw = unquote(urlparse(raw).path)
            if not raw or raw.endswith("/"):
                return None
        else:
            return None

    if raw.startswith("/"):
        assets_roots = _assets_root_candidates(assets_dir)
        candidates = [raw]
        resolved_raw = Path(raw).resolve().as_posix()
        if resolved_raw not in candidates:
            candidates.append(resolved_raw)
        for candidate in candidates:
            rel = _relative_to_assets(candidate, assets_roots)
            if rel is not None:
                return rel
        return None

    if scene_usd_path is not None and str(scene_usd_path).strip():
        assets_roots = _assets_root_candidates(assets_dir)
        scene_path = Path(str(scene_usd_path).strip().replace("\\", "/"))
        if not scene_path.is_absolute():
            assets_path = Path(assets_roots[0])
            if scene_path.parts and scene_path.parts[0] == assets_path.name:
                scene_path = assets_path.parent / scene_path
            else:
                scene_path = assets_path / scene_path
        base_dirs = [scene_path.parent.as_posix()]
        resolved_base = scene_path.parent.resolve().as_posix()
        if resolved_base not in base_dirs:
            base_dirs.append(resolved_base)
        for base_dir in base_dirs:
            joined = posixpath.normpath(posixpath.join(base_dir, raw))
            rel = _relative_to_assets(joined, assets_roots)
            if rel is not None:
                return rel
            resolved_joined = Path(joined).resolve().as_posix()
            if resolved_joined != joined:
                rel = _relative_to_assets(resolved_joined, assets_roots)
                if rel is not None:
                    return rel
        return None

    norm_rel = posixpath.normpath(raw)
    if norm_rel.startswith("assets/"):
        norm_rel = norm_rel[len("assets/") :]
    if not norm_rel or norm_rel in (".", "..") or norm_rel.startswith("../") or norm_rel.startswith("/"):
        return None
    return norm_rel


def _payload_layer_path(prim: Any, target_asset_path: str) -> str | None:
    get_stack = getattr(prim, "GetPrimStack", None)
    if not callable(get_stack):
        return None
    stack = get_stack()
    if not isinstance(stack, (list, tuple)):
        return None
    for prim_spec in stack:
        payload_list = getattr(prim_spec, "payloadList", None)
        prepended = getattr(payload_list, "prependedItems", None) if payload_list is not None else None
        if prepended is None or not hasattr(prepended, "__iter__"):
            continue
        for payload in prepended:
            if getattr(payload, "assetPath", None) == target_asset_path:
                layer = getattr(prim_spec, "layer", None)
                layer_path = getattr(layer, "realPath", None) or getattr(layer, "identifier", None)
                if isinstance(layer_path, str) and layer_path and not layer_path.startswith("anon:"):
                    return layer_path
    return None


def extract_prim_asset_id(
    prim: Any,
    scene_usd_path: str | Path | None = None,
    assets_dir: str | Path | None = None,
) -> str | None:
    from robolab import constants
    from robolab.core.utils import usd_utils

    if prim is None:
        return None
    resolved_assets_dir = constants.ASSET_DIR if assets_dir is None else assets_dir
    payloads = usd_utils.get_prim_payload(prim, as_string=True)
    for raw_payload in payloads or ():
        if not isinstance(raw_payload, str) or not raw_payload.strip():
            continue
        anchor_path = _payload_layer_path(prim, raw_payload) or scene_usd_path
        return normalize_asset_id(raw_payload, scene_usd_path=anchor_path, assets_dir=resolved_assets_dir)
    return None


def extract_prim_asset_transform(
    prim: Any,
    asset_id: str | None = None,
    assets_dir: str | Path | None = None,
) -> np.ndarray | None:
    return resolve_prim_grasp_transform(prim, asset_id=asset_id, assets_dir=assets_dir)


def build_scene_mesh_entry(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    com_local: np.ndarray | None,
    is_fixture: bool,
    asset_id: str | None,
    grasp_library: GraspAnnotationLibrary | None = None,
    asset_transform: np.ndarray | None = None,
) -> dict[str, Any]:
    grasps = grasp_library.get_grasps(asset_id) if grasp_library is not None else ()
    if grasps and asset_transform is not None:
        grasps = transform_local_grasps(grasps, asset_transform)
    return {
        "vertices": vertices,
        "faces": faces,
        "com_local": com_local,
        "is_fixture": bool(is_fixture),
        "asset_id": asset_id,
        "local_grasps": [grasp.to_dict() for grasp in grasps],
    }
