# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot-agnostic object-local grasp annotation schema and YAML loader."""

from __future__ import annotations

import functools
import os
import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCHEMA_VERSION = 1
DEFAULT_PREGRASP_OFFSET_M = 0.08
DEFAULT_GRASP_SCORE = 1.0
UNIT_VECTOR_TOL = 1e-2
ORTHOGONALITY_TOL = 1e-3
MAX_TAG_LENGTH = 64
DEFAULT_GRASP_ANNOTATIONS_RELPATH = Path("objects") / "grasp_annotations.yaml"
GRASP_ANNOTATIONS_ENV_VAR = "ROBOLAB_GRASP_ANNOTATIONS_PATH"

_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_TOP_LEVEL_KEYS = frozenset({"schema_version", "templates", "assets"})
_TEMPLATE_KEYS = frozenset({"grasps"})
_ASSET_KEYS = frozenset({"template", "grasps"})
_GRASP_KEYS = frozenset(
    {
        "grasp_point_local",
        "approach_dir_local",
        "closing_axis_local",
        "width_m",
        "pregrasp_offset_m",
        "score",
        "symmetric_180",
        "tags",
    }
)


class _StrictSafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader: _StrictSafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


@dataclass(frozen=True)
class LocalGrasp:
    grasp_point_local: tuple[float, float, float]
    approach_dir_local: tuple[float, float, float]
    closing_axis_local: tuple[float, float, float]
    width_m: float
    pregrasp_offset_m: float = DEFAULT_PREGRASP_OFFSET_M
    score: float = DEFAULT_GRASP_SCORE
    symmetric_180: bool = True
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "grasp_point_local": list(self.grasp_point_local),
            "approach_dir_local": list(self.approach_dir_local),
            "closing_axis_local": list(self.closing_axis_local),
            "width_m": self.width_m,
            "pregrasp_offset_m": self.pregrasp_offset_m,
            "score": self.score,
            "symmetric_180": self.symmetric_180,
            "tags": list(self.tags),
        }


class GraspAnnotationLibrary:
    def __init__(
        self,
        assets: Mapping[str, tuple[LocalGrasp, ...]] | None = None,
        templates: Mapping[str, tuple[LocalGrasp, ...]] | None = None,
        *,
        source_path: Path | None = None,
    ) -> None:
        self._assets: dict[str, tuple[LocalGrasp, ...]] = {k: tuple(v) for k, v in (assets or {}).items()}
        self._templates: dict[str, tuple[LocalGrasp, ...]] = {k: tuple(v) for k, v in (templates or {}).items()}
        self.source_path = source_path

    @property
    def templates(self) -> Mapping[str, tuple[LocalGrasp, ...]]:
        return dict(self._templates)

    def asset_ids(self) -> tuple[str, ...]:
        return tuple(self._assets.keys())

    def get_grasps(self, asset_id: str | None) -> tuple[LocalGrasp, ...]:
        if not isinstance(asset_id, str) or not asset_id:
            return ()
        return self._assets.get(asset_id, ())

    def get_local_grasps(self, asset_id: str | None) -> list[dict[str, Any]]:
        return [grasp.to_dict() for grasp in self.get_grasps(asset_id)]

    def __contains__(self, asset_id: object) -> bool:
        return isinstance(asset_id, str) and asset_id in self._assets

    def __len__(self) -> int:
        return len(self._assets)


def _require_finite_float(value: Any, *, field: str, context: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{context}.{field} must be a finite number, got {value!r}")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{context}.{field} must be finite, got {value!r}")
    if positive and out <= 0.0:
        raise ValueError(f"{context}.{field} must be > 0, got {out!r}")
    return out


def _require_vec3(value: Any, *, field: str, context: str) -> np.ndarray:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{context}.{field} must be a 3-element sequence")
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.shape[0] != 3:
            raise ValueError(f"{context}.{field} must have shape (3,), got {value.shape}")
        items = value.tolist()
    elif isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise ValueError(f"{context}.{field} must have length 3, got {len(value)}")
        items = list(value)
    else:
        raise ValueError(f"{context}.{field} must be a 3-element sequence, got {type(value).__name__}")
    coords = [_require_finite_float(v, field=f"{field}[{idx}]", context=context) for idx, v in enumerate(items)]
    return np.asarray(coords, dtype=np.float64)


def _normalize_unit_vec3(value: Any, *, field: str, context: str) -> np.ndarray:
    vec = _require_vec3(value, field=field, context=context)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-6 or abs(norm - 1.0) > UNIT_VECTOR_TOL:
        raise ValueError(f"{context}.{field} must be a unit vector (norm={norm:.6f})")
    return vec / norm


def _validate_tags(value: Any, *, context: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{context}.tags must be a list of strings")
    tags: list[str] = []
    for idx, tag in enumerate(value):
        if not isinstance(tag, str) or not tag or tag.strip() != tag or len(tag) > MAX_TAG_LENGTH:
            raise ValueError(f"{context}.tags[{idx}] must be a non-empty trimmed string <= {MAX_TAG_LENGTH} chars")
        tags.append(tag)
    return tuple(tags)


def _validate_asset_id(asset_id: Any) -> str:
    if not isinstance(asset_id, str) or not asset_id or asset_id.strip() != asset_id:
        raise ValueError(f"Invalid asset_id key: {asset_id!r}")
    if "\\" in asset_id or _URI_SCHEME_RE.match(asset_id) or asset_id.startswith("/") or asset_id.endswith("/"):
        raise ValueError(f"asset_id must be a canonical relative POSIX path under assets/: {asset_id!r}")
    if asset_id.startswith("assets/"):
        raise ValueError(f"asset_id must be relative to assets/ (omit leading 'assets/'): {asset_id!r}")
    norm = posixpath.normpath(asset_id)
    if norm != asset_id or norm in (".", "..") or norm.startswith("../"):
        raise ValueError(f"asset_id must already be normalized: {asset_id!r}")
    return asset_id


def _require_mapping(value: Any, allowed: frozenset[str], context: str) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"{context} has unknown key(s): {sorted(unknown)}")
    return value


def validate_local_grasp(raw: Any, *, context: str = "grasp") -> LocalGrasp:
    raw = _require_mapping(raw, _GRASP_KEYS, context)
    for required in ("grasp_point_local", "approach_dir_local", "closing_axis_local", "width_m"):
        if required not in raw:
            raise ValueError(f"{context} missing required field {required!r}")

    point = _require_vec3(raw["grasp_point_local"], field="grasp_point_local", context=context)
    approach = _normalize_unit_vec3(raw["approach_dir_local"], field="approach_dir_local", context=context)
    closing = _normalize_unit_vec3(raw["closing_axis_local"], field="closing_axis_local", context=context)
    dot = float(np.dot(approach, closing))
    if abs(dot) >= ORTHOGONALITY_TOL:
        raise ValueError(
            f"{context}.approach_dir_local and closing_axis_local must be orthogonal (|dot|={abs(dot):.6f})"
        )
    closing = closing - dot * approach
    closing = closing / float(np.linalg.norm(closing))

    width_m = _require_finite_float(raw["width_m"], field="width_m", context=context, positive=True)
    pregrasp_offset_m = _require_finite_float(
        raw.get("pregrasp_offset_m", DEFAULT_PREGRASP_OFFSET_M),
        field="pregrasp_offset_m",
        context=context,
        positive=True,
    )
    score = _require_finite_float(raw.get("score", DEFAULT_GRASP_SCORE), field="score", context=context)
    symmetric_180 = raw.get("symmetric_180", True)
    if type(symmetric_180) is not bool:
        raise ValueError(f"{context}.symmetric_180 must be a boolean, got {symmetric_180!r}")
    tags = _validate_tags(raw.get("tags", ()), context=context)

    return LocalGrasp(
        grasp_point_local=(float(point[0]), float(point[1]), float(point[2])),
        approach_dir_local=(float(approach[0]), float(approach[1]), float(approach[2])),
        closing_axis_local=(float(closing[0]), float(closing[1]), float(closing[2])),
        width_m=width_m,
        pregrasp_offset_m=pregrasp_offset_m,
        score=score,
        symmetric_180=symmetric_180,
        tags=tags,
    )


def transform_local_grasp(grasp: LocalGrasp, matrix: np.ndarray) -> LocalGrasp:
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"Expected finite (4, 4) transform matrix, got shape={mat.shape}")
    linear = mat[:3, :3]
    translation = mat[:3, 3]
    point = linear @ np.asarray(grasp.grasp_point_local, dtype=np.float64) + translation
    approach_raw = linear @ np.asarray(grasp.approach_dir_local, dtype=np.float64)
    closing_raw = linear @ np.asarray(grasp.closing_axis_local, dtype=np.float64)
    approach_norm = float(np.linalg.norm(approach_raw))
    closing_norm = float(np.linalg.norm(closing_raw))
    if approach_norm <= 1e-6 or closing_norm <= 1e-6:
        raise ValueError("Degenerate transform collapses grasp direction vector")
    approach = approach_raw / approach_norm
    closing = closing_raw / closing_norm
    dot = float(np.dot(approach, closing))
    if abs(dot) >= ORTHOGONALITY_TOL:
        raise ValueError(f"Transform broke approach/closing orthogonality (|dot|={abs(dot):.6f})")
    closing = closing - dot * approach
    closing = closing / float(np.linalg.norm(closing))
    return LocalGrasp(
        grasp_point_local=(float(point[0]), float(point[1]), float(point[2])),
        approach_dir_local=(float(approach[0]), float(approach[1]), float(approach[2])),
        closing_axis_local=(float(closing[0]), float(closing[1]), float(closing[2])),
        width_m=grasp.width_m * closing_norm,
        pregrasp_offset_m=grasp.pregrasp_offset_m,
        score=grasp.score,
        symmetric_180=grasp.symmetric_180,
        tags=grasp.tags,
    )


def transform_local_grasps(grasps: Sequence[LocalGrasp], matrix: np.ndarray) -> tuple[LocalGrasp, ...]:
    return tuple(transform_local_grasp(grasp, matrix) for grasp in grasps)


@functools.lru_cache(maxsize=64)
def _canonical_mesh_transforms(asset_path_str: str) -> dict[str, np.ndarray]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(asset_path_str)
    default_prim = stage.GetDefaultPrim() if stage is not None else None
    if not default_prim or not default_prim.IsValid():
        return {}
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    w2r = xc.GetLocalToWorldTransform(default_prim).RemoveScaleShear().GetInverse()
    root_path = default_prim.GetPath()
    return {
        str(c.GetPath().MakeRelativePath(root_path)): np.asarray(
            xc.GetLocalToWorldTransform(c) * w2r, dtype=np.float64
        ).T
        for c in Usd.PrimRange(default_prim)
        if c != default_prim and c.IsA(UsdGeom.Mesh)
    }


def resolve_prim_grasp_transform(
    prim: Any,
    asset_id: str | None = None,
    assets_dir: str | Path | None = None,
) -> np.ndarray | None:
    if prim is None or not (
        callable(getattr(prim, "GetPrimStack", None)) and callable(getattr(prim, "GetStage", None))
    ):
        return None
    from pxr import Usd, UsdGeom

    time_code = Usd.TimeCode.Default()
    xc = UsdGeom.XformCache(time_code)
    r2w = xc.GetLocalToWorldTransform(prim)
    w2r = r2w.RemoveScaleShear().GetInverse()
    root_scale = np.asarray(r2w * w2r, dtype=np.float64).T

    override_layers = set()
    for spec in prim.GetPrimStack():
        override_layers.add(spec.layer)
        payloads = getattr(getattr(spec, "payloadList", None), "prependedItems", None)
        if payloads and any(getattr(p, "assetPath", None) for p in payloads):
            break

    has_child_override = False
    scene_meshes: list[tuple[str, np.ndarray]] = []
    root_path = prim.GetPath()
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if child == prim:
            continue
        if any(
            spec.layer in override_layers and any(prop.name.startswith("xformOp:") for prop in spec.properties)
            for spec in child.GetPrimStack()
        ):
            has_child_override = True
        if child.IsA(UsdGeom.Mesh):
            img = UsdGeom.Imageable(child)
            if (
                img.ComputeVisibility(time_code) != UsdGeom.Tokens.invisible
                and img.ComputePurpose() != UsdGeom.Tokens.guide
            ):
                rel_key = str(child.GetPath().MakeRelativePath(root_path))
                scene_meshes.append(
                    (rel_key, np.asarray(xc.GetLocalToWorldTransform(child) * w2r, dtype=np.float64).T)
                )

    if has_child_override and scene_meshes:
        canon_map: dict[str, np.ndarray] = {}
        if asset_id and assets_dir is not None:
            asset_file = Path(assets_dir) / asset_id
            if asset_file.is_file():
                canon_map = _canonical_mesh_transforms(str(asset_file))
        deltas = []
        for rel_key, m_scene in scene_meshes:
            m_canon = canon_map.get(rel_key, np.eye(4, dtype=np.float64))
            if abs(float(np.linalg.det(m_canon[:3, :3]))) <= 1e-9:
                return None
            deltas.append(m_scene @ np.linalg.inv(m_canon))
        if all(np.allclose(mat, deltas[0], atol=1e-5) for mat in deltas[1:]):
            return None if np.allclose(deltas[0], np.eye(4), atol=1e-5) else deltas[0]
    return None if np.allclose(root_scale, np.eye(4), atol=1e-5) else root_scale


def _parse_grasp_list(raw_list: Any, *, context: str, require_non_empty: bool) -> list[LocalGrasp]:
    if not isinstance(raw_list, list):
        raise ValueError(f"{context} must be a list of grasps")
    if require_non_empty and not raw_list:
        raise ValueError(f"{context} must contain at least one grasp")
    return [validate_local_grasp(item, context=f"{context}[{idx}]") for idx, item in enumerate(raw_list)]


def _sort_grasps(grasps: list[LocalGrasp]) -> tuple[LocalGrasp, ...]:
    indexed = sorted(enumerate(grasps), key=lambda pair: (-pair[1].score, pair[0]))
    return tuple(grasp for _, grasp in indexed)


def parse_grasp_annotations(raw: Any, *, source_path: Path | None = None) -> GraspAnnotationLibrary:
    root = _require_mapping(raw, _TOP_LEVEL_KEYS, "Grasp annotations root")
    version = root.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported grasp annotations schema_version: {version!r} (expected {SCHEMA_VERSION})")

    raw_templates = {} if root.get("templates") is None else root.get("templates")
    if not isinstance(raw_templates, Mapping):
        raise ValueError("templates must be a mapping")
    templates: dict[str, tuple[LocalGrasp, ...]] = {}
    for tpl_name, tpl_spec in raw_templates.items():
        if not isinstance(tpl_name, str) or not tpl_name or tpl_name.strip() != tpl_name:
            raise ValueError(f"Invalid template name: {tpl_name!r}")
        spec = _require_mapping(tpl_spec, _TEMPLATE_KEYS, f"templates.{tpl_name}")
        if "grasps" not in spec:
            raise ValueError(f"templates.{tpl_name} missing required key 'grasps'")
        templates[tpl_name] = _sort_grasps(
            _parse_grasp_list(spec["grasps"], context=f"templates.{tpl_name}.grasps", require_non_empty=True)
        )

    raw_assets = {} if root.get("assets") is None else root.get("assets")
    if not isinstance(raw_assets, Mapping):
        raise ValueError("assets must be a mapping")
    assets: dict[str, tuple[LocalGrasp, ...]] = {}
    for raw_asset_id, asset_spec in raw_assets.items():
        asset_id = _validate_asset_id(raw_asset_id)
        spec = _require_mapping(asset_spec, _ASSET_KEYS, f"assets[{asset_id!r}]")
        if "template" not in spec and "grasps" not in spec:
            raise ValueError(f"assets[{asset_id!r}] must specify 'template' and/or 'grasps'")

        combined: list[LocalGrasp] = []
        if "template" in spec:
            tpl_ref = spec["template"]
            if not isinstance(tpl_ref, str) or tpl_ref not in templates:
                raise ValueError(f"assets[{asset_id!r}] references unknown template: {tpl_ref!r}")
            combined.extend(templates[tpl_ref])
        if "grasps" in spec:
            combined.extend(
                _parse_grasp_list(
                    spec["grasps"],
                    context=f"assets[{asset_id!r}].grasps",
                    require_non_empty="template" not in spec,
                )
            )
        assets[asset_id] = _sort_grasps(combined)

    return GraspAnnotationLibrary(assets=assets, templates=templates, source_path=source_path)


def default_grasp_annotations_path(assets_dir: str | Path | None = None) -> Path:
    if assets_dir is None:
        from robolab import constants

        assets_dir = constants.ASSET_DIR
    return Path(assets_dir) / DEFAULT_GRASP_ANNOTATIONS_RELPATH


def load_grasp_annotations(
    path: str | Path | None = None,
    *,
    assets_dir: str | Path | None = None,
    allow_missing: bool = False,
) -> GraspAnnotationLibrary:
    if path is None:
        env_path = os.environ.get(GRASP_ANNOTATIONS_ENV_VAR, "").strip()
        resolved = Path(env_path) if env_path else default_grasp_annotations_path(assets_dir)
    else:
        resolved = Path(path)

    if not resolved.exists():
        if allow_missing:
            return GraspAnnotationLibrary(source_path=resolved)
        raise FileNotFoundError(f"Grasp annotations file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.load(handle, Loader=_StrictSafeLoader)
    return parse_grasp_annotations(raw, source_path=resolved)
