# Copyright 2026 Evo-DexBench Authors
# SPDX-License-Identifier: Apache-2.0

"""Centralized Evo-DexBench (ManiSkill3 / SAPIEN 3) rendering service and CPU-only worker hook.

In native mode every ``CPUParallelEnv`` child process owns its own CUDA context,
Vulkan device, SAPIEN RenderSystem, and full copy of room/robot/object GPU meshes and textures
(~2.9-3.7 GiB VRAM per env process). With ``render_mode: central``:

* **Worker side** (``install_worker``): Runs with ``CUDA_VISIBLE_DEVICES=""`` (0 MiB VRAM).
  Replaces ``sapien.render`` visual/light/camera classes with pure-Python recorders, strips
  ``RenderSystem`` from ``sapien.Scene`` so physics runs purely on ``PhysxCpuSystem``, and provides
  a virtual CPU render backend to ManiSkill so all visual/lighting/camera setup code runs unchanged.
  On the first camera read after ``update_render()``, the worker sends a compact ``scene_digest``;
  on cache hit (e.g. slots 1-3 of a wave or other processes sharing the service), the service
  attaches in <0.2 ms without retransmitting scene specs. Every rendered frame sends only entity
  poses, visibilities, light states, and camera states, reading back native-dtype RGB through POSIX
  ``SharedMemory``.
* **Service side** (``python -m dex_benchmark.evaluation.central_render``):
  Holds one Vulkan ``RenderSystem`` device (no PyTorch CUDA context needed because SAPIEN's
  ``get_picture("Color")`` matches ``get_picture_cuda("Color")`` bit-for-bit under ``minimal``,
  ``default``, and ``rectangular_aperture``). Deduplicates identical static scenes across all
  connected env processes by ``scene_digest`` with ref-counting plus a small idle LRU, applies
  differential pose/visibility/light/camera updates, renders active sensor cameras, and writes
  native-dtype RGB into shared memory.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from collections import OrderedDict
from multiprocessing.connection import Client, Connection, wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any

import numpy as np

READY_MARKER = "EVODEX_CENTRAL_RENDER_READY"
SERVICE_LOST_MARKER = "EVODEX_CENTRAL_RENDER_SERVICE_LOST"
CONNECT_TIMEOUT_S = 30.0
DEFAULT_MAX_IDLE_SCENES = 2

RECORDED_VALUE_CLASSES = (
    "RenderMaterial",
    "RenderTexture2D",
    "RenderTexture",
    "RenderCubemap",
    "RenderShapeBox",
    "RenderShapeSphere",
    "RenderShapeCapsule",
    "RenderShapeCylinder",
    "RenderShapePlane",
    "RenderShapeTriangleMesh",
)
SHARED_VALUE_CLASSES = (
    "RenderMaterial",
    "RenderTexture2D",
    "RenderTexture",
    "RenderCubemap",
)

_ROS2OPENCV = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def _release_free_heap() -> None:
    if not sys.platform.startswith("linux"):
        return
    with contextlib.suppress(AttributeError, OSError):
        ctypes.CDLL(None).malloc_trim(0)


def _raise_open_file_limit() -> None:
    if not sys.platform.startswith("linux"):
        return
    with contextlib.suppress(Exception):
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = hard
        if hard == resource.RLIM_INFINITY:
            target = int(Path("/proc/sys/fs/nr_open").read_text())
        if soft == resource.RLIM_INFINITY or soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


def _pose_to_array(pose: Any) -> np.ndarray:
    if pose is None:
        return np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return np.concatenate(
        (
            np.asarray(pose.p, dtype=np.float32).reshape(3),
            np.asarray(pose.q, dtype=np.float32).reshape(4),
        )
    )


def _to_float_list(value: Any, expected_len: int | None = None) -> list[float]:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(f"Expected {expected_len} floats, got {arr.size}")
    return [float(x) for x in arr.tolist()]


def _abs_if_path_arg(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, str) and value:
        return os.path.abspath(value)
    return value


# --------------------------------------------------------------------------- binary encoding & hashing


def encode(value: Any) -> Any:
    """Encode recorded visual arguments into pickle-friendly structures (keeping numpy arrays binary)."""
    import sapien

    if isinstance(value, Recorder):
        data: dict[str, Any] = {
            "__stub__": type(value).__name__,
            "ops": [encode(op) for op in value._ops],
        }
        part_ops = getattr(value, "_part_material_ops", None)
        if part_ops:
            data["part_material_ops"] = [encode(op) for op in part_ops]
        return data
    if isinstance(value, sapien.Pose):
        return (
            "__pose__",
            tuple(float(x) for x in np.asarray(value.p, dtype=np.float64).reshape(3)),
            tuple(float(x) for x in np.asarray(value.q, dtype=np.float64).reshape(4)),
        )
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return np.ascontiguousarray(value.detach().cpu().numpy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, tuple):
        return tuple(encode(item) for item in value)
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {encode(k): encode(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    raise TypeError(f"cannot record visual argument of type {type(value).__name__}")


def _hash_value(hasher: Any, value: Any) -> None:
    if value is None:
        hasher.update(b"N;")
    elif isinstance(value, bool):
        hasher.update(b"B1;" if value else b"B0;")
    elif isinstance(value, int):
        hasher.update(f"I{value};".encode())
    elif isinstance(value, float):
        v = 0.0 if value == 0.0 else value
        hasher.update(b"F")
        hasher.update(np.float64(v).tobytes())
    elif isinstance(value, str):
        b = value.encode("utf-8")
        hasher.update(f"S{len(b)}:".encode())
        hasher.update(b)
    elif isinstance(value, bytes):
        hasher.update(f"Y{len(value)}:".encode())
        hasher.update(value)
    elif isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        hasher.update(f"A{arr.dtype.str}:{arr.shape}:".encode())
        hasher.update(arr.tobytes())
    elif isinstance(value, tuple):
        hasher.update(f"T{len(value)}[".encode())
        for item in value:
            _hash_value(hasher, item)
        hasher.update(b"]")
    elif isinstance(value, list):
        hasher.update(f"L{len(value)}[".encode())
        for item in value:
            _hash_value(hasher, item)
        hasher.update(b"]")
    elif isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: str(kv[0]))
        hasher.update(f"D{len(items)}{{".encode())
        for k, v in items:
            _hash_value(hasher, k)
            _hash_value(hasher, v)
        hasher.update(b"}")
    else:
        raise TypeError(f"cannot hash value of type {type(value).__name__}")


def canonical_digest(value: Any) -> str:
    hasher = hashlib.sha256()
    _hash_value(hasher, value)
    return hasher.hexdigest()


# --------------------------------------------------------------------------- worker-side recorders


class _PartMaterialRecorder:
    """Records ``part.material.*`` overrides (e.g. m07, b03, b04) onto its parent mesh shape."""

    def __init__(self, ops: list[Any]) -> None:
        object.__setattr__(self, "_ops", ops)

    def __setattr__(self, name: str, value: Any) -> None:
        self._ops.append(("set", name, value))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)

        def call(*args: Any, **kwargs: Any) -> Any:
            self._ops.append(("call", name, list(args), dict(kwargs)))
            return None

        return call


class _AllPartsProxy:
    def __init__(self, ops: list[Any]) -> None:
        self.material = _PartMaterialRecorder(ops)


class Recorder:
    """Stand-in for a ``sapien.render`` value class: records construction, attribute writes and calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        args_list = list(args)
        kwargs_dict = dict(kwargs)
        cls_name = type(self).__name__
        if cls_name in (
            "RenderShapeTriangleMesh",
            "RenderTexture2D",
            "RenderTexture",
            "RenderCubemap",
        ):
            if args_list and isinstance(args_list[0], (str, Path)):
                args_list[0] = _abs_if_path_arg(args_list[0])
            if "filename" in kwargs_dict:
                kwargs_dict["filename"] = _abs_if_path_arg(kwargs_dict["filename"])

        object.__setattr__(self, "_ops", [("init", args_list, kwargs_dict)])
        object.__setattr__(self, "_values", dict(kwargs_dict))
        object.__setattr__(self, "_part_material_ops", [])

    @property
    def parts(self) -> list[_AllPartsProxy]:
        return [_AllPartsProxy(object.__getattribute__(self, "_part_material_ops"))]

    def __setattr__(self, name: str, value: Any) -> None:
        self._ops.append(("set", name, value))
        self._values[name] = value

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        if name.startswith("get_") and name[4:] in values:
            return lambda: values[name[4:]]

        def call(*args: Any, **kwargs: Any) -> Any:
            self._ops.append(("call", name, list(args), dict(kwargs)))
            if name.startswith("set_") and len(args) == 1 and not kwargs:
                values[name[4:]] = args[0]
            if name == "attach":
                values.setdefault("render_shapes", []).append(args[0])
            return self

        return call


class _RecordedBodyComponent:
    """Stand-in for ``sapien.render.RenderBodyComponent`` with mutable visibility tracking."""

    def __init__(self) -> None:
        self._shapes: list[Any] = []
        self.name: str = ""
        self._visibility: float = 1.0
        self._shading_mode: int = 0
        self.entity: Any = None

    def attach(self, shape: Any) -> _RecordedBodyComponent:
        self._shapes.append(shape)
        return self

    @property
    def render_shapes(self) -> list[Any]:
        return self._shapes

    @property
    def visibility(self) -> float:
        return self._visibility

    @visibility.setter
    def visibility(self, value: float) -> None:
        self._visibility = float(value)

    def set_visibility(self, value: float) -> None:
        self._visibility = float(value)

    def get_visibility(self) -> float:
        return self._visibility

    @property
    def shading_mode(self) -> int:
        return self._shading_mode

    @shading_mode.setter
    def shading_mode(self, value: int) -> None:
        self._shading_mode = int(value)

    def set_shading_mode(self, value: int) -> None:
        self._shading_mode = int(value)

    def set_name(self, name: str) -> None:
        self.name = str(name)

    def get_name(self) -> str:
        return self.name

    def encode_static(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shading_mode": self._shading_mode,
            "shapes": [encode(s) for s in self._shapes],
        }


class _RecordedLightComponent:
    """Stand-in for SAPIEN light components supporting runtime color/pose/enable mutations."""

    LIGHT_KIND = "point"

    def __init__(self) -> None:
        import sapien

        self.name: str = ""
        self.entity: Any = None
        self._enabled: bool = True
        self._color: list[float] = [1.0, 1.0, 1.0]
        self._local_pose: Any = sapien.Pose()
        self._explicit_pose: Any = None
        self.shadow: bool = False
        self.shadow_near: float = 0.1
        self.shadow_far: float = 10.0
        self.shadow_map_size: int = 2048
        self.shadow_half_size: float = 10.0
        self.inner_fov: float = 0.5
        self.outer_fov: float = 1.0
        self.half_size: list[float] = [1.0, 1.0]

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def enable_shadow(self) -> None:
        self.shadow = True

    def disable_shadow(self) -> None:
        self.shadow = False

    @property
    def color(self) -> list[float]:
        return list(self._color)

    @color.setter
    def color(self, value: Any) -> None:
        self._color = _to_float_list(value, 3)

    def set_color(self, value: Any) -> None:
        self.color = value

    def get_color(self) -> np.ndarray:
        return np.asarray(self._color, dtype=np.float32)

    @property
    def local_pose(self) -> Any:
        return self._local_pose

    @local_pose.setter
    def local_pose(self, value: Any) -> None:
        self._local_pose = value
        self._explicit_pose = None

    def set_local_pose(self, value: Any) -> None:
        self.local_pose = value

    def get_local_pose(self) -> Any:
        return self._local_pose

    @property
    def pose(self) -> Any:
        return self.get_global_pose()

    @pose.setter
    def pose(self, value: Any) -> None:
        self._explicit_pose = value
        if self.entity is not None:
            self.entity.pose = value

    def set_pose(self, value: Any) -> None:
        self.pose = value

    def get_pose(self) -> Any:
        return self.get_global_pose()

    def get_global_pose(self) -> Any:
        import sapien

        if self.entity is not None:
            return self.entity.pose * self._local_pose
        if self._explicit_pose is not None:
            return self._explicit_pose
        return self._local_pose if self._local_pose is not None else sapien.Pose()

    def set_shadow_near(self, v: float) -> None:
        self.shadow_near = float(v)

    def set_shadow_far(self, v: float) -> None:
        self.shadow_far = float(v)

    def set_shadow_map_size(self, v: int) -> None:
        self.shadow_map_size = int(v)

    def set_shadow_half_size(self, v: float) -> None:
        self.shadow_half_size = float(v)

    def set_inner_fov(self, v: float) -> None:
        self.inner_fov = float(v)

    def get_inner_fov(self) -> float:
        return float(self.inner_fov)

    def set_outer_fov(self, v: float) -> None:
        self.outer_fov = float(v)

    def get_outer_fov(self) -> float:
        return float(self.outer_fov)

    def set_name(self, name: str) -> None:
        self.name = str(name)

    def get_name(self) -> str:
        return self.name

    def encode_static(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "kind": self.LIGHT_KIND,
            "shadow": bool(self.shadow),
            "shadow_near": float(self.shadow_near),
            "shadow_far": float(self.shadow_far),
            "shadow_map_size": int(self.shadow_map_size),
        }
        if self.LIGHT_KIND == "directional":
            spec["shadow_half_size"] = float(self.shadow_half_size)
        elif self.LIGHT_KIND == "spot":
            spec["inner_fov"] = float(self.inner_fov)
            spec["outer_fov"] = float(self.outer_fov)
        elif self.LIGHT_KIND == "parallelogram":
            spec["half_size"] = _to_float_list(self.half_size, 2)
        return spec

    def dynamic_state(self) -> tuple[bool, tuple[float, float, float], np.ndarray]:
        return (
            bool(self._enabled),
            (float(self._color[0]), float(self._color[1]), float(self._color[2])),
            _pose_to_array(self.get_global_pose()),
        )


class _RecordedPointLight(_RecordedLightComponent):
    LIGHT_KIND = "point"


class _RecordedSpotLight(_RecordedLightComponent):
    LIGHT_KIND = "spot"


class _RecordedDirectionalLight(_RecordedLightComponent):
    LIGHT_KIND = "directional"


class _RecordedParallelogramLight(_RecordedLightComponent):
    LIGHT_KIND = "parallelogram"


_WORKER_SHADER_STATE: dict[str, Any] = {
    "camera_shader_dir": "default",
    "viewer_shader_dir": "default",
    "picture_formats": {},
}


def _resolve_aperture_spec_for_shader_dir(shader_dir: str) -> tuple[Any, ...] | None:
    """Map a patched rectangular-aperture temp shader directory back to its portable spec tuple."""
    mod = sys.modules.get("dex_benchmark.sim.rendering.rectangular_aperture")
    if mod is None:
        return None
    cache = getattr(mod, "_SHADER_CONFIG_CACHE", None)
    if not isinstance(cache, dict):
        return None
    for aperture, configs in cache.items():
        for idx, cfg in enumerate(configs):
            if getattr(cfg, "shader_pack", None) == shader_dir:
                variant = "minimal" if idx == 0 else "default"
                return (
                    tuple(float(x) for x in aperture.center_xyz),
                    tuple(float(x) for x in aperture.axis_u_xyz),
                    tuple(float(x) for x in aperture.axis_v_xyz),
                    tuple(float(x) for x in aperture.half_size_uv),
                    float(aperture.edge_softness_m),
                    variant,
                )
    return None


class _RecordedCameraComponent:
    """Stand-in for ``sapien.render.RenderCameraComponent`` backed by the central render service."""

    def __init__(self, width: int, height: int) -> None:
        import sapien

        self.width = int(width)
        self.height = int(height)
        self.name: str = ""
        self.entity: Any = None
        self._scene_ref: Any = None
        self._local_pose: Any = sapien.Pose()
        self.near: float = 0.01
        self.far: float = 100.0
        self.skew: float = 0.0
        self.cx: float = self.width / 2.0
        self.cy: float = self.height / 2.0
        self._fovy: float = math.pi / 2.0
        self._compute_x: bool = True
        self._use_fovy: bool = True
        self.fy: float = (self.height / 2.0) / math.tan(self._fovy / 2.0)
        self.fx: float = self.fy
        self._enabled: bool = True
        self._captured: bool = False
        self.shader_dir: str = str(_WORKER_SHADER_STATE["camera_shader_dir"])
        self.aperture_spec: tuple[Any, ...] | None = _resolve_aperture_spec_for_shader_dir(
            self.shader_dir
        )
        self.picture_formats: dict[str, str] = dict(_WORKER_SHADER_STATE["picture_formats"])

    @property
    def fovy(self) -> float:
        return self._fovy

    @property
    def fovx(self) -> float:
        return 2.0 * math.atan((self.width / 2.0) / self.fx)

    def set_fovy(self, fovy: float, compute_x: bool = True) -> None:
        self._fovy = float(fovy)
        self._compute_x = bool(compute_x)
        self._use_fovy = True
        self.fy = (self.height / 2.0) / math.tan(self._fovy / 2.0)
        if compute_x:
            self.fx = self.fy

    def set_fovx(self, fovx: float, compute_y: bool = True) -> None:
        self._use_fovy = False
        self.fx = (self.width / 2.0) / math.tan(float(fovx) / 2.0)
        if compute_y:
            self.fy = self.fx
            self._fovy = 2.0 * math.atan((self.height / 2.0) / self.fy)

    def set_focal_lengths(self, fx: float, fy: float) -> None:
        self._use_fovy = False
        self.fx = float(fx)
        self.fy = float(fy)
        self._fovy = 2.0 * math.atan((self.height / 2.0) / self.fy)

    def set_principal_point(self, cx: float, cy: float) -> None:
        self.cx = float(cx)
        self.cy = float(cy)

    def set_near(self, near: float) -> None:
        self.near = float(near)

    def get_near(self) -> float:
        return self.near

    def set_far(self, far: float) -> None:
        self.far = float(far)

    def get_far(self) -> float:
        return self.far

    def set_skew(self, skew: float) -> None:
        self.skew = float(skew)

    def set_name(self, name: str) -> None:
        self.name = str(name)

    def get_name(self) -> str:
        return self.name

    @property
    def local_pose(self) -> Any:
        return self._local_pose

    @local_pose.setter
    def local_pose(self, value: Any) -> None:
        self._local_pose = value

    def set_local_pose(self, value: Any) -> None:
        self._local_pose = value

    def get_local_pose(self) -> Any:
        return self._local_pose

    @property
    def pose(self) -> Any:
        return self.get_global_pose()

    @pose.setter
    def pose(self, value: Any) -> None:
        if self.entity is not None:
            self.entity.pose = value
        else:
            self._local_pose = value

    def set_pose(self, value: Any) -> None:
        self.pose = value

    def get_pose(self) -> Any:
        return self.get_global_pose()

    def get_global_pose(self) -> Any:
        import sapien

        if self.entity is not None:
            return self.entity.pose * self._local_pose
        return self._local_pose if self._local_pose is not None else sapien.Pose()

    def get_intrinsic_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, self.skew, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def get_extrinsic_matrix(self) -> np.ndarray:
        inv_mat = self.get_global_pose().inv().to_transformation_matrix().astype(np.float32)
        return (_ROS2OPENCV @ inv_mat)[:3, :4]

    def get_model_matrix(self) -> np.ndarray:
        import sapien

        gl_to_ros = sapien.Pose(p=[0.0, 0.0, 0.0], q=[-0.5, -0.5, 0.5, 0.5])
        return (self.get_global_pose() * gl_to_ros).to_transformation_matrix().astype(np.float32)

    def get_width(self) -> int:
        return self.width

    def get_height(self) -> int:
        return self.height

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def take_picture(self) -> None:
        self._captured = True
        scene = self._resolve_scene()
        if scene is not None:
            reg = _registry(scene)
            if self not in reg.captured_cameras:
                reg.captured_cameras.append(self)

    def _resolve_scene(self) -> Any:
        if self._scene_ref is not None:
            return self._scene_ref
        if self.entity is not None:
            scene = getattr(self.entity, "scene", None)
            if scene is not None:
                self._scene_ref = scene
                return scene
        return None

    def get_picture(self, name: str) -> np.ndarray:
        if name != "Color":
            raise RuntimeError(
                f"Evo-DexBench central rendering serves 'Color' RGB only; got {name!r}"
            )
        scene = self._resolve_scene()
        if scene is None:
            raise RuntimeError(f"Camera {self.name!r} is not attached to a scene")
        return _render_scene_and_get(scene, self)

    def get_picture_cuda(self, name: str) -> Any:
        raise RuntimeError("central-render worker cameras do not provide CUDA tensors")

    def encode_static(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "shader_dir": None if self.aperture_spec is not None else self.shader_dir,
            "aperture_spec": self.aperture_spec,
            "picture_formats": dict(self.picture_formats),
        }

    def dynamic_state(self) -> tuple[Any, ...]:
        return (
            _pose_to_array(self.get_global_pose()),
            bool(self._use_fovy),
            float(self._fovy),
            bool(self._compute_x),
            float(self.fx),
            float(self.fy),
            float(self.cx),
            float(self.cy),
            float(self.skew),
            float(self.near),
            float(self.far),
        )


_STUB_COMPONENT_TYPES = (
    _RecordedBodyComponent,
    _RecordedLightComponent,
    _RecordedCameraComponent,
)


class _RecordedRenderSystem:
    """Placeholder for ``sapien.render.RenderSystem`` storing ambient light on CPU workers."""

    def __init__(self, device: Any = None) -> None:
        self._device = device
        self._ambient_light: list[float] = [0.0, 0.0, 0.0]
        self._registry_ref: _SceneRegistry | None = None

    @property
    def ambient_light(self) -> list[float]:
        return list(self._ambient_light)

    @ambient_light.setter
    def ambient_light(self, value: Any) -> None:
        self._ambient_light = _to_float_list(value, 3)

    @property
    def lights(self) -> list[Any]:
        if self._registry_ref is None:
            return []
        return [light for _, light in self._registry_ref.lights]

    @property
    def cameras(self) -> list[Any]:
        if self._registry_ref is None:
            return []
        return list(self._registry_ref.cameras)

    @property
    def render_bodies(self) -> list[Any]:
        if self._registry_ref is None:
            return []
        return [body for _, body in self._registry_ref.bodies]


class _VirtualRenderDevice:
    """Non-None CPU sentinel so ManiSkill's ``can_render()`` is True without touching CUDA/Vulkan."""

    def is_cuda(self) -> bool:
        return False

    def is_cpu(self) -> bool:
        return True

    def __repr__(self) -> str:
        return "VirtualCentralRenderDevice()"


# --------------------------------------------------------------------------- per-scene visual registry


class _SceneRegistry:
    """Tracks recorded visual bodies, lights, cameras and remote attachment for one CPU Scene."""

    def __init__(self, render_system: _RecordedRenderSystem | None = None) -> None:
        self.render_system = render_system or _RecordedRenderSystem()
        self.render_system._registry_ref = self
        self.bodies: list[tuple[Any, _RecordedBodyComponent]] = []
        self.lights: list[tuple[Any, _RecordedLightComponent]] = []
        self.cameras: list[_RecordedCameraComponent] = []
        self.removed_body_indices: set[int] = set()
        self.entity_ids: set[int] = set()
        self.captured_cameras: list[_RecordedCameraComponent] = []
        self.attached_digest: str | None = None
        self.attached_camera_names: tuple[str, ...] = ()
        self.attached_camera_objs: tuple[_RecordedCameraComponent, ...] = ()
        self.render_dirty: bool = True
        self.last_images: dict[str, np.ndarray] | None = None
        self.client_slot_id: int | None = None

    def register_entity_components(self, entity: Any, components: list[Any], scene: Any) -> None:
        self.entity_ids.add(id(entity))
        for comp in components:
            if isinstance(comp, _RecordedBodyComponent):
                self.bodies.append((entity, comp))
            elif isinstance(comp, _RecordedLightComponent):
                self.lights.append((entity, comp))
            elif isinstance(comp, _RecordedCameraComponent):
                comp._scene_ref = scene
                self.cameras.append(comp)
        self.attached_digest = None

    def mark_removed(self, entity: Any) -> None:
        for index, (known, _) in enumerate(self.bodies):
            if known is entity:
                self.removed_body_indices.add(index)

    def build_spec(self, active_cameras: list[_RecordedCameraComponent]) -> tuple[str, dict[str, Any]]:
        spec = {
            "bodies": [body.encode_static() for _, body in self.bodies],
            "lights": [light.encode_static() for _, light in self.lights],
            "cameras": [cam.encode_static() for cam in active_cameras],
        }
        digest = canonical_digest(spec)
        return digest, spec

    def body_poses_and_visibilities(self) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.bodies)
        poses = np.empty((n, 7), dtype=np.float32)
        vis = np.empty((n,), dtype=np.float32)
        removed = self.removed_body_indices
        for index, (entity, body) in enumerate(self.bodies):
            if index in removed:
                poses[index] = (0.0, 0.0, -1000.0, 1.0, 0.0, 0.0, 0.0)
                vis[index] = 0.0
            else:
                pose = entity.pose
                poses[index, :3] = pose.p
                poses[index, 3:] = pose.q
                vis[index] = body._visibility
        return poses, vis


_PENDING_COMPONENTS: dict[int, list[Any]] = {}
_ENTITY_COMPONENTS: dict[int, list[Any]] = {}
_SCENE_REGISTRIES: dict[int, _SceneRegistry] = {}
_WORKER_ADDRESS: str | None = None
_WORKER_CLIENT: RenderClient | None = None
_WORKER_INSTALLED: bool = False


def _registry(scene: Any) -> _SceneRegistry:
    key = id(scene)
    reg = _SCENE_REGISTRIES.get(key)
    if reg is None:
        reg = _SceneRegistry()
        _SCENE_REGISTRIES[key] = reg
    return reg


def _cleanup_scene(scene: Any) -> None:
    reg = _SCENE_REGISTRIES.pop(id(scene), None)
    if reg is None:
        return
    for eid in reg.entity_ids:
        _ENTITY_COMPONENTS.pop(eid, None)
        _PENDING_COMPONENTS.pop(eid, None)
    if reg.client_slot_id is not None and _WORKER_CLIENT is not None:
        _WORKER_CLIENT.detach(reg.client_slot_id)
        reg.client_slot_id = None


# --------------------------------------------------------------------------- worker RPC client


class RenderServiceLost(RuntimeError):
    pass


def _service_lost(detail: str) -> RenderServiceLost:
    print(SERVICE_LOST_MARKER, json.dumps({"pid": os.getpid(), "detail": detail}), flush=True)
    return RenderServiceLost(f"Evo-DexBench render service lost: {detail}")


class RenderClient:
    """One CPU env process's connection to its GPU central render service."""

    def __init__(self, address: str, timeout_s: float = CONNECT_TIMEOUT_S) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self.connection = Client(address, family="AF_UNIX")
                break
            except (FileNotFoundError, ConnectionRefusedError) as error:
                if time.monotonic() > deadline:
                    raise _service_lost(f"cannot connect to {address}: {error!r}") from error
                time.sleep(0.1)
        self.pid = os.getpid()
        self.next_slot_id = 1
        self.slots: dict[int, tuple[SharedMemory, list[tuple[str, tuple[int, int, int], str, int, int]]]] = {}

    def _request(self, message: dict[str, Any], expected_kind: str | tuple[str, ...]) -> dict[str, Any]:
        try:
            self.connection.send(message)
            reply = self.connection.recv()
        except (EOFError, OSError) as error:
            raise _service_lost(f"connection closed: {error!r}") from error
        if reply.get("kind") == "error":
            raise _service_lost("the service failed:\n" + str(reply.get("error", "")))
        allowed = (expected_kind,) if isinstance(expected_kind, str) else expected_kind
        if reply.get("kind") not in allowed:
            raise RuntimeError(f"unexpected Evo-DexBench render reply {reply.get('kind')!r}")
        return reply

    def attach(self, slot_id: int | None, digest: str, spec_builder: Any) -> int:
        if slot_id is None:
            slot_id = self.next_slot_id
            self.next_slot_id += 1
        reply = self._request(
            {"kind": "attach", "slot_id": slot_id, "digest": digest},
            ("attached", "need_spec"),
        )
        if reply["kind"] == "need_spec":
            spec = spec_builder()
            reply = self._request(
                {"kind": "register_and_attach", "slot_id": slot_id, "digest": digest, "spec": spec},
                "attached",
            )
        self._bind_shm(slot_id, reply["memory"], reply["layout"])
        return slot_id

    def _bind_shm(
        self,
        slot_id: int,
        memory_name: str,
        layout: list[tuple[str, tuple[int, int, int], str, int, int]],
    ) -> None:
        old = self.slots.get(slot_id)
        if old is not None and old[0].name == memory_name:
            self.slots[slot_id] = (old[0], layout)
            return
        if old is not None:
            old[0].close()
        shm = SharedMemory(name=memory_name)
        from multiprocessing import resource_tracker

        resource_tracker.unregister(shm._name, "shared_memory")
        self.slots[slot_id] = (shm, layout)

    def render(
        self,
        slot_id: int,
        entity_poses: np.ndarray,
        visibilities: np.ndarray,
        ambient_rgb: list[float],
        light_states: list[tuple[bool, tuple[float, float, float], np.ndarray]],
        camera_states: list[tuple[Any, ...]],
    ) -> dict[str, np.ndarray]:
        self._request(
            {
                "kind": "render",
                "slot_id": slot_id,
                "entity_poses": entity_poses,
                "visibilities": visibilities,
                "ambient_rgb": ambient_rgb,
                "light_states": light_states,
                "camera_states": camera_states,
            },
            "rendered",
        )
        shm, layout = self.slots[slot_id]
        out: dict[str, np.ndarray] = {}
        buf = shm.buf
        for cam_name, shape, dtype_str, offset, elem_count in layout:
            arr = np.frombuffer(
                buf, dtype=np.dtype(dtype_str), count=elem_count, offset=offset
            ).reshape(shape)
            out[cam_name] = arr.copy()
        return out

    def detach(self, slot_id: int) -> None:
        old = self.slots.pop(slot_id, None)
        if old is not None:
            old[0].close()
        with contextlib.suppress(OSError, EOFError, RenderServiceLost):
            self._request({"kind": "detach", "slot_id": slot_id}, "detached")

    def close(self) -> None:
        for shm, _ in list(self.slots.values()):
            with contextlib.suppress(OSError):
                shm.close()
        self.slots.clear()
        with contextlib.suppress(OSError, EOFError):
            self.connection.send({"kind": "close"})
            self.connection.recv()
        with contextlib.suppress(OSError):
            self.connection.close()


def _get_client() -> RenderClient:
    global _WORKER_CLIENT
    if _WORKER_CLIENT is not None and _WORKER_CLIENT.pid != os.getpid():
        _WORKER_CLIENT = None
    if _WORKER_CLIENT is None:
        if not _WORKER_ADDRESS:
            raise RuntimeError("EVODEX_RENDER_SERVICE address is not configured")
        _WORKER_CLIENT = RenderClient(_WORKER_ADDRESS)
    return _WORKER_CLIENT


def close_worker_client() -> None:
    global _WORKER_CLIENT
    if _WORKER_CLIENT is not None:
        client, _WORKER_CLIENT = _WORKER_CLIENT, None
        client.close()


def _render_scene_and_get(scene: Any, camera: _RecordedCameraComponent) -> np.ndarray:
    reg = _registry(scene)
    if not reg.render_dirty and reg.last_images is not None and camera.name in reg.last_images:
        return reg.last_images[camera.name]

    active_cameras = list(reg.captured_cameras)
    if camera not in active_cameras:
        active_cameras.append(camera)
    active_names = tuple(c.name for c in active_cameras)

    client = _get_client()
    if reg.attached_digest is None or reg.attached_camera_names != active_names:
        digest, spec = reg.build_spec(active_cameras)
        reg.client_slot_id = client.attach(reg.client_slot_id, digest, lambda: spec)
        reg.attached_digest = digest
        reg.attached_camera_names = active_names
        reg.attached_camera_objs = tuple(active_cameras)

    poses, vis = reg.body_poses_and_visibilities()
    light_states = [light.dynamic_state() for _, light in reg.lights]
    camera_states = [cam.dynamic_state() for cam in reg.attached_camera_objs]
    images = client.render(
        reg.client_slot_id,
        poses,
        vis,
        reg.render_system.ambient_light,
        light_states,
        camera_states,
    )
    reg.last_images = images
    reg.render_dirty = False
    reg.captured_cameras.clear()
    return images[camera.name]


# --------------------------------------------------------------------------- worker installation


def install_worker(address: str) -> None:
    """Install CPU-only SAPIEN/ManiSkill recording hooks in this worker (or forkserver) process."""
    global _WORKER_ADDRESS, _WORKER_CLIENT, _WORKER_INSTALLED
    new_address = str(address)
    if _WORKER_CLIENT is not None and _WORKER_ADDRESS != new_address:
        close_worker_client()
    _WORKER_ADDRESS = new_address
    if _WORKER_INSTALLED:
        return
    _WORKER_INSTALLED = True

    import sapien
    from sapien import pysapien

    value_stubs = {name: type(name, (Recorder,), {}) for name in RECORDED_VALUE_CLASSES}
    all_stubs: dict[str, Any] = {
        **value_stubs,
        "RenderBodyComponent": _RecordedBodyComponent,
        "RenderPointLightComponent": _RecordedPointLight,
        "RenderSpotLightComponent": _RecordedSpotLight,
        "RenderDirectionalLightComponent": _RecordedDirectionalLight,
        "RenderParallelogramLightComponent": _RecordedParallelogramLight,
        "RenderCameraComponent": _RecordedCameraComponent,
        "RenderSystem": _RecordedRenderSystem,
    }

    def _set_camera_shader_dir(shader_dir: str) -> None:
        _WORKER_SHADER_STATE["camera_shader_dir"] = str(shader_dir)

    def _get_camera_shader_dir() -> str:
        return str(_WORKER_SHADER_STATE["camera_shader_dir"])

    def _set_viewer_shader_dir(shader_dir: str) -> None:
        _WORKER_SHADER_STATE["viewer_shader_dir"] = str(shader_dir)

    def _set_picture_format(name: str, fmt: str) -> None:
        _WORKER_SHADER_STATE["picture_formats"][str(name)] = str(fmt)

    def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    for module in {id(sapien.render): sapien.render, id(pysapien.render): pysapien.render}.values():
        for name, obj in all_stubs.items():
            setattr(module, name, obj)
        module.set_camera_shader_dir = _set_camera_shader_dir
        module.get_camera_shader_dir = _get_camera_shader_dir
        module.set_viewer_shader_dir = _set_viewer_shader_dir
        module.set_picture_format = _set_picture_format
        module.set_log_level = _noop
        module.clear_cache = _noop

    for mod_name, attrs in (
        ("mani_skill.envs.scene", ("RenderCameraComponent",)),
        ("mani_skill.utils.building._mjcf_loader", ("RenderMaterial", "RenderTexture2D")),
        ("mani_skill.utils.building.urdf_loader", ("RenderCameraComponent",)),
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            for attr in attrs:
                if hasattr(mod, attr):
                    setattr(mod, attr, all_stubs[attr])

    orig_add_component = sapien.Entity.add_component
    orig_find_component = sapien.Entity.find_component_by_type
    orig_get_components = sapien.Entity.get_components

    def add_component(self: Any, component: Any) -> Any:
        if isinstance(component, _STUB_COMPONENT_TYPES):
            component.entity = self
            eid = id(self)
            _ENTITY_COMPONENTS.setdefault(eid, []).append(component)
            scene = getattr(self, "scene", None)
            if scene is not None:
                _registry(scene).register_entity_components(self, [component], scene)
            else:
                _PENDING_COMPONENTS.setdefault(eid, []).append(component)
            return self
        return orig_add_component(self, component)

    def find_component_by_type(self: Any, cls: Any) -> Any:
        if isinstance(cls, type) and issubclass(cls, _STUB_COMPONENT_TYPES):
            for comp in _ENTITY_COMPONENTS.get(id(self), ()):
                if isinstance(comp, cls):
                    return comp
            return None
        return orig_find_component(self, cls)

    def get_components(self: Any) -> list[Any]:
        comps = list(orig_get_components(self))
        extra = _ENTITY_COMPONENTS.get(id(self))
        if extra:
            comps.extend(extra)
        return comps

    sapien.Entity.add_component = add_component
    sapien.Entity.find_component_by_type = find_component_by_type
    sapien.Entity.get_components = get_components
    sapien.Entity.components = property(get_components)

    orig_scene_init = sapien.Scene.__init__
    orig_add_entity = sapien.Scene.add_entity
    orig_remove_entity = sapien.Scene.remove_entity

    def scene_init(self: Any, systems: Any = None) -> None:
        recorded_rs: _RecordedRenderSystem | None = None
        if systems is not None:
            filtered = []
            for sys_obj in systems:
                if isinstance(sys_obj, _RecordedRenderSystem):
                    recorded_rs = sys_obj
                else:
                    filtered.append(sys_obj)
            orig_scene_init(self, filtered)
        else:
            orig_scene_init(self, [sapien.physx.PhysxCpuSystem()])
        _SCENE_REGISTRIES[id(self)] = _SceneRegistry(render_system=recorded_rs)

    def add_entity(self: Any, entity: Any) -> Any:
        result = orig_add_entity(self, entity)
        pending = _PENDING_COMPONENTS.pop(id(entity), None)
        if pending:
            _registry(self).register_entity_components(entity, pending, self)
        return result

    def remove_entity(self: Any, entity: Any) -> Any:
        reg = _SCENE_REGISTRIES.get(id(self))
        if reg is not None:
            reg.mark_removed(entity)
        return orig_remove_entity(self, entity)

    def update_render(self: Any) -> None:
        reg = _SCENE_REGISTRIES.get(id(self))
        if reg is not None:
            reg.render_dirty = True
            reg.last_images = None
            reg.captured_cameras.clear()

    def get_render_system(self: Any) -> _RecordedRenderSystem:
        return _registry(self).render_system

    def get_ambient_light(self: Any) -> list[float]:
        return _registry(self).render_system.ambient_light

    def set_ambient_light(self, color: Any) -> None:
        _registry(self).render_system.ambient_light = color

    sapien.Scene.__init__ = scene_init
    sapien.Scene.add_entity = add_entity
    sapien.Scene.remove_entity = remove_entity
    sapien.Scene.update_render = update_render
    sapien.Scene.render_system = property(get_render_system)
    sapien.Scene.ambient_light = property(get_ambient_light, set_ambient_light)
    sapien.Scene.set_ambient_light = set_ambient_light

    import torch
    from mani_skill.envs import sapien_env as ms_sapien_env
    from mani_skill.envs.utils.system import backend as ms_backend

    orig_parse_backend = ms_backend.parse_sim_and_render_backend

    def parse_sim_and_render_backend(sim_backend: str, render_backend: str) -> Any:
        sb = sim_backend.split(":")[0]
        if sb in ("cpu", "physx_cpu") and render_backend not in (None, "none"):
            return ms_backend.BackendInfo(
                device=torch.device("cpu"),
                sim_device=sapien.Device("cpu"),
                sim_backend="physx_cpu",
                render_device=_VirtualRenderDevice(),
                render_backend="sapien_cpu",
            )
        return orig_parse_backend(sim_backend, render_backend)

    ms_backend.parse_sim_and_render_backend = parse_sim_and_render_backend
    ms_sapien_env.parse_sim_and_render_backend = parse_sim_and_render_backend

    orig_clear = ms_sapien_env.BaseEnv._clear

    def env_clear(self: Any) -> None:
        scene = getattr(self, "scene", None)
        if scene is not None:
            for sub in getattr(scene, "sub_scenes", ()):
                _cleanup_scene(sub)
        return orig_clear(self)

    ms_sapien_env.BaseEnv._clear = env_clear


# --------------------------------------------------------------------------- service side


class Realizer:
    """Replays recorded ``sapien.render`` value objects; identical materials/textures are shared."""

    def __init__(self) -> None:
        self.cache: dict[str, Any] = {}

    def decode(self, value: Any) -> Any:
        import sapien

        if isinstance(value, tuple):
            if len(value) == 3 and value[0] == "__pose__":
                return sapien.Pose(value[1], value[2])
            return tuple(self.decode(item) for item in value)
        if isinstance(value, list):
            return [self.decode(item) for item in value]
        if isinstance(value, dict):
            if "__stub__" in value:
                return self.realize(value)
            return {self.decode(k): self.decode(v) for k, v in value.items()}
        return value

    def realize(self, node: dict[str, Any]) -> Any:
        import sapien

        name = node["__stub__"]
        key = canonical_digest(node) if name in SHARED_VALUE_CLASSES else None
        if key is not None and key in self.cache:
            return self.cache[key]
        built = None
        for op in node["ops"]:
            kind = op[0]
            if kind == "init":
                built = getattr(sapien.render, name)(*self.decode(op[1]), **self.decode(op[2]))
            elif kind == "set":
                setattr(built, op[1], self.decode(op[2]))
            elif kind == "call":
                getattr(built, op[1])(*self.decode(op[2]), **self.decode(op[3]))
            else:
                raise ValueError(f"unknown recorded op {kind!r}")
        part_ops = node.get("part_material_ops")
        if part_ops and built is not None:
            for part in built.parts:
                mat = part.material
                for op in part_ops:
                    kind = op[0]
                    if kind == "set":
                        setattr(mat, op[1], self.decode(op[2]))
                    elif kind == "call":
                        getattr(mat, op[1])(*self.decode(op[2]), **self.decode(op[3]))
                    else:
                        raise ValueError(f"unknown part material op {kind!r}")
        if key is not None:
            self.cache[key] = built
        return built


_UINT8_COLOR_FORMATS = frozenset({"r8g8b8a8unorm", "r8g8b8a8srgb"})


def _apply_camera_shader_spec(cam_spec: dict[str, Any]) -> str:
    """Configure SAPIEN's camera shader/picture formats and return the expected Color numpy dtype."""
    import sapien

    aperture_tuple = cam_spec.get("aperture_spec")
    color_format = "r32g32b32a32sfloat"
    if aperture_tuple is not None:
        from dex_benchmark.sim.rendering.rectangular_aperture import (
            rectangular_aperture_camera_shader_config,
            rectangular_aperture_viewer_shader_config,
        )
        from dex_benchmark.sim.scenes.layouts.spec import RectangularLightApertureSpec

        aperture = RectangularLightApertureSpec(
            center_xyz=tuple(aperture_tuple[0]),
            axis_u_xyz=tuple(aperture_tuple[1]),
            axis_v_xyz=tuple(aperture_tuple[2]),
            half_size_uv=tuple(aperture_tuple[3]),
            edge_softness_m=float(aperture_tuple[4]),
        )
        variant = str(aperture_tuple[5]) if len(aperture_tuple) > 5 else "minimal"
        if variant == "default":
            cfg = rectangular_aperture_viewer_shader_config(aperture)
            sapien.render.set_camera_shader_dir(cfg.shader_pack)
            sapien.render.set_picture_format("Color", "r32g32b32a32sfloat")
            sapien.render.set_picture_format("ColorRaw", "r32g32b32a32sfloat")
            sapien.render.set_picture_format("PositionSegmentation", "r32g32b32a32sfloat")
            color_format = "r32g32b32a32sfloat"
        else:
            cfg = rectangular_aperture_camera_shader_config(aperture)
            sapien.render.set_camera_shader_dir(cfg.shader_pack)
            color_format = "r8g8b8a8unorm"
    else:
        shader_dir = cam_spec.get("shader_dir") or "minimal"
        sapien.render.set_camera_shader_dir(shader_dir)
        if shader_dir == "minimal":
            sapien.render.set_picture_format("Color", "r8g8b8a8unorm")
            sapien.render.set_picture_format("ColorRaw", "r8g8b8a8unorm")
            sapien.render.set_picture_format("PositionSegmentation", "r16g16b16a16sint")
            color_format = "r8g8b8a8unorm"
        elif shader_dir == "default":
            sapien.render.set_picture_format("Color", "r32g32b32a32sfloat")
            sapien.render.set_picture_format("ColorRaw", "r32g32b32a32sfloat")
            sapien.render.set_picture_format("PositionSegmentation", "r32g32b32a32sfloat")
            color_format = "r32g32b32a32sfloat"
    for pic_name, pic_fmt in cam_spec.get("picture_formats", {}).items():
        sapien.render.set_picture_format(pic_name, pic_fmt)
        if pic_name == "Color":
            color_format = str(pic_fmt)
    return "uint8" if color_format.lower() in _UINT8_COLOR_FORMATS else "float32"


class SharedRenderScene:
    """One Vulkan rasterization scene shared across all env slots with identical ``scene_digest``."""

    def __init__(self, spec: dict[str, Any], realizer: Realizer) -> None:
        import sapien

        self.scene = sapien.Scene([sapien.render.RenderSystem()])
        self.entities: list[Any] = []
        self.bodies: list[Any] = []
        self.lights: list[tuple[Any, Any]] = []
        self.cameras: list[tuple[str, Any, Any]] = []
        self.camera_layout: list[tuple[str, tuple[int, int, int], str, int, int]] = []
        self.total_image_bytes: int = 0
        self._warmed_up: bool = False

        for body_spec in spec["bodies"]:
            entity = sapien.Entity()
            entity.name = body_spec["name"]
            comp = sapien.render.RenderBodyComponent()
            comp.name = body_spec["name"]
            if body_spec.get("shading_mode"):
                comp.shading_mode = int(body_spec["shading_mode"])
            for shape_node in body_spec["shapes"]:
                comp.attach(realizer.decode(shape_node))
            entity.add_component(comp)
            self.scene.add_entity(entity)
            self.entities.append(entity)
            self.bodies.append(comp)

        light_cls_map = {
            "point": sapien.render.RenderPointLightComponent,
            "spot": sapien.render.RenderSpotLightComponent,
            "directional": sapien.render.RenderDirectionalLightComponent,
            "parallelogram": sapien.render.RenderParallelogramLightComponent,
        }
        for light_spec in spec["lights"]:
            kind = light_spec["kind"]
            entity = sapien.Entity()
            entity.name = f"{kind}_light"
            light = light_cls_map[kind]()
            entity.add_component(light)
            light.shadow = bool(light_spec["shadow"])
            light.shadow_near = float(light_spec["shadow_near"])
            light.shadow_far = float(light_spec["shadow_far"])
            light.shadow_map_size = int(light_spec["shadow_map_size"])
            if kind == "directional":
                light.shadow_half_size = float(light_spec["shadow_half_size"])
            elif kind == "spot":
                light.inner_fov = float(light_spec["inner_fov"])
                light.outer_fov = float(light_spec["outer_fov"])
            elif kind == "parallelogram":
                light.set_half_size(*light_spec["half_size"])
            self.scene.add_entity(entity)
            self.lights.append((entity, light))

        offset = 0
        for cam_spec in spec["cameras"]:
            color_dtype = _apply_camera_shader_spec(cam_spec)
            w, h = int(cam_spec["width"]), int(cam_spec["height"])
            cam = sapien.render.RenderCameraComponent(w, h)
            cam.name = cam_spec["name"]
            entity = sapien.Entity()
            entity.name = cam_spec["name"]
            entity.pose = sapien.Pose()
            entity.add_component(cam)
            self.scene.add_entity(entity)
            self.cameras.append((cam_spec["name"], entity, cam))
            offset = (offset + 3) & ~3
            shape = (h, w, 3)
            elem_count = h * w * 3
            nbytes = elem_count * np.dtype(color_dtype).itemsize
            self.camera_layout.append((cam_spec["name"], shape, color_dtype, offset, elem_count))
            offset += nbytes
        self.total_image_bytes = offset

        self._last_poses: np.ndarray | None = None
        self._last_vis: np.ndarray | None = None
        self._last_ambient: list[float] | None = None
        self._last_lights: list[tuple[bool, tuple[float, float, float], np.ndarray]] | None = None
        self._last_cameras: list[tuple[Any, ...]] | None = None

    def render_into(
        self,
        shm_buf: memoryview,
        entity_poses: np.ndarray,
        visibilities: np.ndarray,
        ambient_rgb: list[float],
        light_states: list[tuple[bool, tuple[float, float, float], np.ndarray]],
        camera_states: list[tuple[Any, ...]],
    ) -> bool:
        """Render the requested frame into ``shm_buf``. Returns True if this was the cold first render."""
        import sapien

        n_bodies = len(self.entities)
        if entity_poses.shape != (n_bodies, 7) or visibilities.shape != (n_bodies,):
            raise RuntimeError(
                f"pose/visibility shape mismatch: got {entity_poses.shape}/{visibilities.shape}, "
                f"expected {n_bodies}"
            )

        if self._last_poses is None:
            for i in range(n_bodies):
                p = entity_poses[i]
                self.entities[i].pose = sapien.Pose(p[:3], p[3:])
            self._last_poses = entity_poses.copy()
        else:
            changed = np.flatnonzero(np.any(entity_poses != self._last_poses, axis=1))
            for i in changed:
                p = entity_poses[i]
                self.entities[i].pose = sapien.Pose(p[:3], p[3:])
            if changed.size:
                self._last_poses[changed] = entity_poses[changed]

        if self._last_vis is None:
            for i in range(n_bodies):
                self.bodies[i].visibility = float(visibilities[i])
            self._last_vis = visibilities.copy()
        else:
            changed_v = np.flatnonzero(visibilities != self._last_vis)
            for i in changed_v:
                self.bodies[i].visibility = float(visibilities[i])
            if changed_v.size:
                self._last_vis[changed_v] = visibilities[changed_v]

        if self._last_ambient != ambient_rgb:
            self.scene.render_system.ambient_light = ambient_rgb
            self._last_ambient = list(ambient_rgb)

        for idx, ((_entity, light), state) in enumerate(zip(self.lights, light_states, strict=True)):
            prev = None if self._last_lights is None else self._last_lights[idx]
            enabled, color, pose_arr = state
            if prev is None or prev[0] != enabled:
                if enabled:
                    light.enable()
                else:
                    light.disable()
            if prev is None or prev[1] != color:
                light.color = color
            if prev is None or not np.array_equal(prev[2], pose_arr):
                light.pose = sapien.Pose(pose_arr[:3], pose_arr[3:])
        self._last_lights = [(s[0], s[1], s[2].copy()) for s in light_states]

        for idx, ((_, _, cam), cstate) in enumerate(zip(self.cameras, camera_states, strict=True)):
            prev = None if self._last_cameras is None else self._last_cameras[idx]
            pose_arr, use_fovy, fovy, compute_x, fx, fy, cx, cy, skew, near, far = cstate
            if prev is None or not np.array_equal(prev[0], pose_arr):
                cam.set_local_pose(sapien.Pose(pose_arr[:3], pose_arr[3:]))
            if prev is None or prev[1:] != cstate[1:]:
                if use_fovy:
                    cam.set_fovy(fovy, compute_x=compute_x)
                else:
                    cam.set_focal_lengths(fx, fy)
                cam.set_principal_point(cx, cy)
                cam.set_skew(skew)
                cam.near = near
                cam.far = far
        self._last_cameras = [(c[0].copy(), *c[1:]) for c in camera_states]

        self.scene.update_render()
        for _, _, cam in self.cameras:
            cam.take_picture()
        for (_, _, cam), (_, shape, dtype_str, offset, elem_count) in zip(
            self.cameras, self.camera_layout, strict=True
        ):
            rgba = cam.get_picture("Color")
            rgb = rgba[..., :3]
            expected_dtype = np.dtype(dtype_str)
            if rgb.dtype != expected_dtype:
                raise RuntimeError(
                    f"Camera {cam.name!r} returned Color dtype {rgb.dtype}, expected {expected_dtype}"
                )
            dst = np.frombuffer(
                shm_buf, dtype=expected_dtype, count=elem_count, offset=offset
            ).reshape(shape)
            np.copyto(dst, rgb)

        was_cold = not self._warmed_up
        if was_cold:
            self._warmed_up = True
            # SAPIEN uploads textures on short-lived worker threads during the first render.
            _release_free_heap()
        return was_cold

    def close(self) -> None:
        self.entities.clear()
        self.bodies.clear()
        self.lights.clear()
        self.cameras.clear()
        self.scene = None


class _SlotBinding:
    def __init__(self) -> None:
        self.digest: str | None = None
        self.memory: SharedMemory | None = None

    def allocate(self, size: int) -> str:
        size = max(1, int(size))
        if self.memory is None or self.memory.size < size:
            self.release_memory()
            self.memory = SharedMemory(create=True, size=size)
        return self.memory.name

    def release_memory(self) -> None:
        if self.memory is not None:
            with contextlib.suppress(OSError):
                self.memory.close()
            with contextlib.suppress(OSError):
                self.memory.unlink()
            self.memory = None


def serve(address: str, parent_pid: int, max_idle_scenes: int = DEFAULT_MAX_IDLE_SCENES) -> None:
    """Serve render requests on Unix socket ``address`` until parent exits or SIGTERM."""
    import sapien

    _raise_open_file_limit()
    sapien.render.set_log_level(os.getenv("MS_RENDERER_LOG_LEVEL", "warn"))
    realizer = Realizer()

    if os.path.exists(address):
        os.unlink(address)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(address)
    server.listen(128)

    clients: dict[Connection, dict[int, _SlotBinding]] = {}
    scenes: dict[str, SharedRenderScene] = {}
    refcounts: dict[str, int] = {}
    idle_lru: OrderedDict[str, float] = OrderedDict()
    stats: dict[str, Any] = {
        "cache_hits": 0,
        "cache_misses": 0,
        "evictions": 0,
        "renders": 0,
        "warmup_renders": 0,
        "attach_s": 0.0,
        "warmup_render_s": 0.0,
        "steady_render_s": 0.0,
        "peak_scenes": 0,
    }

    def _evict_idle(target_max: int) -> None:
        evicted_any = False
        while len(idle_lru) > target_max:
            old_digest, _ = idle_lru.popitem(last=False)
            if refcounts.get(old_digest, 0) == 0:
                scene_obj = scenes.pop(old_digest, None)
                refcounts.pop(old_digest, None)
                if scene_obj is not None:
                    scene_obj.close()
                    stats["evictions"] += 1
                    evicted_any = True
        if evicted_any:
            realizer.cache.clear()
            gc.collect()
            sapien.render.clear_cache()
            _release_free_heap()

    def _release_digest(digest: str | None) -> None:
        if digest is None or digest not in refcounts:
            return
        refcounts[digest] = max(0, refcounts[digest] - 1)
        if refcounts[digest] == 0:
            idle_lru[digest] = time.monotonic()
            idle_lru.move_to_end(digest)
            _evict_idle(max_idle_scenes)

    def _acquire_digest(digest: str) -> SharedRenderScene:
        idle_lru.pop(digest, None)
        refcounts[digest] = refcounts.get(digest, 0) + 1
        return scenes[digest]

    def _drop_client(conn: Connection) -> None:
        bindings = clients.pop(conn, {})
        for binding in bindings.values():
            _release_digest(binding.digest)
            binding.digest = None
            binding.release_memory()
        with contextlib.suppress(OSError):
            conn.close()

    print(READY_MARKER, json.dumps({"pid": os.getpid(), "address": address}), flush=True)

    def _handle(conn: Connection) -> None:
        bindings = clients[conn]
        try:
            message = conn.recv()
        except (EOFError, OSError):
            _drop_client(conn)
            return
        kind = message["kind"]
        if kind == "attach":
            began = time.perf_counter()
            slot_id = int(message["slot_id"])
            digest = str(message["digest"])
            if digest not in scenes:
                conn.send({"kind": "need_spec"})
                return
            binding = bindings.setdefault(slot_id, _SlotBinding())
            if binding.digest != digest:
                _release_digest(binding.digest)
                scene_obj = _acquire_digest(digest)
                binding.digest = digest
            else:
                scene_obj = scenes[digest]
            mem_name = binding.allocate(scene_obj.total_image_bytes)
            stats["cache_hits"] += 1
            stats["attach_s"] += time.perf_counter() - began
            conn.send({"kind": "attached", "memory": mem_name, "layout": scene_obj.camera_layout})
        elif kind == "register_and_attach":
            began = time.perf_counter()
            slot_id = int(message["slot_id"])
            digest = str(message["digest"])
            binding = bindings.setdefault(slot_id, _SlotBinding())
            if binding.digest != digest:
                _release_digest(binding.digest)
            if digest not in scenes:
                _evict_idle(max(0, max_idle_scenes - 1))
                scenes[digest] = SharedRenderScene(message["spec"], realizer)
                refcounts[digest] = 0
                stats["cache_misses"] += 1
                stats["peak_scenes"] = max(stats["peak_scenes"], len(scenes))
                _release_free_heap()
            else:
                stats["cache_hits"] += 1
            if binding.digest != digest:
                scene_obj = _acquire_digest(digest)
                binding.digest = digest
            else:
                scene_obj = scenes[digest]
            mem_name = binding.allocate(scene_obj.total_image_bytes)
            stats["attach_s"] += time.perf_counter() - began
            conn.send({"kind": "attached", "memory": mem_name, "layout": scene_obj.camera_layout})
        elif kind == "render":
            began = time.perf_counter()
            slot_id = int(message["slot_id"])
            binding = bindings.get(slot_id)
            if binding is None or binding.digest is None or binding.memory is None:
                raise RuntimeError(f"render requested for unattached slot {slot_id}")
            scene_obj = scenes[binding.digest]
            was_cold = scene_obj.render_into(
                binding.memory.buf,
                message["entity_poses"],
                message["visibilities"],
                message["ambient_rgb"],
                message["light_states"],
                message["camera_states"],
            )
            dt = time.perf_counter() - began
            stats["renders"] += 1
            if was_cold:
                stats["warmup_renders"] += 1
                stats["warmup_render_s"] += dt
            else:
                stats["steady_render_s"] += dt
            conn.send({"kind": "rendered"})
        elif kind == "detach":
            slot_id = int(message["slot_id"])
            binding = bindings.pop(slot_id, None)
            if binding is not None:
                _release_digest(binding.digest)
                binding.digest = None
                binding.release_memory()
            conn.send({"kind": "detached"})
        elif kind == "close":
            conn.send({"kind": "closed"})
            _drop_client(conn)
        elif kind == "stats":
            conn.send({"kind": "stats", "stats": dict(stats), "active_scenes": len(scenes)})
        else:
            raise RuntimeError(f"unknown Evo-DexBench render request {kind!r}")

    try:
        while parent_pid <= 0 or os.getppid() == parent_pid:
            for ready in wait([server, *clients], timeout=1.0):
                if ready is server:
                    accepted, _ = server.accept()
                    clients[Connection(accepted.detach())] = {}
                else:
                    _handle(ready)
    except Exception:
        error = traceback.format_exc()
        for conn in list(clients):
            with contextlib.suppress(OSError):
                conn.send({"kind": "error", "error": error})
        raise
    finally:
        print("EVODEX_CENTRAL_RENDER_STATS", json.dumps(stats), flush=True)
        for conn in list(clients):
            _drop_client(conn)
        _evict_idle(0)
        server.close()
        if os.path.exists(address):
            os.unlink(address)



class CentralRenderService:
    """Managed subprocess running ``dex_benchmark.evaluation.central_render`` on one GPU."""

    def __init__(
        self,
        *,
        python: str | Path | None = None,
        socket_path: str | Path | None = None,
        cuda_visible_devices: str | None = None,
        max_idle_scenes: int = DEFAULT_MAX_IDLE_SCENES,
        ready_timeout_s: float = 120.0,
        log_path: str | Path | None = None,
        malloc_arena_max: int | None = 4,
    ) -> None:
        self._owns_dir = socket_path is None
        if socket_path is None:
            self._tmp_dir: Path | None = Path(tempfile.mkdtemp(prefix="evodex-central-render-"))
            self.socket_path = self._tmp_dir / "render.sock"
        else:
            self._tmp_dir = None
            self.socket_path = Path(socket_path)
            self.socket_path.parent.mkdir(parents=True, exist_ok=True)
            self.socket_path.unlink(missing_ok=True)

        self._log_path = (
            Path(log_path)
            if log_path is not None
            else (self._tmp_dir / "render-service.log" if self._tmp_dir is not None else self.socket_path.with_suffix(".log"))
        )
        env = dict(os.environ)
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        env.pop("EVODEX_RENDER_SERVICE", None)
        if malloc_arena_max is not None and not env.get("MALLOC_ARENA_MAX"):
            env["MALLOC_ARENA_MAX"] = str(int(malloc_arena_max))
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        cmd = [
            str(python or sys.executable),
            "-m",
            "dex_benchmark.evaluation.central_render",
            "--socket",
            str(self.socket_path),
            "--parent-pid",
            str(os.getpid()),
            "--max-idle-scenes",
            str(max_idle_scenes),
        ]
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("w", encoding="utf-8") as log_file:
            self.process: subprocess.Popen[bytes] | None = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        deadline = time.monotonic() + ready_timeout_s
        while not self.socket_path.exists():
            if self.process.poll() is not None or time.monotonic() > deadline:
                self.close()
                tail = ""
                with contextlib.suppress(OSError):
                    tail = self._log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(
                    f"Evo-DexBench central render service failed to start on {self.socket_path}:\n{tail}"
                )
            time.sleep(0.05)

    @property
    def address(self) -> str:
        return str(self.socket_path)

    def close(self) -> None:
        proc = self.process
        self.process = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        with contextlib.suppress(OSError):
            self.socket_path.unlink(missing_ok=True)
        if self._owns_dir and self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def __enter__(self) -> CentralRenderService:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, help="Unix socket path to serve on")
    parser.add_argument(
        "--parent-pid", type=int, default=0, help="exit when this parent exits (0=ignore)"
    )
    parser.add_argument("--max-idle-scenes", type=int, default=DEFAULT_MAX_IDLE_SCENES)
    args = parser.parse_args()

    def _stop(*_args: Any) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _stop)
    serve(args.socket, args.parent_pid, max_idle_scenes=args.max_idle_scenes)


if __name__ == "__main__":
    main()
