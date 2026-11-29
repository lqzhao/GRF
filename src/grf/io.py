"""Portable, non-pickle input/output formats for refinement."""
from __future__ import annotations

from dataclasses import asdict, fields
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_sha256(config) -> str:
    return hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(path: str | Path):
    from .refinement import GRFConfig

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "robot" not in data:
        raise ValueError("Configuration must be an object containing 'robot'")
    unknown = data.keys() - {f.name for f in fields(GRFConfig)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
    for name in ("base_joint_trust_deg", "q_prior_sigma_deg", "candidate_alphas"):
        if name in data:
            data[name] = tuple(data[name])
    robot = data.pop("robot")
    config = GRFConfig.for_robot(robot, **data)
    config.validate()
    return config


def load_initial_state(path: str | Path, joint_count: int) -> dict:
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"q_rad": (joint_count,), "rotation_C_B": (3, 3), "translation_C_B_m": (3,)}
    output = {}
    for name, shape in required.items():
        if name not in state:
            raise ValueError(f"Initial state is missing '{name}'")
        array = np.asarray(state[name], dtype=np.float64)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"'{name}' must have shape {shape} and finite values")
        output[name] = array
    rotation = output["rotation_C_B"]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.e-3) or not np.isclose(np.linalg.det(rotation), 1., atol=1.e-3):
        raise ValueError("rotation_C_B must be a proper rotation matrix")
    return output


def unproject_depth(mask: np.ndarray, depth: np.ndarray, K: np.ndarray):
    """Unproject foreground depth in metres using OpenCV camera coordinates."""
    mask, depth, K = np.asarray(mask), np.asarray(depth), np.asarray(K, np.float32)
    if mask.ndim != 2 or depth.shape != mask.shape:
        raise ValueError("mask and depth_m must have the same [H,W] shape")
    ys, xs = np.nonzero((mask > .5) & np.isfinite(depth) & (depth > .05))
    pixels = np.stack((xs, ys), axis=1).astype(np.float32)
    rays = np.c_[pixels, np.ones(len(pixels), np.float32)] @ np.linalg.inv(K).T
    return (rays * depth[ys, xs, None]).astype(np.float32), pixels, ys, xs


def load_observations(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    mask_key = "mask" if "mask" in arrays else "robot_mask"
    if mask_key not in arrays or "K" not in arrays:
        raise ValueError("Observation archive must contain mask (or robot_mask) and K")
    if "mask" in arrays and "robot_mask" in arrays:
        raise ValueError("Use one mask field, not both mask and robot_mask")
    mask = np.asarray(arrays[mask_key], np.float32)
    K = np.asarray(arrays["K"], np.float32)
    if mask.ndim != 2 or min(mask.shape) < 2:
        raise ValueError("mask must have shape [H,W] with both dimensions >= 2")
    if not np.isfinite(mask).all() or ((mask < 0) | (mask > 1)).any():
        raise ValueError("mask must be finite and lie in [0,1]")
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]) or not np.allclose(K[[0, 1], [1, 0]], 0):
        raise ValueError("K must be a finite zero-skew pinhole camera matrix with positive focal lengths")
    points_present = "points_camera" in arrays or "pixels_uv" in arrays
    if points_present:
        if not {"points_camera", "pixels_uv"} <= arrays.keys() or "depth_m" in arrays:
            raise ValueError("Supply points_camera and pixels_uv together, or depth_m")
        points = np.asarray(arrays["points_camera"], np.float32)
        pixels = np.asarray(arrays["pixels_uv"], np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or pixels.shape != (len(points), 2):
            raise ValueError("Expected points_camera [N,3] and pixels_uv [N,2]")
        confidence = np.asarray(arrays.get("confidence", np.ones(len(points))), np.float32)
    elif "depth_m" in arrays:
        points, pixels, ys, xs = unproject_depth(mask, arrays["depth_m"], K)
        confidence_map = arrays.get("depth_confidence")
        if confidence_map is not None and confidence_map.shape != mask.shape:
            raise ValueError("depth_confidence must have shape [H,W]")
        confidence = np.ones(len(points), np.float32) if confidence_map is None else np.asarray(confidence_map[ys, xs], np.float32)
    else:
        raise ValueError("Observation archive must contain depth_m or points_camera/pixels_uv")
    if confidence.shape != (len(points),) or not np.isfinite(confidence).all() or (confidence < 0).any():
        raise ValueError("Point confidence must be finite, nonnegative, and have shape [N]")
    valid = np.isfinite(points).all(1) & np.isfinite(pixels).all(1) & (points[:, 2] > .05)
    points, pixels, confidence = points[valid], pixels[valid], confidence[valid]
    if len(pixels) and ((pixels[:, 0] < 0).any() or (pixels[:, 0] >= mask.shape[1]).any() or (pixels[:, 1] < 0).any() or (pixels[:, 1] >= mask.shape[0]).any()):
        raise ValueError("pixels_uv must use the mask's image coordinates")
    result = dict(mask=mask, points_camera=points, pixels_uv=pixels, confidence=confidence, K=K)
    for name in ("keypoints_uv", "keypoint_confidence"):
        result[name] = None if name not in arrays else np.asarray(arrays[name], np.float32)
    if (result["keypoints_uv"] is None) != (result["keypoint_confidence"] is None):
        raise ValueError("Supply keypoints_uv and keypoint_confidence together")
    if result["keypoints_uv"] is not None:
        keypoints, weights = result["keypoints_uv"], result["keypoint_confidence"]
        if keypoints.ndim != 2 or keypoints.shape[1] != 2 or weights.shape != (len(keypoints),):
            raise ValueError("Expected keypoints_uv [K,2] and keypoint_confidence [K]")
        if not np.isfinite(keypoints).all() or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Predicted keypoints must be finite and their confidence nonnegative")
    return result
