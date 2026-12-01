# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Observation and action transforms for Isaac Lab's dual-arm Bar task."""

import dataclasses

import numpy as np
from scipy.spatial.transform import Rotation

from openpi import transforms


def _image_hwc(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected an RGB image with 3 channels, got {image.shape}")
    return image


def rotation6d_to_wxyz(rotation6d: np.ndarray) -> np.ndarray:
    """Convert two rotation matrix columns into normalized wxyz quaternions."""
    first, second = rotation6d[..., :3], rotation6d[..., 3:]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm < 1e-8):
        raise ValueError("Cannot convert a rotation with a zero first column")
    first = first / first_norm
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm < 1e-8):
        raise ValueError("Cannot convert a rotation with collinear columns")
    second = second / second_norm
    matrix = np.stack((first, second, np.cross(first, second)), axis=-1)
    shape = matrix.shape[:-2]
    xyzw = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_quat().reshape(*shape, 4)
    return xyzw[..., [3, 0, 1, 2]].astype(np.float32)


@dataclasses.dataclass(frozen=True)
class IsaacLabBarInputs(transforms.DataTransformFn):
    """Map ZED stereo images and the 32-D dual-arm state to OpenPI inputs."""

    def __call__(self, data: dict) -> dict:
        left, right = _image_hwc(data["zed_left"]), _image_hwc(data["zed_right"])
        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape != (32,):
            raise ValueError(f"Expected dual-arm state shape (32,), got {state.shape}")
        result = {
            "state": state,
            "image": {"base_0_rgb": left, "left_wrist_0_rgb": right, "right_wrist_0_rgb": np.zeros_like(left)},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
        }
        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class IsaacLabBarOutputs(transforms.DataTransformFn):
    """Convert 20-D predicted pose actions to Isaac Lab's 16-D absolute actions."""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"], dtype=np.float32)
        if actions.shape[-1] < 20 or not np.isfinite(actions[..., :20]).all():
            raise ValueError(f"Expected finite actions with at least 20 dimensions, got {actions.shape}")
        parts = []
        for start in (0, 10):
            parts.extend(
                (
                    actions[..., start : start + 3],
                    rotation6d_to_wxyz(actions[..., start + 3 : start + 9]),
                    np.where(actions[..., start + 9 : start + 10] >= 0, 1.0, -1.0),
                )
            )
        return {"actions": np.concatenate(parts, axis=-1).astype(np.float32)}
