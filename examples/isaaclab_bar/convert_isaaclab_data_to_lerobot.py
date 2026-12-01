# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Convert Isaac Lab Bar HDF5 demonstrations into a local LeRobot dataset."""

import argparse
import json
import logging
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

LOGGER = logging.getLogger(__name__)
CAMERAS = ("zed_left", "zed_right")
STATE_FIELDS = tuple(
    (f"{name}_{side}", width)
    for side in ("left", "right")
    for name, width in (("joint_pos", 7), ("eef_pos", 3), ("eef_quat", 4), ("gripper", 2))
)


def observation_key(name: str) -> str:
    """Return the HDF5 field for a state component."""
    prefix, side = name.rsplit("_", 1)
    if prefix in ("eef_pos", "eef_quat"):
        return f"{prefix}_{side}_b"
    if prefix == "gripper":
        return f"gripper_{side}_pos"
    return name


def convert_actions(raw: np.ndarray) -> np.ndarray:
    """Convert left/right absolute xyz+wxyz+gripper actions to xyz+rot6d+gripper."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[-1] != 16 or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite actions with shape (T, 16), got {raw.shape}")
    parts = []
    for start in (0, 8):
        quat = raw[:, start + 3 : start + 7]
        if np.any(np.linalg.norm(quat, axis=-1) < 1e-8):
            raise ValueError("Action quaternion must not be zero")
        matrix = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
        rot6d = matrix[:, :, :2].transpose(0, 2, 1).reshape(-1, 6)
        parts.extend((raw[:, start : start + 3], rot6d, raw[:, start + 7 : start + 8]))
    return np.concatenate(parts, axis=-1).astype(np.float32)


def read_state(observations: h5py.Group, length: int) -> np.ndarray:
    """Read 32 state values in left-arm, then right-arm order."""
    parts = []
    for field, width in STATE_FIELDS:
        key = observation_key(field)
        values = np.asarray(observations[key][:length], dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != length or values.shape[1] < width:
            raise ValueError(f"Expected {key} shape ({length}, >= {width}), got {values.shape}")
        parts.append(values[:, :width])
    state = np.concatenate(parts, axis=-1)
    if not np.isfinite(state).all():
        raise ValueError("State contains non-finite values")
    return state


def main() -> None:
    """Convert demonstrations without modifying the source or overwriting a dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source Isaac Lab HDF5 file")
    parser.add_argument("--repo-id", default="local/isaaclab_bar", help="Local LeRobot dataset ID")
    parser.add_argument("--fps", type=int, required=True, help="Recorded control frequency in frames per second")
    parser.add_argument(
        "--task", default="Pick up the bar and insert it into the slot", help="Natural-language task instruction"
    )
    parser.add_argument("--max-episodes", type=int, help="Limit episodes for a small conversion check")
    parser.add_argument("--max-frames", type=int, help="Limit frames per episode for a small conversion check")
    args = parser.parse_args()
    if args.fps <= 0 or not args.task.strip():
        parser.error("--fps must be positive and --task must not be empty")
    if (args.max_episodes is not None and args.max_episodes <= 0) or (
        args.max_frames is not None and args.max_frames <= 0
    ):
        parser.error("--max-episodes and --max-frames must be positive")
    if len(args.repo_id.split("/")) != 2 or any(part in ("", ".", "..") for part in args.repo_id.split("/")):
        parser.error("--repo-id must have the form namespace/dataset")

    from lerobot.common.constants import HF_LEROBOT_HOME
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    output = HF_LEROBOT_HOME / args.repo_id
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a different --repo-id.")

    with h5py.File(args.input, "r") as source:
        demos = source["data"]
        keys = sorted(demos.keys(), key=lambda name: int(name.split("_")[-1]))
        if args.max_episodes is not None:
            keys = keys[: args.max_episodes]
        if not keys:
            raise ValueError("Input HDF5 has no demonstration episodes")
        shape = tuple(demos[keys[0]]["obs"][CAMERAS[0]].shape[1:])
        if len(shape) != 3 or shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB camera images, got {shape}")
        for key in keys:
            demo = demos[key]
            n = demo["actions"].shape[0]
            if n == 0 or demo["actions"].shape != (n, 16):
                raise ValueError(f"Expected {key}/actions shape (T, 16), got {demo['actions'].shape}")
            for camera in CAMERAS:
                image = demo["obs"][camera]
                if image.shape != (n, *shape) or image.dtype != np.uint8:
                    raise ValueError(f"Expected {key}/{camera} uint8 {(n, *shape)}, got {image.dtype} {image.shape}")
            for field, width in STATE_FIELDS:
                state_field = demo["obs"][observation_key(field)]
                if len(state_field.shape) != 2 or state_field.shape[0] != n or state_field.shape[1] < width:
                    raise ValueError(f"Invalid state field {key}/{state_field.name}: {state_field.shape}")

        features = {
            "state": {"dtype": "float32", "shape": (32,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (20,), "names": ["actions"]},
            **{camera: {"dtype": "video", "shape": shape, "names": ["height", "width", "channel"]} for camera in CAMERAS},
        }
        dataset = LeRobotDataset.create(repo_id=args.repo_id, fps=args.fps, robot_type="dual_franka", features=features)
        manifest = {"source": str(args.input.resolve()), "fps": args.fps, "task": args.task, "episodes": []}
        for key in keys:
            demo = demos[key]
            n = demo["actions"].shape[0]
            if args.max_frames is not None:
                n = min(n, args.max_frames)
            actions = convert_actions(demo["actions"][:n])
            state = read_state(demo["obs"], n)
            for index in range(n):
                frame = {"state": state[index], "actions": actions[index], "task": args.task}
                frame.update({camera: demo["obs"][camera][index] for camera in CAMERAS})
                dataset.add_frame(frame)
            dataset.save_episode()
            manifest["episodes"].append({"source": key, "frames": n, "success": bool(demo.attrs.get("success", False))})
            LOGGER.info("Converted %s (%d frames)", key, n)
        (output / "conversion_info.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        LOGGER.info("Dataset saved to %s", output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
