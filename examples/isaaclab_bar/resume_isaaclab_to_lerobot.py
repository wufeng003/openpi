# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Resume a partially converted Isaac Lab Bar LeRobot v2.1 dataset."""

import argparse
import json
import logging
from pathlib import Path
import shutil
from uuid import uuid4

import av
import convert_isaaclab_data_to_lerobot as converter
import h5py
from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import pyarrow.parquet as pq

LOGGER = logging.getLogger(__name__)
DEFAULT_TASK = "Pick up the bar and insert it into the slot"


def _read_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _video_frames(path: Path) -> int:
    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def _episode_paths(root: Path, index: int) -> tuple[Path, list[Path]]:
    chunk = index // 1000
    basename = f"episode_{index:06d}"
    table = root / f"data/chunk-{chunk:03d}/{basename}.parquet"
    videos = [root / f"videos/chunk-{chunk:03d}/{camera}/{basename}.mp4" for camera in converter.CAMERAS]
    return table, videos


def validate_existing(root: Path, demos: h5py.Group, *, fps: int, task: str, verify_videos: bool) -> int:
    """Check saved episodes against the source and return the next episode index."""
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    episodes = _read_records(meta / "episodes.jsonl")
    stats = _read_records(meta / "episodes_stats.jsonl")
    tasks = _read_records(meta / "tasks.jsonl")
    count = info["total_episodes"]
    if info.get("codebase_version") != "v2.1" or info.get("fps") != fps:
        raise ValueError(f"Expected LeRobot v2.1 at {fps} fps, got {info.get('codebase_version')} at {info.get('fps')}")
    if info.get("chunks_size") != 1000:
        raise ValueError(f"Expected 1000 episodes per chunk, found {info.get('chunks_size')}")
    if count <= 0 or count > len(demos):
        raise ValueError(f"Expected 1 to {len(demos)} completed episodes, found {count}")
    expected_indices = list(range(count))
    if [item["episode_index"] for item in episodes] != expected_indices:
        raise ValueError("Episode records are missing, duplicated, or out of order")
    if [item["episode_index"] for item in stats] != expected_indices:
        raise ValueError("Episode statistics are missing, duplicated, or out of order")
    if [item["task"] for item in tasks] != [task] or any(item["tasks"] != [task] for item in episodes):
        raise ValueError("Existing task instructions do not match the requested task")
    features = info["features"]
    for name, shape in (("state", [32]), ("actions", [20])):
        if features[name]["shape"] != shape:
            raise ValueError(f"Expected {name} shape {shape}, found {features[name]['shape']}")
    for camera in converter.CAMERAS:
        if features[camera]["dtype"] != "video":
            raise ValueError(f"Expected video camera {camera}")
    tables = list((root / "data").rglob("*.parquet"))
    videos = list((root / "videos").rglob("*.mp4"))
    if len(tables) != count or len(videos) != count * len(converter.CAMERAS):
        raise ValueError(f"Expected {count} tables and {2 * count} videos, found {len(tables)} and {len(videos)}")

    total_frames = 0
    for index, record in enumerate(episodes):
        key = f"demo_{index}"
        if key not in demos:
            raise ValueError(f"Source does not contain {key}")
        demo = demos[key]
        length = demo["actions"].shape[0]
        if record["length"] != length:
            raise ValueError(f"{key}: expected {length} frames, record has {record['length']}")
        table_path, video_paths = _episode_paths(root, index)
        table = pq.read_table(table_path, columns=["state", "actions"])
        if table.num_rows != length:
            raise ValueError(f"{table_path}: expected {length} rows, found {table.num_rows}")
        state = np.asarray(table.column("state").to_pylist(), dtype=np.float32)
        actions = np.asarray(table.column("actions").to_pylist(), dtype=np.float32)
        if not np.allclose(state, converter.read_state(demo["obs"], length), rtol=1e-5, atol=1e-6):
            raise ValueError(f"{key}: saved state does not match source")
        if not np.allclose(actions, converter.convert_actions(demo["actions"][:]), rtol=1e-5, atol=1e-6):
            raise ValueError(f"{key}: saved actions do not match source")
        for video in video_paths:
            if not video.is_file() or video.stat().st_size == 0:
                raise ValueError(f"Missing or empty video: {video}")
            if verify_videos and (frames := _video_frames(video)) != length:
                raise ValueError(f"{video}: expected {length} decoded frames, found {frames}")
        total_frames += length
        LOGGER.info("Verified saved %s (%d frames)", key, length)
    if info["total_frames"] != total_frames:
        raise ValueError(f"Expected {total_frames} total frames, found {info['total_frames']}")

    for index in range(count, len(demos)):
        key = f"demo_{index}"
        if key not in demos:
            raise ValueError(f"Source does not contain {key}")
        demo = demos[key]
        length = demo["actions"].shape[0]
        if length == 0 or demo["actions"].shape != (length, 16):
            raise ValueError(f"{key}: expected actions with shape (T, 16), got {demo['actions'].shape}")
        for camera in converter.CAMERAS:
            image = demo["obs"][camera]
            if image.shape != (length, *features[camera]["shape"]) or image.dtype != np.uint8:
                raise ValueError(f"{key}/{camera}: unexpected image shape or dtype")
        converter.read_state(demo["obs"], length)
        converter.convert_actions(demo["actions"][:])
    return count


def main() -> None:
    """Resume conversion without overwriting completed episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Original Isaac Lab HDF5 file")
    parser.add_argument("--repo-id", default="local/isaaclab_bar", help="Existing LeRobot dataset ID")
    parser.add_argument("--fps", type=int, required=True, help="Recorded dataset frequency")
    parser.add_argument("--task", default=DEFAULT_TASK, help="Task instruction used in the existing dataset")
    parser.add_argument("--verify-videos", action="store_true", help="Fully decode all completed videos")
    parser.add_argument("--dry-run", action="store_true", help="Validate without modifying the dataset")
    args = parser.parse_args()
    if args.fps <= 0 or not args.task.strip():
        parser.error("--fps must be positive and --task must not be empty")
    if len(args.repo_id.split("/")) != 2 or any(part in ("", ".", "..") for part in args.repo_id.split("/")):
        parser.error("--repo-id must have the form namespace/dataset")

    root = HF_LEROBOT_HOME / args.repo_id
    if not root.is_dir():
        raise FileNotFoundError(f"Existing dataset not found: {root}")
    manifest_path = root / "conversion_info.json"
    if manifest_path.exists():
        raise FileExistsError(f"Dataset has a completion manifest: {manifest_path}")

    with h5py.File(args.input, "r") as source:
        demos = source["data"]
        start = validate_existing(root, demos, fps=args.fps, task=args.task, verify_videos=args.verify_videos)
        if args.dry_run:
            LOGGER.info("Validation passed; next is demo_%d of %d", start, len(demos))
            return
        dataset = LeRobotDataset(args.repo_id, root=root)
        if dataset.num_episodes != start:
            raise ValueError(f"Expected {start} loaded episodes, found {dataset.num_episodes}")
        LOGGER.info("Validated %d completed episodes; next is demo_%d", start, start)

        images = root / "images"
        if images.is_symlink():
            raise ValueError(f"Refusing to move a symlink: {images}")
        backup = root.parent / f"{root.name}_resume_backup_{uuid4().hex}"
        backup.mkdir(exist_ok=False)
        shutil.copytree(root / "meta", backup / "meta")
        if images.exists():
            images.rename(backup / "images")
        LOGGER.info("Saved metadata and interrupted images to %s", backup)

        manifest = {"source": str(args.input.resolve()), "fps": args.fps, "task": args.task, "episodes": []}
        for index in range(len(demos)):
            demo = demos[f"demo_{index}"]
            length = demo["actions"].shape[0]
            manifest["episodes"].append(
                {"source": f"demo_{index}", "frames": length, "success": bool(demo.attrs.get("success", False))}
            )
            if index < start:
                continue
            state = converter.read_state(demo["obs"], length)
            actions = converter.convert_actions(demo["actions"][:])
            for frame_index in range(length):
                frame = {"state": state[frame_index], "actions": actions[frame_index], "task": args.task}
                frame.update({camera: demo["obs"][camera][frame_index] for camera in converter.CAMERAS})
                dataset.add_frame(frame)
            dataset.save_episode()
            LOGGER.info("Converted demo_%d (%d frames)", index, length)

        with manifest_path.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2, ensure_ascii=False)
            file.write("\n")
        LOGGER.info("Completed %d episodes at %s", len(demos), root)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
