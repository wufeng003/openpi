# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise recovery of interrupted LeRobot datasets with real files."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
from PIL import Image

EXAMPLE_DIR = Path(__file__).resolve().parent


class ResumeDatasetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="isaaclab-resume-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.hdf5"
        self.home = self.root / "lerobot"
        self.dataset = self.home / "local/isaaclab_bar"
        self.env = {**os.environ, "HF_LEROBOT_HOME": str(self.home), "HF_HUB_OFFLINE": "1"}
        with h5py.File(self.source, "w") as file:
            demos = file.create_group("data")
            for index in range(2):
                demo = demos.create_group(f"demo_{index}")
                demo.attrs["success"] = True
                actions = np.zeros((3, 16), dtype=np.float32)
                actions[:, 0] = index + np.arange(3) / 10
                actions[:, (3, 11)] = 1
                actions[:, (7, 15)] = 1
                demo.create_dataset("actions", data=actions)
                obs = demo.create_group("obs")
                for side in ("left", "right"):
                    obs.create_dataset(f"joint_pos_{side}", data=np.ones((3, 9), dtype=np.float32) * index)
                    obs.create_dataset(f"eef_pos_{side}_b", data=np.ones((3, 3), dtype=np.float32) * index)
                    quat = np.zeros((3, 4), dtype=np.float32)
                    quat[:, 0] = 1
                    obs.create_dataset(f"eef_quat_{side}_b", data=quat)
                    obs.create_dataset(f"gripper_{side}_pos", data=np.zeros((3, 2), dtype=np.float32))
                for camera in ("zed_left", "zed_right"):
                    obs.create_dataset(camera, data=np.full((3, 64, 64, 3), 20 + index, dtype=np.uint8))
        self.run_script("convert_isaaclab_data_to_lerobot.py", "--max-episodes", "1")
        (self.dataset / "conversion_info.json").unlink()
        for camera in ("zed_left", "zed_right"):
            image = self.dataset / f"images/{camera}/episode_000001/frame_000000.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (64, 64), "red").save(image)

    def run_script(self, name, *args, check=True):
        result = subprocess.run(
            [sys.executable, str(EXAMPLE_DIR / name), "--input", str(self.source), "--fps", "20", *args],
            cwd=EXAMPLE_DIR,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if check and result.returncode:
            self.fail(result.stdout)
        return result

    def test_resume_preserves_completed_data_and_interrupted_images(self):
        paths = [self.dataset / "data/chunk-000/episode_000000.parquet"]
        paths += [self.dataset / f"videos/chunk-000/{cam}/episode_000000.mp4" for cam in ("zed_left", "zed_right")]
        hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}

        self.run_script("resume_isaaclab_to_lerobot.py", "--dry-run", "--verify-videos")
        assert (self.dataset / "images").is_dir()
        assert list(self.dataset.parent.glob("isaaclab_bar_resume_backup_*")) == []

        self.run_script("resume_isaaclab_to_lerobot.py", "--verify-videos")
        info = json.loads((self.dataset / "meta/info.json").read_text())
        assert (info["total_episodes"], info["total_frames"]) == (2, 6)
        assert len(json.loads((self.dataset / "conversion_info.json").read_text())["episodes"]) == 2
        for path, digest in hashes.items():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        backups = list(self.dataset.parent.glob("isaaclab_bar_resume_backup_*"))
        assert len(backups) == 1
        for camera in ("zed_left", "zed_right"):
            assert (backups[0] / f"images/{camera}/episode_000001/frame_000000.png").is_file()
        assert self.run_script("resume_isaaclab_to_lerobot.py", check=False).returncode != 0

    def test_mismatched_source_stops_before_modifying_dataset(self):
        with h5py.File(self.source, "r+") as file:
            file["data/demo_0/actions"][0, 0] = 10
        result = self.run_script("resume_isaaclab_to_lerobot.py", check=False)
        assert result.returncode != 0
        assert "saved actions do not match source" in result.stdout
        assert (self.dataset / "images/zed_left/episode_000001/frame_000000.png").is_file()
        assert list(self.dataset.parent.glob("isaaclab_bar_resume_backup_*")) == []


if __name__ == "__main__":
    unittest.main()
