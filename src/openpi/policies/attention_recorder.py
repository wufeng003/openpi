"""Save Pi0.5 Bar action-to-image attention for each prediction."""

import io
import json
from pathlib import Path
import re
import uuid

import cv2
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from openpi.models import model as model_lib

_CAMERAS = ("zed_left", "zed_right", "unused")
_PATCH_SIZE = 14


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _overlay(image: np.ndarray, weights: np.ndarray, vmax: float) -> np.ndarray:
    height, width = image.shape[:2]
    resized = cv2.resize(weights, (width, height), interpolation=cv2.INTER_LINEAR)
    intensity = np.rint(np.clip(resized / vmax, 0, 1) * 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(intensity, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.rint(0.5 * image + 0.5 * heat).astype(np.uint8)


def _save_panels(
    path: Path | io.BytesIO,
    camera: str,
    image: np.ndarray,
    maps: list[np.ndarray],
    labels: list[str],
    vmax: float,
    *,
    prediction_number: int,
) -> None:
    height, width = image.shape[:2]
    header_height, label_height = 34, 26
    canvas = Image.new("RGB", (width * 4, header_height + label_height + height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 7),
        f"{camera}  |  Prediction {prediction_number}  |  Layer 18  |  Denoising step 10",
        fill="black",
        font=_font(16),
    )
    for index, (label, panel) in enumerate(
        zip(labels, [image, *(_overlay(image, m, vmax) for m in maps)], strict=True)
    ):
        draw.text((index * width + 5, header_height + 4), label, fill="black", font=_font(14))
        canvas.paste(Image.fromarray(panel), (index * width, header_height + label_height))
    canvas.save(path, format="PNG")


class BarAttentionRecorder:
    """Write distinct PNG, NPZ and JSON files for each model prediction."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser()
        # Evaluation clients receive files directly; create a fallback directory only if needed.
        if self.directory.exists() and not self.directory.is_dir():
            raise NotADirectoryError(f"Attention fallback path is not a directory: {self.directory}")
        self._prediction = 0
        self._untracked_run_id = f"untracked_{uuid.uuid4().hex}"
        self._untracked_prediction = 0

    def save(self, observation, attention, *, context: dict | None = None, return_files: bool = False):
        """Save locally, or return the files for the evaluation client to save."""
        weights = np.asarray(attention, dtype=np.float32)
        if weights.ndim != 3 or weights.shape[0] != 1 or weights.shape[1] < 10:
            raise ValueError(f"Expected attention [1, at least 10 actions, source tokens], got {weights.shape}")
        weights = weights[0]
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Attention contains non-finite or negative weights")

        images = []
        valid = []
        for key in model_lib.IMAGE_KEYS:
            image = np.asarray(observation.images[key])[0]
            if image.shape != (224, 224, 3):
                raise ValueError(f"Expected the resized 224x224 RGB model input for {key}, got {image.shape}")
            images.append(np.rint(np.clip((image.astype(np.float32) + 1) * 127.5, 0, 255)).astype(np.uint8))
            valid.append(bool(np.asarray(observation.image_masks[key])[0]))
        if valid != [True, True, False]:
            raise ValueError(f"Expected two valid Bar cameras and one masked placeholder, got {valid}")

        grid = (224 // _PATCH_SIZE, 224 // _PATCH_SIZE)
        tokens_per_camera = grid[0] * grid[1]
        prompt_length = 0 if observation.tokenized_prompt is None else observation.tokenized_prompt.shape[1]
        expected_tokens = len(_CAMERAS) * tokens_per_camera + prompt_length + weights.shape[0]
        if weights.shape[1] != expected_tokens:
            raise ValueError(f"Expected {expected_tokens} source tokens for Pi0.5 Bar, got {weights.shape[1]}")

        camera_maps = weights[:, : len(_CAMERAS) * tokens_per_camera].reshape(weights.shape[0], len(_CAMERAS), *grid)
        selected = (
            [camera_maps[0, 0], camera_maps[9, 0], camera_maps[:10, 0].mean(axis=0)],
            [camera_maps[0, 1], camera_maps[9, 1], camera_maps[:10, 1].mean(axis=0)],
        )
        vmax = max(float(m.max()) for group in selected for m in group)
        if vmax <= 0:
            vmax = 1.0

        if return_files and context is None:
            raise ValueError("Returning attention files requires a rollout and prediction context")
        if context is None:
            run_id = self._untracked_run_id
            rollout_number = None
            prediction_number = self._untracked_prediction + 1
            simulation_step = None
            rollout_folder = "rollout_unknown"
            folder = f"rollout_unknown_prediction_{prediction_number:04d}"
        else:
            if not isinstance(context, dict):
                raise ValueError("Attention context must be a dictionary")
            run_id = context.get("run_id")
            rollout_number = context.get("rollout")
            prediction_number = context.get("prediction")
            simulation_step = context.get("simulation_step")
            if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", run_id):
                raise ValueError("Invalid attention run_id")
            for label, value in (("rollout", rollout_number), ("prediction", prediction_number)):
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"Attention {label} must be a positive one-based integer")
            if simulation_step is not None and (
                isinstance(simulation_step, bool) or not isinstance(simulation_step, int) or simulation_step < 0
            ):
                raise ValueError("Attention simulation_step must be a non-negative integer")
            rollout_folder = f"rollout_{rollout_number:04d}"
            folder = f"{rollout_folder}_prediction_{prediction_number:04d}"

        names = ("left.png", "right.png", "attention.npz")
        if return_files:
            destinations = {name: io.BytesIO() for name in names}
        else:
            prediction_dir = self.directory / run_id / rollout_folder / folder
            prediction_dir.mkdir(parents=True, exist_ok=False)
            destinations = {name: prediction_dir / name for name in names}
        _save_panels(
            destinations["left.png"],
            "zed_left",
            images[0],
            selected[0],
            ["Original", "Action 1", "Action 10", "Mean actions 1-10"],
            vmax,
            prediction_number=prediction_number,
        )
        _save_panels(
            destinations["right.png"],
            "zed_right",
            images[1],
            selected[1],
            ["Original", "Action 1", "Action 10", "Mean actions 1-10"],
            vmax,
            prediction_number=prediction_number,
        )
        np.savez_compressed(
            destinations["attention.npz"],
            weights=weights,
            images=np.stack(images),
            image_masks=np.asarray(valid),
            camera_names=np.asarray(_CAMERAS),
            feature_shape=np.asarray(grid),
            layer=np.asarray(18),
            denoising_step=np.asarray(10),
        )
        metadata = {
            "evaluation_id": run_id,
            "rollout_one_based": rollout_number,
            "prediction_one_based": prediction_number if context is not None else None,
            "simulation_step_zero_based": simulation_step,
            "server_prediction_zero_based": self._prediction,
            "layer_one_based": 18,
            "denoising_step_one_based": 10,
            "noise_time": 0.1,
            "action_count": int(weights.shape[0]),
            "feature_shape": list(grid),
            "shared_color_max": vmax,
            "camera_order": list(_CAMERAS),
            "image_masks": valid,
            "attention_mass_first_action": {
                camera: float(camera_maps[0, i].sum()) for i, camera in enumerate(_CAMERAS)
            },
        }
        metadata_bytes = (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
        if return_files:
            files = {name: destination.getvalue() for name, destination in destinations.items()}
            files["attention.json"] = metadata_bytes
        else:
            (prediction_dir / "attention.json").write_bytes(metadata_bytes)
            files = None
        self._prediction += 1
        if context is None:
            self._untracked_prediction += 1
        return files
