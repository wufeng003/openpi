"""Verify automatic attention overviews for completed rollouts."""

import io
import json

import attention_overview
import eval_isaaclab_bar as evaluation
import numpy as np
from PIL import Image


def _files(context):
    report = {
        "evaluation_id": context["run_id"],
        "rollout_one_based": context["rollout"],
        "prediction_one_based": context["prediction"],
        "simulation_step_zero_based": context["simulation_step"],
    }

    def image_bytes(side):
        stream = io.BytesIO()
        Image.new("RGB", (32, 24), _image_color(context["prediction"], side)).save(stream, format="PNG")
        return stream.getvalue()

    return {
        "left.png": image_bytes("left"),
        "right.png": image_bytes("right"),
        "attention.npz": b"weights",
        "attention.json": json.dumps(report).encode(),
    }


def _image_color(prediction, side):
    return (prediction * 30, 30 if side == "left" else 180, 90)


def test_archiving_attention_creates_ordered_two_camera_overview(tmp_path):
    evaluation._prepare_video_directories(tmp_path)  # noqa: SLF001
    first = {"run_id": "run_a", "rollout": 1, "prediction": 1, "simulation_step": 0}
    second = {**first, "prediction": 2, "simulation_step": 5}
    for context in (second, first):
        evaluation._save_attention_files(tmp_path, context, _files(context))  # noqa: SLF001

    pending = tmp_path / ".attention_pending" / "rollout_000_热力图"
    overview_name = "rollout_000_左右相机注意力总图.png"
    assert not (pending / overview_name).exists()
    evaluation._archive_rollout(tmp_path, 0, success=True, save_video=False, save_attention=True)  # noqa: SLF001
    overview = tmp_path / "成功" / "rollout_000" / "rollout_000_热力图" / overview_name
    with Image.open(overview) as image:
        pixels = np.asarray(image.convert("RGB"))

    positions = {}
    for prediction in (1, 2):
        for side in ("left", "right"):
            ys, xs = np.nonzero(np.all(pixels == _image_color(prediction, side), axis=2))
            assert len(xs) == 32 * 24
            assert xs.max() - xs.min() == 31
            assert ys.max() - ys.min() == 23
            positions[prediction, side] = (xs.min(), ys.min())
        assert positions[prediction, "left"][0] < positions[prediction, "right"][0]
        assert positions[prediction, "left"][1] == positions[prediction, "right"][1]
    assert positions[1, "left"][1] < positions[2, "left"][1]


def test_interrupted_rollout_does_not_create_overview(tmp_path):
    context = {"run_id": "run_a", "rollout": 1, "prediction": 1, "simulation_step": 0}
    evaluation._save_attention_files(tmp_path, context, _files(context))  # noqa: SLF001
    evaluation._archive_rollout(tmp_path, 0, success=None, save_video=False, save_attention=True)  # noqa: SLF001
    attention = tmp_path / "rollout_000" / "rollout_000_热力图"
    assert (attention / "rollout_000_prediction_0001" / "left.png").is_file()
    assert not (attention / "rollout_000_左右相机注意力总图.png").exists()


def test_overview_failure_preserves_archived_results(tmp_path, monkeypatch, caplog):
    evaluation._prepare_video_directories(tmp_path)  # noqa: SLF001
    context = {"run_id": "run_a", "rollout": 1, "prediction": 1, "simulation_step": 0}
    evaluation._save_attention_files(tmp_path, context, _files(context))  # noqa: SLF001

    def fail_overview(*_args, **_kwargs):
        raise OSError("simulated overview failure")

    monkeypatch.setattr(attention_overview, "save_attention_overview", fail_overview)
    evaluation._archive_rollout(tmp_path, 0, success=False, save_video=False, save_attention=True)  # noqa: SLF001
    attention = tmp_path / "失败" / "rollout_000" / "rollout_000_热力图"
    assert (attention / "rollout_000_prediction_0001" / "left.png").is_file()
    assert "simulated overview failure" in caplog.text
