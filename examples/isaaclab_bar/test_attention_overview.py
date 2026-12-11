"""Verify automatic attention overviews for completed rollouts."""

import io
import json
import sys
from types import ModuleType
from types import SimpleNamespace

import attention_overview
import eval_isaaclab_bar as evaluation
import eval_isaaclab_bar_rtc as rtc
import numpy as np
from PIL import Image
import pytest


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


def test_overviews_are_generated_after_all_rollouts_are_archived(tmp_path):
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
    assert not overview.exists()

    failed = {**first, "rollout": 2}
    evaluation._save_attention_files(tmp_path, failed, _files(failed))  # noqa: SLF001
    evaluation._archive_rollout(tmp_path, 1, success=False, save_video=False, save_attention=True)  # noqa: SLF001
    failed_overview = tmp_path / "失败" / "rollout_001" / "rollout_001_热力图" / "rollout_001_左右相机注意力总图.png"
    assert not overview.exists()
    assert not failed_overview.exists()
    evaluation._save_attention_overviews(tmp_path)  # noqa: SLF001
    assert failed_overview.is_file()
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
    other = {**context, "rollout": 2}
    evaluation._save_attention_files(tmp_path, other, _files(other))  # noqa: SLF001
    evaluation._archive_rollout(tmp_path, 0, success=True, save_video=False, save_attention=True)  # noqa: SLF001
    evaluation._archive_rollout(tmp_path, 1, success=False, save_video=False, save_attention=True)  # noqa: SLF001
    save_overview = attention_overview.save_attention_overview

    def fail_overview(directory, stem):
        if stem == "rollout_000":
            raise OSError("simulated overview failure")
        return save_overview(directory, stem)

    monkeypatch.setattr(attention_overview, "save_attention_overview", fail_overview)
    evaluation._save_attention_overviews(tmp_path)  # noqa: SLF001
    attention = tmp_path / "成功" / "rollout_000" / "rollout_000_热力图"
    assert (attention / "rollout_000_prediction_0001" / "left.png").is_file()
    assert "simulated overview failure" in caplog.text
    assert (tmp_path / "失败" / "rollout_001" / "rollout_001_热力图" / "rollout_001_左右相机注意力总图.png").is_file()


@pytest.mark.parametrize("entrypoint", ["normal", "rtc"])
@pytest.mark.parametrize("outcome", ["complete", "stopped", "exception", "rtc_stopped_during_rollout"])
def test_evaluation_generates_overviews_only_after_all_rollouts(tmp_path, monkeypatch, entrypoint, outcome):
    if entrypoint == "normal" and outcome == "rtc_stopped_during_rollout":
        pytest.skip("Only the RTC loop reports a stopped rollout")
    events = []
    checks = iter([True, outcome != "stopped"])

    class App:
        def is_running(self):
            return next(checks)

        def close(self):
            events.append("app_close")

    class AppLauncher:
        def __init__(self, _args):
            self.app = App()

        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", default="cpu")

    class Env:
        step_dt = 0.05

        def __init__(self):
            self.unwrapped = self

        def seed(self, _seed):
            pass

        def close(self):
            events.append("env_close")

    app_module = ModuleType("isaaclab.app")
    app_module.AppLauncher = AppLauncher
    gym_module = ModuleType("gymnasium")
    gym_module.make = lambda *_args, **_kwargs: Env()
    tasks_module = ModuleType("isaaclab_tasks")
    utils_module = ModuleType("isaaclab_tasks.utils")
    utils_module.parse_env_cfg = lambda *_args, **_kwargs: SimpleNamespace(
        observations=SimpleNamespace(policy=SimpleNamespace(concatenate_terms=True)),
        terminations=SimpleNamespace(time_out=True, success=object()),
        recorders=None,
    )
    monkeypatch.setitem(sys.modules, "isaaclab.app", app_module)
    monkeypatch.setitem(sys.modules, "gymnasium", gym_module)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks", tasks_module)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks.utils", utils_module)

    metadata = {
        "interface": evaluation.INTERFACE,
        "bar_attention_recording": True,
        "bar_attention_layout_version": 4,
        "rtc_version": rtc.RTC_VERSION,
        "action_horizon": 50,
    }

    def fake_rollout(*args, **kwargs):
        index = kwargs.get("rollout_index", args[7] if entrypoint == "rtc" else None)
        events.append(f"rollout_{index}")
        if index == 1 and outcome == "exception":
            raise RuntimeError("simulated inference error")
        if index == 1 and outcome == "rtc_stopped_during_rollout":
            return {"success": False, "reason": "stopped"}
        return {"success": True, "reason": "success", "rtc_handoffs": [], "chunk_waits": 0}

    monkeypatch.setattr(evaluation, "rollout", fake_rollout)
    monkeypatch.setattr(rtc, "_rollout", fake_rollout)
    monkeypatch.setattr(evaluation, "_archive_rollout", lambda _path, index, **_kwargs: events.append(f"archive_{index}"))
    monkeypatch.setattr(evaluation, "_save_attention_overviews", lambda _path: events.append("overviews"))
    output = tmp_path / "run"
    argv = ["--output-dir", str(output), "--num-rollouts", "2", "--save-attention"]
    if entrypoint == "normal":
        from openpi_client import websocket_client_policy

        monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda *_args: SimpleNamespace(
            get_server_metadata=lambda: metadata
        ))
        monkeypatch.setattr(sys, "argv", ["eval", "--host", "localhost", *argv])
        run = evaluation.main
    else:
        from openpi_client import msgpack_numpy
        import websockets.sync.client

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def recv(self, **_kwargs):
                return msgpack_numpy.packb(metadata)

        monkeypatch.setattr(websockets.sync.client, "connect", lambda *_args, **_kwargs: Connection())
        def run():
            rtc._evaluate(argv)  # noqa: SLF001

    if outcome == "exception":
        with pytest.raises(RuntimeError, match="simulated inference error"):
            run()
    else:
        run()
    if outcome == "complete":
        assert events[:5] == ["rollout_0", "archive_0", "rollout_1", "archive_1", "overviews"]
    else:
        assert "overviews" not in events
