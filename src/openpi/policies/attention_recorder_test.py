import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
import pytest

from openpi.models import model as model_lib
from openpi.policies import attention_recorder
from openpi.policies.policy import Policy


def _example():
    images = {
        key: np.full((1, 224, 224, 3), value, dtype=np.float32)
        for key, value in zip(model_lib.IMAGE_KEYS, (-1.0, 0.0, -1.0), strict=True)
    }
    masks = {key: np.array([value]) for key, value in zip(model_lib.IMAGE_KEYS, (True, True, False), strict=True)}
    obs = SimpleNamespace(images=images, image_masks=masks, tokenized_prompt=np.zeros((1, 20), dtype=np.int32))
    # Twelve action queries distinguish the tenth action from the fifth and last.
    weights = np.zeros((1, 12, 3 * 256 + 20 + 12), dtype=np.float32)
    for action in range(12):
        weights[0, action, 3] = (action + 1) / 20
        weights[0, action, 256 + 9] = (12 - action) / 20
        weights[0, action, 3 * 256] = 0.6
    return obs, weights


def test_records_requested_action_positions_and_full_weights(tmp_path, monkeypatch):
    obs, weights = _example()
    calls = []
    save_panels = attention_recorder._save_panels  # noqa: SLF001

    def capture(path, camera, image, maps, labels, vmax, *, prediction_number):
        calls.append((camera, maps, labels, vmax, prediction_number))
        save_panels(path, camera, image, maps, labels, vmax, prediction_number=prediction_number)

    monkeypatch.setattr(attention_recorder, "_save_panels", capture)
    recorder = attention_recorder.BarAttentionRecorder(tmp_path / "recording")
    context = {"run_id": "evaluation_first", "rollout": 2, "prediction": 1, "simulation_step": 0}
    recorder.save(obs, weights, context=context)
    recorder.save(obs, weights, context={**context, "prediction": 2, "simulation_step": 5})
    recorder.save(obs, weights, context={**context, "rollout": 3})

    left, right = calls[:2]
    assert left[0] == "zed_left"
    assert right[0] == "zed_right"
    np.testing.assert_allclose([m[0, 3] for m in left[1]], [0.05, 0.5, 0.275])
    np.testing.assert_allclose([m[0, 9] for m in right[1]], [0.6, 0.15, 0.375])
    assert left[2] == ["Original", "Action 1", "Action 10", "Mean actions 1-10"]
    assert right[2] == ["Original", "Action 1", "Action 10", "Mean actions 1-10"]
    assert left[3] == right[3]
    assert [call[4] for call in calls] == [1, 1, 2, 2, 1, 1]

    root = tmp_path / "recording" / "evaluation_first" / "rollout_0002"
    first = root / "rollout_0002_prediction_0001"
    second = root / "rollout_0002_prediction_0002"
    assert {path.name for path in first.iterdir()} == {"left.png", "right.png", "attention.npz", "attention.json"}
    assert Image.open(first / "left.png").size == (896, 284)
    assert (second / "right.png").exists()
    assert (root.parent / "rollout_0003" / "rollout_0003_prediction_0001" / "attention.json").exists()
    with np.load(first / "attention.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["weights"], weights[0])
        np.testing.assert_array_equal(saved["image_masks"], [True, True, False])
        assert saved["layer"] == 18
        assert saved["denoising_step"] == 10
    report = json.loads((first / "attention.json").read_text())
    assert report["action_count"] == 12
    assert report["layer_one_based"] == 18
    assert report["evaluation_id"] == "evaluation_first"
    assert report["rollout_one_based"] == 2
    assert report["prediction_one_based"] == 1
    assert report["simulation_step_zero_based"] == 0


def test_recorder_requires_at_least_ten_actions(tmp_path):
    obs, weights = _example()
    with pytest.raises(ValueError, match="at least 10 actions"):
        attention_recorder.BarAttentionRecorder(tmp_path).save(obs, weights[:, :9, :])


def test_reuses_root_but_never_overwrites_predictions(tmp_path):
    old_file = tmp_path / "prediction_000000_left.png"
    old_file.write_text("older output")
    recorder = attention_recorder.BarAttentionRecorder(tmp_path)
    obs, weights = _example()
    context = {"run_id": "evaluation_first", "rollout": 1, "prediction": 1}
    with pytest.raises(ValueError, match="source tokens"):
        recorder.save(obs, weights[..., :-1], context=context)
    recorder.save(obs, weights, context=context)
    first = tmp_path / "evaluation_first" / "rollout_0001" / "rollout_0001_prediction_0001" / "attention.json"
    original = first.read_bytes()
    with pytest.raises(FileExistsError):
        recorder.save(obs, weights, context=context)
    assert first.read_bytes() == original

    restarted = attention_recorder.BarAttentionRecorder(tmp_path)
    restarted.save(obs, weights, context={**context, "run_id": "evaluation_second"})
    assert (
        tmp_path / "evaluation_second" / "rollout_0001" / "rollout_0001_prediction_0001" / "attention.json"
    ).is_file()
    assert old_file.read_text() == "older output"


def test_missing_or_invalid_context_cannot_mislabel_a_rollout(tmp_path):
    recorder = attention_recorder.BarAttentionRecorder(tmp_path)
    obs, weights = _example()
    recorder.save(obs, weights)
    untracked = list(tmp_path.glob("untracked_*/rollout_unknown/rollout_unknown_prediction_0001/attention.json"))
    assert len(untracked) == 1
    assert json.loads(untracked[0].read_text())["rollout_one_based"] is None
    with pytest.raises(ValueError, match="run_id"):
        recorder.save(obs, weights, context={"run_id": "../outside", "rollout": 1, "prediction": 1})
    with pytest.raises(ValueError, match="rollout"):
        recorder.save(obs, weights, context={"run_id": "valid", "rollout": 0, "prediction": 1})


def test_policy_passes_context_to_recorder_without_feeding_it_to_model():
    seen = []
    policy = object.__new__(Policy)
    policy._is_pytorch_model = False  # noqa: SLF001
    policy._rng = jax.random.key(0)  # noqa: SLF001
    policy._sample_kwargs = {}  # noqa: SLF001
    policy._output_transform = lambda output: output  # noqa: SLF001
    policy._sample_actions_with_attention = lambda _rng, _obs: (jnp.zeros((1, 5, 2)), jnp.zeros((1, 5, 8)))  # noqa: SLF001
    policy._attention_recorder = SimpleNamespace(save=lambda _obs, _weights, *, context: seen.append(context))  # noqa: SLF001

    def transform(raw):
        assert "_attention_context" not in raw
        return {
            "state": np.zeros(2, np.float32),
            "image": {"base_0_rgb": np.zeros((8, 8, 3), np.uint8)},
            "image_mask": {"base_0_rgb": np.True_},
        }

    policy._input_transform = transform  # noqa: SLF001
    context = {"run_id": "evaluation_test", "rollout": 2, "prediction": 3, "simulation_step": 10}
    result = policy.infer({"_attention_context": context})
    assert result["actions"].shape == (5, 2)
    assert seen == [context]
