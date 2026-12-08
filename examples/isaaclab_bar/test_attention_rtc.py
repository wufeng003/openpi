"""Check that RTC records the same final forward pass used for its actions."""

from concurrent.futures import Future
from types import SimpleNamespace

import eval_isaaclab_bar as bar_eval
import eval_isaaclab_bar_rtc as rtc
from eval_isaaclab_bar_rtc import _sample_rtc
from eval_isaaclab_bar_rtc import _sample_rtc_with_attention
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from openpi.models import model as model_lib


def test_old_attention_server_is_rejected_before_evaluation():
    bar_eval._check_attention_server({"bar_attention_recording": False})  # noqa: SLF001
    bar_eval._check_attention_server({"bar_attention_recording": True, "bar_attention_layout_version": 2})  # noqa: SLF001
    with pytest.raises(ValueError, match="restart"):
        bar_eval._check_attention_server({"bar_attention_recording": True})  # noqa: SLF001


def test_rtc_records_tenth_step_without_changing_the_guided_update(monkeypatch):
    class FakeModel:
        action_horizon = 5

        def __init__(self):
            self.PaliGemma = SimpleNamespace(llm=self.llm)

        def embed_prefix(self, obs):
            return jnp.zeros((1, 3, 2)), jnp.ones((1, 3), bool), jnp.zeros(3, bool)

        def embed_suffix(self, obs, noisy, time):
            return noisy, jnp.ones((1, 5), bool), jnp.zeros(5, bool), time[:, None]

        def llm(self, tokens, *, method=None, adarms_cond=None, **kwargs):
            prefix, suffix = tokens
            if suffix is None:
                return [prefix, None], None
            time = adarms_cond[1]
            velocity = 0.25 * suffix + time[:, None, :]
            result = ([None, velocity], None)
            if method == "with_attention":
                # Encode the denoising time in the diagnostic output.
                return (*result, jnp.broadcast_to(time[:, None, :], (1, 5, 8)))
            return result

        def action_out_proj(self, output):
            return output

    monkeypatch.setattr(model_lib, "preprocess_observation", lambda _rng, obs, train: obs)
    model = FakeModel()
    key = jax.random.key(7)
    prefix = jnp.ones((1, 5, 2))
    weights = jnp.array([[[1.0], [0.8], [0.5], [0.2], [0.0]]])
    plain = _sample_rtc(model, key, object(), prefix, weights, 5.0)
    actions, attention = _sample_rtc_with_attention(model, key, object(), prefix, weights, 5.0)

    np.testing.assert_allclose(actions, plain, atol=1e-6)
    np.testing.assert_allclose(attention, 0.1, atol=1e-6)


def test_rtc_requests_identify_each_rollout_and_prediction(monkeypatch, tmp_path):
    requests = []

    def request_plan(_connection, request, origin, horizon, action_dim):
        requests.append(request)
        return rtc.ActionPlan(origin, np.zeros((horizon, 16)), np.zeros((horizon, action_dim)))

    monkeypatch.setattr(rtc, "_request_plan", request_plan)
    monkeypatch.setattr(bar_eval, "make_observation", lambda _obs, _prompt: {"state": np.zeros(32)})

    class ImmediateExecutor:
        def submit(self, fn, *args):
            result = Future()
            result.set_result(fn(*args))
            return result

    class Env:
        step_dt = 0.0
        device = "cpu"

        def reset(self):
            return {"policy": {}}, {}

        def step(self, _command):
            return {"policy": {}}, None, torch.tensor([False]), torch.tensor([False]), {}

    args = SimpleNamespace(
        seed=5, prompt="insert", replan_steps=1, rtc_delay_steps=1, horizon=4, save_video=False, output_dir=tmp_path
    )
    app = SimpleNamespace(is_running=lambda: True)
    success = SimpleNamespace(func=lambda _env: torch.tensor([False]), params={})
    metadata = {"action_horizon": 5, "model_action_dim": 2}
    for index in (2, 3):
        rtc._rollout(  # noqa: SLF001
            Env(), app, None, ImmediateExecutor(), success, args, metadata, index, attention_run_id="evaluation_test"
        )

    assert [request["_attention_context"] for request in requests] == [
        {"run_id": "evaluation_test", "rollout": 3, "prediction": 1, "simulation_step": 0},
        {"run_id": "evaluation_test", "rollout": 3, "prediction": 2, "simulation_step": 1},
        {"run_id": "evaluation_test", "rollout": 4, "prediction": 1, "simulation_step": 0},
        {"run_id": "evaluation_test", "rollout": 4, "prediction": 2, "simulation_step": 1},
    ]
