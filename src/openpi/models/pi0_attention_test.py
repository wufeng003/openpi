from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as model_lib
from openpi.models.pi0 import Pi0


def test_pi05_records_the_tenth_denoising_step(monkeypatch):
    class FakeModel:
        action_horizon = 5
        action_dim = 2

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
                return (*result, jnp.broadcast_to(time[:, None, :], (1, 5, 8)))
            return result

        def action_out_proj(self, output):
            return output

    monkeypatch.setattr(model_lib, "preprocess_observation", lambda _rng, obs, train: obs)
    model = FakeModel()
    obs = SimpleNamespace(state=jnp.zeros((1, 2)))
    noise = jax.random.normal(jax.random.key(1), (1, 5, 2))
    key = jax.random.key(0)
    plain = Pi0._sample_actions(model, key, obs, num_steps=10, noise=noise, capture_attention=False)  # noqa: SLF001
    actions, attention = Pi0._sample_actions(  # noqa: SLF001
        model, key, obs, num_steps=10, noise=noise, capture_attention=True
    )
    np.testing.assert_allclose(actions, plain, atol=1e-6)
    np.testing.assert_allclose(attention, 0.1, atol=1e-6)
