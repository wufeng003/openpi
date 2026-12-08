import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import gemma


def test_last_layer_attention_uses_same_forward_and_mask():
    config = gemma.Config(width=16, depth=2, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=8)
    module = nnx_bridge.ToNNX(gemma.Module(configs=[config, config], embed_dtype="float32", adarms=True))
    module.lazy_init([False, True], method="init", rngs=nnx.Rngs(0))
    prefix = jnp.ones((1, 4, config.width))
    suffix = jnp.ones((1, 5, config.width))
    _, cache = module([prefix, None], positions=jnp.arange(4)[None], mask=jnp.ones((1, 4, 4), dtype=bool))
    mask = jnp.ones((1, 5, 9), dtype=bool).at[:, :, 1].set(False)
    kwargs = {
        "positions": jnp.arange(4, 9)[None],
        "mask": mask,
        "kv_cache": cache,
        "adarms_cond": [None, jnp.ones((1, config.width))],
    }
    plain, _ = module([None, suffix], **kwargs)
    captured, _, attention = module([None, suffix], method="with_attention", **kwargs)

    np.testing.assert_array_equal(plain[1], captured[1])
    assert attention.shape == (1, 5, 9)
    np.testing.assert_allclose(attention.sum(axis=-1), 1, atol=1e-6)
    np.testing.assert_array_equal(attention[..., 1], 0)

    def loss(p, s):
        outputs, _ = module(
            [p, s],
            positions=jnp.arange(9)[None],
            mask=jnp.ones((1, 9, 9), dtype=bool),
            adarms_cond=[None, jnp.ones((1, config.width))],
        )
        return jnp.sum(jnp.square(outputs[1]))

    gradients = jax.grad(loss, argnums=(0, 1))(prefix, suffix)
    assert all(np.isfinite(gradient).all() for gradient in gradients)
