import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model
from openpi.models import pi0_config
from openpi.training import config as training_config


def test_isaaclab_stereo_augmentation_is_synchronized():
    image = jnp.linspace(-1.0, 1.0, 224 * 224 * 3).reshape(1, 224, 224, 3)
    images = dict.fromkeys(model.IMAGE_KEYS, image)
    observation = model.Observation(
        images=images,
        image_masks={key: jnp.ones((1,), dtype=jnp.bool_) for key in images},
        state=jnp.zeros((1, 32)),
    )
    key = jax.random.key(0)
    extra_keys = training_config.get_config("pi05_isaaclab_bar_lora").model.extra_geometric_augmentation_keys
    assert extra_keys == ("left_wrist_0_rgb",)
    assert (
        training_config.get_config("pi05_isaaclab_bar_lora_center_crop").model.extra_geometric_augmentation_keys
        == extra_keys
    )
    assert pi0_config.Pi0Config().extra_geometric_augmentation_keys == ()

    augmented = model.preprocess_observation(key, observation, train=True, extra_geometric_augmentation_keys=extra_keys)
    np.testing.assert_allclose(augmented.images["base_0_rgb"], augmented.images["left_wrist_0_rgb"])
    assert not np.allclose(augmented.images["base_0_rgb"], augmented.images["right_wrist_0_rgb"])

    inference = model.preprocess_observation(
        None, observation, train=False, extra_geometric_augmentation_keys=extra_keys
    )
    np.testing.assert_array_equal(inference.images["base_0_rgb"], image)
    np.testing.assert_array_equal(inference.images["left_wrist_0_rgb"], image)
