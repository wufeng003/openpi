import functools

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
import pytest

from openpi.models import model
from openpi.training import config
from scripts import train


def test_capture_matches_full_batch_training_augmentation():
    batch_size = 3
    image = jnp.linspace(-1, 1, batch_size * 224 * 224 * 3).reshape(batch_size, 224, 224, 3)
    images = {
        "base_0_rgb": image,
        "left_wrist_0_rgb": jnp.flip(image, axis=2),
        "right_wrist_0_rgb": jnp.zeros_like(image),
    }
    observation = model.Observation(
        images=images,
        image_masks={key: jnp.ones((batch_size,), dtype=bool) for key in images},
        state=jnp.zeros((batch_size, 32)),
    )
    rng = jax.random.key(37)
    step, sample_index = 123, 2
    extra_keys = ("left_wrist_0_rgb",)

    # This mirrors train_step's fold_in and Pi0.compute_loss's split on the full batch.
    train_rng = jax.random.fold_in(rng, step)
    preprocess_rng, _, _ = jax.random.split(train_rng, 3)
    expected = model.preprocess_observation(
        preprocess_rng, observation, train=True, extra_geometric_augmentation_keys=extra_keys
    )
    capture = jax.jit(functools.partial(train.capture_augmented_images, extra_geometric_augmentation_keys=extra_keys))
    actual = capture(rng, observation, step=step, sample_index=sample_index)

    assert set(actual) == {"zed_left", "zed_right"}
    np.testing.assert_allclose(actual["zed_left"], expected.images["base_0_rgb"][sample_index], atol=2e-6)
    np.testing.assert_allclose(actual["zed_right"], expected.images["left_wrist_0_rgb"][sample_index], atol=2e-6)


def test_save_augmented_images_writes_both_views(tmp_path):
    images = {
        "zed_left": np.array([[[-1.0, 0.0, 1.0]]], dtype=np.float32),
        "zed_right": np.array([[[1.0, -1.0, 0.0]]], dtype=np.float32),
    }
    train.save_augmented_images(images, tmp_path, step=500, sample_index=2)

    left = tmp_path / "step_0000500_sample_002_zed_left.png"
    right = tmp_path / "step_0000500_sample_002_zed_right.png"
    assert sorted(tmp_path.glob("*.png")) == [left, right]
    np.testing.assert_array_equal(np.asarray(Image.open(left)), [[[0, 128, 255]]])
    np.testing.assert_array_equal(np.asarray(Image.open(right)), [[[255, 0, 128]]])


def test_image_sampling_defaults_to_isaaclab_only():
    assert config.get_config("pi05_isaaclab_bar_lora").augmentation_image_save_interval == 1000
    assert config.get_config("pi05_isaaclab_bar_lora_center_crop").augmentation_image_save_interval == 1000
    assert config.get_config("pi05_droid").augmentation_image_save_interval == 0
    with pytest.raises(ValueError, match="augmentation_image_save_interval"):
        config.TrainConfig(name="invalid", augmentation_image_save_interval=-1)
