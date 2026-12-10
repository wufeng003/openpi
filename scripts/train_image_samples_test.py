import contextlib
import dataclasses
import functools
import sys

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


def test_image_sampling_defaults_to_disabled():
    assert config.get_config("pi05_isaaclab_bar_lora").augmentation_image_save_interval == 1000
    assert config.get_config("pi05_isaaclab_bar_lora_center_crop").augmentation_image_save_interval == 1000
    assert not config.get_config("pi05_isaaclab_bar_lora").save_augmentation_images
    assert not config.get_config("pi05_isaaclab_bar_lora_center_crop").save_augmentation_images
    assert not config.get_config("pi05_droid").save_augmentation_images
    with pytest.raises(ValueError, match="augmentation_image_save_interval"):
        config.TrainConfig(name="invalid", augmentation_image_save_interval=-1)


@pytest.mark.parametrize("script", ["train.py", "train_best_loss.py", "train_best_val_loss.py"])
def test_command_line_flag_enables_image_sampling(monkeypatch, script):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            script,
            "pi05_isaaclab_bar_lora",
            "--exp-name=sample_test",
            "--save-augmentation-images",
            "--augmentation-image-save-dir=/tmp/preview",
        ],
    )
    if script == "train_best_loss.py":
        monkeypatch.syspath_prepend(str(__import__("pathlib").Path(__file__).parent))
        import train_best_loss

        parsed = config.cli(transform=train_best_loss.best_loss_config)
    else:
        parsed = config.cli()
    assert parsed.save_augmentation_images
    assert parsed.augmentation_image_save_interval == 1000
    assert parsed.augmentation_image_save_dir == "/tmp/preview"


def test_sampler_saves_first_step_and_1000_step_boundary(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train.sharding, "set_mesh", lambda _mesh: contextlib.nullcontext())
    train_config = dataclasses.replace(
        config.get_config("pi05_isaaclab_bar_lora"),
        exp_name="sampling_test",
        batch_size=2,
        save_augmentation_images=True,
        augmentation_image_save_dir=str(tmp_path / "training_image_samples"),
    )
    image = jnp.linspace(-1, 1, 2 * 224 * 224 * 3).reshape(2, 224, 224, 3)
    images = dict.fromkeys(model.IMAGE_KEYS, image)
    observation = model.Observation(
        images=images,
        image_masks={key: jnp.ones((2,), dtype=bool) for key in images},
        state=jnp.zeros((2, 32)),
    )
    sampler = train.AugmentationImageSampler(train_config, jax.random.key(1), None, start_step=17)
    for step in (17, 18, 999, 1000, 1001):
        sampler.maybe_save(observation, step=step)
    output = tmp_path / "training_image_samples" / train_config.name / train_config.exp_name
    names = sorted(path.name for path in output.glob("*.png"))
    assert len(names) == 4
    assert sum(name.startswith("step_0000017_") for name in names) == 2
    assert sum(name.startswith("step_0001000_") for name in names) == 2


def test_disabled_sampler_does_not_capture(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    train_config = dataclasses.replace(config.get_config("pi05_isaaclab_bar_lora"), exp_name="disabled")
    sampler = train.AugmentationImageSampler(train_config, jax.random.key(1), None, start_step=0)
    sampler.maybe_save(None, step=0)
    assert not (tmp_path / "training_image_samples").exists()
