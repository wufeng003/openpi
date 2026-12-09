import contextlib
import dataclasses
import itertools
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).parent))

import train_best_loss as training


class FakeManager:
    def __init__(self, directory: Path):
        self.directory = directory
        self.records = {}
        self.save_calls = []

    def all_steps(self):
        return list(self.records)

    def metrics(self, step):
        return self.records[step]

    def save(self, step, items, *, metrics):
        assert step not in self.records
        self.save_calls.append(step)
        self.records[step] = metrics
        return True

    def delete(self, step):
        del self.records[step]

    def wait_until_finished(self):
        pass


@pytest.mark.parametrize(
    ("flag", "save_best"), [("--save-best-checkpoint", True), ("--no-save-best-checkpoint", False)]
)
def test_cli_accepts_checkpoint_options(monkeypatch, flag, save_best):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_best_loss.py", "debug", "--save-interval=75", "--save-start-step=120", flag],
    )
    config = training.config_lib.cli(transform=training.best_loss_config)
    assert config.save_interval == 75
    assert config.save_start_step == 120
    assert config.save_best_checkpoint is save_best


def test_standard_training_cli_remains_unchanged(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "debug", "--save-interval=75"])
    config = training.config_lib.cli()
    assert config.save_interval == 75
    assert not hasattr(config, "save_best_checkpoint")


def test_resume_preserves_existing_checkpoints_when_interval_changes(tmp_path):
    manager = FakeManager(tmp_path)
    manager.records = {
        5000: {"mean_loss": 0.8, "loss_window": 100},
        7500: {"mean_loss": 0.7, "loss_window": 100},
        10000: {"mean_loss": 0.6, "loss_window": 100},
        10100: {"mean_loss": 0.5, "loss_window": 100, "best_only": True},
        10200: {"mean_loss": 0.4, "loss_window": 100, "best_only": True},
    }

    assert training.refresh_retention(manager, save_best_checkpoint=True) == 0.4
    assert sorted(manager.records) == [5000, 7500, 10000, 10200]
    assert (tmp_path / "best").readlink() == Path("10200")

    assert math.isinf(training.refresh_retention(manager, save_best_checkpoint=False))
    assert sorted(manager.records) == [5000, 7500, 10000, 10200]
    assert (tmp_path / "best").readlink() == Path("10200")


@pytest.mark.parametrize(
    ("start_step", "save_best", "expected_saves", "expected_retained"),
    [
        (0, True, [75, 100, 150, 200, 220], [75, 150, 200, 220]),
        (0, False, [75, 150, 220], [75, 150, 220]),
        (120, True, [120, 195, 200, 220], [120, 195, 200, 220]),
        (120, False, [120, 195, 220], [120, 195, 220]),
    ],
)
def test_training_saves_at_arbitrary_intervals_and_final_step(
    monkeypatch, tmp_path, start_step, save_best, expected_saves, expected_retained
):
    manager = FakeManager(tmp_path)
    config = dataclasses.replace(
        training.best_loss_config(training.config_lib.get_config("debug")),
        batch_size=1,
        num_train_steps=220,
        log_interval=1000,
        save_interval=75,
        save_start_step=start_step,
        save_best_checkpoint=save_best,
        overwrite=False,
    )
    observation = SimpleNamespace(images={"camera": np.zeros((1, 1, 1, 3))})

    class DataLoader:
        def __iter__(self):
            return itertools.repeat((observation, None))

        def data_config(self):
            return SimpleNamespace(norm_stats=None, asset_id=None)

    class Progress:
        def __init__(self, iterable, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def write(self, message):
            pass

    class LossHistory:
        points: ClassVar[list[tuple[int, float]]] = []

        def __init__(self, *args, **kwargs):
            pass

        def record(self, step, mean_loss):
            self.points.append((step, mean_loss))

        def save_plot(self):
            pass

    def train_step(config, rng, state, batch):
        step = state.step + 1
        return SimpleNamespace(step=step), {"loss": 2.0 if step <= 100 else 1.0}

    monkeypatch.setattr(training.original_train, "init_logging", lambda: None)
    monkeypatch.setattr(training.original_train, "init_wandb", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        training.original_train, "init_train_state", lambda *args, **kwargs: (SimpleNamespace(step=0), None)
    )
    monkeypatch.setattr(training.original_train, "train_step", train_step)
    monkeypatch.setattr(training, "open_manager", lambda config: (manager, False))
    monkeypatch.setattr(training, "LossHistory", LossHistory)
    monkeypatch.setattr(training.training_utils, "array_tree_to_info", lambda batch: "fake batch")
    monkeypatch.setattr(training.tqdm, "tqdm", Progress)
    monkeypatch.setattr(training.data_loader_lib, "create_data_loader", lambda *args, **kwargs: DataLoader())
    monkeypatch.setattr(training.checkpoints, "_split_params", lambda state: (state, {}))
    monkeypatch.setattr(training.sharding, "make_mesh", lambda *args: None)
    monkeypatch.setattr(training.sharding, "set_mesh", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(training.jax.sharding, "NamedSharding", lambda *args: None)
    monkeypatch.setattr(training.jax.config, "update", lambda *args: None)
    monkeypatch.setattr(training.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(training.jax, "device_count", lambda: 1)
    monkeypatch.setattr(training.jax, "process_count", lambda: 1)
    monkeypatch.setattr(training.jax.random, "key", lambda *args: None)
    monkeypatch.setattr(training.jax.random, "split", lambda *args: (None, None))
    monkeypatch.setattr(training.jax, "jit", lambda func, **kwargs: func)
    monkeypatch.setattr(training.jax, "block_until_ready", lambda state: state)
    monkeypatch.setattr(training.jax, "device_get", lambda value: value)
    monkeypatch.setattr(training.jnp, "mean", np.mean)
    monkeypatch.setattr(training.wandb, "Image", lambda image: image)
    monkeypatch.setattr(training.wandb, "log", lambda *args, **kwargs: None)

    training.main(config)

    assert manager.save_calls == expected_saves
    assert sorted(manager.records) == expected_retained
    assert LossHistory.points == [(100, 2.0), (200, 1.0), (220, 1.0)]
    assert (tmp_path / "best").is_symlink() == save_best
    if save_best:
        assert (tmp_path / "best").readlink() == Path("200")


def test_real_checkpoint_metadata_survives_resume(monkeypatch, tmp_path):
    config = dataclasses.replace(
        training.best_loss_config(training.config_lib.get_config("debug")),
        checkpoint_base_dir=str(tmp_path),
        overwrite=False,
    )
    monkeypatch.setattr(
        training.checkpoints,
        "_split_params",
        lambda state: ({"step": np.array(state)}, {"weight": np.array([state])}),
    )
    data_loader = SimpleNamespace(data_config=lambda: SimpleNamespace(norm_stats=None, asset_id=None))
    manager, resuming = training.open_manager(config)
    assert not resuming
    for step, mean_loss, window, best_only in [(100, 2.0, 100, True), (150, 0.1, 50, False), (200, 1.0, 100, True)]:
        training.save_and_retain(
            manager,
            step,
            data_loader,
            step,
            mean_loss,
            window,
            best_only=best_only,
            save_best_checkpoint=True,
        )
    manager.close()

    manager, resuming = training.open_manager(dataclasses.replace(config, resume=True))
    assert resuming
    assert training.refresh_retention(manager, save_best_checkpoint=True) == 1.0
    assert sorted(manager.all_steps()) == [150, 200]
    assert (config.checkpoint_dir / "best").readlink() == Path("200")
    manager.close()


def test_invalid_save_interval_is_rejected(tmp_path):
    config = dataclasses.replace(
        training.best_loss_config(training.config_lib.get_config("debug")),
        checkpoint_base_dir=str(tmp_path),
        save_interval=0,
    )
    with pytest.raises(ValueError, match="save_interval must be positive"):
        training.main(config)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("save_start_step", [-1, 221])
def test_invalid_save_start_step_is_rejected(tmp_path, save_start_step):
    config = dataclasses.replace(
        training.best_loss_config(training.config_lib.get_config("debug")),
        checkpoint_base_dir=str(tmp_path),
        num_train_steps=220,
        save_start_step=save_start_step,
    )
    with pytest.raises(ValueError, match="save_start_step must be between 0 and num_train_steps"):
        training.main(config)
    assert not any(tmp_path.iterdir())
