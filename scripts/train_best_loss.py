"""Train with checkpoints selected by recent training loss.

This is a separate entry point from train.py. Each checkpoint stores its loss
alongside the ordinary OpenPI inference parameters and resumable train state.
"""

import dataclasses
import functools
import logging
import math
from pathlib import Path
import platform

from etils import epath
from flax.training import common_utils
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from plot_loss import LossHistory
import tqdm_loggable.auto as tqdm
import train as original_train
import tyro
import wandb

import openpi.shared.array_typing as at
import openpi.shared.normalize as normalize
import openpi.training.checkpoints as checkpoints
import openpi.training.config as config_lib
import openpi.training.data_loader as data_loader_lib
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils

DEFAULT_CHECKPOINT_INTERVAL = 5000
LOSS_WINDOW = 100
MARKER_NAME = ".best_loss_training_v1"


@dataclasses.dataclass(frozen=True)
class BestLossTrainConfig(config_lib.TrainConfig):
    # Periodic checkpoints are always retained by this entry point.
    keep_period: tyro.conf.Suppress[int | None] = None
    # First completed step to save, then save periodically from there. 0 keeps the original schedule.
    save_start_step: int = 0
    # Save a checkpoint when a complete 100-step training-loss window reaches a new low.
    save_best_checkpoint: bool = True


def best_loss_config(config: config_lib.TrainConfig) -> BestLossTrainConfig:
    values = {field.name: getattr(config, field.name) for field in dataclasses.fields(config_lib.TrainConfig)}
    # This entry point historically saved every 5000 steps regardless of the shared config.
    values["save_interval"] = DEFAULT_CHECKPOINT_INTERVAL
    return BestLossTrainConfig(**values)


def refresh_retention(manager, *, save_best_checkpoint: bool) -> float:
    """Recover the best checkpoint and discard only superseded best-only saves."""
    steps = sorted(manager.all_steps())
    if not steps or not save_best_checkpoint:
        return math.inf
    best_step = None
    best_loss = math.inf
    best_only_steps = set()
    for step in steps:
        metrics = manager.metrics(step)
        if not metrics or not math.isfinite(float(metrics.get("mean_loss", math.nan))):
            raise ValueError(f"Missing or invalid loss for checkpoint {step}.")
        loss = float(metrics["mean_loss"])
        if metrics.get("best_only", False):
            best_only_steps.add(step)
        if step % LOSS_WINDOW == 0 and metrics.get("loss_window") == LOSS_WINDOW and loss < best_loss:
            best_step, best_loss = step, loss

    if best_step is not None:
        link = Path(manager.directory) / "best"
        if not link.is_symlink() or link.readlink() != Path(str(best_step)):
            if link.exists() and not link.is_symlink():
                raise FileExistsError(f"Expected a checkpoint symlink at {link}.")
            pending = link.with_name(".best.next")
            if pending.is_symlink():
                pending.unlink()
            pending.symlink_to(str(best_step), target_is_directory=True)
            pending.replace(link)
    # Older checkpoints lack the marker, so changing the interval on resume cannot delete them.
    for step in sorted(best_only_steps - {best_step, steps[-1]}):
        manager.delete(step)
    logging.info("Best checkpoint: %s (mean loss %.6f)", best_step, best_loss)
    return best_loss


def open_manager(config):
    """Open only experiment directories created by this training script."""
    directory = config.checkpoint_dir
    marker = directory / MARKER_NAME
    if config.overwrite:
        raise ValueError("--overwrite is not supported; choose a new --exp-name instead.")
    if directory.exists():
        if not config.resume:
            raise FileExistsError(f"{directory} already exists; use a new --exp-name or --resume.")
        if not marker.is_file():
            raise ValueError(f"{directory} is not an experiment created by train_best_loss.py.")
    else:
        if config.resume:
            raise FileNotFoundError(f"Cannot resume: {directory} does not exist.")
        directory.mkdir(parents=True)
        marker.write_text("best_loss_v1\n")

    manager = ocp.CheckpointManager(
        directory,
        item_handlers={
            "assets": checkpoints.CallbackHandler(),
            "train_state": ocp.PyTreeCheckpointHandler(),
            "params": ocp.PyTreeCheckpointHandler(),
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=None,
            best_fn=lambda metrics: metrics["mean_loss"],
            best_mode="min",
            create=False,
            async_options=ocp.AsyncOptions(timeout_secs=7200),
        ),
    )
    return manager, bool(config.resume and manager.all_steps())


def save_and_retain(
    manager,
    state,
    data_loader,
    step: int,
    mean_loss: float,
    window_size: int,
    *,
    best_only: bool,
    save_best_checkpoint: bool,
):
    """Finish writing the new checkpoint before removing older checkpoints."""
    if not math.isfinite(mean_loss):
        raise ValueError(f"Step {step} has non-finite mean loss {mean_loss}; checkpoint not saved.")

    def save_assets(directory):
        data_config = data_loader.data_config()
        if data_config.norm_stats is not None and data_config.asset_id is not None:
            normalize.save(directory / data_config.asset_id, data_config.norm_stats)

    with at.disable_typechecking():
        train_state, params = checkpoints._split_params(state)  # noqa: SLF001
    saved = manager.save(
        step,
        {"assets": save_assets, "train_state": train_state, "params": {"params": params}},
        metrics={"mean_loss": mean_loss, "loss_window": window_size, "best_only": best_only},
    )
    if not saved:
        raise RuntimeError(f"Checkpoint {step} was not saved; no checkpoints were deleted.")
    manager.wait_until_finished()

    return refresh_retention(manager, save_best_checkpoint=save_best_checkpoint)


def main(config: BestLossTrainConfig):
    original_train.init_logging()
    logging.info("Running on: %s", platform.node())
    if config.save_interval <= 0:
        raise ValueError("save_interval must be positive.")
    if config.num_train_steps <= 0:
        raise ValueError("num_train_steps must be positive.")
    if not 0 <= config.save_start_step <= config.num_train_steps:
        raise ValueError("save_start_step must be between 0 and num_train_steps.")
    if jax.default_backend() != "gpu":
        raise RuntimeError("JAX did not detect a GPU; check nvidia-smi and the OpenPI JAX environment.")
    if config.batch_size % jax.device_count() != 0:
        raise ValueError("Batch size must be divisible by the number of JAX devices.")
    if jax.process_count() != 1:
        raise ValueError("train_best_loss.py currently supports one training process only.")

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))
    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    manager, resuming = open_manager(config)
    best_loss = refresh_retention(manager, save_best_checkpoint=config.save_best_checkpoint)
    original_train.init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)
    data_loader = data_loader_lib.create_data_loader(config, sharding=data_sharding, shuffle=True)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info("Initialized data loader:\n%s", training_utils.array_tree_to_info(batch))
    images = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images}, step=0)

    state, state_sharding = original_train.init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(state)
    if resuming:
        state = checkpoints.restore_state(manager, state, data_loader)
    ptrain_step = jax.jit(
        functools.partial(original_train.train_step, config),
        in_shardings=(replicated_sharding, state_sharding, data_sharding),
        out_shardings=(state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start = int(state.step)
    image_sampler = original_train.AugmentationImageSampler(config, train_rng, mesh, start_step=start)
    loss_history = LossHistory(Path(manager.directory), restored_step=start)
    pbar = tqdm.tqdm(range(start, config.num_train_steps), initial=start, total=config.num_train_steps)
    infos = []
    losses = []
    for step in pbar:
        image_sampler.maybe_save(batch[0], step=step)
        with sharding.set_mesh(mesh):
            state, info = ptrain_step(train_rng, state, batch)
        infos.append(info)
        losses.append(info["loss"])
        completed = step + 1
        if completed % config.log_interval == 0 or completed == 1:
            reduced = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            pbar.write(f"Step {completed}: " + ", ".join(f"{key}={value:.4f}" for key, value in reduced.items()))
            wandb.log(reduced, step=completed)
            infos = []
        window_boundary = completed % LOSS_WINDOW == 0
        can_save = completed >= config.save_start_step
        periodic = can_save and (completed - config.save_start_step) % config.save_interval == 0
        final = completed == config.num_train_steps
        if window_boundary or periodic or final:
            mean_loss = float(np.mean(jax.device_get(losses), dtype=np.float64))
            if not math.isfinite(mean_loss):
                raise ValueError(f"Step {completed} has non-finite mean training loss {mean_loss}.")
            if window_boundary or final:
                loss_history.record(completed, mean_loss)
                logging.info("Step %d: mean training loss %.6f over %d steps", completed, mean_loss, len(losses))
            new_best = (
                can_save
                and config.save_best_checkpoint
                and window_boundary
                and len(losses) == LOSS_WINDOW
                and mean_loss < best_loss
            )
            if periodic or final or new_best:
                best_loss = save_and_retain(
                    manager,
                    state,
                    data_loader,
                    completed,
                    mean_loss,
                    len(losses),
                    best_only=new_best and not (periodic or final),
                    save_best_checkpoint=config.save_best_checkpoint,
                )
            if window_boundary or final:
                losses.clear()
        if completed < config.num_train_steps:
            batch = next(data_iter)
    manager.wait_until_finished()
    loss_history.save_plot()


if __name__ == "__main__":
    main(config_lib.cli(transform=best_loss_config))
