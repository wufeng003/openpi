"""Train Isaac Lab Bar with an episode holdout and select checkpoints by validation loss."""

import dataclasses
import fcntl
import functools
import json
import logging
import math
from pathlib import Path

import flax.nnx as nnx
from flax.training import common_utils
import jax
import jax.numpy as jnp
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
import numpy as np
import orbax.checkpoint as ocp
from plot_loss import LossHistory
import torch
import tqdm_loggable.auto as tqdm
import train as original_train
import wandb

import openpi.models.model as model_lib
import openpi.shared.array_typing as at
import openpi.shared.normalize as normalize
import openpi.training.checkpoints as checkpoints
import openpi.training.config as config_lib
import openpi.training.data_loader as data_loader_lib
import openpi.training.sharding as sharding

VALIDATION_INTERVAL = 100
CHECKPOINT_INTERVAL = 5000
VALIDATION_SAMPLES_PER_EPISODE = 10
SPLIT_FORMAT = "isaaclab_bar_validation_v1"


def write_atomically(path: Path, content: str) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(content)
    pending.replace(path)


def episode_split(path: Path, metadata: LeRobotDatasetMetadata, seed: int, *, resume: bool):
    """Return the frame indices for training and for fixed validation samples."""
    episode_ids = sorted(metadata.episodes)
    lengths = [metadata.episodes[episode]["length"] for episode in episode_ids]
    if len(episode_ids) < 2 or min(lengths) < 1:
        raise ValueError("Expected at least two nonempty LeRobot episodes.")
    train_count = 9 * len(episode_ids) // 10
    identity = {
        "format": SPLIT_FORMAT,
        "repo_id": metadata.repo_id,
        "seed": seed,
        "episode_lengths": list(map(list, zip(episode_ids, lengths, strict=True))),
    }
    if resume:
        split = json.loads(path.read_text())
        if any(split.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Saved split at {path} does not match the current dataset and seed.")
        train_ids, val_ids = split["train_episodes"], split["validation_episodes"]
        if len(train_ids) != train_count or sorted(train_ids + val_ids) != episode_ids:
            raise ValueError(f"Expected disjoint training and validation episodes covering the dataset in {path}.")
    else:
        shuffled = np.random.default_rng(seed).permutation(episode_ids).tolist()
        train_ids, val_ids = sorted(shuffled[:train_count]), sorted(shuffled[train_count:])
        split = {**identity, "train_episodes": train_ids, "validation_episodes": val_ids}
        write_atomically(path, json.dumps(split, indent=2) + "\n")

    ends = np.cumsum(lengths).tolist()
    spans = dict(zip(episode_ids, zip([0, *ends[:-1]], ends, strict=True), strict=True))
    train_indices = [index for episode in train_ids for index in range(*spans[episode])]
    val_indices = []
    for episode in val_ids:
        start, end = spans[episode]
        count = min(VALIDATION_SAMPLES_PER_EPISODE, end - start)
        val_indices.extend(np.linspace(start, end - 1, count, dtype=int).tolist())
    logging.info("Training episodes (%d): %s", len(train_ids), train_ids)
    logging.info("Validation episodes (%d): %s (%d samples)", len(val_ids), val_ids, len(val_indices))
    return train_indices, val_indices, ends[-1]


def norm_fields(sample):
    return {key: np.asarray(sample[key]) for key in ("state", "actions")}


def training_norm_stats(manager, train_dataset, data_config, num_workers):
    """Fit statistics on training samples and reuse them across restarts."""
    directory = Path(manager.directory)
    latest = manager.latest_step()
    if latest is not None:
        return checkpoints.load_norm_stats(directory / str(latest) / "assets", data_config.asset_id)

    path = directory / "norm_stats.json"
    if path.is_file():
        return normalize.load(directory)

    numeric_dataset = data_loader_lib.TransformedDataset(
        train_dataset, [*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs, norm_fields]
    )
    loader = torch.utils.data.DataLoader(
        numeric_dataset,
        batch_size=16,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers else None,
    )
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    for batch in tqdm.tqdm(loader, desc="Computing training-only norm stats"):
        for key, running in stats.items():
            running.update(np.asarray(batch[key]))
    result = {key: running.get_statistics() for key, running in stats.items()}
    write_atomically(path, normalize.serialize_json(result))
    return result


def validation_step(rng, state, batch):
    params = state.ema_params if state.ema_params is not None else state.params
    model = nnx.merge(state.model_def, params)
    model.eval()
    observation, actions = batch
    return jnp.mean(model.compute_loss(rng, observation, actions, train=False))


def evaluate(pvalidate, rng, state, batches, replicated_sharding):
    losses = []
    for frame_index, batch in batches:
        key = jax.random.fold_in(rng, frame_index)
        losses.append(float(pvalidate(key, state, jax.device_put(batch, replicated_sharding))))
    return float(np.mean(losses, dtype=np.float64))


def refresh_retention(manager: ocp.CheckpointManager) -> tuple[int | None, float]:
    """Recover the best committed checkpoint and retain it alongside two periodic saves."""
    steps = sorted(manager.all_steps())
    if not steps:
        return None, math.inf
    best_step, best_loss = None, math.inf
    for step in steps:
        metrics = manager.metrics(step)
        loss = float((metrics or {}).get("mean_validation_loss", math.nan))
        if not math.isfinite(loss):
            raise ValueError(f"Missing or invalid validation loss in checkpoint {step}.")
        if loss < best_loss:
            best_step, best_loss = step, loss

    link = Path(manager.directory) / "best"
    target = Path(str(best_step))
    if not link.is_symlink() or link.readlink() != target:
        if link.exists() and not link.is_symlink():
            raise FileExistsError(f"Expected a checkpoint symlink at {link}.")
        pending = link.with_name(".best.next")
        pending.unlink(missing_ok=True)
        pending.symlink_to(target, target_is_directory=True)
        pending.replace(link)

    periodic = [step for step in steps if step % CHECKPOINT_INTERVAL == 0]
    keep = {best_step, *periodic[-2:]}
    for step in steps:
        if step not in keep:
            manager.delete(step)
    logging.info(
        "Best checkpoint: %d (mean validation loss %.6f); retained steps: %s", best_step, best_loss, sorted(keep)
    )
    return best_step, best_loss


def save_checkpoint(manager, state, data_config, step, validation_loss):
    def save_assets(directory):
        normalize.save(directory / data_config.asset_id, data_config.norm_stats)

    with at.disable_typechecking():
        train_state, params = checkpoints._split_params(state)  # noqa: SLF001
    saved = manager.save(
        step,
        {"assets": save_assets, "train_state": train_state, "params": {"params": params}},
        metrics={"mean_validation_loss": validation_loss},
    )
    if not saved:
        raise RuntimeError(f"Orbax did not save checkpoint {step}.")
    manager.wait_until_finished()
    return refresh_retention(manager)


def train(config, manager, train_dataset, val_dataset, val_indices, data_config):
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    train_loader = data_loader_lib.DataLoaderImpl(
        data_config,
        data_loader_lib.TorchDataLoader(
            data_loader_lib.transform_dataset(train_dataset, data_config),
            local_batch_size=config.batch_size,
            sharding=data_sharding,
            shuffle=True,
            num_workers=config.num_workers,
            seed=config.seed,
        ),
    )
    val_dataset = data_loader_lib.transform_dataset(val_dataset, data_config)
    val_batches = []
    for frame_index, sample in zip(val_indices, val_dataset, strict=True):
        batch = jax.tree.map(lambda value: np.expand_dims(value, 0), sample)
        val_batches.append((frame_index, (model_lib.Observation.from_dict(batch), batch["actions"])))

    best_step, best_loss = refresh_retention(manager)
    resuming = manager.latest_step() is not None
    original_train.init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)
    rng = jax.random.key(config.seed)
    train_rng, init_rng, val_rng = jax.random.split(rng, 3)
    state, state_sharding = original_train.init_train_state(config, init_rng, mesh, resume=resuming)
    if resuming:
        state = checkpoints.restore_state(manager, state, train_loader)

    ptrain = jax.jit(
        functools.partial(original_train.train_step, config),
        in_shardings=(replicated, state_sharding, data_sharding),
        out_shardings=(state_sharding, replicated),
        donate_argnums=(1,),
    )
    pvalidate = jax.jit(
        validation_step,
        in_shardings=(replicated, state_sharding, replicated),
        out_shardings=replicated,
    )

    start = int(state.step)
    image_sampler = original_train.AugmentationImageSampler(config, train_rng, mesh, start_step=start)
    loss_history = LossHistory(Path(manager.directory), restored_step=start)
    train_iter = iter(train_loader)
    progress = tqdm.tqdm(range(start + 1, config.num_train_steps + 1), initial=start, total=config.num_train_steps)
    infos = []
    train_losses = []
    for step in progress:
        batch = next(train_iter)
        image_sampler.maybe_save(batch[0], step=step - 1)
        with sharding.set_mesh(mesh):
            state, info = ptrain(train_rng, state, batch)
        infos.append(info)
        train_losses.append(info["loss"])
        if step == start + 1 or step % config.log_interval == 0 or step == config.num_train_steps:
            summary = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            if not math.isfinite(float(summary["loss"])):
                raise ValueError(f"Step {step} has non-finite training loss {summary['loss']}.")
            progress.write(f"Step {step}: " + ", ".join(f"{key}={value:.4f}" for key, value in summary.items()))
            wandb.log(summary, step=step)
            infos.clear()

        validation_boundary = step % VALIDATION_INTERVAL == 0
        if not validation_boundary and step != config.num_train_steps:
            continue
        mean_train_loss = float(np.mean(jax.device_get(train_losses), dtype=np.float64))
        if not math.isfinite(mean_train_loss):
            raise ValueError(f"Step {step} has non-finite mean training loss {mean_train_loss}.")
        train_losses.clear()
        if not validation_boundary:
            loss_history.record(step, mean_train_loss)
            continue
        loss = evaluate(pvalidate, val_rng, state, val_batches, replicated)
        if not math.isfinite(loss):
            raise ValueError(f"Step {step} has non-finite validation loss {loss}.")
        loss_history.record(step, mean_train_loss, validation_loss=loss)
        logging.info("Step %d: mean validation loss %.6f over %d samples", step, loss, len(val_batches))
        if loss < best_loss or step % CHECKPOINT_INTERVAL == 0:
            best_step, best_loss = save_checkpoint(manager, state, data_config, step, loss)
        wandb.log({"validation_loss": loss, "best_validation_loss": best_loss, "best_step": best_step}, step=step)
    loss_history.save_plot()
    logging.info("Training ended at step %d. Best validation checkpoint: %s", int(state.step), best_step)


def main(config: config_lib.TrainConfig) -> None:
    original_train.init_logging()
    if config.name not in config_lib.ISAACLAB_BAR_CONFIG_NAMES:
        raise ValueError(f"Expected one of {config_lib.ISAACLAB_BAR_CONFIG_NAMES}, got {config.name}.")
    if jax.default_backend() != "gpu" or jax.process_count() != 1:
        raise RuntimeError("Expected one JAX training process with a GPU.")
    if config.batch_size <= 0 or config.batch_size % jax.device_count() != 0:
        raise ValueError(f"Expected a positive batch size divisible by {jax.device_count()}, got {config.batch_size}.")
    if config.num_train_steps <= 0 or config.log_interval <= 0:
        raise ValueError("Expected positive num_train_steps and log_interval.")
    if config.overwrite:
        raise ValueError("--overwrite is not supported. Choose a new --exp-name.")

    metadata = LeRobotDatasetMetadata(config.data.repo_id)
    directory = config.checkpoint_dir
    split_path = directory / "split.json"
    if config.resume:
        if not split_path.is_file():
            raise FileNotFoundError(f"Expected a saved validation split at {split_path}.")
    else:
        directory.mkdir(parents=True)

    jax.config.update("jax_compilation_cache_dir", str(Path("~/.cache/jax").expanduser()))
    with (directory / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Experiment directory is already in use: {directory}") from exc

        train_indices, val_indices, num_frames = episode_split(split_path, metadata, config.seed, resume=config.resume)
        data_config = config.data.create(directory, config.model)
        dataset = data_loader_lib.create_torch_dataset(data_config, config.model.action_horizon, config.model)
        if len(dataset) != num_frames:
            raise ValueError(f"Expected {num_frames} frames from episode metadata, got {len(dataset)}.")
        # Keep LeRobot's global frame indices so action chunks stop at their original episode boundary.
        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        val_dataset = torch.utils.data.Subset(dataset, val_indices)

        with ocp.CheckpointManager(
            directory,
            item_handlers={
                "assets": checkpoints.CallbackHandler(),
                "train_state": ocp.PyTreeCheckpointHandler(),
                "params": ocp.PyTreeCheckpointHandler(),
            },
            options=ocp.CheckpointManagerOptions(
                max_to_keep=None,
                best_fn=lambda metrics: metrics["mean_validation_loss"],
                best_mode="min",
                create=False,
                async_options=ocp.AsyncOptions(timeout_secs=7200),
            ),
        ) as manager:
            norm_stats = training_norm_stats(manager, train_dataset, data_config, config.num_workers)
            train(
                config,
                manager,
                train_dataset,
                val_dataset,
                val_indices,
                dataclasses.replace(data_config, norm_stats=norm_stats),
            )


if __name__ == "__main__":
    main(config_lib.cli())
