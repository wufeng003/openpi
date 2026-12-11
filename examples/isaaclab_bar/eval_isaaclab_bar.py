# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate an OpenPI Bar policy through Isaac Lab and a policy server."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import contextlib
import json
import logging
from pathlib import Path
import random
import time
from typing import TYPE_CHECKING
import uuid

import imageio.v2 as imageio
import numpy as np
import torch

if TYPE_CHECKING:
    from openpi_client.base_policy import BasePolicy

LOGGER = logging.getLogger(__name__)
DEFAULT_PROMPT = "Pick up the bar and insert it into the slot"
INTERFACE = "isaaclab_bar_v1"


def _new_attention_run_id() -> str:
    """Give each evaluation a unique, readable attention-output directory."""
    return f"evaluation_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:12]}"


def _check_attention_server(metadata: dict, *, requested: bool = False) -> None:
    if metadata.get("bar_attention_recording") and metadata.get("bar_attention_layout_version") != 4:
        raise ValueError("Attention server uses the old output layout; restart it to use --save-attention")
    if requested and not metadata.get("bar_attention_recording"):
        raise ValueError("--save-attention requires a policy server with attention capture enabled")


def _prepare_video_directories(output_dir: Path) -> None:
    """Create the result folders before recording any rollouts."""
    for name in ("成功", "失败"):
        (output_dir / name).mkdir()


def _save_attention_files(output_dir: Path, context: dict, files) -> None:
    """Save one prediction to the evaluation's temporary rollout folder."""
    names = {"left.png", "right.png", "attention.npz", "attention.json"}
    if not isinstance(files, dict) or set(files) != names or not all(isinstance(data, bytes) for data in files.values()):
        raise ValueError("The attention server did not return the four expected files")
    report = json.loads(files["attention.json"])
    expected = (context["run_id"], context["rollout"], context["prediction"], context["simulation_step"])
    actual = (
        report.get("evaluation_id"),
        report.get("rollout_one_based"),
        report.get("prediction_one_based"),
        report.get("simulation_step_zero_based"),
    )
    if actual != expected:
        raise ValueError(f"Attention files do not match the prediction: expected {expected}, got {actual}")
    video_stem = f"rollout_{context['rollout'] - 1:03d}"
    prediction_dir = (
        output_dir / ".attention_pending" / f"{video_stem}_热力图" / f"{video_stem}_prediction_{context['prediction']:04d}"
    )
    prediction_dir.mkdir(parents=True, exist_ok=False)
    for name in sorted(names):
        (prediction_dir / name).write_bytes(files[name])


def _archive_rollout(
    output_dir: Path, rollout_index: int, *, success: bool | None, save_video: bool, save_attention: bool
) -> Path | None:
    """Place one rollout's video and attention together without overwriting results."""
    if not save_video and not save_attention:
        return None
    stem = f"rollout_{rollout_index:03d}"
    parent = output_dir if success is None else output_dir / ("成功" if success else "失败")
    directory = parent / stem
    sources = []
    if save_video:
        video = output_dir / f"{stem}.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"Rollout video not found: {video}")
        sources.append(video)
    if save_attention:
        attention = output_dir / ".attention_pending" / f"{stem}_热力图"
        if not attention.is_dir():
            raise FileNotFoundError(f"Attention files not found: {attention}")
        sources.append(attention)
    directory.mkdir(exist_ok=False)
    moved = []
    try:
        for source in sources:
            destination = directory / source.name
            source.rename(destination)
            moved.append((destination, source))
    except OSError:
        for destination, source in reversed(moved):
            try:
                destination.rename(source)
            except OSError:
                LOGGER.exception("Could not restore %s to %s", destination, source)
        with contextlib.suppress(OSError):
            directory.rmdir()
        raise
    if save_attention:
        with contextlib.suppress(OSError):
            (output_dir / ".attention_pending").rmdir()
    return directory


def _save_attention_overviews(output_dir: Path) -> None:
    """Generate overviews for completed rollouts after the evaluation finishes."""
    for category in ("成功", "失败"):
        for directory in sorted((output_dir / category).glob("rollout_*")):
            if not directory.is_dir():
                continue
            stem = directory.name
            try:
                from attention_overview import save_attention_overview

                overview = save_attention_overview(directory / f"{stem}_热力图", stem)
                LOGGER.info("Saved attention overview: %s", overview)
            except Exception:
                LOGGER.exception("Could not create attention overview for %s; original files were retained", stem)


def _numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def make_observation(policy_obs: dict, prompt: str) -> dict:
    """Create the same two-image and 32-D state input used by training."""
    parts = []
    for side in ("left", "right"):
        for name, width in (
            (f"joint_pos_{side}", 7),
            (f"eef_pos_{side}_b", 3),
            (f"eef_quat_{side}_b", 4),
            (f"gripper_{side}_pos", 2),
        ):
            value = _numpy(policy_obs[name])
            if value.ndim != 2 or value.shape[0] != 1 or value.shape[1] < width:
                raise ValueError(f"Expected {name} shape (1, >= {width}), got {value.shape}")
            parts.append(value[0, :width])
    state = np.concatenate(parts).astype(np.float32)
    if not np.isfinite(state).all():
        raise ValueError("Robot state contains non-finite values")

    observation = {"state": state, "prompt": prompt}
    for camera in ("zed_left", "zed_right"):
        image = _numpy(policy_obs[camera])
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f"Expected {camera} uint8 shape (1, H, W, 3), got {image.dtype} {image.shape}")
        observation[camera] = np.ascontiguousarray(image[0])
    return observation


def _check_action_chunk(result: dict, replan_steps: int) -> np.ndarray:
    actions = np.asarray(result["actions"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 16 or actions.shape[0] < replan_steps:
        raise ValueError(f"Expected actions shape (H >= {replan_steps}, 16), got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Policy returned non-finite actions")
    for start in (3, 11):
        norms = np.linalg.norm(actions[:, start : start + 4], axis=-1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError("Policy returned non-unit pose quaternions")
    if not np.all(np.isin(actions[:, [7, 15]], [-1.0, 1.0])):
        raise ValueError("Policy returned gripper actions outside {-1, 1}")
    return actions


def rollout(
    env, client, success_term, *, horizon: int, replan_steps: int, prompt: str, video_path=None,
    attention_run_id: str | None = None, rollout_index: int | None = None, attention_output_dir: Path | None = None,
) -> dict:
    """Run one closed-loop episode with the Bar success condition."""
    if (attention_run_id is None) != (rollout_index is None):
        raise ValueError("attention_run_id and rollout_index must be provided together")
    if attention_output_dir is not None and attention_run_id is None:
        raise ValueError("Saving attention beside videos requires an evaluation and rollout number")
    obs, _ = env.reset()
    client.reset()
    actions = None
    action_index = 0
    inferences = 0
    frames = 0
    success = False
    reason = "horizon"
    started = time.monotonic()
    writer = imageio.get_writer(video_path, fps=20) if video_path is not None else None
    try:
        while frames < horizon:
            request = make_observation(obs["policy"], prompt)
            if writer is not None:
                writer.append_data(request["zed_left"])
            if actions is None or action_index >= replan_steps:
                if attention_run_id is not None:
                    request["_attention_context"] = {
                        "run_id": attention_run_id,
                        "rollout": rollout_index + 1,
                        "prediction": inferences + 1,
                        "simulation_step": frames,
                        "capture_attention": attention_output_dir is not None,
                    }
                    if attention_output_dir is not None:
                        request["_attention_context"]["return_files"] = True
                result = client.infer(request)
                actions = _check_action_chunk(result, replan_steps)
                if attention_output_dir is not None:
                    _save_attention_files(attention_output_dir, request["_attention_context"], result.get("_attention_files"))
                action_index = 0
                inferences += 1
            command = torch.as_tensor(actions[action_index].copy(), dtype=torch.float32, device=env.device).unsqueeze(0)
            obs, _, terminated, truncated, _ = env.step(command)
            action_index += 1
            frames += 1
            # Isaac Lab automatically resets terminated environments inside step().
            if bool(terminated[0]) or bool(truncated[0]):
                reason = "terminated" if bool(terminated[0]) else "truncated"
                break
            if bool(success_term.func(env, **success_term.params)[0]):
                success = True
                reason = "success"
                break
    finally:
        if writer is not None:
            writer.close()
    return {
        "success": success,
        "reason": reason,
        "steps": frames,
        "inferences": inferences,
        "elapsed_seconds": time.monotonic() - started,
    }


def main(*, temporal_ensemble: Callable[[BasePolicy], BasePolicy] | None = None) -> None:
    """Launch Isaac Lab and evaluate one policy server against the Bar task."""
    from isaaclab.app import AppLauncher

    description = "Evaluate an OpenPI Bar policy using ACT-style temporal aggregation." if temporal_ensemble else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--host", help="IP or hostname of the OpenPI policy server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-rollouts", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--replan-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--checkpoint-label", default=None, help="Checkpoint identifier to record with the results")
    parser.add_argument("--output-dir", type=Path, help="New result directory; never overwritten")
    parser.add_argument("--save-video", action="store_true", help="Save each left ZED view at 20 fps")
    parser.add_argument("--save-attention", action="store_true", help="Save attention images beside each rollout video")
    parser.add_argument("--disable-fabric", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.host or args.output_dir is None:
        parser.error("--host and --output-dir are required")
    if min(args.num_rollouts, args.horizon, args.replan_steps, args.port) <= 0 or not args.prompt.strip():
        parser.error("Rollout count, horizon, replan steps and port must be positive; prompt must not be empty")
    if temporal_ensemble is not None and args.replan_steps != 1:
        parser.error("Temporal aggregation requires --replan-steps=1")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    from openpi_client import websocket_client_policy

    server = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    metadata = server.get_server_metadata()
    if metadata.get("interface") != INTERFACE:
        raise ValueError(f"Expected server interface {INTERFACE!r}, got metadata {metadata!r}")
    _check_attention_server(metadata, requested=args.save_attention)
    attention_enabled = args.save_attention
    client = temporal_ensemble(server) if temporal_ensemble is not None else server
    attention_run_id = _new_attention_run_id()
    if attention_enabled:
        LOGGER.info("Attention images will be saved beside the classified rollout videos")

    args.enable_cameras = True
    app = AppLauncher(args).app
    env = None
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg

        env_cfg = parse_env_cfg("Bar", device=args.device, num_envs=1, use_fabric=not args.disable_fabric)
        env_cfg.observations.policy.concatenate_terms = False
        env_cfg.terminations.time_out = None
        env_cfg.recorders = None
        success_term = env_cfg.terminations.success
        if success_term is None:
            raise ValueError("The Bar environment does not define a success condition")
        env_cfg.terminations.success = None
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        env = gym.make("Bar", cfg=env_cfg).unwrapped
        env.seed(args.seed)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        if args.save_video or attention_enabled:
            _prepare_video_directories(args.output_dir)
        config = {
            "task": "Bar", "seed": args.seed, "host": args.host, "port": args.port,
            "requested_rollouts": args.num_rollouts, "horizon": args.horizon,
            "replan_steps": args.replan_steps, "prompt": args.prompt, "server_metadata": metadata,
            "checkpoint_label": args.checkpoint_label,
            "attention_run_id": attention_run_id,
            "save_video": args.save_video,
            "save_attention": args.save_attention,
            "success_condition": "Bar environment success term, one successful step",
        }
        if temporal_ensemble is not None:
            config["action_mode"] = "temporal_aggregation"
        (args.output_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        records = []
        with torch.inference_mode():
            for index in range(args.num_rollouts):
                if not app.is_running():
                    LOGGER.warning("Isaac Sim stopped before rollout %d", index)
                    break
                video = args.output_dir / f"rollout_{index:03d}.mp4" if args.save_video else None
                result = rollout(env, client, success_term, horizon=args.horizon,
                                 replan_steps=args.replan_steps, prompt=args.prompt, video_path=video,
                                 attention_run_id=attention_run_id, rollout_index=index,
                                 attention_output_dir=args.output_dir if attention_enabled else None)
                records.append({"rollout": index, **result})
                with (args.output_dir / "trials.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(records[-1], ensure_ascii=False) + "\n")
                successes = sum(record["success"] for record in records)
                summary = {"completed": len(records), "successes": successes,
                           "success_rate": successes / len(records), "requested": args.num_rollouts}
                (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                _archive_rollout(
                    args.output_dir, index, success=result["success"],
                    save_video=video is not None, save_attention=attention_enabled,
                )
                LOGGER.info("Rollout %d: %s; success rate %d/%d", index, result["reason"], successes, len(records))
            else:
                if attention_enabled:
                    _save_attention_overviews(args.output_dir)
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
