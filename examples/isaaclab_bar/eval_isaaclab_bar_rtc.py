"""Serve and evaluate a Bar checkpoint with inference-time Real-Time Chunking.

Implements the inference-time guidance from https://arxiv.org/abs/2506.07339.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

LOGGER = logging.getLogger(__name__)
INTERFACE = "isaaclab_bar_v1"
RTC_VERSION = 1
DEFAULT_ATTENTION_FALLBACK = Path(__file__).resolve().parents[2] / "eval_results" / "attention_untracked"


def _prefix_weights(horizon: int, delay: int, available: int) -> np.ndarray:
    """Apply the RTC exponential schedule to the time-aligned old chunk."""
    steps = np.arange(horizon, dtype=np.float32)
    taper = np.clip((available - steps) / (available - delay + 1), 0, 1)
    return np.where(steps < available, taper * np.expm1(taper) / np.expm1(1.0), 0).astype(np.float32)


def _guided_velocity(velocity, x, noise_time, prefix, weights, cap, *, capture_attention=False):
    """Guide the denoised endpoint toward prior actions using a VJP."""
    import jax
    import jax.numpy as jnp

    # OpenPI integrates from noise time 1 to clean time 0, opposite to the RTC paper.
    def denoise(value):
        result = velocity(value)
        if capture_attention:
            v, attention = result
            v = v.astype(jnp.float32)
            return value - noise_time * v, (v, attention)
        v = result.astype(jnp.float32)
        return value - noise_time * v, v

    endpoint, pullback, auxiliary = jax.vjp(jax.checkpoint(denoise), x, has_aux=True)
    if capture_attention:
        v, attention = auxiliary
    else:
        v = auxiliary
    error = (prefix - endpoint) * weights
    (correction,) = pullback(error)
    signal_time = 1 - noise_time
    gain = (noise_time**2 + signal_time**2) / jnp.maximum(noise_time * signal_time, 1e-6)
    guided = v - jnp.minimum(gain, cap) * correction
    return (guided, attention) if capture_attention else guided


def _sample_rtc(model, rng, observation, prefix, weights, cap):
    """Run Pi0.5's flow matching sampler with inference-time prefix guidance."""
    return _sample_rtc_impl(model, rng, observation, prefix, weights, cap, capture_attention=False)


def _sample_rtc_with_attention(model, rng, observation, prefix, weights, cap):
    return _sample_rtc_impl(model, rng, observation, prefix, weights, cap, capture_attention=True)


def _sample_rtc_impl(model, rng, observation, prefix, weights, cap, *, capture_attention):
    import jax
    import jax.numpy as jnp

    from openpi.models import model as model_lib
    from openpi.models.pi0 import make_attn_mask

    observation = model_lib.preprocess_observation(None, observation, train=False)
    tokens, valid, autoregressive = model.embed_prefix(observation)
    positions = jnp.cumsum(valid, axis=1) - 1
    _, cache = model.PaliGemma.llm([tokens, None], mask=make_attn_mask(valid, autoregressive), positions=positions)

    def step(index, noisy, *, capture=False):
        noise_time = 1.0 - index / 10.0

        def predict_velocity(value):
            suffix, mask, ar_mask, condition = model.embed_suffix(
                observation, value, jnp.broadcast_to(noise_time, (value.shape[0],))
            )
            prefix_mask = jnp.broadcast_to(valid[:, None, :], (value.shape[0], suffix.shape[1], tokens.shape[1]))
            attention = jnp.concatenate((prefix_mask, make_attn_mask(mask, ar_mask)), axis=-1)
            suffix_positions = jnp.sum(valid, axis=-1, keepdims=True) + jnp.cumsum(mask, axis=-1) - 1
            result = model.PaliGemma.llm(
                [None, suffix],
                mask=attention,
                positions=suffix_positions,
                kv_cache=cache,
                adarms_cond=[None, condition],
                method="with_attention" if capture else None,
            )
            (_, output), _ = result[:2]
            velocity = model.action_out_proj(output[:, -model.action_horizon :])
            return (velocity, result[2]) if capture else velocity

        result = _guided_velocity(predict_velocity, noisy, noise_time, prefix, weights, cap, capture_attention=capture)
        if capture:
            v, attention = result
            return noisy - 0.1 * v, attention
        return noisy - 0.1 * result

    noise = jax.random.normal(rng, prefix.shape, dtype=jnp.float32)
    if capture_attention:
        # Keep the same ten-iteration loop as the RTC sampler, recording only
        # the final iteration rather than changing the preceding trajectory.
        initial_attention = jnp.zeros((noise.shape[0], noise.shape[1], tokens.shape[1] + noise.shape[1]))

        def recorded_step(index, carry):
            noisy, previous_attention = carry
            return jax.lax.cond(
                index == 9,
                lambda value: step(index, value, capture=True),
                lambda value: (step(index, value), previous_attention),
                noisy,
            )

        return jax.lax.fori_loop(0, 10, recorded_step, (noise, initial_attention))
    return jax.lax.fori_loop(0, 10, step, noise)


class RTCPolicy:
    """Expose normalized actions to the client for the next guidance request."""

    def __init__(self, policy, horizon: int, action_dim: int, guidance: float) -> None:
        from types import MethodType

        from openpi.shared.nnx_utils import module_jit

        self.policy = policy
        self.horizon = horizon
        self.action_dim = action_dim
        self.guidance = np.float32(guidance)
        # The shared loader owns the model and transforms. RTC needs the actions before unnormalization.
        self.sample_rtc = module_jit(MethodType(_sample_rtc, policy._model))  # noqa: SLF001
        if policy._attention_recorder is not None:  # noqa: SLF001
            self.sample_rtc_with_attention = module_jit(MethodType(_sample_rtc_with_attention, policy._model))  # noqa: SLF001
        self.metadata = dict(
            policy.metadata, rtc_version=RTC_VERSION, action_horizon=horizon, model_action_dim=action_dim
        )

    def infer(self, request: dict) -> dict:
        import jax
        import jax.numpy as jnp

        from openpi.models.model import Observation

        context = request.get("_attention_context")
        capture_attention = self.policy._should_capture_attention(context)  # noqa: SLF001
        rng = jax.random.key(request["sample_seed"])
        inputs = self.policy._input_transform(dict(request["observation"]))  # noqa: SLF001
        obs = Observation.from_dict(jax.tree.map(lambda item: jnp.asarray(item)[None, ...], inputs))
        old_actions = request.get("rtc_prefix")
        if old_actions is None:
            if capture_attention:
                normalized, attention = self.policy._sample_actions_with_attention(rng, obs)  # noqa: SLF001
            else:
                normalized = self.policy._sample_actions(rng, obs)  # noqa: SLF001
        else:
            old_actions = np.asarray(old_actions, dtype=np.float32)
            delay = request["rtc_delay"]
            if (
                old_actions.ndim != 2
                or old_actions.shape[1] != self.action_dim
                or not isinstance(delay, int)
                or not 1 <= delay <= len(old_actions) <= self.horizon
                or not np.isfinite(old_actions).all()
            ):
                raise ValueError("Expected a finite normalized RTC prefix covering the requested delay.")
            target = np.zeros((1, self.horizon, self.action_dim), dtype=np.float32)
            target[0, : len(old_actions)] = old_actions
            weights = _prefix_weights(self.horizon, delay, len(old_actions))[None, :, None]
            if capture_attention:
                normalized, attention = self.sample_rtc_with_attention(
                    rng, obs, jnp.asarray(target), jnp.asarray(weights), self.guidance
                )
            else:
                normalized = self.sample_rtc(rng, obs, jnp.asarray(target), jnp.asarray(weights), self.guidance)
        attention_files = None
        if capture_attention:
            return_files = isinstance(context, dict) and context.get("return_files") is True
            attention_files = self.policy._attention_recorder.save(  # noqa: SLF001
                obs, attention, context=context, return_files=return_files
            )
        actions = np.asarray(normalized[0])
        response = self.policy._output_transform(  # noqa: SLF001
            {"state": np.asarray(inputs["state"]), "actions": actions}
        )
        if attention_files is not None:
            response["_attention_files"] = attention_files
        return dict(response, rtc_model_actions=actions)


def _serve(argv: list[str]) -> None:
    from openpi.training import config as config_lib

    parser = argparse.ArgumentParser(description="Serve a JAX Pi0.5 Bar checkpoint with RTC.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--config",
        choices=config_lib.ISAACLAB_BAR_CONFIG_NAMES,
        default=config_lib.ISAACLAB_BAR_CONFIG_NAMES[0],
        help="Training config used by the checkpoint.",
    )
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-guidance", type=float, default=5.0)
    attention_options = parser.add_mutually_exclusive_group()
    attention_options.add_argument(
        "--attention-dir", type=Path, help="Fallback directory for clients that do not receive attention files"
    )
    attention_options.add_argument("--no-attention", action="store_true", help="Disable attention recording")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not math.isfinite(args.max_guidance) or args.max_guidance <= 0:
        parser.error("Expected a valid port and a positive finite --max-guidance.")
    if not (args.checkpoint / "params").is_dir() or (args.checkpoint / "model.safetensors").exists():
        parser.error("--checkpoint must point to the JAX Bar checkpoint directory containing params/.")

    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    config = config_lib.get_config(args.config)
    policy = create_trained_policy(config, args.checkpoint)
    if not args.no_attention:
        fallback = args.attention_dir or DEFAULT_ATTENTION_FALLBACK
        policy.enable_bar_attention(str(fallback))
        LOGGER.info("Attention capture is available; request it in the evaluation client")
        LOGGER.info("Fallback for clients without evaluation output: %s", fallback)
    rtc = RTCPolicy(policy, config.model.action_horizon, config.model.action_dim, args.max_guidance)
    WebsocketPolicyServer(rtc, host="127.0.0.1", port=args.port, metadata=rtc.metadata).serve_forever()


@dataclass(frozen=True)
class ActionPlan:
    start: int
    commands: np.ndarray
    normalized: np.ndarray

    @property
    def end(self) -> int:
        return self.start + len(self.commands)


@dataclass(frozen=True)
class PendingPlan:
    future: Future[ActionPlan]
    switch_at: int


def _request_plan(
    connection, request: dict, origin: int, horizon: int, action_dim: int, attention_output_dir: Path | None = None
) -> ActionPlan:
    from eval_isaaclab_bar import _check_action_chunk
    from eval_isaaclab_bar import _save_attention_files
    from openpi_client import msgpack_numpy

    connection.send(msgpack_numpy.packb(request))
    output = connection.recv(timeout=300)
    if isinstance(output, str):
        raise RuntimeError(output)
    result = msgpack_numpy.unpackb(output)
    actions = _check_action_chunk(result, horizon)
    normalized = np.asarray(result["rtc_model_actions"], dtype=np.float32)
    if len(actions) != horizon or normalized.shape != (horizon, action_dim) or not np.isfinite(normalized).all():
        raise ValueError("RTC server returned an invalid action chunk.")
    if attention_output_dir is not None:
        _save_attention_files(attention_output_dir, request["_attention_context"], result.get("_attention_files"))
    return ActionPlan(origin, actions, normalized)


def _rollout(
    env, app, connection, executor, success_term, args, metadata, index: int, *, attention_run_id: str
) -> dict:
    from eval_isaaclab_bar import make_observation
    import imageio.v2 as imageio
    import torch

    obs, _ = env.reset()
    horizon, action_dim = metadata["action_horizon"], metadata["model_action_dim"]
    dt = float(env.step_dt)
    seeds = np.random.default_rng(np.random.SeedSequence([args.seed, index]))
    prediction_number = 0
    attention_enabled = args.save_attention

    def submit(step: int, prefix: np.ndarray | None = None, delay: int = 0) -> Future[ActionPlan]:
        nonlocal prediction_number
        prediction_number += 1
        snapshot = make_observation(obs["policy"], args.prompt)
        request = {
            "observation": {
                key: value.copy() if isinstance(value, np.ndarray) else value for key, value in snapshot.items()
            },
            "sample_seed": int(seeds.integers(0, 2**32, dtype=np.uint32)),
            "_attention_context": {
                "run_id": attention_run_id,
                "rollout": index + 1,
                "prediction": prediction_number,
                "simulation_step": step,
                "capture_attention": attention_enabled,
            },
        }
        if prefix is not None:
            request.update(rtc_prefix=prefix, rtc_delay=delay)
        if attention_enabled:
            request["_attention_context"]["return_files"] = True
            return executor.submit(_request_plan, connection, request, step, horizon, action_dim, args.output_dir)
        return executor.submit(_request_plan, connection, request, step, horizon, action_dim)

    started = time.monotonic()
    plan = submit(0).result()
    pending = None
    next_request_at = args.replan_steps
    next_tick = time.monotonic()
    steps = 0
    inferences = 1
    waits = 0
    wait_seconds = 0.0
    handoffs = []
    reason = "horizon"
    writer = imageio.get_writer(args.output_dir / f"rollout_{index:03d}.mp4", fps=1 / dt) if args.save_video else None
    try:
        while steps < args.horizon and app.is_running():
            time.sleep(max(0.0, next_tick - time.monotonic()))
            exhausted = steps >= plan.end
            if pending is not None and (exhausted or (steps >= pending.switch_at and pending.future.done())):
                if exhausted and not pending.future.done():
                    wait_start = time.monotonic()
                    plan = pending.future.result()
                    waits += 1
                    wait_seconds += time.monotonic() - wait_start
                else:
                    plan = pending.future.result()
                handoffs.append({"step": steps, "delay_steps": steps - plan.start})
                pending = None
                next_request_at = steps + args.replan_steps

            if not plan.start <= steps < plan.end:
                raise RuntimeError(f"No RTC action covers simulation step {steps}.")
            offset = steps - plan.start
            # Start early enough to overlap inference with at least the configured delay.
            if (
                pending is None
                and steps >= min(next_request_at, plan.end - args.rtc_delay_steps)
                and (steps + args.rtc_delay_steps < args.horizon or plan.end < args.horizon)
            ):
                delay = min(args.rtc_delay_steps, plan.end - steps)
                pending = PendingPlan(submit(steps, plan.normalized[offset:], delay), steps + delay)
                inferences += 1

            if writer is not None:
                writer.append_data(obs["policy"]["zed_left"][0].detach().cpu().numpy())
            command = torch.as_tensor(plan.commands[offset].copy(), device=env.device).unsqueeze(0)
            next_tick = time.monotonic() + dt
            obs, _, terminated, truncated, _ = env.step(command)
            steps += 1
            if bool(terminated[0]) or bool(truncated[0]):
                reason = "terminated" if bool(terminated[0]) else "truncated"
                break
            if bool(success_term.func(env, **success_term.params)[0]):
                reason = "success"
                break
        else:
            if steps < args.horizon:
                reason = "stopped"
    finally:
        if writer is not None:
            writer.close()
    if pending is not None:
        pending.future.result()  # Drain the single in-flight request before resetting the environment.
    return {
        "rollout": index,
        "success": reason == "success",
        "reason": reason,
        "steps": steps,
        "inferences": inferences,
        "rtc_handoffs": handoffs,
        "chunk_waits": waits,
        "chunk_wait_seconds": wait_seconds,
        "elapsed_seconds": time.monotonic() - started,
    }


def _evaluate(argv: list[str]) -> None:
    from eval_isaaclab_bar import DEFAULT_PROMPT
    from eval_isaaclab_bar import _archive_rollout
    from eval_isaaclab_bar import _check_attention_server
    from eval_isaaclab_bar import _new_attention_run_id
    from eval_isaaclab_bar import _prepare_video_directories
    from eval_isaaclab_bar import _save_attention_overviews
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Evaluate the RTC policy in Isaac Lab's Bar task.")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--num-rollouts", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--replan-steps", type=int, default=5, help="Control steps after takeover before next request.")
    parser.add_argument("--rtc-delay-steps", type=int, default=5, help="Expected inference delay in control steps.")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--checkpoint-label", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--save-attention", action="store_true", help="Save attention images beside each rollout video")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        parser.error("--output-dir is required.")
    if (
        min(args.num_rollouts, args.horizon, args.replan_steps, args.rtc_delay_steps) < 1
        or not 1 <= args.port <= 65535
        or not 0 <= args.seed < 2**32
        or not args.prompt.strip()
    ):
        parser.error("Expected positive rollout and RTC settings, a valid port and seed, and a nonempty prompt.")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    from openpi_client import msgpack_numpy
    import torch
    from websockets.sync.client import connect

    attention_run_id = _new_attention_run_id()
    uri = f"ws://127.0.0.1:{args.port}"
    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        connect(uri, proxy=None, compression=None, max_size=None, open_timeout=10) as connection,
    ):
        metadata = msgpack_numpy.unpackb(connection.recv(timeout=10))
        if metadata.get("interface") != INTERFACE or metadata.get("rtc_version") != RTC_VERSION:
            raise ValueError(f"Expected the Bar RTC server at {uri}; got {metadata!r}.")
        _check_attention_server(metadata, requested=args.save_attention)
        attention_enabled = args.save_attention
        if attention_enabled:
            LOGGER.info("Attention images will be saved beside the classified rollout videos")
        if args.replan_steps + args.rtc_delay_steps > metadata["action_horizon"]:
            parser.error("--replan-steps + --rtc-delay-steps must fit within the model's action horizon.")

        args.enable_cameras = True
        app = AppLauncher(args).app
        env = None
        try:
            import gymnasium as gym
            import isaaclab_tasks  # noqa: F401
            from isaaclab_tasks.utils import parse_env_cfg

            cfg = parse_env_cfg("Bar", device=args.device, num_envs=1)
            cfg.seed = args.seed
            cfg.observations.policy.concatenate_terms = False
            cfg.terminations.time_out = None
            cfg.recorders = None
            success_term = cfg.terminations.success
            if success_term is None:
                raise ValueError("The Bar environment does not define a success condition.")
            cfg.terminations.success = None
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            env = gym.make("Bar", cfg=cfg).unwrapped
            env.seed(args.seed)
            args.output_dir.mkdir(parents=True)
            if args.save_video or attention_enabled:
                _prepare_video_directories(args.output_dir)
            run_config = dict(
                vars(args),
                output_dir=str(args.output_dir),
                server_metadata=metadata,
                control_dt=env.step_dt,
                attention_run_id=attention_run_id,
            )
            (args.output_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
            successes = 0
            with torch.inference_mode(), (args.output_dir / "trials.jsonl").open("w", encoding="utf-8") as log:
                for index in range(args.num_rollouts):
                    if not app.is_running():
                        break
                    result = _rollout(
                        env,
                        app,
                        connection,
                        executor,
                        success_term,
                        args,
                        metadata,
                        index,
                        attention_run_id=attention_run_id,
                    )
                    log.write(json.dumps(result) + "\n")
                    log.flush()
                    if result["reason"] == "stopped":
                        video = args.output_dir / f"rollout_{index:03d}.mp4"
                        _archive_rollout(
                            args.output_dir,
                            index,
                            success=None,
                            save_video=args.save_video and video.is_file(),
                            save_attention=attention_enabled,
                        )
                        break
                    successes += int(result["success"])
                    summary = {
                        "completed": index + 1,
                        "successes": successes,
                        "success_rate": successes / (index + 1),
                        "requested": args.num_rollouts,
                    }
                    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                    _archive_rollout(
                        args.output_dir,
                        index,
                        success=result["success"],
                        save_video=args.save_video,
                        save_attention=attention_enabled,
                    )
                    LOGGER.info(
                        "Rollout %d: %s; successes %d/%d, RTC handoffs %d, chunk waits %d",
                        index,
                        result["reason"],
                        successes,
                        index + 1,
                        len(result["rtc_handoffs"]),
                        result["chunk_waits"],
                    )
                else:
                    if attention_enabled:
                        _save_attention_overviews(args.output_dir)
        finally:
            if env is not None:
                env.close()
            app.close()


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "eval"))
    command = parser.parse_args(argv[:1]).command
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    (_serve if command == "serve" else _evaluate)(argv[1:])


if __name__ == "__main__":
    main()
