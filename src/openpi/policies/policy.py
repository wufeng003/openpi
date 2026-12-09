from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._attention_recorder = None

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    def enable_bar_attention(self, directory: str) -> None:
        """Record the last-layer, tenth-step attention of each JAX Pi0.5 Bar prediction."""
        from openpi.models.pi0 import Pi0
        from openpi.policies.attention_recorder import BarAttentionRecorder

        if self._is_pytorch_model or not isinstance(self._model, Pi0) or not self._model.pi05:
            raise ValueError("Attention recording requires the JAX Pi0.5 Bar model")
        if self._metadata.get("interface") != "isaaclab_bar_v1":
            raise ValueError("Attention recording currently supports the Isaac Lab Bar interface only")
        if self._model.PaliGemma.llm.module.configs[0].depth != 18 or self._model.action_horizon < 10:
            raise ValueError("Attention recording requires 18 layers and an action horizon of at least 10")
        if self._sample_kwargs.get("num_steps", 10) != 10:
            raise ValueError("Attention recording requires exactly 10 denoising steps")
        self._sample_actions_with_attention = nnx_utils.module_jit(self._model.sample_actions_with_attention)
        self._attention_recorder = BarAttentionRecorder(directory)
        self._metadata = {**self._metadata, "bar_attention_recording": True, "bar_attention_layout_version": 4}

    def _should_capture_attention(self, context: dict | None) -> bool:
        """Honor the client's explicit choice while retaining legacy recording behavior."""
        if context is not None and not isinstance(context, dict):
            raise ValueError("Attention context must be a dictionary")
        requested = True if context is None else context.get("capture_attention", True)
        if not isinstance(requested, bool):
            raise ValueError("capture_attention must be a boolean")
        if requested and self._attention_recorder is None and context is not None and "capture_attention" in context:
            raise ValueError("Attention was requested, but the policy server has attention disabled")
        return self._attention_recorder is not None and requested

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        attention_context = obs.get("_attention_context")
        inputs = jax.tree.map(lambda x: x, {key: value for key, value in obs.items() if key != "_attention_context"})
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        capture_attention = self._should_capture_attention(attention_context)
        if capture_attention:
            sample_kwargs.pop("num_steps", None)  # The diagnostic sampler always runs exactly ten steps.
            actions, attention = self._sample_actions_with_attention(
                sample_rng_or_pytorch_device, observation, **sample_kwargs
            )
        else:
            actions = self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs)
        outputs = {
            "state": inputs["state"],
            "actions": actions,
        }
        model_time = time.monotonic() - start_time
        attention_files = None
        if capture_attention:
            return_files = isinstance(attention_context, dict) and attention_context.get("return_files") is True
            attention_files = self._attention_recorder.save(
                observation, attention, context=attention_context, return_files=return_files
            )
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        if attention_files is not None:
            outputs["_attention_files"] = attention_files
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
