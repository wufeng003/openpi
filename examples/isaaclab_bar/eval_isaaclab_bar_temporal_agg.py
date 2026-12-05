# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate Bar with one prediction and an ACT-style action ensemble per control step."""

import logging

from eval_isaaclab_bar import _check_action_chunk
from eval_isaaclab_bar import main
import numpy as np
from openpi_client.base_policy import BasePolicy

WEIGHT_DECAY = 0.01


class TemporalEnsemblePolicy(BasePolicy):
    """Wrap a Bar policy to return one fused Isaac Lab command per inference."""

    def __init__(self, client: BasePolicy) -> None:
        self._client = client
        self._chunks: list[tuple[int, np.ndarray]] = []
        self._step = 0

    def reset(self) -> None:
        self._chunks.clear()
        self._step = 0
        self._client.reset()

    def infer(self, obs: dict) -> dict:
        result = self._client.infer(obs)
        chunk = _check_action_chunk(result, replan_steps=1)
        self._chunks = [(start, actions) for start, actions in self._chunks if self._step < start + len(actions)]
        self._chunks.append((self._step, chunk.copy()))
        candidates = np.stack([actions[self._step - start] for start, actions in self._chunks])
        # ACT assigns the largest weight to the oldest prediction for this step.
        weights = np.exp(-WEIGHT_DECAY * np.arange(len(candidates)))
        weights /= weights.sum()

        command = np.empty(16, dtype=np.float32)
        for start in (0, 8):
            command[start : start + 3] = weights @ candidates[:, start : start + 3]
            rotations = candidates[:, start + 3 : start + 7]
            # Opposite quaternion signs can encode the same rotation.
            signs = np.where(rotations @ rotations[-1] < 0, -1.0, 1.0)
            rotation = (weights * signs) @ rotations
            command[start + 3 : start + 7] = rotation / np.linalg.norm(rotation)
            gripper = candidates[:, start + 7]
            vote = weights @ gripper
            command[start + 7] = np.sign(vote) if vote else gripper[-1]

        self._step += 1
        return {**result, "actions": command[None, :]}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main(temporal_ensemble=TemporalEnsemblePolicy)
