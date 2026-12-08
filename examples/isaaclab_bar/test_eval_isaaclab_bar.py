# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Contract checks for Bar observations and the remote evaluation loop."""

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from websockets.sync.server import serve

import convert_isaaclab_data_to_lerobot as converter
import eval_isaaclab_bar as evaluation


class BarEvaluationTest(unittest.TestCase):
    def test_recorded_state_matches_evaluation_request(self):
        with tempfile.TemporaryDirectory() as tmp, h5py.File(Path(tmp) / "demo.hdf5", "w") as h5:
            obs = h5.create_group("obs")
            policy_obs = {}
            for index, (field, width) in enumerate(converter.STATE_FIELDS):
                key = converter.observation_key(field)
                values = np.arange(width, dtype=np.float32)[None, :] + index * 10
                if key.startswith("joint_pos"):
                    values = np.pad(values, ((0, 0), (0, 2)))
                obs.create_dataset(key, data=values)
                policy_obs[key] = torch.from_numpy(values)
            for camera in converter.CAMERAS:
                policy_obs[camera] = torch.full((1, 4, 6, 3), 42, dtype=torch.uint8)
            request = evaluation.make_observation(policy_obs, "insert")
            np.testing.assert_array_equal(request["state"], converter.read_state(obs, 1)[0])
            np.testing.assert_array_equal(request["zed_left"], policy_obs["zed_left"][0].numpy())
            self.assertEqual(request["prompt"], "insert")

    def test_websocket_actions_replan_and_success(self):
        requests = []
        policy_obs = {}
        for field, width in converter.STATE_FIELDS:
            policy_obs[converter.observation_key(field)] = torch.zeros((1, width))
        for camera in converter.CAMERAS:
            policy_obs[camera] = torch.zeros((1, 4, 6, 3), dtype=torch.uint8)
        actions = np.zeros((2, 16), dtype=np.float32)
        actions[:, (3, 11)] = 1.0
        actions[:, (7, 15)] = 1.0
        actions[:, 0] = [0.1, 0.2]

        def handle(ws):
            ws.send(msgpack_numpy.packb({"interface": evaluation.INTERFACE}))
            for _ in range(2):
                requests.append(msgpack_numpy.unpackb(ws.recv()))
                ws.send(msgpack_numpy.packb({"actions": actions}))

        class Env:
            device = "cpu"

            def __init__(self):
                self.steps = []

            def reset(self):
                return {"policy": policy_obs}, {}

            def step(self, action):
                self.steps.append(action.numpy()[0])
                return {"policy": policy_obs}, None, torch.tensor([False]), torch.tensor([False]), {}

        server = serve(handle, "127.0.0.1", 0, compression=None, max_size=None)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = WebsocketClientPolicy("127.0.0.1", server.socket.getsockname()[1])
            self.assertEqual(client.get_server_metadata()["interface"], evaluation.INTERFACE)
            env = Env()
            success = SimpleNamespace(func=lambda env: torch.tensor([len(env.steps) == 3]), params={})
            result = evaluation.rollout(
                env, client, success, horizon=5, replan_steps=2, prompt="insert",
                attention_run_id="evaluation_test", rollout_index=2,
            )
            self.assertEqual((result["success"], result["steps"], result["inferences"]), (True, 3, 2))
            np.testing.assert_array_equal(np.stack(env.steps), actions[[0, 1, 0]])
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0]["state"].shape, (32,))
            assert requests[0]["_attention_context"] == {
                "run_id": "evaluation_test", "rollout": 3, "prediction": 1, "simulation_step": 0,
            }
            assert requests[1]["_attention_context"] == {
                "run_id": "evaluation_test", "rollout": 3, "prediction": 2, "simulation_step": 2,
            }
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_rejects_invalid_policy_action(self):
        with self.assertRaisesRegex(ValueError, "unit pose quaternions"):
            evaluation._check_action_chunk({"actions": np.zeros((2, 16), dtype=np.float32)}, 1)


if __name__ == "__main__":
    unittest.main()
