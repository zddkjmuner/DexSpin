import unittest

import torch

from dexspin.rl.core.network_layers import RunningNorm
from dexspin.rl.core.policy_models import Actor, restore_actor


class PolicyLoadingTest(unittest.TestCase):
    def test_version_three_preserves_actions_for_both_normalizers(self):
        for width, legacy in [(207, True), (155, True), (207, False)]:
            with self.subTest(width=width, legacy=legacy):
                original = Actor(width).eval()
                if legacy:
                    original.norm = RunningNorm(width)
                observations = torch.linspace(-1, 1, 4 * width).reshape(4, width)
                original.norm.update(observations)
                checkpoint = {"format_version": 3, "modules": {"actor": original.state_dict()}}
                restored = restore_actor(checkpoint, "cpu")
                torch.testing.assert_close(restored(observations), original(observations), atol=0, rtol=0)

    def test_incomplete_policy_is_rejected(self):
        state = Actor().state_dict()
        del state["net.0.bias"]
        with self.assertRaisesRegex(RuntimeError, "net.0.bias"):
            restore_actor({"format_version": 3, "modules": {"actor": state}}, "cpu")
