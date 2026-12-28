import unittest

import mujoco as mj
import numpy as np
import torch
from mujoco.rollout import Rollout

from dexspin.assets.download_sharpa import ROOT
from dexspin.cross_hand import PERIOD, Grasp
from dexspin.cross_hand_wm import STATE, TIPS, ResidualPolicy, controller
from dexspin.distill_turn import TurnPolicy, execute
from dexspin.feedback_turn import SETTLE, Stabilizer
from dexspin.quarter_turn import INTERVALS, FingertipPlanner
from dexspin.rl.core.dynamics_state import difference, integrate, pack
from dexspin.rl.core.policy_models import WorldModel
from dexspin.transfer import Episode, goal_quat, pen_progress


class CrossHandTest(unittest.TestCase):
    def test_pen_progress_counts_signed_turns_not_axial_roll(self):
        angle = np.linspace(0, 2 * np.pi, 101)
        zeros = np.zeros_like(angle)
        w, z = np.cos(angle / 2), np.sin(angle / 2)
        yaw = np.stack((w, zeros, zeros, z), axis=-1)
        roll = np.stack((w, z, zeros, zeros), axis=-1)
        progress, _ = pen_progress(np.stack((yaw, yaw[::-1], roll)), 0)
        np.testing.assert_allclose(progress, np.stack((angle, -angle, zeros)), atol=1e-12)

    def test_rotation_is_about_world_axis(self):
        initial = np.array([0.5, 0.5, 0.5, 0.5])
        goal = goal_quat(initial, np.array([np.pi / 2, 0, 0]))
        np.testing.assert_allclose(goal, [0, np.sqrt(0.5), 0, np.sqrt(0.5)], atol=1e-12)

    def test_stationary_pen_does_not_count_as_a_full_turn(self):
        grasp = Grasp("wuji", 1, pen=True)
        grasp.reset(0)
        episode = Episode(grasp, np.array([0, 0, 2 * np.pi]), True)
        errors, _, invalid, _ = episode.metrics(grasp.initial[None, None], 0)
        self.assertFalse(invalid[0])
        self.assertAlmostEqual(errors[0, 0], 2 * np.pi)

    def test_feedback_uses_live_orientation_and_latches_grip(self):
        grasp = Grasp("wuji", 1)
        grasp.reset(0)
        gains = np.zeros((4, TIPS))
        gains[3] = 0.25
        grips = np.zeros((6, TIPS))
        grips[4] = 0.01
        control = Stabilizer(np.zeros((SETTLE, TIPS)), gains, grips)
        command = np.zeros(TIPS)
        np.testing.assert_array_equal(control(grasp, 90, SETTLE - 1, command), command)
        first = control(grasp, 90, SETTLE, command)
        self.assertFalse(np.allclose(first, grips[4]))
        grasp.data[0].qpos[-4:] = -grasp.yaw_goal(90)
        np.testing.assert_allclose(control(grasp, 90, SETTLE + 1, command), grips[4], atol=1e-12)

    def test_zero_feedback_preserves_student_trajectory(self):
        grasp = Grasp("wuji", 1)
        policy = TurnPolicy()
        grasp.reset(0)
        _, _, original = execute(policy, grasp, -90)
        grasp.reset(0)
        control = Stabilizer(np.zeros((SETTLE, TIPS)), np.zeros((4, TIPS)))
        _, _, replay = execute(policy, grasp, -90, feedback=control)
        np.testing.assert_array_equal(replay, original)

    def test_student_executes_one_prediction_without_planning(self):
        grasp = Grasp("wuji", 1)
        grasp.reset(0)
        policy = TurnPolicy()
        calls = []
        policy.register_forward_hook(lambda module, args, result: calls.append(args[0].clone()))
        errors, _, states = execute(policy, grasp, -90)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0, -1].item(), -1)
        self.assertEqual(len(errors), INTERVALS * PERIOD)
        np.testing.assert_allclose(np.diff(np.r_[grasp.initial[0], states[:, 0]]), grasp.model.opt.timestep)
        grasp.reset(0)
        execute(policy, grasp, 90)
        torch.testing.assert_close(calls[0][:, :-1], calls[1][:, :-1])
        self.assertEqual(calls[1][0, -1].item(), 1)

    def test_planned_motion_replays_without_resets(self):
        grasp = Grasp("wuji", 4)
        grasp.reset(0)
        with Rollout(nthread=4) as pool:
            planner = FingertipPlanner(pool, controller(ResidualPolicy()), 42)
            errors, _, states, commands = planner.run(grasp, np.zeros((2, TIPS)), -90)

        # Independently replay only the issued joint targets, including solver warm starts.
        grasp.reset(0)
        live = grasp.data[0]
        goal = grasp.yaw_goal(-90)
        self.assertAlmostEqual(abs(goal @ grasp.quat), np.sqrt(0.5))
        for i, command in enumerate(commands):
            live.ctrl[:] = grasp.joint_targets(command)
            mj.mj_step(grasp.model, live, nstep=PERIOD)
            end = (i + 1) * PERIOD - 1
            np.testing.assert_allclose(live.qpos, states[end, 1:1 + grasp.model.nq])
            angle = 2 * np.arccos(np.clip(abs(live.qpos[-4:] @ goal), 0, 1))
            self.assertAlmostEqual(errors[end], angle)

    def test_fingertip_world_model_rollout(self):
        x = pack(torch.zeros(2, TIPS), torch.zeros(2, TIPS), torch.zeros(2, 3),
                 torch.eye(3).expand(2, 3, 3), torch.zeros(2, 3), torch.zeros(2, 3))
        delta = torch.randn(2, 2 * TIPS + 12) * 0.01
        target = integrate(x, delta, TIPS)
        torch.testing.assert_close(difference(x, target, TIPS), delta)
        wm = WorldModel(STATE, 0, hidden=(16,), amp=False, dof=TIPS)
        pred, _ = wm(x, torch.zeros(2, TIPS), x)
        torch.testing.assert_close(pred, x)

    def check_adapter(self, name, joints):
        grasp = Grasp(name, 1)
        grasp.reset(0)
        self.assertEqual(grasp.adapter.shape, (15, joints))
        self.assertEqual(np.linalg.matrix_rank(grasp.adapter), 15)

        # Reversing the goal must select a different synergy without moving the cube directly.
        weights = np.zeros((2, 2, 15))
        weights[1, 0, 0] = 0.02
        with Rollout(nthread=1) as pool:
            _, errors, dropped, positive = grasp.run(pool, weights, 30)
            _, _, _, negative = grasp.run(pool, weights, -30)
            _, _, _, initial = grasp.run(pool, weights, 30, adjust=controller(ResidualPolicy()))
        np.testing.assert_allclose(initial, positive, atol=1e-4, rtol=1e-4)
        self.assertFalse(dropped[0])
        self.assertGreater(errors[0, -1], 0.2)
        self.assertFalse(np.allclose(positive[0, :, 1:joints + 1], positive[1, :, 1:joints + 1]))
        np.testing.assert_allclose(negative[0], negative[1])

    def test_wuji(self):
        self.check_adapter("wuji", 20)

    @unittest.skipUnless(ROOT.is_dir(), "Download the optional Sharpa model first")
    def test_sharpa(self):
        self.check_adapter("sharpa", 22)
