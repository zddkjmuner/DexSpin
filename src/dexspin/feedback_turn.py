"""Offline refinement and closed-loop stabilization of the distilled quarter turn."""

import argparse
import csv
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mujoco.rollout import Rollout

from dexspin.cross_hand import HANDS, HOLD, PERIOD, Grasp, render_trials
from dexspin.distill_turn import DIRECTIONS, TurnPolicy, execute, features
from dexspin.cross_hand_wm import TIPS
from dexspin.quarter_turn import INTERVALS


SETTLE = 5


@torch.inference_mode()
def refine(pool, policy, grasp, degrees, rng):
    """Search for small changes to the launch that work across many grasps."""
    best = np.zeros((SETTLE, TIPS))
    mean = best
    scale = 0.003
    for step in range(10):
        samples = rng.normal(mean, scale, (32, SETTLE, TIPS)).clip(-0.012, 0.012)
        samples[0] = best
        samples[1] = mean
        samples[2] = 0
        costs = []
        for offset in np.linspace(-0.004, 0.004, 17):
            grasp.reset(offset)
            base = policy(features(grasp, degrees)[None])[0].clamp(-0.06, 0.06).numpy()
            actions = np.clip(base[:SETTLE] + samples, -0.06, 0.06)
            targets = np.repeat(grasp.joint_targets(actions), PERIOD, axis=1)
            states, _ = pool.rollout(grasp.model, grasp.data, grasp.initial, targets,
                                     initial_warmstart=grasp.data[0].qacc_warmstart.copy())
            errors, distance, dropped = grasp.measure(states, grasp.yaw_goal(degrees))
            peak = errors[:, -PERIOD:].max(axis=1)
            costs.append(peak + 0.25 * (peak >= 0.18) + 3 * distance[:, -1] + 3 * dropped)
        scores = mean_cost(costs)
        elite = samples[scores.argsort()[:6]]
        best = elite[0]
        mean = elite.mean(axis=0)
        scale = np.maximum(elite.std(axis=0), 0.00045)
    print(grasp.hand, degrees, "launch cost", scores[2].round(3), "->", scores.min().round(3), flush=True)
    return best


def mean_cost(costs):
    scores = np.mean(costs, axis=0)
    if not np.isfinite(scores).all():
        raise RuntimeError("Invalid feedback training rollout")
    return scores


def observation(grasp, degrees):
    live = grasp.data[0]
    mj.mj_kinematics(grasp.model, live)
    tips = live.site_xpos[grasp.tips]
    inverse = live.qpos[-4:].copy()
    inverse[1:] *= -1
    delta = np.empty(4)
    mj.mju_mulQuat(delta, grasp.yaw_goal(degrees), inverse)
    rotation = np.empty(3)
    mj.mju_quat2Vel(rotation, delta, 1)
    return rotation, np.cross(rotation, tips - live.qpos[-7:-4]).ravel()


class Stabilizer:
    def __init__(self, residual, gains, holds=None):
        self.residual = residual
        self.gains = gains
        self.holds = holds

    def __call__(self, grasp, degrees, i, command):
        if i < SETTLE:
            return np.clip(command + self.residual[i], -0.06, 0.06)
        rotation, tangent = observation(grasp, degrees)
        correction = rotation @ self.gains[:3] + self.gains[3] * tangent
        if self.holds is not None:
            if i == SETTLE:
                self.grip = self.holds[sector(rotation)]
            command = self.grip
        return np.clip(command + np.clip(correction, -0.012, 0.012), -0.06, 0.06)


def sector(rotation):
    axis = np.abs(rotation).argmax()
    return 2 * axis + int(rotation[axis] < 0)


@torch.inference_mode()
def launch_states(policy, grasp, degrees, residual, offsets):
    for offset in offsets:
        grasp.reset(offset)
        live = grasp.data[0]
        base = policy(features(grasp, degrees)[None])[0].clamp(-0.06, 0.06).numpy()
        for target in grasp.joint_targets((base[:SETTLE] + residual).clip(-0.06, 0.06)):
            live.ctrl[:] = target
            mj.mj_step(grasp.model, live, nstep=PERIOD)
        initial = np.empty_like(grasp.initial)
        mj.mj_getState(grasp.model, live, initial, mj.mjtState.mjSTATE_FULLPHYSICS)
        yield (initial, live.qacc_warmstart.copy(), grasp.adapter, grasp.yaw_goal(degrees),
               base[SETTLE:], *observation(grasp, degrees))


def fit_hold(pool, policy, grasp, degrees, control):
    """Fit the sustained grip against the full hold window, not just the next step."""
    rng = np.random.default_rng(357)
    groups = [[] for _ in range(6)]
    starts = list(launch_states(policy, grasp, degrees, control.residual, rng.uniform(-0.004, 0.004, 72)))
    for initial, warm, adapter, goal, base, rotation, _ in starts:
        groups[sector(rotation)].append((initial, warm, adapter, goal))
    default = np.mean([start[4][0] for start in starts], axis=0)
    return np.stack([fit_grip(pool, grasp, group, default, rng) for group in groups])


def fit_grip(pool, grasp, starts, default, rng):
    best = default
    if not starts:
        return best
    mean = best
    scale = 0.025
    for _ in range(8):
        actions = rng.normal(mean, scale, (32, TIPS)).clip(-0.06, 0.06)
        actions[0] = best
        actions[1] = mean
        costs = []
        for initial, warm, adapter, goal in starts:
            targets = np.clip(grasp.home + actions @ adapter, *grasp.model.actuator_ctrlrange.T)
            states, _ = pool.rollout(grasp.model, grasp.data, initial, targets[:, None],
                                     nstep=PERIOD * (INTERVALS - SETTLE), initial_warmstart=warm)
            quat = states[:, -HOLD:, 1 + grasp.model.nq - 4:1 + grasp.model.nq]
            peak = (2 * np.arccos(np.clip(np.abs(quat @ goal), 0, 1))).max(axis=1)
            costs.append(peak + 0.2 * (peak >= 0.18))
        elite = actions[mean_cost(costs).argsort()[:6]]
        best = elite[0]
        mean = elite.mean(axis=0)
        scale = np.maximum(elite.std(axis=0), 0.001)
    return best


def fit_gains(pool, policy, grasp, degrees, residual, rng):
    starts = list(launch_states(policy, grasp, degrees, residual, rng.uniform(-0.004, 0.004, 32)))
    best = np.zeros((4, TIPS))
    best[3] = 0.25
    mean = best
    scale = np.array([0.025, 0.025, 0.025, 0.3])[:, None]
    for _ in range(12):
        gains = rng.normal(mean, scale, (48, 4, TIPS))
        gains[0] = best
        gains[1] = mean
        costs = []
        for initial, warm, adapter, goal, base, rotation, tangent in starts:
            correction = rotation @ gains[:, :3] + gains[:, 3] * tangent
            actions = (base[:2] + correction[:, None].clip(-0.012, 0.012)).clip(-0.06, 0.06)
            targets = np.clip(grasp.home + actions @ adapter, *grasp.model.actuator_ctrlrange.T)
            states, _ = pool.rollout(grasp.model, grasp.data, initial, np.repeat(targets, PERIOD, axis=1),
                                     initial_warmstart=warm)
            quat = states[:, -PERIOD:, 1 + grasp.model.nq - 4:1 + grasp.model.nq]
            peak = (2 * np.arccos(np.clip(np.abs(quat @ goal), 0, 1))).max(axis=1)
            costs.append(peak + 0.15 * (peak >= 0.18))
        elite = gains[mean_cost(costs).argsort()[:8]]
        best = elite[0]
        mean = elite.mean(axis=0)
        scale = elite.std(axis=0)
    return best


def validate(policy, grasp, degrees, candidates):
    scores = []
    for control in candidates:
        failed = drops = 0
        peaks = []
        for offset in np.r_[0, np.random.default_rng(101).uniform(-4, 4, 30)]:
            grasp.reset(offset / 1000)
            errors, dropped, _ = execute(policy, grasp, degrees, feedback=control)
            peak = errors[-HOLD:].max()
            peaks.append(peak)
            failed += int(dropped or peak >= 0.2)
            drops += int(dropped)
        scores.append((failed + drops, failed, np.mean(peaks)))
    selected = min(range(len(scores)), key=scores.__getitem__)
    print(grasp.hand, degrees, "validation failures", [s[1] for s in scores], "selected", selected, flush=True)
    return candidates[selected], scores[selected][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--student", type=Path)
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = TurnPolicy()
    data = torch.load(args.student or args.checkpoint, weights_only=True, map_location="cpu")
    policy.load_state_dict(data if args.student else data["student"])
    policy.eval()
    root = Path("logs/cross_hand")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix="feedback-"))
    print(output, flush=True)
    grasps = [Grasp(hand, 8) for hand in HANDS]
    if args.checkpoint:
        corrections = data["corrections"].numpy()
        gains = data["gains"].numpy()
        holds = data["holds"]
    else:
        rng = np.random.default_rng(42)
        holds = {}
        with Rollout(nthread=8) as pool:
            corrections = np.array([[refine(pool, policy, g, d, rng) for d in DIRECTIONS] for g in grasps])
            gains = np.zeros((len(grasps), len(DIRECTIONS), 4, TIPS))
            for h, grasp in enumerate(grasps):
                for d, degrees in enumerate(DIRECTIONS):
                    candidates = []
                    for residual in (np.zeros_like(corrections[h, d]), corrections[h, d]):
                        learned = fit_gains(pool, policy, grasp, degrees, residual, rng)
                        geometric = np.zeros_like(learned)
                        geometric[3] = 0.25
                        for gain in (np.zeros_like(learned), geometric, learned, learned * 0.5):
                            candidates.append(Stabilizer(residual, gain))
                    chosen, failures = validate(policy, grasp, degrees, candidates)
                    if failures > 6:
                        grips = fit_hold(pool, policy, grasp, degrees, chosen)
                        variants = [Stabilizer(chosen.residual, chosen.gains * f, grips) for f in (0, 0.5, 1, 2)]
                        chosen, _ = validate(policy, grasp, degrees, [chosen, *variants])
                        if chosen.holds is not None:
                            holds[grasp.hand, degrees] = torch.from_numpy(chosen.holds)
                    corrections[h, d] = chosen.residual
                    gains[h, d] = chosen.gains
        torch.save(dict(student=policy.state_dict(), corrections=torch.from_numpy(corrections),
                        gains=torch.from_numpy(gains), holds=holds), output / "feedback.pt")
    offsets = np.r_[0, np.random.default_rng(2029).uniform(-4, 4, 100)]
    trials = {}
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("hand", "degrees", "mode", "offset_mm", "peak_deg", "dropped"))
        for h, grasp in enumerate(grasps):
            for d, degrees in enumerate(DIRECTIONS):
                grips = holds.get((grasp.hand, degrees))
                for mode, control in (
                    ("student", None),
                    ("launch", Stabilizer(corrections[h, d], np.zeros_like(gains[h, d]))),
                    ("feedback", Stabilizer(corrections[h, d], gains[h, d], None if grips is None else grips.numpy())),
                ):
                    successes = drops = 0
                    for offset in offsets:
                        grasp.reset(offset / 1000)
                        errors, dropped, states = execute(policy, grasp, degrees, feedback=control)
                        peak = errors[-HOLD:].max()
                        writer.writerow((grasp.hand, degrees, mode, offset, np.rad2deg(peak), int(dropped)))
                        if offset == 0:
                            trials[degrees, grasp.hand] = (errors, states)
                        else:
                            successes += int(not dropped and peak < 0.2)
                            drops += int(dropped)
                    print(grasp.hand, degrees, mode, successes, drops, flush=True)
    if args.demo:
        render_trials(grasps, trials, output / "comparison.gif")


if __name__ == "__main__":
    main()
