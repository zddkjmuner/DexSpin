"""Quarter-turn experiment: refine a shared fingertip policy with MuJoCo lookahead."""

import argparse
import copy
import tempfile
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mujoco.rollout import Rollout

from dexspin.cross_hand import HANDS, HOLD, PERIOD, Grasp, render_trials
from dexspin.cross_hand_wm import ResidualPolicy, controller

HORIZON = 4
STRIDE = 2
INTERVALS = 14


class FingertipPlanner:
    """Plan Cartesian targets only. Each rollout starts from the current physical state."""

    def __init__(self, pool, prior, seed):
        self.pool = pool
        self.prior = prior
        self.rng = np.random.default_rng(seed)

    def cost(self, grasp, state, warmstart, goal, candidates, final):
        targets = np.repeat(grasp.joint_targets(candidates), PERIOD, axis=1)
        trajectory, _ = self.pool.rollout(
            grasp.model, grasp.data, state, targets, initial_warmstart=warmstart
        )
        errors, distance, dropped = grasp.measure(trajectory, goal)
        if final:
            objective = errors[:, -HOLD:].max(axis=1)
        else:
            objective = errors[:, -PERIOD:].mean(axis=1) + 0.2 * errors.mean(axis=1)
        return objective + 3 * distance.mean(axis=1) + 10 * dropped

    def search(self, grasp, state, warmstart, goal, prior, previous, final):
        best = np.tile(prior, (HORIZON, 1))
        if previous is not None:
            best[:-STRIDE] = previous[STRIDE:]
            best[-STRIDE:] = previous[-1]
        mean = best
        std = np.full_like(mean, 0.010 if final else 0.018)
        for _ in range(4):
            samples = self.rng.normal(mean, std, (64, *mean.shape)).clip(-0.06, 0.06)
            samples[0] = best
            samples[1] = prior
            samples[2] = mean
            if previous is not None:
                samples[3] = previous[STRIDE - 1]
            scores = self.cost(grasp, state, warmstart, goal, samples, final)
            if not np.isfinite(scores).all():
                raise RuntimeError("Non-finite lookahead score")
            elite = samples[scores.argsort()[:8]]
            best = elite[0]
            mean = elite.mean(axis=0)
            std = np.maximum(elite.std(axis=0), 0.003)
        return best

    def run(self, grasp, weights, degrees, *, plan_enabled=True):
        # Never use the prediction workers' states for execution, even for the winning sample.
        live = copy.copy(grasp.data[0])
        goal = grasp.yaw_goal(degrees)
        states = np.empty((INTERVALS * PERIOD, len(grasp.initial)))
        commands = np.empty((INTERVALS, 15))
        progress = np.zeros((1, 1))
        plan = None
        for i in range(INTERVALS):
            current = grasp.initial if i == 0 else states[i * PERIOD - 1]
            progress, prior = grasp.advance_policy(current[None], progress, weights[None], degrees, goal, self.prior)
            if not plan_enabled:
                commands[i] = prior[0]
            elif i % STRIDE == 0 and i <= INTERVALS - HORIZON:
                final = i == INTERVALS - HORIZON
                plan = self.search(grasp, current, live.qacc_warmstart, goal, prior, plan, final)
                commands[i:i + HORIZON] = plan
            live.ctrl[:] = grasp.joint_targets(commands[i])
            for state in states[i * PERIOD:(i + 1) * PERIOD]:
                mj.mj_step(grasp.model, live)
                mj.mj_getState(grasp.model, live, state, mj.mjtState.mjSTATE_FULLPHYSICS)
        errors, _, drops = grasp.measure(states[None], goal)
        if not np.isfinite(states).all() or not np.all(np.diff(states[:, 0]) > 0):
            raise RuntimeError("Invalid or interrupted MuJoCo trajectory")
        return errors[0], drops[0], states, commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--sweep", action="store_true", help="Also evaluate +/-2 and +/-4 mm initial offsets")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    weights = checkpoint["base"].numpy()
    actor = ResidualPolicy()
    actor.load_state_dict(checkpoint["actor"])
    prior = controller(actor.eval())
    root = Path("logs/cross_hand")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix="turn-"))
    print(output, flush=True)
    trials = {}
    grasps = [Grasp(hand, 8) for hand in HANDS]
    with Rollout(nthread=8) as pool:
        for grasp in grasps:
            hand = grasp.hand
            baseline = successes = drops = 0
            offsets = (0, -2, 2, -4, 4) if args.sweep else (0,)
            for offset in offsets:
                for degrees in (90, -90):
                    planner = FingertipPlanner(pool, prior, 42)
                    grasp.reset(offset / 1000)
                    raw, raw_drop, _, _ = planner.run(grasp, weights, degrees, plan_enabled=False)
                    baseline += int(not raw_drop and raw[-HOLD:].max() < 0.2)
                    grasp.reset(offset / 1000)
                    start = time.perf_counter()
                    errors, dropped, states, commands = planner.run(grasp, weights, degrees)
                    peak = errors[-HOLD:].max()
                    success = not dropped and peak < 0.2
                    successes += int(success)
                    drops += int(dropped)
                    print(
                        hand, degrees, f"offset_mm={offset} peak_deg={np.rad2deg(peak):.2f}",
                        f"dropped={dropped} success={success} seconds={time.perf_counter() - start:.2f}", flush=True,
                    )
                    np.savez(
                        output / f"{hand}_{degrees}_{offset}.npz", states=states, errors=errors,
                        commands=commands, baseline_errors=raw, baseline_drop=raw_drop, dropped=dropped,
                    )
                    if offset == 0:
                        trials[degrees, hand] = (errors, states)
            count = len(offsets) * 2
            print(f"{hand}: policy={baseline}/{count}, planned={successes}/{count}, drops={drops}", flush=True)
    if args.demo:
        render_trials(grasps, trials, output / "comparison.gif")


if __name__ == "__main__":
    main()
