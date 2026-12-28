"""Distill planned quarter turns into a single grasp-conditioned action sequence network."""

import argparse
import copy
import tempfile
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mujoco.rollout import Rollout
from torch import nn

from dexspin.cross_hand import HANDS, HOLD, PERIOD, Grasp, render_trials
from dexspin.cross_hand_wm import TIPS
from dexspin.quarter_turn import HORIZON, INTERVALS, STRIDE


TRAIN_MM = (-4, -2, 0, 2, 4)
DIRECTIONS = (90, -90)


class TurnPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(TIPS + 1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, INTERVALS * TIPS),
        )

    def forward(self, x):
        return 0.06 * self.net(x).reshape(-1, INTERVALS, TIPS)


def features(grasp, degrees):
    tips = grasp.data[0].site_xpos[grasp.tips].flatten()
    return torch.tensor(np.append(20 * (tips - tips.mean()), degrees / 90), dtype=torch.float32)


def refine(pool, grasp, degrees, demonstrations, rounds, rng):
    # Different plans for the same goal may have incompatible contact sequences.
    # Rank complete demonstrations across starts rather than averaging their actions.
    starts = []
    for offset in TRAIN_MM:
        grasp.reset(offset / 1000)
        start = copy.copy(grasp)
        start.data = [copy.copy(grasp.data[0])]
        starts.append(start)
    demos = np.stack(demonstrations)
    plan = np.zeros_like(demos[0])
    for i in range(0, INTERVALS - HORIZON + 1, STRIDE):
        final = i + HORIZON == INTERVALS
        segment = plan[i:i + HORIZON]
        candidates = np.concatenate((demos[:, i:i + HORIZON], segment[None]))
        for step in range(rounds + 1):
            losses = []
            for start in starts:
                live = start.data[0]
                initial = np.empty_like(start.initial)
                mj.mj_getState(start.model, live, initial, mj.mjtState.mjSTATE_FULLPHYSICS)
                actions = candidates + rng.normal(0, 0.00025, candidates.shape)
                targets = np.repeat(start.joint_targets(actions.clip(-0.06, 0.06)), PERIOD, axis=1)
                states, _ = pool.rollout(grasp.model, grasp.data, initial, targets, initial_warmstart=live.qacc_warmstart)
                errors, distance, dropped = start.measure(states, start.yaw_goal(degrees))
                peak = errors[:, -HOLD:].max(axis=1) if final else errors[:, -PERIOD:].mean(axis=1)
                losses.append(peak + 5 * distance.mean(axis=1) + 3 * dropped)
            scores = np.mean(losses, axis=0) + 0.5 * np.max(losses, axis=0)
            if not np.isfinite(scores).all():
                raise RuntimeError("Invalid demonstration rollout")
            elite = candidates[scores.argsort()[:6]]
            segment[:] = elite[0]
            if step == rounds:
                break
            mean = elite[0] if step == 0 else elite.mean(axis=0)
            std = 0.016 if step == 0 else np.maximum(elite.std(axis=0), 0.0015)
            candidates = rng.normal(mean, std, (32, HORIZON, TIPS)).clip(-0.06, 0.06)
            candidates[0] = elite[0]
            candidates[1] = mean
            candidates[2:10] = np.clip(elite[0] + rng.normal(0, 0.002, (8, HORIZON, TIPS)), -0.06, 0.06)
        if not final:
            plan[i + HORIZON:] = segment[-1]
            for start in starts:
                for target in start.joint_targets(segment[:STRIDE]):
                    start.data[0].ctrl[:] = target
                    mj.mj_step(start.model, start.data[0], nstep=PERIOD)
    return plan


def select_example(pool, grasp, degrees, teacher, rounds, rng):
    demonstrations = []
    inputs = []
    for offset in TRAIN_MM:
        grasp.reset(offset / 1000)
        inputs.append(features(grasp, degrees))
        with np.load(teacher / f"{grasp.hand}_{degrees}_{offset}.npz") as data:
            if not data["dropped"] and data["errors"][-HOLD:].max() < 0.2:
                demonstrations.append(data["commands"])
    if not demonstrations:
        raise ValueError(f"No successful demonstrations for {grasp.hand} {degrees}")
    plans = np.stack(demonstrations + [
        refine(pool, grasp, degrees, demonstrations, rounds, rng) for _ in range(4)
    ])
    losses = []
    for offset in range(-4, 5):
        grasp.reset(offset / 1000)
        actions = plans + rng.normal(0, 0.00015, plans.shape)
        targets = np.repeat(grasp.joint_targets(actions.clip(-0.06, 0.06)), PERIOD, axis=1)
        states, _ = pool.rollout(grasp.model, grasp.data, grasp.initial, targets,
                                 initial_warmstart=grasp.data[0].qacc_warmstart.copy())
        errors, _, dropped = grasp.measure(states, grasp.yaw_goal(degrees))
        peak = errors[:, -HOLD:].max(axis=1)
        losses.append(peak + (peak >= 0.2) + 3 * dropped)
    scores = np.mean(losses, axis=0)
    print(grasp.hand, degrees, "candidate losses", scores.round(2), flush=True)
    return torch.stack(inputs), torch.from_numpy(plans[scores.argmin()]).float()


def train(policy, teacher, rounds):
    rng = np.random.default_rng(42)
    with Rollout(nthread=8) as pool:
        samples = [
            select_example(pool, Grasp(hand, 8), degrees, teacher, rounds, rng)
            for hand in HANDS for degrees in DIRECTIONS
        ]
    x = torch.cat([obs for obs, _ in samples])
    y = torch.stack([target for _, target in samples]).repeat_interleave(len(TRAIN_MM), dim=0)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.005)
    for step in range(2000):
        if step in (1000, 1800):
            optimizer.param_groups[0]["lr"] *= 0.1
        loss = ((policy(x) - y) / 0.06).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("Action RMSE (mm)", (policy(x) - y).square().mean().sqrt().item() * 1000)


@torch.inference_mode()
def execute(policy, grasp, degrees, *, feedback=None):
    commands = policy(features(grasp, degrees)[None])[0].clamp(-0.06, 0.06).numpy()
    states = np.empty((INTERVALS * PERIOD, len(grasp.initial)))
    live = grasp.data[0]
    # Preserve the original batched projection: contact trajectories can amplify roundoff.
    for i, target in enumerate(grasp.joint_targets(commands)):
        if feedback is not None:
            command = feedback(grasp, degrees, i, commands[i])
            if not np.array_equal(command, commands[i]):
                target = grasp.joint_targets(command)
        live.ctrl[:] = target
        for state in states[i * PERIOD:(i + 1) * PERIOD]:
            mj.mj_step(grasp.model, live)
            mj.mj_getState(grasp.model, live, state, mj.mjtState.mjSTATE_FULLPHYSICS)
    if not np.isfinite(states).all() or not np.all(np.diff(states[:, 0]) > 0):
        raise RuntimeError("Invalid or interrupted MuJoCo trajectory")
    errors, _, dropped = grasp.measure(states[None], grasp.yaw_goal(degrees))
    return errors[0], dropped[0], states


def evaluate(policy, output, demo):
    trials = {}
    grasps = [Grasp(hand, 1) for hand in HANDS]
    random_mm = np.random.default_rng(2027).uniform(-4, 4, 50)
    results = []
    for grasp in grasps:
        for split, offsets in (("train", TRAIN_MM), ("heldout", random_mm)):
            for degrees in DIRECTIONS:
                successes = drops = 0
                elapsed = 0
                for offset in offsets:
                    grasp.reset(offset / 1000)
                    start = time.perf_counter()
                    errors, dropped, states = execute(policy, grasp, degrees)
                    elapsed += time.perf_counter() - start
                    peak = errors[-HOLD:].max()
                    successes += int(not dropped and peak < 0.2)
                    drops += int(dropped)
                    results.append((grasp.hand, split, degrees, offset, np.rad2deg(peak), int(dropped)))
                    if offset == 0:
                        trials[degrees, grasp.hand] = (errors, states)
                print(grasp.hand, split, degrees, f"{successes}/{len(offsets)} drops={drops}",
                      f"{elapsed * 1000 / len(offsets):.1f} ms")
    np.savetxt(output / "results.csv", results, fmt="%s", delimiter=",",
               header="hand,split,degrees,offset_mm,peak_deg,dropped", comments="")
    if demo:
        render_trials(grasps, trials, output / "comparison.gif")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", type=Path, help="Quarter-turn --sweep output directory")
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.rounds < 0:
        parser.error("--rounds must be nonnegative")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    root = Path("logs/cross_hand")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix="student-"))
    print(output, flush=True)
    policy = TurnPolicy()
    if args.teacher:
        train(policy, args.teacher, args.rounds)
        torch.save(policy.state_dict(), output / "student.pt")
    else:
        policy.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    evaluate(policy.eval(), output, args.demo)


if __name__ == "__main__":
    main()
