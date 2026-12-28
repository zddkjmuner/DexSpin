"""Shared fingertip planning and policy learning for free rotations and pen spins."""

import argparse
import copy
import csv
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mujoco.rollout import Rollout
from torch import nn

from dexspin.cross_hand import HANDS, HOLD, PERIOD, Grasp, render_trials


def pen_progress(quats, initial):
    """Signed, unwrapped azimuth of the pen's local +X axis, not its axial roll."""
    w, x, y, z = np.moveaxis(quats, -1, 0)
    azimuth = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
    start = np.full_like(azimuth[..., :1], initial)
    progress = np.unwrap(np.concatenate((start, azimuth), axis=-1), axis=-1)[..., 1:] - initial
    return progress, np.abs(2 * (x * z - w * y))


def goal_quat(initial, rotation):
    delta = np.empty(4)
    angle = np.linalg.norm(rotation)
    if angle == 0:
        return initial.copy()
    mj.mju_axisAngle2Quat(delta, rotation / angle, angle)
    goal = np.empty(4)
    mj.mju_mulQuat(goal, delta, initial)
    return goal


class TransferPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(46, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                                 nn.Linear(256, 15), nn.Tanh())

    def forward(self, inputs):
        return self.net(inputs)


class Episode:
    def __init__(self, grasp, rotation, pen):
        self.grasp = grasp
        self.pen = pen
        self.live = copy.copy(grasp.data[0])
        self.goal = goal_quat(grasp.quat, rotation)
        self.turn = rotation[2]
        self.start = pen_progress(grasp.quat[None], 0)[0][0]
        self.progress = 0.0
        self.plan_tail = None
        self.periods = 30 if pen else 20

    def metrics(self, states, progress):
        g = self.grasp
        errors, distance, drops = g.measure(states, self.goal)
        tilt = np.zeros_like(errors)
        if self.pen:
            q = states[..., g.model.nq - 3:g.model.nq + 1]
            angle, tilt = pen_progress(q, self.start + progress)
            errors = np.abs(self.turn - progress - angle)
            drops |= tilt.max(axis=1) > 0.94
        return errors, distance, drops, tilt

    def observe(self, previous):
        g, d = self.grasp, self.live
        mj.mj_kinematics(g.model, d)
        delta = np.empty(3)
        mj.mju_subQuat(delta, self.goal, d.qpos[-4:])
        if self.pen:
            delta[2] = self.turn - self.progress
        return np.r_[d.site_xpos[g.tips].ravel() * 10, d.qpos[-7:-4] * 10, d.qpos[-4:],
                     d.qvel[-6:] * 0.1, delta, previous / 0.06].astype(np.float32)

    def plan(self, pool, rng, state, previous, proposal, remaining):
        g = self.grasp
        horizon = min(3, remaining)
        best = np.tile(previous, (horizon, 1))
        if self.plan_tail is not None:
            best[:len(self.plan_tail)] = self.plan_tail
            best[len(self.plan_tail):] = self.plan_tail[-1]
        mean = best
        std = 0.018
        for _ in range(4):
            actions = rng.normal(mean, std, (48, horizon, 15)).clip(-0.06, 0.06)
            actions[0] = best
            actions[1] = previous
            actions[2] = proposal
            actions[3] = 0
            targets = np.repeat(g.joint_targets(actions), PERIOD, axis=1)
            states, _ = pool.rollout(g.model, g.data, state, targets, initial_warmstart=self.live.qacc_warmstart)
            errors, distance, drops, tilt = self.metrics(states, self.progress)
            terminal = errors[:, -PERIOD:].mean(axis=1)
            if remaining <= 3:
                terminal = errors[:, -HOLD:].max(axis=1)
            costs = terminal + 0.2 * errors.mean(axis=1) + 5 * distance.max(axis=1) + 12 * drops
            costs += 0.3 * tilt.max(axis=1) + 0.04 * np.linalg.norm(states[:, -1, -6:-3], axis=1)
            # MuJoCo rollout repeats the last state when a solver warning interrupts a candidate.
            costs[(np.diff(states[:, :, 0], axis=1) <= 0).any(axis=1)] = np.inf
            if np.isnan(costs).any() or np.isfinite(costs).sum() < 6:
                raise RuntimeError("Non-finite planning score")
            elite = actions[costs.argsort()[:6]]
            best = elite[0]
            mean = elite.mean(axis=0)
            std = np.maximum(elite.std(axis=0), 0.003)
        self.plan_tail = best[1:]
        return best[0]

    @torch.inference_mode()
    def run(self, pool, rng, policy, direct=False):
        g = self.grasp
        states = np.empty((self.periods * PERIOD, len(g.initial)))
        previous = np.zeros(15)
        samples = []
        for i in range(self.periods):
            obs = self.observe(previous)
            proposal = policy(torch.from_numpy(obs)).numpy() * 0.06 if policy is not None else previous
            state = states[i * PERIOD - 1] if i else g.initial
            action = proposal if direct else self.plan(pool, rng, state, previous, proposal, self.periods - i)
            samples.append((obs, action / 0.06))
            self.live.ctrl[:] = g.joint_targets(action)
            part = states[i * PERIOD:(i + 1) * PERIOD]
            for row in part:
                mj.mj_step(g.model, self.live)
                mj.mj_getState(g.model, self.live, row, mj.mjtState.mjSTATE_FULLPHYSICS)
            if self.pen:
                q = part[:, g.model.nq - 3:g.model.nq + 1]
                self.progress += pen_progress(q, self.start + self.progress)[0][-1]
            previous = action
        if (not np.isfinite(states).all() or not np.all(np.diff(states[:, 0]) > 0)
                or any(warning.number for warning in self.live.warning)):
            raise RuntimeError("Invalid or interrupted simulation")
        errors, _, drops, _ = self.metrics(states[None], 0)
        return errors[0], bool(drops[0]), states, samples


def fit(policy, samples):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = [torch.as_tensor(np.stack(values), device=device, dtype=torch.float32) for values in zip(*samples)]
    policy.to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.002)
    for _ in range(600):
        idx = torch.randint(len(x), (128,), device=device)
        loss = (policy(x[idx]) - y[idx]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("Training", device, len(x), "samples; MSE", loss.item(), flush=True)
    policy.cpu().eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("cube", "pen"))
    parser.add_argument("--train", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--tests", type=int, default=1)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.tests < 1 or args.train < 0 or (args.direct and not (args.train or args.checkpoint)):
        parser.error("Use positive --tests and nonnegative --train; --direct requires a trained policy")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    pen = args.task == "pen"
    policy = None
    if args.checkpoint:
        ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if ck["task"] != args.task:
            parser.error("Wrong checkpoint task")
        policy = TransferPolicy()
        policy.load_state_dict(ck["policy"])
        policy.eval()
    root = Path("logs/cross_hand")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix=args.task + "-"))
    print(output, flush=True)
    grasps = [Grasp(hand, 8, pen=pen) for hand in HANDS]
    trials = {}
    samples = []
    with Rollout(nthread=8) as pool, (output / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "case", "hand", "mode", "offset_m", "rx", "ry", "rz", "peak_deg", "invalid", "success"))
        for split, count, seed in (("train", args.train, 43), ("test", args.tests, 709)):
            goals = np.random.default_rng(seed)
            for case in range(count):
                axis = goals.normal(size=3)
                rotation = axis / np.linalg.norm(axis) * goals.uniform(np.pi / 3, np.pi)
                if pen:
                    rotation = np.array([0., 0., 2 * np.pi])
                offset = 0 if case == 0 else goals.uniform(-0.002, 0.002)
                direct = args.direct and split == "test"
                for grasp in grasps:
                    grasp.reset(offset)
                    episode = Episode(grasp, rotation, pen)
                    errors, invalid, states, batch = episode.run(
                        pool, np.random.default_rng(seed + case), policy, direct)
                    peak = errors[-HOLD:].max()
                    success = not invalid and peak < 0.2
                    print(split, case, grasp.hand, "target", np.rad2deg(rotation).round(1),
                          "peak", round(np.rad2deg(peak), 2), "invalid", invalid, "success", success, flush=True)
                    mode = "direct" if direct else "planner" if policy is None else "guided"
                    writer.writerow((split, case, grasp.hand, mode, offset, *rotation, np.rad2deg(peak), invalid, success))
                    stream.flush()
                    if split == "train" and success:
                        samples.extend(batch)
                    if split == "test" and case == 0:
                        trials[np.linalg.norm(np.rad2deg(rotation)), grasp.hand] = (errors, states)
                        np.savez(output / f"{grasp.hand}.npz", states=states, errors=errors, rotation=rotation)
            if split == "train" and count:
                if not samples:
                    raise RuntimeError("No successful training demonstrations")
                policy = policy or TransferPolicy()
                fit(policy, samples)
                torch.save(dict(task=args.task, policy=policy.state_dict()), output / "shared.pt")
    if args.demo:
        render_trials(grasps, trials, output / "comparison.gif", label_goal="360 deg" if pen else "3D")


if __name__ == "__main__":
    main()
