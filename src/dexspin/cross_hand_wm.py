"""Train a shared fingertip residual policy through a learned MuJoCo dynamics model."""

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

from dexspin.cross_hand import FEEDBACK_GAIN, HANDS, HOLD, PERIOD, Grasp, evaluate, load_synergies, render_comparison
from dexspin.rl.core.dynamics_state import difference, pack, unpack
from dexspin.rl.core.network_layers import build_mlp
from dexspin.rl.core.policy_models import WorldModel
from dexspin.rl.core.rotation_math import mat_to_quat, quat_to_mat

TIPS = 15
STATE = 2 * TIPS + 18
RESIDUAL_LIMIT = 0.004


def observe(grasp, states):
    """Encode actual fingertip kinematics rather than padding one hand's joints."""
    m = grasp.model
    d = grasp.data[0]
    jac = np.empty((3, m.nv))
    tips = np.empty((len(states), 5, 3))
    velocity = np.empty_like(tips)
    for i, state in enumerate(states):
        mj.mj_setState(m, d, state, mj.mjtState.mjSTATE_FULLPHYSICS)
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        tips[i] = d.site_xpos[grasp.tips]
        for j, site in enumerate(grasp.tips):
            mj.mj_jacSite(m, d, jac, None, site)
            velocity[i, j] = jac @ d.qvel
    pos = torch.as_tensor(states[:, 1 + m.nu:1 + m.nq], dtype=torch.float32)
    speed = torch.as_tensor(states[:, 1 + m.nq + m.nu:1 + m.nq + m.nv], dtype=torch.float32)
    return pack(
        torch.from_numpy(tips).float().flatten(1), torch.from_numpy(velocity).float().flatten(1),
        pos[:, :3], quat_to_mat(pos[:, 3:]), speed[:, :3], speed[:, 3:],
    )


class ResidualPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = build_mlp(STATE + TIPS, [128, 128], TIPS)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, goal, base):
        tips, speed, p, r, v, w = unpack(x, TIPS)
        relative = (r @ goal.transpose(-1, -2)).flatten(-2)
        features = torch.cat((10 * tips, speed, 10 * p, relative, v, w * 0.1, base / 0.06), -1)
        return base + RESIDUAL_LIMIT * torch.tanh(self.net(features))


def controller(actor):
    @torch.no_grad()
    def adjust(grasp, states, goal, progress, base):
        rotation = quat_to_mat(torch.tensor(goal, dtype=torch.float32))
        return actor(observe(grasp, states), rotation, torch.from_numpy(base).float()).numpy()

    return adjust


def collect(pool, grasps, weights, batch, device):
    rng = np.random.default_rng(42)
    episodes = []
    for grasp in grasps:
        for offset in (-0.003, 0, 0.003):
            grasp.reset(offset)
            for degrees in (-38, -30, -22, 22, 30, 38):
                actions, progress = [], []
                # Perturb whole grasp synergies, not just individual servo commands.
                bias = rng.normal(size=(batch, TIPS)) * 0.002
                goal = None

                def explore(hand, states, target, fraction, base):
                    nonlocal goal
                    goal = target
                    noise = bias * fraction + rng.normal(size=base.shape) * 0.001
                    noise[0] = 0
                    actions.append(base + noise)
                    progress.append(fraction.copy())
                    return actions[-1]

                _, errors, drops, trajectory = grasp.run(pool, np.tile(weights, (batch, 1, 1)), degrees, adjust=explore)
                start = np.tile(grasp.initial, (batch, 1, 1))
                states = np.concatenate((start, trajectory[:, PERIOD - 1::PERIOD]), axis=1)
                x = observe(grasp, states.reshape(-1, states.shape[-1])).reshape(batch, -1, STATE)
                goal = quat_to_mat(torch.tensor(goal, dtype=torch.float32))
                score = errors[:, -HOLD:].max(axis=1) + np.pi * drops
                elite = np.argsort(score[1:])[:5] + 1
                correction = bias[elite].mean(axis=0) if score[elite].mean() < score[0] else np.zeros(TIPS)
                episodes.append((
                    x, torch.tensor(np.stack(actions, axis=1), dtype=torch.float32),
                    torch.tensor(np.stack(progress, axis=1), dtype=torch.float32),
                    goal.expand(batch, 3, 3), torch.full((batch, 1), np.sign(degrees)),
                    torch.tensor(correction, dtype=torch.float32).expand(batch, TIPS),
                ))
    tensors = tuple(torch.cat(parts).to(device) for parts in zip(*episodes, strict=True))
    train = torch.arange(len(tensors[0]), device=device) % batch != 0
    return tuple(t[train] for t in tensors), (tensors[0][~train], tensors[1][~train])


def fit_dynamics(wm, data, holdout, steps):
    x, u = data[:2]
    wm.norm.update(wm.inputs(x[:, :-1], u))
    wm.delta_norm.update(difference(x[:, :-1], x[:, 1:], TIPS))
    scale = torch.maximum(wm.delta_norm.std(), wm.error_floor)
    optimizer = torch.optim.Adam(wm.parameters(), lr=0.001)
    for _ in range(steps):
        rows = torch.randint(len(x), (256,), device=x.device)
        t = torch.randint(u.shape[1] - 2, (256,), device=x.device)
        state = x[rows, t]
        loss = 0
        for j in range(3):
            state, _ = wm(state, u[rows, t + j], state)
            loss = loss + (difference(state, x[rows, t + j + 1], TIPS) / scale).square().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    wm.requires_grad_(False)
    clean, commands = holdout
    pred, _ = wm(clean[:, :-1], commands, clean[:, :-1])
    for label, est in (("static", clean[:, :-1]), ("model", pred)):
        err = difference(est, clean[:, 1:], TIPS)[..., -9:-6].norm(dim=-1)
        print(f"Clean one-step rotation MAE ({label}): {err.rad2deg().mean().item():.2f} deg")


def validation_score(pool, grasps, weights, actor):
    """Rank checkpoints by held-out physical rollouts, not imagined reward."""
    adjust = controller(copy.deepcopy(actor).cpu().eval())
    peaks = []
    for grasp in grasps:
        for offset in (-0.0035, -0.001, 0.001, 0.0035):
            grasp.reset(offset)
            for degrees in (-33, -27, 27, 33):
                _, errors, dropped, _ = grasp.run(pool, weights[None], degrees, adjust=adjust)
                peaks.append(np.pi if dropped[0] else errors[0, -HOLD:].max())
    return int(np.count_nonzero(np.array(peaks) >= 0.2)), float(np.mean(peaks))


def improve_policy(actor, wm, data, weights, steps, pool, grasps):
    states, _, progress, goals, signs, corrections = data
    synergies = torch.as_tensor(weights, device=states.device, dtype=torch.float32)
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
    best = None
    for step in range(steps + 1):
        if step % 40 == 0:
            score = validation_score(pool, grasps, weights, actor)
            print(f"Validation step {step}: misses={score[0]}, mean peak={np.rad2deg(score[1]):.2f} deg", flush=True)
            if best is None or score < best:
                best, selected, params = score, step, copy.deepcopy(actor.state_dict())
        if step == steps:
            break
        rows = torch.randint(len(states), (256,), device=states.device)
        t = torch.randint(progress.shape[1] - 3, (256,), device=states.device)
        x = states[rows, t]
        fraction = progress[rows, t]
        goal, sign = goals[rows], signs[rows]
        synergy = synergies[(sign[:, 0] < 0).long()]
        loss = 0
        for j in range(4):
            base = fraction * synergy
            action = actor(x, goal, base)
            x, _ = wm(x, action, x)
            _, _, pos, rotation, _, _ = unpack(x, TIPS)
            rel = rotation @ goal.transpose(-1, -2)
            distance = (pos - states[rows, 0, 2 * TIPS:2 * TIPS + 3]).square().sum(-1)
            angle_cost = 3 - rel.diagonal(dim1=-2, dim2=-1).sum(-1)
            # Anchor imagined updates to the best real rollouts for this hand and goal.
            reference = base + fraction * corrections[rows]
            penalty = ((action - reference) / RESIDUAL_LIMIT).square().mean(-1)
            loss = loss + (angle_cost + 25 * distance + 0.3 * penalty).mean()
            quat = mat_to_quat(rel)
            yaw = 2 * torch.atan2(quat[:, 3:4], quat[:, :1])
            fraction = (fraction - FEEDBACK_GAIN * sign * yaw).clamp(0, 1)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    print(f"Selected step {selected} (step 0 = unmodified baseline)")
    actor.load_state_dict(params)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-from", type=Path, help="Read-only shared fingertip .npy policy")
    source.add_argument("--checkpoint", type=Path, help="Evaluate a trained cross-hand checkpoint")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = 8 if args.train_from else 1
    grasps = [Grasp(hand, workers) for hand in HANDS]
    actor = ResidualPolicy()
    root = Path("logs/cross_hand")
    root.mkdir(parents=True, exist_ok=True)
    if args.train_from or args.demo:
        output = Path(tempfile.mkdtemp(dir=root, prefix="wm-"))
        print(f"Output: {output}", flush=True)
    with Rollout(nthread=workers) as pool:
        if args.train_from:
            weights = load_synergies(args.train_from)
            wm = WorldModel(STATE, 0, hidden=(256, 256), amp=False, dof=TIPS).to(device)
            start = time.perf_counter()
            data, holdout = collect(pool, grasps, weights, 48, device)
            print(f"Collection: {time.perf_counter() - start:.2f}s", flush=True)
            start = time.perf_counter()
            fit_dynamics(wm, data, holdout, 800)
            print(f"World model ({device}): {time.perf_counter() - start:.2f}s", flush=True)
            start = time.perf_counter()
            selected = improve_policy(actor.to(device), wm, data, weights, 200, pool, grasps)
            actor.cpu()
            print(f"Policy update and validation: {time.perf_counter() - start:.2f}s", flush=True)
            torch.save(dict(base=torch.from_numpy(weights), actor=actor.state_dict(), wm=wm.cpu().state_dict(), step=selected),
                       output / "shared.pt")
        else:
            checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
            weights = checkpoint["base"].numpy()
            actor.load_state_dict(checkpoint["actor"])
        adjust = controller(actor.eval())
        evaluate(pool, grasps, weights, adjust=adjust)
        if args.demo:
            render_comparison(pool, grasps, weights, output / "comparison.gif", adjust=adjust)


if __name__ == "__main__":
    main()
