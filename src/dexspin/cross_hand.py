"""Experimental shared fingertip policy for palm-up cube rotation in CPU MuJoCo."""

import argparse
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco.rollout import Rollout

from dexspin.assets.download_sharpa import ROOT
from dexspin.assets.inhand_cube import INHAND_OBJECT_XML, get_inhand_object_cfg
from dexspin.assets.pen import PEN_XML, get_tracking_pen_spec
from dexspin.tasks.dex_reorient.config.wuji_hand2.env_cfgs import get_wuji_hand2_rig_cfg
from dexspin.tasks.dex_reorient.config.wuji_hand2.hand2_constants import (
    REORIENT_HAND2_JOINT_POS,
    REORIENT_HAND2_ROOT_ROT,
)


HANDS = ("wuji", "sharpa")
STEP = 0.002
PERIOD = 50  # physics steps per feedback update
HOLD = 130  # 13 consecutive 50 Hz control intervals
FEEDBACK_GAIN = 0.6


def load_synergies(path):
    weights = np.load(path, allow_pickle=False)
    if weights.shape != (2, 15) or weights.dtype != np.float64 or not np.isfinite(weights).all():
        raise ValueError("Expected a finite float64 (2, 15) fingertip policy")
    return weights


def build_hand(hand, *, pen=False):
    if hand == "sharpa":
        path = ROOT / "right_hand.xml"
        if not path.is_file():
            raise FileNotFoundError("Run `uv run python -m dexspin.assets.download_sharpa` first")
        spec = mj.MjSpec.from_file(str(path.resolve()))
        spec.body("right_hand_C_MC").quat = [2**-0.5, 0, -(2**-0.5), 0]
        tips = [f"right_{f}_fingertip" for f in ("thumb", "index", "middle", "ring", "pinky")]
        home = np.array([
            1.30, -0.30, 0.65, 0.15, 0.75,
            0.75, -0.10, 1.05, 0.6,
            0.75, 0, 1.05, 0.6,
            0.75, 0.05, 1.05, 0.6,
            0, 0.80, 0.15, 1.05, 0.6,
        ])
        if pen:
            # Keep the pen above the fingertips rather than trapping it against the palm.
            home = np.array([
                1.4626, -0.349, 0.5323, 0.2788, 0.8622,
                0.5559, -0.0188, 0.913, 0.5208,
                0.7245, 0.0045, 0.9138, 0.5173,
                1.0395, 0.2986, 0.962, 0.6297,
                0.1113, 1.1693, 0.349, 1.0694, 0.4353,
            ])
    elif hand == "wuji":
        spec = get_wuji_hand2_rig_cfg(play=True).spec_fn()
        spec.body("right_palm_link").quat = REORIENT_HAND2_ROOT_ROT
        tips = [f"right_finger{i}_tip" for i in range(1, 6)]
        home = np.array(list(REORIENT_HAND2_JOINT_POS.values()))
    else:
        raise ValueError(f"Unknown hand: {hand}")
    cube = get_tracking_pen_spec(competition_grips=True) if pen else get_inhand_object_cfg().spec_fn()
    if spec.assets:
        root = (PEN_XML if pen else INHAND_OBJECT_XML).parent.parent
        cube.assets = {
            str(p.relative_to(root)): p.read_bytes()
            for folder in ("textures", "meshes") for p in (root / folder).glob("*") if p.is_file()
        }
    cube.body("cube").pos = [-0.08, 0, 0.055]
    if pen:
        cube.body("cube").pos = [-0.11, 0, 0.085] if hand == "wuji" else [-0.112, 0, 0.126]
    cube.body("cube").quat = [2**-0.5, 0, 0, 2**-0.5] if pen else [1, 0, 0, 0]
    spec.attach(cube, prefix="object_", frame=spec.worldbody.add_frame())
    spec.option.timestep = STEP
    model = spec.compile()
    if not np.array_equal(model.actuator_trnid[:, 0], np.arange(len(home))):
        raise ValueError("Expected one position actuator per joint in joint order")
    return model, home, [model.site(name).id for name in tips]


def fingertip_adapter(model, data, tips):
    """Damped inverse of the stacked translational Jacobian at grasp closure."""
    jac = np.empty((5, 3, model.nv))
    for block, site in zip(jac, tips, strict=True):
        mj.mj_jacSite(model, data, block, None, site)
    j = jac.reshape(15, model.nv)[:, :model.nu]
    return np.linalg.solve(j @ j.T + 0.012**2 * np.eye(15), j)


class Grasp:
    def __init__(self, hand, workers, *, pen=False):
        self.hand = hand
        self.model, self.home, tips = build_hand(hand, pen=pen)
        self.tips = tips
        self.data = [mj.MjData(self.model) for _ in range(workers)]

    def reset(self, offset):
        m = self.model
        d = self.data[0]
        mj.mj_resetData(m, d)
        d.qpos[:m.nu] = self.home * 0.7
        d.qpos[m.nu + 1] += offset
        d.ctrl[:] = self.home
        mj.mj_step(m, d, nstep=250)
        mj.mj_forward(m, d)
        self.adapter = fingertip_adapter(m, d, self.tips)
        self.center = d.qpos[m.nu:m.nu + 3].copy()
        if self.center[2] < 0.02:
            raise RuntimeError(f"{self.hand}: object dropped during initial grasp")
        self.quat = d.qpos[-4:].copy()
        # Left-multiplication by the unit Z quaternion, for palm-normal rotations.
        w, x, y, z = self.quat
        self.yaw_tangent = np.array([-z, -y, x, w])
        self.initial = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS))
        mj.mj_getState(m, d, self.initial, mj.mjtState.mjSTATE_FULLPHYSICS)

    def joint_targets(self, displacement):
        target = self.home + displacement @ self.adapter
        return np.clip(target, *self.model.actuator_ctrlrange.T)

    def measure(self, trajectory, goal):
        cube = 1 + self.model.nu
        pos = trajectory[:, :, cube:cube + 3]
        quat = trajectory[:, :, cube + 3:cube + 7]
        distance = np.linalg.norm(pos - self.center, axis=-1)
        errors = 2 * np.arccos(np.clip(np.abs(quat @ goal), 0, 1))
        dropped = (pos[:, :, 2].min(axis=1) < 0) | (distance.max(axis=1) > 0.09)
        return errors, distance, dropped

    def yaw_goal(self, degrees):
        angle = np.deg2rad(degrees) / 2
        return np.cos(angle) * self.quat + np.sin(angle) * self.yaw_tangent

    def advance_policy(self, state, progress, weights, degrees, goal, adjust):
        cube = 1 + self.model.nu
        orientation = state[:, cube + 3:cube + 7]
        yaw = 2 * np.arctan2(orientation @ self.yaw_tangent, orientation @ self.quat)
        delta = np.deg2rad(degrees) - yaw
        error = np.arctan2(np.sin(delta), np.cos(delta))
        progress = np.clip(progress + FEEDBACK_GAIN * np.sign(degrees) * error[:, None], 0, 1)
        displacement = progress * weights[:, 0 if degrees > 0 else 1]
        if adjust is not None:
            displacement = adjust(self, state, goal, progress, displacement)
        return progress, displacement

    def run(self, pool, weights, degrees, *, adjust=None):
        """Run a batch of policies; only joint position targets reach the simulator."""
        goal = self.yaw_goal(degrees)
        state = np.tile(self.initial, (len(weights), 1))
        progress = np.zeros((len(weights), 1))
        history = []
        for _ in range(10):
            progress, displacement = self.advance_policy(state, progress, weights, degrees, goal, adjust)
            target = self.joint_targets(displacement)
            batch, _ = pool.rollout(self.model, self.data, state, target[:, None, :], nstep=PERIOD)
            history.append(batch)
            state = batch[:, -1]
        trajectory = np.concatenate(history, axis=1)
        errors, distance, dropped = self.measure(trajectory, goal)
        loss = errors[:, -HOLD:].mean(axis=1) + 2 * distance[:, -HOLD:].mean(axis=1) + dropped
        if not np.isfinite(loss).all():
            raise RuntimeError("Non-finite simulation result")
        return loss, errors, dropped, trajectory


def train(pool, grasps, generations, initial):
    """Cross-entropy search: rank each candidate on both embodiments together."""
    rng = np.random.default_rng(42)
    mean = np.zeros((2, 15)) if initial is None else initial.copy()
    std = np.full_like(mean, 0.022 if initial is None else 0.008)
    best = mean.copy()
    best_score = np.full(2, np.inf)
    for generation in range(generations):
        candidates = rng.normal(mean, std, (48, 2, 15)).clip(-0.06, 0.06)
        candidates[0] = mean
        candidates[1] = best
        losses = [[], []]
        for grasp in grasps:
            for offset in (0, -0.003, 0.003):
                grasp.reset(offset)
                for direction, degrees in enumerate((30, -30)):
                    loss, errors, _, _ = grasp.run(pool, candidates, degrees)
                    losses[direction].append(loss + errors[:, -HOLD:].max(axis=1))
        for direction, values in enumerate(losses):
            scores = np.mean(values, axis=0) + np.max(values, axis=0)
            order = scores.argsort()
            best[direction] = candidates[order[0], direction]
            best_score[direction] = scores[order[0]]
            elite = candidates[order[:8], direction]
            mean[direction] = elite.mean(axis=0)
            std[direction] = np.maximum(elite.std(axis=0), 0.002)
        print(f"generation {generation + 1}: losses={best_score.round(3)}", flush=True)
    return best


def evaluate(pool, grasps, weights, *, adjust=None):
    for grasp in grasps:
        successes = drops = trials = 0
        for offset in (0, -0.002, 0.002, -0.004, 0.004):
            grasp.reset(offset)
            for degrees in (30, -30, 25, -25, 35, -35):
                _, errors, dropped, _ = grasp.run(pool, weights[None], degrees, adjust=adjust)
                peak = errors[0, -HOLD:].max()
                success = not dropped[0] and peak < 0.2
                successes += int(success)
                drops += int(dropped[0])
                trials += 1
                print(
                    grasp.hand, degrees, f"offset_mm={offset*1000:g}",
                    f"peak_deg={np.rad2deg(peak):.2f}", f"dropped={dropped[0]}", f"success={success}",
                )
        print(f"{grasp.hand}: {successes}/{trials} successes, {drops} drops")


def render_comparison(pool, grasps, weights, path, *, adjust=None):
    trials = {}
    for degrees in (30, -30):
        for grasp in grasps:
            grasp.reset(0)
            _, errors, _, trajectory = grasp.run(pool, weights[None], degrees, adjust=adjust)
            trials[degrees, grasp.hand] = (errors[0], trajectory[0])
    render_trials(grasps, trials, path)


def render_trials(grasps, trials, path, *, label_goal=None):
    """Replay the actual simulated states side by side, at quarter speed."""
    from PIL import Image, ImageDraw

    frames = []
    for degrees in dict.fromkeys(key[0] for key in trials):
        length = len(trials[degrees, grasps[0].hand][0])
        panels = [Image.new("RGB", (880, 320)) for _ in range(length // 10 + 1)]
        for column, grasp in enumerate(grasps):
            grasp.reset(0)
            errors, trajectory = trials[degrees, grasp.hand]
            model = grasp.model
            data = mj.MjData(model)
            camera = mj.MjvCamera()
            camera.lookat[:] = [-0.08, 0, 0.035]
            camera.distance, camera.azimuth, camera.elevation = 0.28, 90, -60
            model.vis.headlight.ambient[:] = 0.55
            model.vis.headlight.diffuse[:] = 0.6
            with mj.Renderer(model, height=320, width=440) as renderer:
                for i, panel in enumerate(panels):
                    state = trajectory[10 * i - 1] if i else grasp.initial
                    mj.mj_setState(model, data, state, mj.mjtState.mjSTATE_FULLPHYSICS)
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera)
                    panel.paste(Image.fromarray(renderer.render()), (440 * column, 0))
                    error = np.rad2deg(errors[10 * i - 1]) if i else abs(degrees)
                    target = label_goal or f"{degrees:+} deg"
                    label = f"{grasp.hand.upper()}   {model.nu} DoF   |   goal {target}   |   error {error:.1f} deg"
                    ImageDraw.Draw(panel).text((440 * column + 18, 15), label, fill="white", font_size=15)
        frames.extend(panels)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0, disposal=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, metavar="GENERATIONS")
    parser.add_argument("--policy", type=Path, help="Evaluate or refine a shared .npy policy")
    parser.add_argument("--demo", action="store_true", help="Render both hands side by side to a new GIF")
    args = parser.parse_args()
    if args.train is not None and args.train < 1:
        parser.error("--train requires a positive generation count")
    if not args.train and not args.policy:
        parser.error("Specify --train or --policy")
    weights = load_synergies(args.policy) if args.policy else None
    workers = 8 if args.train else 1
    grasps = [Grasp(hand, workers) for hand in HANDS]
    with Rollout(nthread=workers) as pool:
        if args.train or args.demo:
            root = Path("logs/cross_hand")
            root.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(dir=root, prefix="run-"))
            print(f"Output: {output}", flush=True)
        if args.train:
            weights = train(pool, grasps, args.train, weights)
            np.save(output / "policy.npy", weights)
        evaluate(pool, grasps, weights)
        if args.demo:
            render_comparison(pool, grasps, weights, output / "comparison.gif")


if __name__ == "__main__":
    main()
