"""Dedicated entry points; no PPO runner or reference-repository imports."""

import random
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import tyro
from .training_config import DexSpinCfg


def training_main():
    cfg = tyro.cli(DexSpinCfg)
    run_training(cfg)


def run_training(cfg, folder=None):
    if not cfg.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Training requires an NVIDIA CUDA GPU.")
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv
    from dexspin.tasks.dex_reorient.config.task import make_env_cfg
    from dexspin.tasks.dex_reorient.config.recipe import configure_wuji_ppo
    from .trainer import PolicyTrainer

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    wp.set_device(cfg.device)
    env_cfg = make_env_cfg(cfg.num_envs, cfg.control_hz, task=cfg.task, recipe_path=cfg.recipe_path, clips_root=cfg.clips_root)
    if cfg.algorithm == "ppo":
        configure_wuji_ppo(env_cfg, cfg.control_hz)
    env_cfg.seed = cfg.seed
    env_cfg.auto_reset = False
    env = ManagerBasedRlEnv(env_cfg, device=cfg.device)
    log_root = Path(cfg.log_dir)
    log_root /= cfg.task
    folder = Path(folder) if folder else log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    runner = None
    try:
        runner = PolicyTrainer(env, cfg, folder)
        try:
            runner.train()
        except KeyboardInterrupt:
            runner.save(folder / "model_interrupted.pt")
            print(f"Saved interrupted checkpoint to {folder}", flush=True)
    finally:
        if runner is not None:
            runner.close()
        env.close()
