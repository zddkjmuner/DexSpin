# DexSpin

DexSpin simulates dexterous manipulation with the Wuji Hand 2 and Sharpa Wave using [SuperMimic](https://supermimic.github.io/) and MuJoCo.

| Wuji Hand 2 · Cube Reorientation | Wuji Hand 2 · Pen Spinning |
| :---: | :---: |
| ![Wuji Hand 2 rotating a cube](docs/demos/hand2_reorient.gif) | ![Wuji Hand 2 spinning a pen](docs/demos/hand2_pen_spin.gif) |

## Quick Start

You'll need Linux (x86_64), a CUDA-capable NVIDIA GPU, and [uv](https://docs.astral.sh/uv/). Run `uv sync` from the project root to install dependencies.

Download the [pretrained Wuji Hand 2 weights](https://github.com/CumulusAlpha/Dex-Supermimic/releases/tag/pretrained-wuji-v2) and place them in `logs/dex_supermimic/pretrained/`. Run either demo below, then open the URL printed in the terminal.

```bash
# Cube reorientation
uv run python webplay_supermimic.py

# Pen spinning (download the reference motions before the first run)
uv run python -m dexspin.tasks.pen_spin.tooling.download
uv run python webplay_supermimic.py logs/dex_supermimic/pretrained/model_hand2_pen_spin_8000.pt
```

To train a policy for cube reorientation, run `uv run dexspin-train --task hand2-reorient`. For pen spinning, use `--task hand2-pen-spin` instead.

## Cross-Hand Experiments

For each task, both hands share a single neural network and use online physics-based planning to rotate a cube in 3D or spin a pen one full turn in the horizontal plane. The experiments save model weights and comparison animations to `logs/cross_hand/`.

```bash
uv run python -m dexspin.assets.download_sharpa
MUJOCO_GL=egl uv run python -m dexspin.transfer --task cube --train 6 --demo
MUJOCO_GL=egl uv run python -m dexspin.transfer --task pen --train 6 --demo
```
