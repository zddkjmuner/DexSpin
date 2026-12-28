# DexSpin

基于 [SuperMimic](https://supermimic.github.io/) 和 MuJoCo 的灵巧手仿真，支持 Wuji Hand 2 和 Sharpa Wave。

| Wuji Hand 2 · 旋转方块 | Wuji Hand 2 · 转笔 |
| :---: | :---: |
| ![旋转方块](docs/demos/hand2_reorient.gif) | ![转笔](docs/demos/hand2_pen_spin.gif) |

## 快速开始

需要 Linux x86_64、NVIDIA 显卡（CUDA）和 [uv](https://docs.astral.sh/uv/)。在项目根目录运行 `uv sync`。

将 [Wuji 二代预训练权重](https://github.com/CumulusAlpha/Dex-Supermimic/releases/tag/pretrained-wuji-v2) 放入 `logs/dex_supermimic/pretrained/`。任选一个演示，打开终端显示的网址。

```bash
# 旋转方块
uv run python webplay_supermimic.py

# 转笔（首次运行前下载参考动作）
uv run python -m dexspin.tasks.pen_spin.tooling.download
uv run python webplay_supermimic.py logs/dex_supermimic/pretrained/model_hand2_pen_spin_8000.pt
```

训练：`uv run dexspin-train --task hand2-reorient`，转笔任务名为 `hand2-pen-spin`。

## 跨手实验

两种手共用同一任务的网络，配合在线物理规划完成三维方块旋转或水平转笔一圈。权重和对比动画保存到 `logs/cross_hand/`。

```bash
uv run python -m dexspin.assets.download_sharpa
MUJOCO_GL=egl uv run python -m dexspin.transfer --task cube --train 6 --demo
MUJOCO_GL=egl uv run python -m dexspin.transfer --task pen --train 6 --demo
```
