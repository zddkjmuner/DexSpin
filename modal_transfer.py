"""Optional user-launched Modal training for the cross-hand experiments."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal


app = modal.App("dexspin-transfer")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libegl1", "libglib2.0-0")
    .pip_install(
        "torch==2.10.0", "mujoco==3.11.0", "mujoco-warp==3.11.0",
        "warp-lang @ https://pypi.nvidia.com/warp-lang/warp_lang-1.14.0-py3-none-manylinux_2_28_x86_64.whl",
        "mjlab @ git+https://github.com/mujocolab/mjlab.git@0fb8a681136be94ffc636a3dd423cabb97d91f10",
    )
    .env({"PYTHONPATH": "/opt/dexspin", "OPENBLAS_NUM_THREADS": "1"})
    .add_local_dir("src/dexspin", "/opt/dexspin/dexspin",
                   ignore=["**/__pycache__/**", "**/data/**", "**/*.pt", "**/*.npz"])
    .add_local_dir("packages/wuji-description/src/wuji_description", "/opt/dexspin/wuji_description",
                   ignore=["**/__pycache__/**"])
    .add_local_dir("thirdparty/sharpa_wave", "/opt/dexspin/thirdparty/sharpa_wave")
)


@app.function(image=image, cpu=8, gpu="L4", timeout=1800, max_containers=1)
def train(task: str, episodes: int, tests: int):
    if task not in ("pen", "cube") or episodes < 1 or tests < 1:
        raise ValueError("Expected cube or pen and positive episode counts")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work / "thirdparty").symlink_to("/opt/dexspin/thirdparty", target_is_directory=True)
        subprocess.run(
            [sys.executable, "-m", "dexspin.transfer", "--task", task, "--train", str(episodes),
             "--tests", str(tests)],
            cwd=work, check=True, env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        output, = (work / "logs/cross_hand").iterdir()
        return (output / "shared.pt").read_bytes(), (output / "results.csv").read_bytes()


@app.local_entrypoint()
def main(task: str, episodes: int = 6, tests: int = 5):
    weights, metrics = train.remote(task, episodes, tests)
    root = Path("logs/cross_hand")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix=f"modal-{task}-"))
    (output / "shared.pt").write_bytes(weights)
    (output / "results.csv").write_bytes(metrics)
    print(output)
