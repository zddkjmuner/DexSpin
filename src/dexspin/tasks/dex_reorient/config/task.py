"""Select a Wuji Hand 2 task."""

from typing import Literal, get_args

TaskName = Literal["hand2-reorient", "hand2-pen-spin"]
SUPPORTED_TASKS = get_args(TaskName)
DEFAULT_TASK: TaskName = "hand2-reorient"


def make_env_cfg(num_envs=1024, control_hz=50, play=False, task: TaskName = DEFAULT_TASK, recipe_path=None, clips_root=None):
    if task == "hand2-pen-spin":
        from dexspin.tasks.pen_spin.task import make_env_cfg as factory
        return factory(num_envs, control_hz, play, recipe_path, clips_root)
    if task == "hand2-reorient":
        from .wuji_hand2.task import make_env_cfg as factory
    else:
        raise ValueError(f"Unknown DexSpin task: {task!r}")
    return factory(num_envs, control_hz, play)


def checkpoint_task(config) -> TaskName:
    """Checkpoints saved before task selection belong to Hand 2."""
    task = config.get("task", DEFAULT_TASK)
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"Unknown checkpoint task: {task!r}")
    return task
