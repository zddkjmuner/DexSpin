# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""250 mm pen in the +X tracking frame."""

import math
from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

PEN_XML = Path(__file__).resolve().parent / "resources" / "aruco_pen250" / "xmls" / "pen_tracking.xml"


def _add_competition_grips(spec: mujoco.MjSpec) -> None:
  """Hide the marker boxes but retain their contacts and inertia."""
  body = spec.body("cube")
  red = (0.92, 0.025, 0.045, 1.0)
  rubber = (0.025, 0.025, 0.035, 1.0)
  silver = (0.65, 0.70, 0.78, 1.0)
  for name in ("A_bottom", "A_top"):
    box = spec.geom(name)
    box.group = 3
    box.material = ""
    box.rgba[3] = 0
    # Axial offset from the weight center, half-length and radius, in mm.
    for index, (offset, half, radius, color) in enumerate((
      (0, 18, 9, red),
      (-16, 2, 9.3, silver),
      (-12, 2, 9.4, rubber),
      (-7, 1, 9.4, rubber),
      (-3, 1, 9.4, rubber),
      (13, 1.5, 9.3, silver),
    )):
      body.add_geom(
        name=f"{name}_grip_{index}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=(box.pos[0] + math.copysign(0.001, box.pos[0]) * offset, 0, 0),
        quat=box.quat,
        size=(radius * 0.001, half * 0.001, 0),
        rgba=color, group=2, contype=0, conaffinity=0, mass=0,
      )


def get_tracking_pen_spec(*, mass: float = 0.030, competition_grips: bool = False) -> mujoco.MjSpec:
  """Load the tracking-frame pen and scale its inertia to ``mass``."""
  if not math.isfinite(mass) or mass <= 0:
    raise ValueError(f"Invalid pen mass: {mass}")

  spec = mujoco.MjSpec.from_file(str(PEN_XML))
  source = spec.compile().body("cube")
  body = spec.body("cube")
  body.explicitinertial = 1
  body.mass = mass
  body.ipos = source.ipos.copy()
  body.iquat = source.iquat.copy()
  body.inertia = source.inertia.copy() * (mass / float(source.mass[0]))
  if competition_grips:
    _add_competition_grips(spec)
  return spec


def get_pen_cfg(mass: float = 0.030, *, competition_grips: bool = False) -> EntityCfg:
  return EntityCfg(spec_fn=partial(get_tracking_pen_spec, mass=mass, competition_grips=competition_grips))
