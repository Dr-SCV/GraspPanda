"""Parallel-jaw detection in clutter: the highest-ranked grasp of a detector on each object.

    python family_parallel_jaw.py DATA.npz OUT.png --meshes MESHES --method rngnet --theme light

DATA is written by compare_data.py. MESHES holds the object models of
GraspNet-1Billion as ``<object id>.glb``. Objects without a grasp among the 50 that enter AP stay
without a gripper. The grasp of highest score is orange.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from stage import ORANGE, Stage, shrink

ap = argparse.ArgumentParser()
ap.add_argument("data", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--meshes", type=Path, required=True)
ap.add_argument("--method", default="rngnet")
ap.add_argument("--theme", default="light")
ap.add_argument("--size", default="1400x1050")
ap.add_argument("--fov", type=float, default=0.42)
ap.add_argument("--distance", type=float, default=1.15)
ap.add_argument("--azimuth", type=float, default=0.0)
ap.add_argument("--elevation", type=float, default=34.0)
ap.add_argument("--height", type=float, default=0.0)
ap.add_argument("--spp", type=int, default=64)
a = ap.parse_args()
z = np.load(a.data)
stage = Stage(a.spp, theme=a.theme)
for i, m in zip(z["ids"], z["poses"], strict=True):
    stage.mesh(a.meshes / f"{int(i):03d}.glb", m)
seen = set()
for m, width, owner in zip(
    z[f"{a.method}_hand"], z[f"{a.method}_width"], z[f"{a.method}_owner"], strict=True
):
    if owner not in seen:
        color = {"light": "#3f76b5", "dark": "#6fa8e6"}[a.theme] if seen else ORANGE
        stage.grasp(m, min(width + 0.006, 0.1), color, 0.0034, glow=0.4, stem=0.05)
        seen.add(owner)
center = z["poses"][:, :3, 3].mean(0) * [1, 1, 0] + [0, 0, a.height]
ahead = z["camera"][:3, 3] - center
turn, up = np.arctan2(ahead[1], ahead[0]) + np.radians(a.azimuth), np.radians(a.elevation)
eye = center + a.distance * np.array(
    [np.cos(turn) * np.cos(up), np.sin(turn) * np.cos(up), np.sin(up)]
)
w, h = map(int, a.size.split("x"))
stage.camera("main", 2 * w, 2 * h, a.fov, eye, center)
rgba = (np.clip(shrink(stage.shoot("main")), 0, 1) * 255 + 0.5).astype(np.uint8)
a.out.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(rgba).save(a.out)
