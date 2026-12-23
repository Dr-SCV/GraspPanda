"""One picture per detector: its 50 highest-ranked grasps on one benchmark frame.

    python compare.py DATA.npz OUT --meshes MESHES --theme light [--methods rngnet,gsnet]

DATA is written by compare_data.py. MESHES holds the object models of GraspNet-1Billion as
``<object id>.glb`` with three digits, for example ``000.glb``. Blue grippers have force closure
at a friction coefficient of at most 0.8 and are free of collisions. Orange ones fail at least
one of the two tests. The camera has the azimuth of the sensor and an elevation of 38 degrees.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from stage import ORANGE, Stage, shrink

LIMIT = 0.8
FAIL = {"light": ORANGE, "dark": "#ff7a22"}
HOLD = {"light": "#3f76b5", "dark": "#6fa8e6"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--meshes", type=Path, required=True)
    ap.add_argument("--theme", default="light")
    ap.add_argument("--methods")
    ap.add_argument("--size", default="1500x900")
    ap.add_argument("--fov", type=float, default=0.40)
    ap.add_argument("--distance", type=float, default=1.05)
    ap.add_argument("--azimuth", type=float, default=0.0, help="degrees about the table normal")
    ap.add_argument("--elevation", type=float, default=38.0)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--radius", type=float, default=0.0013)
    a = ap.parse_args()
    z = np.load(a.data)
    names = a.methods.split(",") if a.methods else [k[:-5] for k in z.files if k.endswith("_hand")]
    stage = Stage(a.spp, theme=a.theme)
    for i, m in zip(z["ids"], z["poses"], strict=True):
        stage.mesh(a.meshes / f"{int(i):03d}.glb", m)
    center = z["poses"][:, :3, 3].mean(0) * [1, 1, 0] + [0, 0, 0.035]
    ahead = z["camera"][:3, 3] - center
    turn = np.arctan2(ahead[1], ahead[0]) + np.radians(a.azimuth)
    up = np.radians(a.elevation)
    eye = center + a.distance * np.array(
        [np.cos(turn) * np.cos(up), np.sin(turn) * np.cos(up), np.sin(up)]
    )
    w, h = map(int, a.size.split("x"))
    stage.camera("main", 2 * w, 2 * h, a.fov, eye, center)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = a.out / f"{name}_{a.theme}.png"
        if path.exists():
            continue
        stage.clear_grasps()
        if name != "none":
            f = z[f"{name}_friction"]
            for m, width, mu in zip(z[f"{name}_hand"], z[f"{name}_width"], f, strict=True):
                color = HOLD if 0 < mu <= LIMIT else FAIL
                stage.grasp(m, min(width, 0.1), color[a.theme], a.radius, glow=0.45, stem=0.035)
        rgba = (np.clip(shrink(stage.shoot("main")), 0, 1) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(rgba).save(path)
        print(name, flush=True)


if __name__ == "__main__":
    main()
