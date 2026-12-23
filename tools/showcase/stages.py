"""The stages of a seed-based detector on one frame, one path-traced picture per stage.

    python stages.py STAGES.npz SCENE.npz OUT --meshes MESHES --theme light [--only cloud,seeds]

STAGES is written by stages_data.py, SCENE by compare_data.py. MESHES holds the object
models of GraspNet-1Billion as ``<object id>.glb``. Pictures: ``cloud`` (the input
points), ``graspness`` (their predicted graspness, from slate to orange), ``seeds`` (the selected
seeds), ``views`` (the approach direction of a part of the seeds) and ``grasps`` (the highest-ranked
grasp of each object on the object models). All have the same camera.
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree
from stage import ORANGE, Stage, material, shrink

NAMES = ("cloud", "graspness", "seeds", "views", "grasps")
BLUE = {"light": "#3f76b5", "dark": "#6fa8e6"}
POINT = {"light": "#8fa3b8", "dark": "#8296ab"}
#: Graspness ramp: low to high.
RAMP = {
    "light": ("#a9b9ca", "#7f9fc4", "#c9a27e", "#ef8a45", "#e8641b"),
    "dark": ("#5d6f83", "#6f95c2", "#c59a75", "#f2904c", "#ff7a22"),
}


def rgb(color):
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], float)


def ramp(theme, t):
    stops = np.array([rgb(c) for c in RAMP[theme]])
    x = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    c = stops[i] + (stops[i + 1] - stops[i]) * (x - i)[:, None]
    return ["#" + "".join(f"{round(v):02x}" for v in row) for row in c]


def balls(stage, points, radius, color, glow=0.15, detail=1):
    """Many balls as one mesh."""
    if len(points):
        ball = trimesh.creation.icosphere(detail, 1.0)
        n, k = len(points), len(ball.vertices)
        v = (points[:, None] + radius * ball.vertices[None]).reshape(-1, 3)
        f = (ball.faces[None] + k * np.arange(n)[:, None, None]).reshape(-1, 3)
        stage.triangles(
            v, f, material(color, 0.6, 0.3, glow=glow), normals=np.tile(ball.vertices, (n, 1))
        )


def spread(points, count):
    """Indices of ``count`` points far from each other."""
    chosen, d = [int(np.argmax(points[:, 2]))], np.full(len(points), np.inf)
    while len(chosen) < min(count, len(points)):
        d = np.minimum(d, np.linalg.norm(points - points[chosen[-1]], axis=1))
        chosen.append(int(d.argmax()))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", type=Path)
    ap.add_argument("scene", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--meshes", type=Path, required=True)
    ap.add_argument("--theme", default="light")
    ap.add_argument("--only")
    ap.add_argument("--method", default="gsnet")
    ap.add_argument("--size", default="1000x900")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--fov", type=float, default=0.42)
    a = ap.parse_args()
    s, z = np.load(a.stages), np.load(a.scene)
    points, graspness = s["points"], s["graspness"] * (s["objectness"] > 0.5)
    center = z["poses"][:, :3, 3].mean(0) * [1, 1, 0]
    lift = 0.0015 - np.median(points[s["objectness"] < 0.5, 2])
    solid = s["objectness"] > 0.5
    away = np.linalg.norm((points - center)[:, :2], axis=1)
    crowd = cKDTree(points).query(points, 6)[0][:, -1] < 0.02
    table, solid = ~solid & (away < 0.235) & crowd, solid & crowd
    table, points, graspness = (
        points[table] * [1, 1, 0] + [0, 0, 0.0015],
        points[solid] + [0, 0, lift],
        graspness[solid],
    )
    ahead = z["camera"][:3, 3] - center
    turn, up = np.arctan2(ahead[1], ahead[0]), np.radians(34)
    eye = center + 1.2 * np.array(
        [np.cos(turn) * np.cos(up), np.sin(turn) * np.cos(up), np.sin(up)]
    )
    w, h = map(int, a.size.split("x"))
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.only.split(",") if a.only else NAMES:
        path = a.out / f"{name}_{a.theme}.png"
        if path.exists():
            continue
        stage = Stage(a.spp, theme=a.theme)
        if name in ("cloud", "seeds", "views"):
            balls(
                stage,
                points,
                0.0026 if name == "cloud" else 0.0019,
                BLUE[a.theme] if name == "cloud" else POINT[a.theme],
            )
        if name != "grasps":
            balls(stage, table, 0.0013, POINT[a.theme])
        if name == "graspness":
            level = np.minimum(
                (graspness / np.percentile(graspness, 97) * 11).clip(0).astype(int), 11
            )
            for k, color in enumerate(ramp(a.theme, np.arange(12) / 11)):
                balls(
                    stage, points[level == k], 0.0025 + 0.0004 * k / 11, color, 0.15 + 0.25 * k / 11
                )
        seeds = s["seeds"] + [0, 0, lift]
        if name == "seeds":
            balls(stage, seeds, 0.0034, ORANGE, 0.45, 2)
        if name == "views":
            chosen = spread(seeds, 90)
            balls(stage, seeds[chosen], 0.0034, ORANGE, 0.45, 2)
            surface = material(BLUE[a.theme], 0.35, 0.5, glow=0.4)
            for p, d in zip(seeds[chosen], s["approach"][chosen], strict=True):
                stage.bar(p - 0.006 * d, p - 0.055 * d, 0.0012, surface)
        if name == "grasps":
            for i, m in zip(z["ids"], z["poses"], strict=True):
                stage.mesh(a.meshes / f"{int(i):03d}.glb", m)
            seen = set()
            for m, width, owner in zip(
                z[f"{a.method}_hand"], z[f"{a.method}_width"], z[f"{a.method}_owner"], strict=True
            ):
                if owner not in seen:
                    stage.grasp(
                        m,
                        min(width + 0.006, 0.1),
                        BLUE[a.theme] if seen else ORANGE,
                        0.0034,
                        glow=0.4,
                    )
                    seen.add(owner)
        stage.camera("main", 2 * w, 2 * h, a.fov, eye, center + np.array([0, 0, 0.02]))
        image = (np.clip(shrink(stage.shoot("main")), 0, 1) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(image).save(path)
        print(name, flush=True)


if __name__ == "__main__":
    main()
