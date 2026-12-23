"""Suction points that a network predicts on a GraspNet-1Billion test scene.

    python family_suction.py --predictions DUMP --graspnet DATA --meshes GLB --out OUT --scene 189 --view 190

DUMP holds ``<split>/scene_XXXX/realsense/suction/XXXX.npz`` as SuctionNet's evaluation reads it:
score, outward normal and point in the frame of the camera. The strongest points of one view are
kept at a distance from each other. The one with the highest score is orange.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from family import CANDIDATE, arguments, layout, render, seat
from stage import ORANGE, material

#: Outlines from the lip upwards, as radius and height in units of the lip radius: a cup with
#: three bellows, and the barrel that holds it.
CUP = np.array([
    [0.0, 0.40], [0.60, 0.22], [0.92, 0.0], [1.0, 0.0], [1.02, 0.08], [0.80, 0.36], [0.70, 0.46], [0.72, 0.52],
    [0.90, 0.66], [0.92, 0.72], [0.90, 0.78], [0.70, 0.92], [0.68, 0.97], [0.70, 1.02], [0.86, 1.15], [0.88, 1.21],
    [0.86, 1.27], [0.66, 1.42], [0.62, 1.50], [0.62, 1.70], [0.0, 1.70],
])  # fmt: skip
BARREL = np.array(
    [[0.0, 1.62], [0.74, 1.62], [0.80, 1.68], [0.80, 2.42], [0.74, 2.48], [0.0, 2.48]]
)


def lathe(profile, sides=48):
    """Vertices, faces and smooth normals of a solid of revolution about z."""
    turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.stack([np.cos(turn), np.sin(turn)], 1)
    v = np.array([[r * c, r * s, z] for r, z in profile for c, s in ring])
    step = np.gradient(profile, axis=0)
    out = np.stack([step[:, 1], -step[:, 0]], 1)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    n = np.array([[r * c, r * s, z] for r, z in out for c, s in ring])
    faces: list[list[int]] = []
    for k in range(len(profile) - 1):
        for i in range(sides):
            a, b = k * sides + i, k * sides + (i + 1) % sides
            faces += [[a, b, b + sides], [a, b + sides, a + sides]]
    return v, np.array(faces), n


def frame(point, normal):
    m = np.eye(4)
    z = normal / np.linalg.norm(normal)
    x = np.cross(z, [0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0])
    x /= np.linalg.norm(x)
    m[:3, :3], m[:3, 3] = np.stack([x, np.cross(z, x), z], 1), point
    return m


def load(folder: Path, scene: int, view: int, camera):
    split = "test_seen" if scene < 130 else "test_similar" if scene < 160 else "test_novel"
    s = np.load(folder / f"{split}/scene_{scene:04d}/realsense/suction/{view:04d}.npz")["arr_0"]
    s = s[np.argsort(-s[:, 0])]
    return s[:, 0], s[:, 4:] @ camera[:3, :3].T + camera[:3, 3], s[:, 1:4] @ camera[:3, :3].T


def spread(points, number, distance):
    """Indices of the first points, in the given order, that keep the distance."""
    kept: list[int] = []
    for i, p in enumerate(points):
        if len(kept) < number and all(np.linalg.norm(p - points[j]) > distance for j in kept):
            kept.append(i)
    return kept


def main():
    ap = arguments(__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--graspnet", type=Path, required=True, help="root of GraspNet-1Billion")
    ap.add_argument("--meshes", type=Path, required=True, help="NNN.glb of the objects")
    ap.add_argument("--scene", type=int, default=189)
    ap.add_argument("--view", type=int, default=190)
    ap.add_argument("--number", type=int, default=12)
    ap.add_argument("--distance", type=float, default=0.042)
    ap.add_argument(
        "--radius", type=float, default=0.012, help="of the lip; the benchmark has 0.010"
    )
    ap.add_argument("--stem", type=float, default=0.045)
    ap.add_argument("--name", default="suction")
    ap.add_argument("--method", default="", help="for the record")
    ap.add_argument("--weights", default="", help="for the record")
    a = ap.parse_args()
    ids, poses, cameras = layout(a.graspnet, a.scene)
    scores, points, normals = load(a.predictions, a.scene, a.view, cameras[a.view])
    kept = spread(points, a.number, a.distance)
    cup, barrel = lathe(CUP), lathe(BARREL)
    poses, bodies, moved = seat(a.meshes, ids, poses)
    for i in kept:  # a point stays on the object that it lies on
        gaps = [
            np.linalg.norm(v - [0, 0, up] - points[i], axis=1).min()
            for v, up in zip(bodies, moved, strict=True)
        ]
        points[i, 2] += moved[int(np.argmin(gaps))]

    def build(stage, theme):
        for k, m in zip(ids, poses, strict=True):
            stage.mesh(a.meshes / f"{k:03d}.glb", m)
        for rank, i in enumerate(kept):
            best = rank == 0
            color, long = (ORANGE, 1.4) if best else (CANDIDATE[theme], 1.0)
            r = a.radius
            at = frame(points[i], normals[i])
            stage.triangles(cup[0] * r, cup[1], material(color, 0.42, 0.5, glow=0.05), at, cup[2])
            stage.triangles(
                barrel[0] * r, barrel[1], material("#c9ced6", 0.28, 0.6, 0.85), at, barrel[2]
            )
            stage.bar(
                [0, 0, 2.3 * r],
                [0, 0, 2.3 * r + a.stem * long],
                0.40 * r,
                material(color, 0.35, 0.5, glow=0.05),
                at,
            )

    tips = points[kept] + normals[kept] * (a.stem * 1.4 + 0.02)
    around = np.concatenate([*(v[::20] for v in bodies), tips])
    record = {
        "task": "suction",
        "method": a.method,
        "weights": a.weights,
        "scene": f"GraspNet-1Billion test scene {a.scene:04d}, RealSense view {a.view}",
        "objects": ids,
        "shown": len(kept),
        "selection": f"predictions of this view in the order of their score, at least {a.distance * 1000:.0f} mm apart; "
        "the orange cup is the prediction with the highest score",
        "objects_moved_mm": "each object was set down on the table, together with its points, by at most "
        f"{abs(moved).max() * 1000:.0f} mm",
        "scores": [round(float(scores[i]), 3) for i in kept],
        "drawing": f"cups of {a.radius * 1000:.0f} mm radius along the predicted normal; the benchmark assumes 10 mm",
        "licenses": {"GraspNet-1Billion objects and scenes": "CC BY-NC-SA 4.0"},
    }
    render(a, a.name, build, around, 118, 35, record=record)


if __name__ == "__main__":
    main()
