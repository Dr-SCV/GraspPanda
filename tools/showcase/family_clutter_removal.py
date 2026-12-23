"""A round of the GIGA clutter removal benchmark: the hand lifts an object off the table.

    python family_clutter_removal.py --log LOG --attempt 50 --code GIGA --out OUT --scene pile

LOG is the folder that ``log_clutter.py`` writes. The picture shows the state of the simulator
after the lift. The lifted object is orange. The blue grippers are the other grasps that the
network proposed from the same view, on the objects that stay behind.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import trimesh
from family import CANDIDATE, arguments, material, render, solid
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from stage import ORANGE

#: From the frame of the hand to the tool center that the grasps of the benchmark name: 22 mm from
#: the center of mass, which lies 40 mm in front of the frame.
TOOL = 0.062
GREYS = ["#d9dde3", "#8d99a8", "#4a5563", "#c2b8a6", "#aab8c6"]


def matrix(at, turn):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = Rotation.from_quat(turn).as_matrix(), at
    return m


def split(file: Path):
    """Parts of a mesh of the hand with the diffuse color of their material."""
    scene = trimesh.load(file, process=False)
    for part in scene.geometry.values() if isinstance(scene, trimesh.Scene) else [scene]:
        diffuse = np.asarray(getattr(part.visual.material, "diffuse", [230, 233, 237]))[:3] / 255
        yield part, material(np.clip(diffuse * 0.78, 0.02, 0.72), 0.32, 0.5)


def bodies(rows, code: Path):
    """Meshes in the world and their names, from the logged visual shapes."""
    out = []
    for row in rows:
        uid, name, link, file, *numbers = ast.literal_eval(str(row))
        if name == "plane":
            continue
        out.append((uid, name, link, code / file, numbers[:3], matrix(numbers[3:6], numbers[6:10])))
    return out


def main():
    ap = arguments(__doc__)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--code", type=Path, required=True, help="clone of GIGA with its data folder")
    ap.add_argument("--attempt", type=int, default=50)
    ap.add_argument("--scene", choices=["pile", "packed"], default="pile")
    ap.add_argument("--name", default="clutter_removal")
    a = ap.parse_args()
    z = np.load(a.log / f"{a.attempt:04d}.npz")
    if not z["label"]:
        raise SystemExit("this attempt failed")
    before = {b[0]: b for b in bodies(z["before"], a.code)}
    after = bodies(z["after"], a.code)
    floor = 0.05
    things, hand, moves = [], [], {}
    for uid, name, _, file, scale, at in after:
        at = at.copy()
        at[2, 3] -= floor
        if uid not in before:
            hand.append((file, at))
            continue
        mesh = trimesh.load(file, force="mesh")
        mesh.apply_scale(scale)
        moves[uid] = at[2, 3] + floor - before[uid][5][2, 3]
        things.append((uid, name, mesh, at))
    lifted = max(moves, key=moves.get)
    rest = [t for t in things if t[0] != lifted]
    clouds = [
        cKDTree(trimesh.sample.sample_surface(t[2], 4000, seed=0)[0] @ t[3][:3, :3].T + t[3][:3, 3])
        for t in things
    ]
    others = []
    for q, w in zip(z["grasps"][1:], z["grasps"][1:, 7], strict=True):
        tool = matrix(q[4:7] - [0, 0, floor], q[:4])
        near = int(np.argmin([c.query(tool[:3, 3])[0] for c in clouds]))
        if things[near][0] != lifted:
            tool[:3, 3] -= tool[:3, 2] * TOOL
            others.append((tool, min(float(w), 0.08)))

    def build(stage, theme):
        for k, (_, _, mesh, at) in enumerate(rest):
            solid(stage, mesh, material(GREYS[k % 5], 0.45, 0.5), at)
        _, _, mesh, at = next(t for t in things if t[0] == lifted)
        solid(stage, mesh, material(ORANGE, 0.4, 0.5), at)
        for file, at in hand:
            for part, surface in split(file):
                solid(stage, part, surface, at)
        for tool, w in others:
            stage.grasp(tool, w, CANDIDATE[theme], 0.0027, 0.35, 0.044, 0.04)

    around = [t[2].vertices @ t[3][:3, :3].T + t[3][:3, 3] for t in things]
    around += [trimesh.load(f, force="mesh").vertices @ m[:3, :3].T + m[:3, 3] for f, m in hand]
    pads = np.array([[0, y, z] for y in (-0.04, 0.04) for z in (-0.02, 0.1124)])
    around += [pads @ m[:3, :3].T + m[:3, 3] for m, _ in others]
    record = {
        "task": "clutter_removal",
        "method": "GIGA",
        "weights": "released by the authors",
        "scene": f"GIGA clutter removal benchmark, {a.scene} scenes, seed 0, round {int(z['round'])}, attempt {a.attempt}",
        "source": "one run of the official implementation with its released weights and settings, on the "
        "CPU, logged by log_clutter.py",
        "objects": [t[1] for t in things],
        "lifted": next(t[1] for t in things if t[0] == lifted),
        "shown": 1 + len(others),
        "selection": "the executed grasp is the one with the highest predicted quality, and it succeeded; the blue grippers "
        "are all other grasps that the network proposed on the objects that stay behind",
        "colors": "the objects of the benchmark have no texture; their colors are not part of the data",
        "licenses": {
            "object models of the GIGA and VGN benchmark": "distributed with GIGA (code MIT) without a license of their own; "
            "they come from public object sets",
            "Panda hand meshes (franka_description)": "Apache License 2.0",
        },
    }
    render(a, a.name, build, np.concatenate(around), -52, 21, record=record)


if __name__ == "__main__":
    main()
