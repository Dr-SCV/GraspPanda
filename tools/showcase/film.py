"""Path-traced frames of one turn of the film of the home page.

    python film.py TURN OUT --meshes MESHES --urdf panda_v2.urdf --theme light [--first 90]

TURN is the path, without suffix, of a turn that ``film_log.py`` stored. The script
replays the stored poses. The highest-ranked grasps of the detector appear as grippers, and the
executed one is orange. ``--first`` is the number of the first frame: the film holds the turns one after
the other, and ``encode.py --cues`` joins them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sapien
from PIL import Image
from stage import ORANGE, SLATE, Stage, shrink

RATE, FPS = 60, 30
HOLD = 14  # frames that stand still while the grasps appear


def frames_of(states, speed):
    """The stored state of every frame."""
    moving = np.arange(0, states, RATE / FPS * speed).round().astype(int)
    return np.r_[np.zeros(HOLD, int), moving]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("turn")
    ap.add_argument("out", type=Path)
    ap.add_argument("--meshes", type=Path, required=True)
    ap.add_argument("--urdf", type=Path, required=True)
    ap.add_argument("--theme", default="light")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--only", help="frames of the turn, for a test")
    ap.add_argument("--size", default="1600x840")
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--eye", default="1.85,-0.58,1.10")
    ap.add_argument("--at", default="-0.17,0.06,0.32")
    ap.add_argument("--fov", type=float, default=0.45)
    a = ap.parse_args()
    z, record = np.load(a.turn + ".npz"), json.loads(Path(a.turn + ".json").read_text())
    states = frames_of(record["states"], a.speed)
    print("frames", len(states), flush=True)
    stage = Stage(a.spp, theme=a.theme)
    x, y, floor, half, wall = record["box"]
    stage.tote([x, y, floor], half, wall / 2)
    names = [str(x) for x in z["names"]]
    arm = stage.robot(a.urdf, names)
    things = [stage.mesh(a.meshes / f"{int(i):03d}.glb") for i in z["ids"]]
    w, h = map(int, a.size.split("x"))
    eye, at = ([float(v) for v in s.split(",")] for s in (a.eye, a.at))
    stage.camera("film", 2 * w, 2 * h, a.fov, eye, at)
    a.out.mkdir(parents=True, exist_ok=True)
    touch = int(np.searchsorted(states, record["touch"]))
    for number in map(int, a.only.split(",")) if a.only else range(len(states)):
        path, state = a.out / f"{a.first + number:05d}.png", states[number]
        if path.exists():
            continue
        for j, name in enumerate(names):
            if name in arm:
                arm[name].set_pose(sapien.Pose(z["links"][state, j, :3], z["links"][state, j, 3:]))
        for j, thing in enumerate(things):
            thing.set_pose(sapien.Pose(z["objects"][state, j, :3], z["objects"][state, j, 3:]))
        stage.clear_grasps()
        grow = np.clip((number - 2) / 9, 0, 1)
        others = grow * np.clip((touch - 10 - number) / 8, 0, 1)
        chosen = grow * np.clip((touch + 6 - number) / 6, 0, 1)
        for j, (hand, width) in enumerate(zip(z["hands"], z["widths"], strict=True)):
            if j and others > 0.05:
                stage.grasp(hand, min(width, 0.1), SLATE, 0.0017 * others)
            elif not j and chosen > 0.05:
                stage.grasp(hand, min(width, 0.1), ORANGE, 0.0030 * chosen, glow=0.5)
        rgba = (np.clip(shrink(stage.shoot("film")), 0, 1) * 255 + 0.5).astype(np.uint8)
        part = path.with_suffix(".part")
        Image.fromarray(rgba).save(part, "PNG", compress_level=1)
        part.rename(path)
    print("TURN DONE", flush=True)


if __name__ == "__main__":
    main()
