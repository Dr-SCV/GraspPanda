"""Grasps that a generative model draws around single objects.

    python family_grasp_generation.py --predictions GRASPS --meshes MESHES --out OUT \
        --objects Mug_d7ba7041

GRASPS holds one ``.npz`` per object with ``grasps`` (poses of the Panda hand, z approach, x
closing), ``conf`` and ``scale``; MESHES holds ``<class>/<hash>.obj``. Of the most confident grasps
of an object, those that touch neither the object nor the table with an open gripper are kept, and
then a set that is spread over the object without grippers that cross each other. The most confident one of these is orange.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from family import CANDIDATE, arguments, material, render, solid
from scipy.spatial import cKDTree
from stage import ORANGE, TIP

CERAMIC = ["#f7efe0", "#39434f", "#aeb9c4"]
WIDTH, FINGER, STEM = 0.08, 0.044, 0.035


def skeleton(steps=12):
    """Points along the bars that stand for a gripper, in the frame of the hand (y closing)."""
    w, back, t = WIDTH / 2, TIP - FINGER, np.linspace(0, 1, steps)[:, None]
    lines = [([0, w, back], [0, w, TIP]), ([0, -w, back], [0, -w, TIP]), ([0, -w, back], [0, w, back]),
             ([0, 0, back - STEM], [0, 0, back])]  # fmt: skip
    return np.concatenate([np.array(a) * (1 - t) + np.array(b) * t for a, b in lines])


def choose(hands, conf, mesh, number, top, gap):
    """Free grasps, the most confident first, each the farthest from those already taken."""
    order = np.argsort(-conf)[:top]
    points = (
        np.einsum("nij,pj->npi", hands[order, :3, :3], skeleton(24)) + hands[order, None, :3, 3]
    )
    # A bar cannot enter the object without passing close to its surface.
    surface = cKDTree(trimesh.sample.sample_surface(mesh, 60000, seed=0)[0])
    free = (surface.query(points)[0].min(1) > gap) & (points[..., 2].min(1) > gap)
    order, points = order[free], points[free]
    tips = hands[order, :3, 3] + hands[order, :3, 2] * TIP
    key = np.concatenate([tips, hands[order, :3, 2] * 0.05, np.abs(hands[order, :3, 1]) * 0.02], 1)
    kept, far, clear = [0], np.linalg.norm(key - key[0], axis=1), np.ones(len(order), bool)
    while len(kept) < number:
        clear &= cKDTree(points[kept[-1]]).query(points)[0].min(1) > 1.6 * gap
        if not clear.any():
            break
        kept.append(int(np.where(clear, far, -1).argmax()))
        far = np.minimum(far, np.linalg.norm(key - key[kept[-1]], axis=1))
    return order[kept], len(order)


def main():
    ap = arguments(__doc__)
    ap.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="the first folder with the object is used",
    )
    ap.add_argument("--meshes", type=Path, nargs="+", required=True)
    ap.add_argument(
        "--objects", nargs="+", default=["Mug_d7ba7041"], help="<class>_<start of the hash>"
    )
    ap.add_argument(
        "--turns", type=float, nargs="+", default=[60.0], help="of each object, in degrees"
    )
    ap.add_argument(
        "--places", type=float, nargs="+", default=[0.0, 0.0], help="x y of each object, in meters"
    )
    ap.add_argument("--number", type=int, default=14, help="grasps per object")
    ap.add_argument("--top", type=int, default=1000, help="most confident grasps to choose from")
    ap.add_argument("--radius", type=float, default=0.0024)
    ap.add_argument("--name", default="grasp_generation")
    a = ap.parse_args()
    items, shown = [], []
    for k, name in enumerate(a.objects):
        file = next(f for folder in a.predictions for f in sorted(folder.glob(f"{name}*.npz")))
        kind, code = file.stem.split("_")[:2]
        z = np.load(file)
        mesh = trimesh.load(
            next(m / kind / f"{code}.obj" for m in a.meshes if (m / kind / f"{code}.obj").exists()),
            force="mesh",
        )
        mesh.apply_scale(float(z["scale"]))
        place = np.eye(4)
        place[:2, 3] = -mesh.bounds.mean(0)[:2]
        place[2, 3] = -mesh.bounds[0, 2]
        turn = trimesh.transformations.rotation_matrix(
            np.radians(a.turns[k % len(a.turns)]), [0, 0, 1]
        )
        turn[:2, 3] = a.places[2 * k : 2 * k + 2]
        place = turn @ place
        mesh.apply_transform(place)
        quarter = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1])
        hands = place @ z["grasps"] @ quarter
        kept, free = choose(hands, z["conf"], mesh, a.number, a.top, 2 * a.radius)
        items.append((mesh, hands[kept]))
        shown.append({
            "object": f"{kind}/{code}", "scale": float(z["scale"]), "generated": len(hands),
            "free_of_the_most_confident": free, "shown": len(kept),
            "confidence": [round(float(c), 3) for c in z["conf"][kept]],
        })  # fmt: skip

    def build(stage, theme):
        for k, (mesh, hands) in enumerate(items):
            # The meshes have about 2000 faces; two steps of Loop subdivision round their edges.
            solid(
                stage,
                mesh.subdivide_loop(iterations=2),
                material(CERAMIC[k % 3], 0.22, 0.6),
                angle=1.2,
            )
            for rank, hand in enumerate(hands):
                color, r = (ORANGE, 1.4) if rank == 0 else (CANDIDATE[theme], 1.0)
                stage.grasp(hand, WIDTH, color, a.radius * r, 0.3, FINGER, STEM)

    around = np.concatenate([np.concatenate([m.vertices, (h[:, None, :3, :3] @ skeleton()[None, :, :, None])[..., 0].reshape(-1, 3)
        + np.repeat(h[:, :3, 3], len(skeleton()), 0)]) for m, h in items])  # fmt: skip
    record = {
        "task": "grasp_generation",
        "method": "GraspGen, Franka Panda",
        "weights": "released by the authors",
        "objects": shown,
        "shown": sum(s["shown"] for s in shown),
        "selection": f"of the {a.top} most confident grasps per object, those that touch neither the object nor the table with "
        "an open gripper, then a set spread over the object by farthest-point sampling in which no two grippers cross; the orange gripper of an object is the "
        "most confident free grasp; the grasps were not tested in simulation",
        "surface": "the simplified mesh was rounded by Loop subdivision for the picture; its color is not part of the data",
        "licenses": {
            "ShapeNetSem meshes, made watertight as for ACRONYM": "ShapeNet terms of use, research and education only",
            "GraspGen code and weights": "NVIDIA License, non-commercial",
        },
    }
    render(a, a.name, build, around, 20, 25, record=record)


if __name__ == "__main__":
    main()
