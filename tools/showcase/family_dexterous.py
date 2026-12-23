"""Hands that a network places on the objects of a GraspNet-1Billion test scene.

    python family_dexterous.py --predictions RESULTS --code DexGraspNet2 --graspnet DATA \
        --meshes GLB --out OUT --scene 142 --grasps 179

RESULTS holds ``scene_XXXX/grasps.npz``, one LEAP hand per camera view in the frame of the table,
and ``scene_XXXX/sim_success.npy``, the outcome of the lift test of every hand, as the evaluation
of DexGraspNet 2.0 writes them. Only hands that lifted their object are accepted. The meshes of
the hand are those of the repository. The first hand has orange finger tips.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from family import CANDIDATE, arguments, layout, material, render, seat, solid
from scipy.spatial.transform import Rotation
from stage import ORANGE


class Hand:
    """Meshes and joints of a hand, from its URDF."""

    def __init__(self, code: Path):
        root = ET.parse(code / "robot_models/urdf/leap_hand.urdf").getroot()
        files: dict[str, trimesh.Trimesh] = {}
        self.parts, self.joints = {}, []
        for link in root.findall("link"):
            visual = link.find("visual")
            name = visual.find("geometry").find("mesh").get("filename").removeprefix("package://")
            if name not in files:
                files[name] = trimesh.load(code / name)
            self.parts[link.get("name")] = (files[name], self.origin(visual), Path(name).stem)
        for joint in root.findall("joint"):
            axis = np.array([float(x) for x in joint.find("axis").get("xyz").split()])
            ends = joint.find("parent").get("link"), joint.find("child").get("link")
            self.joints.append((joint.get("name"), *ends, self.origin(joint), axis))

    @staticmethod
    def origin(node):
        m, o = np.eye(4), node.find("origin")
        m[:3, 3] = [float(x) for x in o.get("xyz").split()]
        m[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in o.get("rpy").split()]).as_matrix()
        return m

    def links(self, base, angles):
        """Pose of the mesh of every link."""
        at, todo = {"hand_base_link": base}, list(self.joints)
        while todo:
            name, parent, child, origin, axis = todo.pop(0)
            if parent not in at:
                todo.append((name, parent, child, origin, axis))
                continue
            turn = np.eye(4)
            turn[:3, :3] = Rotation.from_rotvec(axis * angles[name]).as_matrix()
            at[child] = at[parent] @ origin @ turn
        return {k: at[k] @ self.parts[k][1] for k in at}


def load(folder: Path, scene: int):
    z = np.load(folder / f"scene_{scene:04d}/grasps.npz")
    good = np.load(folder / f"scene_{scene:04d}/sim_success.npy")
    base = np.tile(np.eye(4), (len(good), 1, 1))
    base[:, :3, :3], base[:, :3, 3] = z["rotation"], z["translation"]
    joints = [k for k in z.files if k not in ("rotation", "translation")]
    return base, [{k: float(z[k][i]) for k in joints} for i in range(len(good))], good


def nearest(points, bodies):
    """Index of the body that the points are closest to."""
    return int(np.argmin([trimesh.proximity.cKDTree(b).query(points)[0].mean() for b in bodies]))


def main():
    ap = arguments(__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument(
        "--code", type=Path, required=True, help="clone of the DexGraspNet 2.0 repository"
    )
    ap.add_argument("--graspnet", type=Path, required=True)
    ap.add_argument("--meshes", type=Path, required=True)
    ap.add_argument("--scene", type=int, default=142)
    ap.add_argument("--grasps", type=int, nargs="+", default=[179])
    ap.add_argument("--name", default="dexterous")
    a = ap.parse_args()
    ids, poses, _ = layout(a.graspnet, a.scene)
    poses, bodies, moved = seat(a.meshes, ids, poses)
    bases, angles, good = load(a.predictions, a.scene)
    if not good[a.grasps].all():
        raise SystemExit("a chosen hand did not lift its object in simulation")
    hand, hands, held = Hand(a.code), [], []
    for i in a.grasps:
        links = hand.links(bases[i], angles[i])
        tips = np.array([links[k][:3, 3] for k in links if "fingertip" in k])
        k = nearest(tips, [b[::10] for b in bodies])
        for m in links.values():
            m[2, 3] += moved[k]
        hands.append(links)
        held.append(ids[k])

    def build(stage, theme):
        for k, m in zip(ids, poses, strict=True):
            stage.mesh(a.meshes / f"{k:03d}.glb", m)
        shell = material("#e4e7ec" if theme == "light" else "#cdd3db", 0.36, 0.5)
        frame = material("#2b3139", 0.42, 0.5)
        for rank, links in enumerate(hands):
            accent = material(CANDIDATE[theme] if rank else ORANGE, 0.45, 0.5, glow=0.12)
            for name, at in links.items():
                mesh, _, kind = hand.parts[name]
                surface = (
                    accent
                    if "fingertip" in kind
                    else frame
                    if kind in ("mcp_joint", "dip", "thumb_pip")
                    else shell
                )
                solid(stage, mesh, surface, at)

    around = [b[::20] for b in bodies]
    for links in hands:
        around += [
            hand.parts[k][0].vertices[::50] @ m[:3, :3].T + m[:3, 3] for k, m in links.items()
        ]
    record = {
        "task": "dexterous",
        "method": "DexGraspNet 2.0, LEAP hand",
        "weights": "released by the authors",
        "scene": f"GraspNet-1Billion test scene {a.scene:04d}",
        "objects": ids,
        "held_objects": held,
        "shown": len(hands),
        "predictions": a.grasps,
        "selection": "the highest-ranked hand of a view; the hands shown are selected among those that lift "
        "their object in the Isaac Gym test of the benchmark",
        "objects_moved_mm": "each object was set down on the table, together with its hand, by at most "
        f"{abs(moved).max() * 1000:.0f} mm",
        "licenses": {
            "GraspNet-1Billion objects and scenes": "CC BY-NC-SA 4.0",
            "LEAP hand (CAD), in the version of the DexGraspNet 2.0 repository": "CC BY-NC-SA",
        },
    }
    render(a, a.name, build, np.concatenate(around), -40, 20, record=record)


if __name__ == "__main__":
    main()
