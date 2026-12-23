"""What the stills of the task families share: scenes, framing, hands and output files."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from stage import Stage, material, shrink

SIZE = (1400, 1050)
#: Color of the grasps that were not chosen.
CANDIDATE = {"light": "#3f76b5", "dark": "#6fa8e6"}


class Studio(Stage):
    """The stage with its lights turned about the vertical, so that they follow the camera.

    At turn 0 the key light is on the front left of a camera that looks along -x.
    """

    def __init__(self, spp, theme, turn=0.0):
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        self.turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        super().__init__(spp, theme=theme)

    def light(self, eye, at, color, half):
        super().light(self.turn @ eye, self.turn @ at, color, half)

    def shoot(self, name, fade=0.45):
        """As :meth:`Stage.shoot`; the shadow ends softly before the border of the picture."""
        out = super().shoot(name)
        h, w = out.shape[:2]
        x, y = np.abs(np.linspace(-1, 1, w)), np.abs(np.linspace(-1, 1, h))[:, None]
        soft = np.clip((1 - (x**3 + y**3) ** (1 / 3)) / fade, 0, 1)
        soft = soft * soft * (3 - 2 * soft)
        alpha = out[..., 3]
        out[..., 3] = np.where(alpha < 1, alpha * soft, alpha)
        return out


def arguments(doc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="folder of the pictures")
    ap.add_argument("--themes", nargs="+", default=["light", "dark"])
    ap.add_argument("--scale", type=float, default=1.0, help="smaller than 1 for a draft")
    ap.add_argument("--spp", type=int, default=128)
    ap.add_argument("--azimuth", type=float)
    ap.add_argument("--elevation", type=float)
    return ap


def layout(graspnet: Path, scene: int):
    """Objects of a GraspNet-1Billion scene and its 256 cameras, in the frame of the table."""
    folder = Path(graspnet) / f"scenes/scene_{scene:04d}/realsense"
    table = np.load(folder / "cam0_wrt_table.npy").astype(float)
    cameras = np.load(folder / "camera_poses.npy").astype(float)
    ids, poses = [], []
    for obj in ET.parse(folder / "annotations/0000.xml").getroot().findall("obj"):
        m = np.eye(4)
        m[:3, 3] = [float(x) for x in obj.find("pos_in_world").text.split()]
        w, x, y, z = (float(v) for v in obj.find("ori_in_world").text.split())
        m[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        ids.append(int(obj.find("obj_id").text))
        poses.append(table @ m)
    return ids, np.array(poses), table @ cameras


def seat(meshes: Path, ids, poses, sunk=0.013, floating=0.006):
    """Poses with every object that stands on the table set down exactly on it.

    The annotated heights are off by some millimeters, so that objects sink in or float. An object
    more than ``floating`` above the table leans on another one and stays where it is. Returns the
    new poses, the vertices of the objects and the height that each of them was moved by.
    """
    new, bodies, moved = np.array(poses), [], []
    for k, number in enumerate(ids):
        v = vertices(Path(meshes) / f"{number:03d}.glb", poses[k])
        low = v[:, 2].min()
        up = -low if -sunk < low < floating else 0.0
        new[k, 2, 3] += up
        bodies.append(v + np.array([0, 0, up]))
        moved.append(float(up))
    return new, bodies, np.array(moved)


def fit(points, azimuth, elevation, fov=0.30, margin=0.10, aspect=4 / 3):
    """Eye and target of a camera that sees all points, centered, with a margin on every side.

    ``azimuth`` and ``elevation`` in degrees are the direction from the subject to the camera.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    a, e = np.radians([azimuth, elevation])
    back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(back, right)
    tangent = np.tan(fov / 2) * (1 - 2 * margin)
    at, distance = points.mean(0), 1.0
    for _ in range(60):
        p = points - at
        depth = distance - p @ back
        x, y = p @ right / depth, p @ up / depth
        distance *= max(
            (x.max() - x.min()) / (2 * tangent * aspect), (y.max() - y.min()) / (2 * tangent)
        )
        at = at + (right * (x.max() + x.min()) / 2 + up * (y.max() + y.min()) / 2) * distance
    return at + back * distance, at


def render(a, name, build, points, azimuth, elevation, fov=0.30, margin=0.10, record=None):
    """Build the scene once per theme, and write ``name_theme.png`` and ``name.json``."""
    a.out.mkdir(parents=True, exist_ok=True)
    azimuth = azimuth if a.azimuth is None else a.azimuth
    elevation = elevation if a.elevation is None else a.elevation
    eye, at = fit(points, azimuth, elevation, fov, margin)
    w, h = (round(s * a.scale) for s in SIZE)
    for theme in a.themes:
        stage = Studio(a.spp, theme, azimuth)
        build(stage, theme)
        print(name, theme, "built", flush=True)
        stage.camera("still", 2 * w, 2 * h, fov, eye, at)
        rgba = np.clip(shrink(stage.shoot("still")), 0, 1)
        Image.fromarray((rgba * 255 + 0.5).astype(np.uint8)).save(
            a.out / f"{name}_{theme}.png", optimize=True
        )
        print(name, theme, "eye", np.round(eye, 3), "at", np.round(at, 3), flush=True)
    if record is not None:
        (a.out / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")


def vertices(path, at=None):
    """All vertices of a mesh file, moved by a pose."""
    import trimesh

    v = np.asarray(trimesh.load(path, force="mesh", process=False).vertices)
    return v if at is None else v @ at[:3, :3].T + at[:3, 3]


def smooth(mesh, angle=0.6):
    """Vertices, faces and normals that keep the edges sharper than ``angle`` radians.

    The normal of a corner is the mean, weighted by their angle there, of the faces around its vertex that are
    within the angle of its own face.
    """
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    span = max(np.ptp(v, axis=0).max(), 1e-9)
    _, point = np.unique(np.round(v / span * 1e5).astype(np.int64), axis=0, return_inverse=True)
    point = point.reshape(-1)[f].reshape(-1)  # position of every corner
    area = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    unit = area / np.maximum(np.linalg.norm(area, axis=1, keepdims=True), 1e-20)
    sides = v[f[:, [1, 2, 0]]] - v[f]
    sides /= np.maximum(np.linalg.norm(sides, axis=2, keepdims=True), 1e-20)
    wide = np.arccos(np.clip(-np.einsum("fci,fci->fc", sides, sides[:, [2, 0, 1]]), -1, 1)).reshape(
        -1
    )
    order = np.argsort(point, kind="stable")
    count = np.bincount(point)
    start = np.cumsum(count) - count
    # All pairs of a corner and a corner at the same position.
    size = count[point]
    mine = np.repeat(np.arange(len(point)), size)
    other = order[
        np.arange(len(mine))
        - np.repeat(np.cumsum(size) - size, size)
        + np.repeat(start[point], size)
    ]
    near = np.einsum("ij,ij->i", unit[mine // 3], unit[other // 3]) > np.cos(angle)
    normals = np.stack(
        [
            np.bincount(mine[near], wide[other[near]] * unit[other[near] // 3, k], len(point))
            for k in range(3)
        ],
        1,
    )
    normals += 1e-9 * unit[np.arange(len(point)) // 3]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    return v[f].reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3), normals


def solid(stage, mesh, surface, at=None, angle=0.6):
    v, f, n = smooth(mesh, angle)
    return stage.triangles(v, f, surface, at, n)


__all__ = [
    "CANDIDATE",
    "SIZE",
    "Studio",
    "arguments",
    "fit",
    "layout",
    "material",
    "render",
    "seat",
    "smooth",
    "solid",
    "vertices",
]
