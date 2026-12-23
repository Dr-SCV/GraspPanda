"""A path-traced studio for grasp scenes, on SAPIEN.

The floor is a shadow catcher: :meth:`Stage.shoot` returns a transparent picture that holds the
objects, the arm, the grippers and their shadow, so that it can stand on any page color. The
light is a large softbox in front, a cool rim light behind and a dim ambient term.

SAPIEN is not a dependency of GraspPanda. ``pip install sapien`` in an environment with an
NVIDIA GPU is enough. World frame: z up, table top at z = 0. Lengths are in meters.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

R = sapien.render

#: Distance from the frame of the Panda hand to the finger tips along the approach axis.
TIP = 0.1124
SLATE, ORANGE = "#5b86b5", "#e8641b"

#: Lights are (position, target, color, half size). ``shadow`` and ``strength`` set the color and
#: the density of the shadow on the absent floor.
LOOKS = {
    "light": {
        "floor": "#dfe4ea",
        "ambient": [0.20, 0.21, 0.23],
        "exposure": 1.0,
        "shadow": (0.09, 0.14, 0.22),
        "strength": 1.05,
        "lights": [
            ([1.3, -1.3, 2.3], [0.0, 0.1, 0.0], [62.0, 59.0, 55.0], 0.30),
            ([-1.9, 1.5, 2.1], [-0.2, 0.1, 0.3], [8.0, 8.6, 9.6], 0.60),
        ],
    },
    "dark": {
        "floor": "#20262e",
        "ambient": [0.055, 0.062, 0.075],
        "exposure": 1.0,
        "shadow": (0.02, 0.025, 0.035),
        "strength": 1.25,
        "lights": [
            ([1.3, -1.3, 2.3], [0.0, 0.1, 0.0], [44.0, 41.0, 37.0], 0.30),
            ([-1.7, 1.6, 1.9], [-0.2, 0.1, 0.3], [20.0, 23.0, 28.0], 0.60),
        ],
    },
}


def linear(color: str) -> np.ndarray:
    """Linear RGB of an sRGB hex color."""
    c = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def material(color, rough=0.5, specular=0.5, metallic=0.0, glow=0.0):
    c = linear(color) if isinstance(color, str) else np.asarray(color, float)
    m = R.RenderMaterial(
        base_color=[*map(float, c), 1.0], roughness=rough, specular=specular, metallic=metallic
    )
    if glow:
        m.set_emission([*map(float, c * glow), 1.0])
    return m


def pose(matrix: np.ndarray) -> sapien.Pose:
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
    return sapien.Pose(np.asarray(matrix[:3, 3], np.float32), q)


def look_at(eye, at) -> np.ndarray:
    """Camera pose with SAPIEN axes: x forward, y left, z up."""
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    x = (at - eye) / np.linalg.norm(at - eye)
    y = np.cross([0, 0, 1], x)
    y /= np.linalg.norm(y)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, y, np.cross(x, y)], 1)
    m[:3, 3] = eye
    return m


def tone(hdr: np.ndarray, exposure: float) -> np.ndarray:
    """Filmic curve with a soft shoulder, then the sRGB transfer function; output in 0–1."""
    x = np.maximum(np.nan_to_num(hdr), 0) * exposure
    lum = (x @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]

    def curve(v):
        return v * (1 + v / 6.25) / (1 + v)

    y = np.clip(0.65 * curve(x) + 0.35 * x * curve(lum) / np.maximum(lum, 1e-6), 0, 1)
    return np.where(
        y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 1e-9), 1 / 2.4) - 0.055
    )


class Stage:
    """A scene, its lights and its cameras."""

    def __init__(self, spp: int = 64, depth: int = 6, theme: str = "light"):
        look = LOOKS[theme]
        R.set_camera_shader_dir("rt")
        R.set_ray_tracing_samples_per_pixel(spp)
        R.set_ray_tracing_path_depth(depth)
        R.set_ray_tracing_denoiser("optix")
        self.scene = sapien.Scene()
        self.look = look
        self.cameras: dict[str, object] = {}
        self.empty: dict[str, np.ndarray] = {}
        self.subjects: list = []
        self.marks: list = []
        self.floor = self._entity(
            R.RenderShapeBox([12, 12, 0.02], material(look["floor"], 0.85, 0.2))
        )
        self.floor.set_pose(sapien.Pose([0, 0, -0.02]))
        self.subjects.clear()
        self.scene.set_ambient_light(look["ambient"])
        for eye, at, color, half in look["lights"]:
            self.light(eye, at, color, half)

    def light(self, eye, at, color, half):
        self.scene.add_area_light_for_ray_tracing(pose(look_at(eye, at)), color, half, half)

    def _entity(self, *shapes):
        entity, body = sapien.Entity(), R.RenderBodyComponent()
        for shape in shapes:
            body.attach(shape)
        entity.add_component(body)
        self.scene.add_entity(entity)
        self.subjects.append(entity)
        return entity

    # -- subjects ---------------------------------------------------------------------------
    def mesh(self, path, at=None, surface=None):
        """A mesh file with its own texture, or with one material."""
        shape = (
            R.RenderShapeTriangleMesh(str(path))
            if surface is None
            else R.RenderShapeTriangleMesh(str(path), [1, 1, 1], surface)
        )
        entity = self._entity(shape)
        if at is not None:
            entity.set_pose(pose(np.asarray(at)))
        return entity

    def triangles(self, vertices, faces, surface, at=None, normals=None):
        v, f = np.asarray(vertices, np.float32), np.asarray(faces, np.uint32)
        if normals is None:
            v, f = v[f].reshape(-1, 3), np.arange(3 * len(f), dtype=np.uint32).reshape(-1, 3)
            n = np.cross(v[1::3] - v[0::3], v[2::3] - v[0::3])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            normals = np.repeat(n, 3, axis=0)
        uv = np.zeros((len(v), 2), np.float32)
        entity = self._entity(
            R.RenderShapeTriangleMesh(v, f, np.asarray(normals, np.float32), uv, surface)
        )
        if at is not None:
            entity.set_pose(pose(np.asarray(at)))
        return entity

    def box(self, half, at, surface):
        entity = self._entity(R.RenderShapeBox(np.asarray(half, np.float32), surface))
        entity.set_pose(pose(at) if np.shape(at) == (4, 4) else sapien.Pose(at))
        return entity

    def tote(self, center, width=0.17, height=0.07, wall=0.006, color="#8fa6c0"):
        """An open box; ``width`` is half of its inner side."""
        c, w, h, t = np.asarray(center, float), width, height, wall
        m = material(color, 0.4, 0.5)
        for half, off in (
            ([w, w, t / 2], [0, 0, t / 2]),
            ([w + t, t / 2, h], [0, w, h]),
            ([w + t, t / 2, h], [0, -w, h]),
            ([t / 2, w, h], [w, 0, h]),
            ([t / 2, w, h], [-w, 0, h]),
        ):
            self.box(half, c + off, m)

    def robot(self, urdf, links=None) -> dict[str, object]:
        """The links of a URDF as separate bodies; the caller sets their poses."""
        folder, bodies = Path(urdf).parent, {}
        for link in ET.parse(urdf).getroot().findall("link"):
            name = link.get("name")
            if links is not None and name not in links:
                continue
            builder = self.scene.create_actor_builder()
            for visual in link.findall("visual"):
                m, origin = np.eye(4), visual.find("origin")
                if origin is not None:
                    m[:3, 3] = [float(x) for x in (origin.get("xyz") or "0 0 0").split()]
                    rpy = [float(x) for x in (origin.get("rpy") or "0 0 0").split()]
                    m[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
                mesh = visual.find("geometry").find("mesh")
                scale = [float(x) for x in (mesh.get("scale") or "1 1 1").split()]
                file = str(folder / mesh.get("filename"))
                extra = (
                    {"material": material("#9aa0a6", 0.35, 0.5, 0.6)}
                    if file.endswith(".stl")
                    else {}
                )
                builder.add_visual_from_file(file, pose=pose(m), scale=scale, **extra)
            bodies[name] = builder.build_kinematic(name=name)
            self.subjects.append(bodies[name])
        return bodies

    # -- grasps -----------------------------------------------------------------------------
    def grasp(self, hand, width, color=SLATE, radius=0.0016, glow=0.35, finger=0.044, stem=0.05):
        """A gripper of round bars. ``hand``: pose of the Panda hand (z approach, y closing)."""
        surface, w, back = material(color, 0.35, 0.5, glow=glow), width / 2, TIP - finger
        spans = (
            ([0, w, back], [0, w, TIP]),
            ([0, -w, back], [0, -w, TIP]),
            ([0, -w, back], [0, w, back]),
            ([0, 0, back - stem], [0, 0, back]),
        )
        for a, b in spans:
            self.marks.append(self.bar(a, b, radius, surface, np.asarray(hand, float)))

    def bar(self, a, b, radius, surface, frame=None):
        """A capsule between two points."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        x = b - a
        length = np.linalg.norm(x)
        x /= length
        y = np.cross(x, [0, 0, 1] if abs(x[2]) < 0.9 else [0, 1, 0])
        y /= np.linalg.norm(y)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([x, y, np.cross(x, y)], 1), (a + b) / 2
        entity = self._entity(R.RenderShapeCapsule(radius, length / 2, surface))
        entity.set_pose(pose(m if frame is None else frame @ m))
        return entity

    def clear_grasps(self):
        for entity in self.marks:
            self.scene.remove_entity(entity)
            self.subjects.remove(entity)
        self.marks = []

    # -- pictures ---------------------------------------------------------------------------
    def camera(self, name, width, height, fov, eye, at):
        """``fov`` is the vertical field of view in radians."""
        camera = self.scene.add_camera(name, width, height, fov, 0.01, 60.0)
        camera.entity.set_pose(pose(look_at(eye, at)))
        self.cameras[name] = camera
        self.empty.pop(name, None)
        return camera

    def _hdr(self, name):
        self.scene.update_render()
        camera = self.cameras[name]
        camera.take_picture()
        return np.asarray(camera.get_picture("HdrColor")[..., :3], np.float32)

    def _empty(self, name):
        """The bare floor. A hidden body still casts a shadow, so the subjects are moved away."""
        poses = [entity.get_pose() for entity in self.subjects]
        for entity in self.subjects:
            entity.set_pose(sapien.Pose([0, 0, -500.0]))
        hdr = self._hdr(name)
        for entity, at in zip(self.subjects, poses, strict=True):
            entity.set_pose(at)
        return hdr

    def shoot(self, name):
        """Straight-alpha RGBA in 0–1: opaque subjects, and their shadow on an absent floor."""
        full = self._hdr(name)
        ids = np.asarray(self.cameras[name].get_picture("Segmentation"))
        floor = ids[..., 1] == self.floor.per_scene_id
        if name not in self.empty:
            self.empty[name] = self._empty(name)
        weights = np.array([0.2126, 0.7152, 0.0722], np.float32)
        ratio = (full @ weights) / np.maximum(self.empty[name] @ weights, 1e-6)
        out = np.empty((*full.shape[:2], 4), np.float32)
        out[..., :3] = np.where(
            floor[..., None],
            np.array(self.look["shadow"], np.float32),
            tone(full, self.look["exposure"]),
        )
        dark = np.clip((1 - ratio - 0.012) / 0.988, 0, 1) * self.look["strength"]
        out[..., 3] = np.where(floor, np.clip(dark, 0, 1), np.where(ids[..., 1] == 0, 0.0, 1.0))
        return out


def shrink(rgba: np.ndarray, factor: int = 2) -> np.ndarray:
    """Average ``factor``² pixels with premultiplied alpha."""
    h, w = rgba.shape[0] // factor, rgba.shape[1] // factor
    a = rgba[: h * factor, : w * factor, 3:]
    p = np.concatenate([rgba[: h * factor, : w * factor, :3] * a, a], -1)
    p = p.reshape(h, factor, w, factor, 4).mean((1, 3))
    return np.concatenate([p[..., :3] / np.maximum(p[..., 3:], 1e-6), p[..., 3:]], -1)
