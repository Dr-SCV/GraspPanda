"""A software renderer for point clouds and grasps.

It runs on a CPU without a display and is deterministic, which makes it usable in tests, in CI
and for documentation images. The cloud is drawn as a lit surface (:mod:`.surface`), each
grasp as a gripper of solid tubes, with soft shadows and ambient occlusion
(:mod:`.raster`). For interactive inspection use a real viewer; this module is for pictures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from grasppanda.structures import GraspGroup

from .raster import LightMaps, hemisphere, rasterize, trace_capsules
from .surface import build_surfaces, to_linear

__all__ = [
    "Camera",
    "SceneRenderer",
    "fit_camera",
    "gripper_segments",
    "orbit_cameras",
    "render",
    "save_gif",
    "score_colors",
]

#: Low score → high score, sRGB. Lightness falls and chroma rises along the ramp.
_SCORE_RAMP = np.array(
    [[157, 183, 211], [195, 167, 153], [225, 138, 85], [232, 100, 27]], dtype=np.float64
)
_TAIL = 0.04  # length of the stem drawn behind the palm, metres
_FOV = 38.0  # vertical field of view of the automatic view, degrees
#: The key light: degrees to the left of the sensor as the picture shows it, and above the floor.
_KEY_AZIMUTH, _KEY_ELEVATION = 55.0, 52.0
_KEY_LIGHTS, _SKY_LIGHTS = 24, 42
#: Shares of the light on an open, level surface; key and sky add up to 1 in each channel.
_KEY_COLOR = (0.56, 0.53, 0.49)
_SKY_COLOR = (0.44, 0.47, 0.51)
_BOUNCE_COLOR = (0.16, 0.16, 0.16)
_AMBIENT = 0.14  # light that reaches every surface
_EXPOSURE = 1.2  # a photograph holds the shading of its own light: brighten it


@dataclass(frozen=True)
class Camera:
    """A pinhole camera looking from ``eye`` at ``target``."""

    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray
    fov_degrees: float = 40.0

    def rotation(self) -> np.ndarray:
        """Rows are the camera's right, down and forward axes in world coordinates."""
        forward = self.target - self.eye
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, self.up)
        right = right / np.linalg.norm(right)
        down = np.cross(forward, right)
        return np.stack([right, down, forward])

    def project(self, points: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Return pixel coordinates ``(N, 2)`` and depth ``(N,)`` for an image of ``size``."""
        width, height = size
        local = (np.asarray(points, dtype=np.float64) - self.eye) @ self.rotation().T
        depth = local[:, 2]
        focal = 0.5 * height / np.tan(np.radians(self.fov_degrees) / 2.0)
        safe = np.where(depth > 1e-6, depth, 1e-6)
        pixels = np.stack(
            [focal * local[:, 0] / safe + width / 2.0, focal * local[:, 1] / safe + height / 2.0],
            axis=1,
        )
        return pixels, depth


def _default_camera(points: np.ndarray) -> Camera:
    """Look at the cloud from where a depth sensor at the origin saw it, slightly raised."""
    if len(points) == 0:
        return Camera(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))
    centre = np.median(points, axis=0)
    eye = centre * 0.12 + np.array([0.0, -0.12, 0.0]) * np.linalg.norm(centre)
    return Camera(eye=eye, target=centre, up=np.array([0.0, -1.0, 0.0]))


def fit_camera(
    points: np.ndarray,
    focus: np.ndarray | None = None,
    *,
    aspect: float = 4.0 / 3.0,
    coverage: float = 0.98,
    margin: float = 1.08,
) -> Camera:
    """The default view, moved along its line of sight until the subject fills the picture.

    Args:
        points: ``(N, 3)`` cloud in the camera frame of the sensor; it fixes the direction
            of view (from the sensor's side, slightly raised).
        focus: ``(M, 3)`` points the picture is about, for example grasp positions.
            Default: the cloud itself.
        aspect: Width over height of the picture.
        coverage: Share of the subject that has to be inside the picture.
        margin: Step back by this factor from the closest position that achieves it.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    base = _default_camera(points)
    subject = points if focus is None or len(focus) == 0 else np.asarray(focus, dtype=np.float64)
    if len(subject) == 0:
        return base
    direction = base.eye - base.target
    direction = direction / np.linalg.norm(direction)
    # Look at the middle of what the subject spans across the view, not at its median: a
    # subject that is dense on one side would otherwise leave the other half of the picture
    # empty. Along the line of sight the median stays, so the distance means the same.
    target = np.median(subject, axis=0)
    across = base.rotation()[:2]  # the picture's right and down, as rows
    spread = (subject - target) @ across.T
    low, high = np.percentile(
        spread, [100.0 * (1.0 - coverage) / 2.0, 100.0 * (1.0 + coverage) / 2.0], axis=0
    )
    target = target + (0.5 * (low + high)) @ across
    size = (round(1000 * aspect), 1000)

    def enough(distance: float) -> bool:
        camera = Camera(target + direction * distance, target, base.up, base.fov_degrees)
        pixels, depth = camera.project(subject, size)
        inside = (depth > 1e-3) & (pixels[:, 0] >= 0) & (pixels[:, 0] < size[0])
        inside &= (pixels[:, 1] >= 0) & (pixels[:, 1] < size[1])
        return inside.mean() >= coverage

    near, far = 0.02, 0.04
    while not enough(far) and far < 50.0:
        near, far = far, far * 2.0
    for _ in range(24):
        middle = 0.5 * (near + far)
        near, far = (near, middle) if enough(middle) else (middle, far)
    return Camera(target + direction * far * margin, target, base.up, base.fov_degrees)


def _frame(
    subject: np.ndarray,
    direction: np.ndarray,
    up: np.ndarray,
    *,
    aspect: float,
    fov_degrees: float,
    margin: float,
) -> Camera:
    """The closest camera in ``direction`` that has the whole subject in the picture."""
    target = np.median(subject, axis=0)
    tan_y = np.tan(np.radians(fov_degrees) / 2.0) / margin
    tan_x = tan_y * aspect
    distance = 1.0
    for _ in range(12):
        rotation = Camera(target + direction * distance, target, up).rotation()
        x, y, z = ((subject - target) @ rotation.T).T
        # Closest distance for a target that is moved so that the extremes touch both edges.
        depth = z + distance
        left, right = (x / depth).min(), (x / depth).max()
        top, bottom = (y / depth).min(), (y / depth).max()
        target = target + 0.5 * distance * (
            (left + right) * rotation[0] + (top + bottom) * rotation[1]
        )
        distance *= max((right - left) / (2.0 * tan_x), (bottom - top) / (2.0 * tan_y))
        distance = max(distance, 0.05)  # a subject without extent
    return Camera(target + direction * distance, target, up, fov_degrees)


def orbit_cameras(
    points: np.ndarray,
    frames: int = 36,
    *,
    swing_degrees: float = 28.0,
    base: Camera | None = None,
) -> list[Camera]:
    """Cameras swinging left and right around the cloud's centre.

    A single-view cloud has no back side, so a full turn would mostly show holes; a
    swing keeps the observed surfaces in view. ``base`` is the view at the middle of the
    swing; the default view of the cloud when omitted.
    """
    base = base or _default_camera(np.asarray(points, dtype=np.float64))
    offset = base.eye - base.target
    axis = base.up / np.linalg.norm(base.up)
    cameras = []
    for index in range(frames):
        angle = np.radians(swing_degrees) * np.sin(2.0 * np.pi * index / frames)
        cos, sin = np.cos(angle), np.sin(angle)
        rotated = offset * cos + np.cross(axis, offset) * sin + axis * (axis @ offset) * (1.0 - cos)
        cameras.append(Camera(base.target + rotated, base.target, base.up, base.fov_degrees))
    return cameras


def score_colors(scores: np.ndarray) -> np.ndarray:
    """Map scores to ``(G, 3)`` uint8 colours by rank: slate (lowest) to orange (highest)."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    if len(scores) == 1:  # the only grasp is the best one
        return _SCORE_RAMP[-1:].astype(np.uint8)
    rank = np.argsort(np.argsort(scores, kind="stable"), kind="stable") / max(len(scores) - 1, 1)
    position = rank * (len(_SCORE_RAMP) - 1)
    lower = np.clip(np.floor(position).astype(int), 0, len(_SCORE_RAMP) - 2)
    blend = (position - lower)[:, None]
    return (_SCORE_RAMP[lower] * (1 - blend) + _SCORE_RAMP[lower + 1] * blend).astype(np.uint8)


def gripper_segments(grasps: GraspGroup) -> np.ndarray:
    """Wire-frame of each gripper as ``(G, 4, 2, 3)`` line segments in the grasp's frame.

    Per grasp: left finger, right finger, palm, stem. Fingers reach ``depth`` past the
    grasp point along the approach axis and start ``depth_base`` behind it.
    """
    translation = grasps.translation.detach().cpu().numpy().astype(np.float64)
    rotation = grasps.rotation.detach().cpu().numpy().astype(np.float64)
    half = grasps.width.detach().cpu().numpy().astype(np.float64)[:, None] / 2.0
    depth = grasps.depth.detach().cpu().numpy().astype(np.float64)[:, None]
    back = np.full_like(depth, -grasps.gripper.depth_base)
    zero = np.zeros_like(depth)

    def local(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.concatenate([x, y, zero], axis=1)

    endpoints = np.stack(
        [
            np.stack([local(back, -half), local(depth, -half)], axis=1),
            np.stack([local(back, half), local(depth, half)], axis=1),
            np.stack([local(back, -half), local(back, half)], axis=1),
            np.stack([local(back - _TAIL, zero), local(back, zero)], axis=1),
        ],
        axis=1,
    )  # (G, 4, 2, 3) in the gripper frame
    return np.einsum("gij,gsej->gsei", rotation, endpoints) + translation[:, None, None, :]


class SceneRenderer:
    """A cloud and its best grasps, prepared once and drawn from any number of viewpoints.

    Surfaces, shadows and ambient occlusion do not depend on the viewpoint, so an animation
    costs little more than its first picture. The sizes of the surfaces suit dense clouds of a
    table top; a cloud of few points or of a whole room is drawn with less detail.

    Args:
        points: ``(N, 3)`` in the frame of the sensor (x right, y down, z forward), meters.
        colors: ``(N, 3)`` uint8 or float in ``[0, 1]``; a neutral clay when omitted.
        grasps: Grasps in the same frame.
        intrinsics: ``(3, 3)`` camera matrix of the depth image that ``points`` comes from. With
            it the image is triangulated; without it the points are drawn as blended discs.
        top_k: Number of grasps to draw; ``None`` draws all.
        point_size: Size of the discs; 2 closes the surface of an evenly sampled cloud.
        line_width: Thickness of the grippers; 3 is a tube of 5 mm for the best grasp.
    """

    def __init__(
        self,
        points: np.ndarray,
        colors: np.ndarray | None = None,
        grasps: GraspGroup | None = None,
        *,
        intrinsics: np.ndarray | None = None,
        top_k: int | None = 50,
        point_size: int = 2,
        line_width: int = 3,
    ) -> None:
        chosen = None
        if grasps is not None and len(grasps):
            chosen = grasps.sort_by_score()
            chosen = chosen if top_k is None else chosen[:top_k]
        segments = np.zeros((0, 4, 2, 3))
        if chosen is not None and len(chosen):
            segments = gripper_segments(chosen)
        self.stage, self.solid, self.floor, self._above = build_surfaces(
            points,
            colors,
            segments.reshape(-1, 3),
            intrinsics=intrinsics,
            disc_scale=point_size / 2.0,
        )

        self._tubes = self.stage.points(segments.reshape(-1, 3)).reshape(-1, 2, 3)
        # The best grasp is the thickest; the others get thinner with their rank.
        count = len(segments)
        rank = np.arange(count) / max(count - 1, 1)
        radii = (0.0021 - 0.0008 * rank) * line_width / 3.0
        radii[:1] = 0.0030 * line_width / 3.0
        self._radii = np.repeat(radii, 4)
        # The first third is solid; the others get more transparent, down to a faint glass.
        opacity = np.where(rank <= 1 / 3, 1.0, 0.9 - 0.6 * (rank - 1 / 3))
        self._opacity = torch.from_numpy(np.repeat(opacity, 4)).float()
        scores = np.zeros(0) if chosen is None else chosen.score.detach().cpu().numpy()
        self._tint = torch.from_numpy(np.repeat(to_linear(score_colors(scores)), 4, axis=0))
        self._light()

    # ---------------------------------------------------------------------------- light

    def _light(self) -> None:
        """Bake the light on the surfaces."""
        middle = self._above.mean(axis=0) if len(self._above) else np.zeros(3)
        front = self.stage.viewpoint[:2] - middle[:2]
        if np.linalg.norm(front) < 0.1 * abs(self.stage.viewpoint[2]):
            front = self._front()
        key = np.arctan2(front[1], front[0]) - np.radians(_KEY_AZIMUTH)
        lift = np.radians(_KEY_ELEVATION)
        self._key = np.array([np.cos(key) * np.cos(lift), np.sin(key) * np.cos(lift), np.sin(lift)])
        up = np.array([0.0, 0.0, 1.0])
        sun = hemisphere(_KEY_LIGHTS, self._key, half_angle=7.0)
        sky = hemisphere(_SKY_LIGHTS, up, half_angle=88.0 if self.floor is not None else 130.0)
        weights = np.zeros((len(sun) + len(sky), 2))
        weights[: len(sun), 0] = 1.0 / np.maximum(sun @ up, 1e-3).sum()
        weights[len(sun) :, 1] = 1.0 / np.maximum(sky @ up, 0.0).sum()

        occluders = [self._tube_points()]
        if self.solid is not None:
            occluders.append(self.solid.vertices)
        self._maps = LightMaps(
            np.concatenate([sun, sky]), weights, torch.cat(occluders), smooth=len(sun)
        )

        self._lit = torch.zeros(0, 3)
        if self.solid is not None:
            light = self._shade(self.solid.vertices, self.solid.normals, wrap=0.15)
            self._lit = _EXPOSURE * self.solid.albedo * light
        if self.floor is not None:
            floor = self.floor
            rows, columns = floor.opacity.shape
            step = max(1, round(0.003 / floor.texel))
            y, x = np.mgrid[0 : rows + step : step, 0 : columns + step : step].astype(np.float32)
            where = np.stack(
                [
                    floor.corner[0] + x.ravel() * floor.texel,
                    floor.corner[1] + y.ravel() * floor.texel,
                    np.zeros(x.size),
                ],
                axis=1,
            )
            normal = torch.tensor([[0.0, 0.0, 1.0]]).expand(len(where), 3)
            shade = self._shade(torch.from_numpy(where).float(), normal, wrap=0.0)
            shade = shade.reshape(*x.shape, 3).numpy()
            # An all but open floor counts as open, so that the page keeps its color.
            shade = np.minimum(ndimage.gaussian_filter(shade, (0.8, 0.8, 0)) / 0.975, 1.0)
            self._floor_light = (step, torch.from_numpy(shade))
            texture = np.concatenate([floor.albedo, floor.opacity[..., None]], axis=2)
            self._floor_texture = torch.from_numpy(texture).float()

    def _shade(
        self, points: torch.Tensor, normals: torch.Tensor, *, wrap: float, stride: int = 1
    ) -> torch.Tensor:
        """Light ``(P, 3)`` that arrives at surface points; 1 on an open, level surface."""
        key, sky = self._maps.light(points, normals, wrap=wrap, stride=stride).unbind(dim=1)
        bounce = 0.5 - 0.5 * normals[:, 2]
        light = (
            key[:, None] * torch.tensor(_KEY_COLOR)
            + sky[:, None] * torch.tensor(_SKY_COLOR)
            + bounce[:, None] * torch.tensor(_BOUNCE_COLOR)
        )
        return _AMBIENT + (1.0 - _AMBIENT) * light

    def _tube_points(self) -> torch.Tensor:
        """Points on the grippers, dense enough to cast a closed shadow."""
        rings = [np.zeros((0, 3))]
        for (a, b), radius, opacity in zip(self._tubes, self._radii, self._opacity):
            if opacity < 1.0:
                continue
            axis = b - a
            length = np.linalg.norm(axis)
            axis = axis / max(length, 1e-9)
            side = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
            side /= max(np.linalg.norm(side), 1e-9)  # a gripper of width 0 has no palm
            other = np.cross(axis, side)
            angle = np.arange(10) * (2.0 * np.pi / 10)
            ring = radius * (np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * other)
            along = np.linspace(0.0, length, max(2, int(np.ceil(length / 0.0012))))
            rings.append((a + along[:, None, None] * axis + ring).reshape(-1, 3))
        return torch.from_numpy(np.concatenate(rings)).float()

    # ---------------------------------------------------------------------------- views

    def _front(self) -> np.ndarray:
        """Floor direction of the bottom of the sensor's image, for a sensor straight above."""
        front = self.stage.axes[:2, 1]
        length = np.linalg.norm(front)
        return front / length if length > 1e-6 else np.array([0.0, -1.0])

    def camera(self, *, aspect: float = 4.0 / 3.0, margin: float = 1.06) -> Camera:
        """A view of all objects and grasps from the side of the sensor, upright on the floor.

        Args:
            aspect: Width over height of the picture.
            margin: Room around the subject; 1 lets it touch the edges of the picture.
        """
        room = 0.006 * np.concatenate([np.eye(3), -np.eye(3)])  # the tubes have a thickness
        ends = (self._tubes.reshape(-1, 1, 3) + room).reshape(-1, 3)
        subject = np.concatenate([self._above, ends])
        if len(subject) == 0:
            return _default_camera(np.zeros((0, 3)))
        low, high = np.percentile(subject, [1.0, 99.0], axis=0)
        toward = self.stage.viewpoint - 0.5 * (low + high)
        across = float(np.hypot(toward[0], toward[1]))
        elevation = np.degrees(np.arctan2(toward[2], across))
        if self.floor is not None:
            elevation = float(np.clip(elevation + 2.0, 35.0, 68.0))
        front = toward[:2] / across if across > 0.1 * abs(toward[2]) else self._front()
        lift = np.radians(elevation)
        direction = np.array([*(front * np.cos(lift)), np.sin(lift)])
        axes = self.stage.axes
        return _frame(
            subject @ axes + self.stage.origin,
            direction @ axes,
            np.array([0.0, 0.0, 1.0]) @ axes,
            aspect=aspect,
            fov_degrees=_FOV,
            margin=margin,
        )

    def draw(
        self,
        camera: Camera | None = None,
        *,
        size: tuple[int, int] = (960, 720),
        background: tuple[int, int, int] = (255, 255, 255),
        supersample: int = 2,
    ) -> Image.Image:
        """The picture from ``camera`` (default: :meth:`camera`) as an RGB image of ``size``."""
        camera = camera or self.camera(aspect=size[0] / size[1])
        width, height = size[0] * supersample, size[1] * supersample
        focal = 0.5 * height / float(np.tan(np.radians(camera.fov_degrees) / 2.0))
        turn = camera.rotation() @ self.stage.axes.T  # stage to camera
        eye = self.stage.points(np.asarray(camera.eye)[None])[0]
        to_camera = torch.from_numpy(turn).float()
        origin = torch.from_numpy(eye).float()

        color = torch.from_numpy(to_linear(np.array(background, dtype=np.uint8))).repeat(
            height * width, 1
        )
        near = torch.zeros(height * width)
        if self.floor is not None:
            self._draw_floor(color, near, turn, eye, focal, (width, height))
        if self.solid is not None:
            local = (self.solid.vertices - origin) @ to_camera.T
            depth = local[:, 2]
            ahead = depth > 1e-3
            safe = torch.where(ahead, depth, torch.ones_like(depth))
            xy = focal * local[:, :2] / safe[:, None] + torch.tensor([width / 2.0, height / 2.0])
            inverse = torch.where(ahead, 1.0 / safe, torch.zeros_like(safe))
            pixel, face, weight, front = rasterize(xy, inverse, self.solid.faces, (width, height))
            values = (self._lit[self.solid.faces[face]] * weight[:, :, None]).sum(dim=1)
            seen = front > near[pixel]
            color[pixel[seen]], near[pixel[seen]] = values[seen], front[seen]
        ends = (self._tubes - eye) @ turn.T
        solid = self._opacity.numpy() >= 1.0
        for group in (np.flatnonzero(solid), np.flatnonzero(~solid)):
            pixel, tube, normal, front = trace_capsules(
                ends[group, 0], ends[group, 1], self._radii[group], focal, (width, height)
            )
            seen = front > near[pixel]
            pixel, normal, front = pixel[seen], normal[seen], front[seen]
            tube = torch.from_numpy(group)[tube[seen]]
            paint = self._shade_tubes(
                pixel, tube, normal, front, to_camera, origin, focal, (width, height)
            )
            share = self._opacity[tube][:, None]
            color[pixel] = paint * share + color[pixel] * (1.0 - share)
            near[pixel] = front

        image = Image.fromarray(_to_srgb(color).reshape(height, width, 3).numpy())
        if supersample > 1:
            image = image.resize(size, Image.LANCZOS)
        return image

    def _rays(self, pixel: torch.Tensor, focal: float, size: tuple[int, int]) -> torch.Tensor:
        width, height = size
        x = (pixel % width + 0.5 - width / 2.0) / focal
        y = (torch.div(pixel, width, rounding_mode="floor") + 0.5 - height / 2.0) / focal
        return torch.stack([x, y, torch.ones_like(x)], dim=1)

    def _draw_floor(self, color, near, turn, eye, focal, size) -> None:
        """The floor: a ray hits it at a point, whose color and light are looked up."""
        floor = self.floor
        rays = self._rays(torch.arange(size[0] * size[1]), focal, size)
        down = rays @ torch.from_numpy(turn[:, 2]).float()
        inverse = -down / float(eye[2])
        hit = torch.nonzero(inverse > 1e-6).flatten() if eye[2] > 0 else torch.zeros(0).long()
        inverse = inverse[hit]
        across = rays[hit] @ torch.from_numpy(turn[:, :2]).float()
        place = across / inverse[:, None] + torch.from_numpy(eye[:2]).float()
        cell = (place - torch.from_numpy(floor.corner).float()) / floor.texel
        rows, columns = floor.opacity.shape
        inside = ((cell >= 0) & (cell < torch.tensor([columns - 1.0, rows - 1.0]))).all(dim=1)
        near[hit] = inverse
        hit, cell = hit[inside], cell[inside]
        value = _bilinear(self._floor_texture, cell)
        step, light = self._floor_light
        light = _bilinear(light, cell / step)
        # Where the table has faded out, the page itself catches the shadow.
        shown = value[:, 3:]
        color[hit] = (value[:, :3] * shown + color[hit] * (1.0 - shown)) * light

    def _shade_tubes(self, pixel, tube, normal, front, to_camera, origin, focal, size):
        """Satin paint: soft light, a highlight of the key light and a brighter rim."""
        ray = self._rays(pixel, focal, size)
        where = (ray / front[:, None]) @ to_camera + origin
        normal = normal @ to_camera
        view = -(ray / ray.norm(dim=1, keepdim=True)) @ to_camera
        light = self._shade(where, normal, wrap=0.25, stride=3)
        half = view + torch.from_numpy(self._key).float()
        half = half / half.norm(dim=1, keepdim=True)
        shine = 0.35 * (normal * half).sum(dim=1).clamp(min=0) ** 60
        rim = 0.10 * (1.0 - (normal * view).sum(dim=1).clamp(0, 1)) ** 3
        return self._tint[tube] * light + (shine + rim)[:, None]


def _bilinear(texture: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Sample ``(H, W, C)`` at ``(P, 2)`` positions ``(x, y)`` in texels."""
    rows, columns, channels = texture.shape
    x = cell[:, 0].clamp(0, columns - 1.001)
    y = cell[:, 1].clamp(0, rows - 1.001)
    x0, y0 = x.floor(), y.floor()
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    index = y0.long() * columns + x0.long()
    flat = texture.reshape(-1, channels)
    above = flat[index] * (1 - fx) + flat[index + 1] * fx
    below = flat[index + columns] * (1 - fx) + flat[index + columns + 1] * fx
    return above * (1 - fy) + below * fy


def _to_srgb(color: torch.Tensor) -> torch.Tensor:
    c = color.clamp(0.0, 1.0)
    c = torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=1e-9) ** (1 / 2.4) - 0.055)
    return (c * 255.0).round().to(torch.uint8)


def render(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    grasps: GraspGroup | None = None,
    *,
    camera: Camera | None = None,
    size: tuple[int, int] = (960, 720),
    top_k: int | None = 50,
    point_size: int = 2,
    line_width: int = 3,
    background: tuple[int, int, int] = (255, 255, 255),
    supersample: int = 2,
    intrinsics: np.ndarray | None = None,
) -> Image.Image:
    """Draw the surface of a cloud and the ``top_k`` highest-scoring grasps as solid grippers.

    For several viewpoints of one scene use :class:`SceneRenderer`, which prepares it once.

    Args:
        points: ``(N, 3)`` in the same frame as the grasps.
        colors: ``(N, 3)`` uint8 or float in ``[0, 1]``; a neutral clay when omitted.
        grasps: Grasps to draw, colored by score rank (slate low, orange high).
        camera: Viewpoint; chosen automatically for a camera-frame cloud when omitted.
        size: ``(width, height)`` of the returned image.
        top_k: Number of grasps to draw; ``None`` draws all.
        point_size: Size of the discs of a cloud without ``intrinsics``.
        line_width: Thickness of the grippers.
        background: sRGB color of the page.
        supersample: Render at this multiple of ``size`` and scale down, for smooth edges.
        intrinsics: ``(3, 3)`` camera matrix of the depth image that the cloud comes from.
    """
    scene = SceneRenderer(
        points,
        colors,
        grasps,
        intrinsics=intrinsics,
        top_k=top_k,
        point_size=point_size,
        line_width=line_width,
    )
    return scene.draw(camera, size=size, background=background, supersample=supersample)


def _shared_palette(frames: Sequence[Image.Image]) -> Image.Image:
    """A palette image with white and 255 colors for all frames.

    A color counts by the square root of its area: otherwise the many shades of the floor would
    leave none for a small object.
    """
    some = frames[:: max(1, len(frames) // 4)]
    pixels = np.concatenate([np.asarray(frame.convert("RGB")).reshape(-1, 3) for frame in some])
    bins = pixels.astype(np.int64) >> 2
    _, first, count = np.unique(
        (bins[:, 0] << 12) + (bins[:, 1] << 6) + bins[:, 2], return_index=True, return_counts=True
    )
    colors = np.repeat(pixels[first], np.ceil(np.sqrt(count)).astype(int), axis=0)
    reduced = Image.fromarray(colors[None]).quantize(255, method=Image.MEDIANCUT, kmeans=1)
    entries = np.array(reduced.getpalette()).reshape(-1, 3)[:255]
    entries[entries.min(axis=1) > 246] = 255  # nothing next to white, so that the page is white
    palette = Image.new("P", (1, 1))
    palette.putpalette([255, 255, 255, *entries.ravel().tolist()])
    return palette


def save_gif(frames: Sequence[Image.Image], path: str | Path, *, duration_ms: int = 80) -> Path:
    """Write frames as a looping GIF with one shared palette, so colours do not flicker."""
    if not frames:
        raise ValueError("save_gif() needs at least one frame")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    palette = _shared_palette(frames)
    quantised = [
        frame.convert("RGB").quantize(palette=palette, dither=Image.NONE) for frame in frames
    ]
    quantised[0].save(
        path,
        save_all=True,
        append_images=quantised[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return path
