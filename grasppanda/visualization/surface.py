"""Surfaces for the pictures of :mod:`.render`, from one depth image or one point cloud.

A cloud from a depth image is put back on its pixel grid and triangulated; a triangle that
spans a jump in depth is left out. Any other cloud is first drawn into a depth image from the
position of the sensor, with discs sized by the spacing of the points. The largest plane below
the points, if there is one, becomes the floor: a flat, textured rectangle without the gaps
that the objects leave in the view of the sensor.

What the sensor did not see is completed for the picture only: the floor continues below and
behind the objects, and the far side of an object is closed down to the floor where the
observed surface hides it. Predictions and saved arrays are not affected.

Coordinates: the *stage* frame has the floor at z = 0 with z up; without a floor, z is
opposite to the y axis of the camera. Lengths are in meters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .raster import splat

__all__ = ["Floor", "Mesh", "Stage", "build_surfaces", "to_linear"]

#: Albedo of a cloud without colors, linear RGB: a light clay for objects, near white below.
_CLAY = (0.52, 0.58, 0.65)
_CLAY_FLOOR = (0.86, 0.885, 0.91)
#: Pixels of a depth image that are triangulated at most; a larger image is subsampled.
_GRID_PIXELS = 1_000_000
#: Points of a cloud without a pixel grid that are used at most.
_CLOUD_POINTS = 200_000
#: Share of the table's own color; the rest is white, so that objects and grasps stand out.
_TABLE_TONE = 0.38


@dataclass(frozen=True)
class Stage:
    """The rigid transform from the frame of the cloud to the stage frame."""

    origin: np.ndarray
    axes: np.ndarray  # rows: stage x, y and z in the frame of the cloud
    has_floor: bool
    viewpoint: np.ndarray  # stage position from which the surfaces were seen

    def points(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points, dtype=np.float64) - self.origin) @ self.axes.T


@dataclass(frozen=True)
class Mesh:
    """What stands on the floor, in the stage frame."""

    vertices: torch.Tensor  # (V, 3)
    normals: torch.Tensor  # (V, 3)
    albedo: torch.Tensor  # (V, 3), linear RGB
    faces: torch.Tensor  # (F, 3)


@dataclass(frozen=True)
class Floor:
    """A textured rectangle at z = 0. ``opacity`` fades to 0 where the table ends."""

    corner: np.ndarray  # stage (x, y) of the center of texel (0, 0)
    texel: float
    albedo: np.ndarray  # (H, W, 3), linear RGB; row = y
    opacity: np.ndarray  # (H, W)


def to_linear(colors: np.ndarray) -> np.ndarray:
    """sRGB, uint8 or float in ``[0, 1]``, to linear RGB (float32)."""
    colors = np.asarray(colors)
    c = colors.astype(np.float32) / (255.0 if colors.dtype == np.uint8 else 1.0)
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


# ------------------------------------------------------------------------------ floor


def _find_stage(points: np.ndarray, viewpoint: np.ndarray, tolerance: float = 0.004) -> Stage:
    """The stage frame of a cloud: on its largest plane, if that is a table below the rest."""

    def stage(origin: np.ndarray, axes: np.ndarray, has_floor: bool) -> Stage:
        return Stage(origin, axes, has_floor, axes @ (viewpoint - origin))

    free = stage(np.zeros(3), np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]), False)
    if len(points) < 200:
        return free
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(len(points), 6000), replace=False)]
    corners = sample[rng.integers(0, len(sample), size=(400, 3))]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normals, axis=1)
    usable = length > 1e-6
    normals, anchors = normals[usable] / length[usable, None], corners[usable, 0]
    if len(normals) == 0:
        return free
    heights = sample @ normals.T - (normals * anchors).sum(axis=1)
    best = int((np.abs(heights) < tolerance).sum(axis=0).argmax())
    normal, anchor = normals[best], anchors[best]
    for _ in range(4):
        near = sample[np.abs((sample - anchor) @ normal) < tolerance]
        if len(near) < 3:
            return free
        anchor = near.mean(axis=0)
        normal = np.linalg.svd(near - anchor, full_matrices=False)[2][2]
    toward = viewpoint - anchor
    normal = normal if normal @ toward > 0 else -normal
    height = (sample - anchor) @ normal
    seen_from = normal @ toward / max(np.linalg.norm(toward), 1e-9)
    share = (np.abs(height) < tolerance).mean()
    if share < 0.15 or (height < -0.015).mean() > 0.15 or seen_from < 0.15:
        return free
    x = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    x = _unit(x)
    return stage(anchor, np.stack([x, np.cross(normal, x), normal]), True)


def _fill(texture: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Continue the known texels smoothly over the unknown ones, coarse to fine."""
    if known.all() or not known.any():
        return texture
    weight = known.astype(np.float32)
    levels = [(texture * weight[..., None], weight)]
    while min(levels[-1][1].shape) > 2:
        value, weight = levels[-1]
        pad = [(0, value.shape[0] % 2), (0, value.shape[1] % 2)]
        value, weight = np.pad(value, [*pad, (0, 0)]), np.pad(weight, pad)
        half = (value.shape[0] // 2, value.shape[1] // 2)
        value = value.reshape(half[0], 2, half[1], 2, 3).sum(axis=(1, 3))
        weight = weight.reshape(half[0], 2, half[1], 2).sum(axis=(1, 3))
        scale = np.minimum(1.0, 1.0 / np.maximum(weight, 1e-9))
        levels.append((value * scale[..., None], weight * scale))
    value, weight = levels[-1]
    mean = value.sum(axis=(0, 1)) / max(weight.sum(), 1e-9)
    filled = value + (1.0 - weight)[..., None] * mean
    for value, weight in reversed(levels[:-1]):
        rows, columns = weight.shape
        grid = np.meshgrid(
            (np.arange(rows) - 0.5) / 2.0, (np.arange(columns) - 0.5) / 2.0, indexing="ij"
        )
        coarse = np.stack(
            [
                ndimage.map_coordinates(filled[..., c], grid, order=1, mode="nearest")
                for c in range(3)
            ],
            axis=-1,
        )
        filled = value + (1.0 - weight)[..., None] * coarse
    return filled.astype(np.float32)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _hull_distance(points: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Approximate distance of a grid to the convex hull of ``(N, 2)`` points, 0 inside."""
    try:
        planes = ConvexHull(points).equations
    except (QhullError, ValueError):
        center = points.mean(axis=0)
        return np.hypot(x - center[0], y - center[1])
    distance = np.full(x.shape, -np.inf)
    for a, b, c in planes:
        distance = np.maximum(distance, a * x + b * y + c)
    return np.maximum(distance, 0.0)


def _build_floor(
    table: np.ndarray,
    albedo: np.ndarray | None,
    objects: np.ndarray,
    subject: np.ndarray,
    spacing: float,
) -> Floor:
    """The floor under a scene.

    Args:
        table: ``(N, 2)`` stage positions of the points on the table.
        albedo: ``(N, 3)`` linear colors of these points, if known.
        objects: ``(M, 2)`` positions of the points above the table.
        subject: ``(K, 2)`` positions around which the table is shown.
        spacing: Distance between neighboring table points.
    """
    margin = 0.25
    low = np.minimum(table.min(axis=0), subject.min(axis=0)) - margin
    high = np.maximum(table.max(axis=0), subject.max(axis=0)) + margin
    texel = max(0.001, 1.2 * spacing, float((high - low).max()) / 1600)
    columns, rows = (np.ceil((high - low) / texel).astype(int) + 1).tolist()

    def cells(xy: np.ndarray) -> np.ndarray:
        column, row = np.round((xy - low) / texel).astype(np.int64).T
        return row * columns + column

    index = cells(table)
    count = np.bincount(index, minlength=rows * columns).reshape(rows, columns)
    if albedo is None:
        texture = np.broadcast_to(np.float32(_CLAY_FLOOR), (rows, columns, 3)).copy()
    else:
        texture = (
            np.stack(
                [
                    np.bincount(index, albedo[:, c], minlength=rows * columns).reshape(
                        rows, columns
                    )
                    for c in range(3)
                ],
                axis=-1,
            )
            / np.maximum(count, 1)[..., None]
        )
        known = count > 0
        if len(objects):  # pixels at the outline of an object mix its color into the table
            above = np.bincount(cells(objects), minlength=rows * columns).reshape(rows, columns)
            known &= ndimage.distance_transform_edt(above == 0) * texel > 0.004
        texture = _fill(texture.astype(np.float32), known)
        texture = 1.0 - _TABLE_TONE * (1.0 - texture)

    # The table fades out towards its end and away from the subject.
    step = max(1, round(0.005 / texel))
    coarse = (rows // step + 1, columns // step + 1)
    seen = np.zeros(coarse, dtype=bool)
    for positions in (table, objects):
        if len(positions):
            cell = np.round((positions - low) / (texel * step)).astype(np.int64)
            cell = np.minimum(cell, [coarse[1] - 1, coarse[0] - 1])
            seen[cell[:, 1], cell[:, 0]] = True
    unit = texel * step
    reach = 0.05
    grown = ndimage.distance_transform_edt(~np.pad(seen, 20)) * unit < reach
    inner = ndimage.distance_transform_edt(grown)[20:-20, 20:-20] * unit - reach
    y, x = np.mgrid[0 : coarse[0], 0 : coarse[1]] * unit
    outside = _hull_distance(subject, x + low[0], y + low[1])
    opacity = _smoothstep(inner / 0.09) * (1.0 - _smoothstep((outside - 0.03) / 0.17))
    opacity = ndimage.gaussian_filter(opacity, 0.012 / unit)
    grid = np.meshgrid(np.arange(rows) / step, np.arange(columns) / step, indexing="ij")
    opacity = ndimage.map_coordinates(opacity, grid, order=1, mode="nearest")
    return Floor(low, texel, texture, opacity.astype(np.float32))


# ------------------------------------------------------------------------ depth image


def _organize(
    points: np.ndarray, colors: np.ndarray | None, intrinsics: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray] | None:
    """Put a cloud back on the pixel grid of its depth image.

    Returns:
        Depth ``(H, W)`` with NaN where nothing was measured, linear colors ``(H, W, 3)`` and
        the intrinsics of the cropped grid; ``None`` if the cloud is no dense image of this
        camera.
    """
    if len(points) < 200 or (points[:, 2] <= 1e-6).any():
        return None
    z = points[:, 2]
    u = points[:, 0] / z * intrinsics[0, 0] + intrinsics[0, 2]
    v = points[:, 1] / z * intrinsics[1, 1] + intrinsics[1, 2]
    column, row = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    if np.abs(u - column).mean() > 0.1 or np.abs(v - row).mean() > 0.1:
        return None
    left, top = column.min() - 2, row.min() - 2
    width, height = int(column.max() - left + 3), int(row.max() - top + 3)
    if len(points) < 0.1 * width * height:
        return None  # a sample of the pixels, too sparse to connect
    depth = np.full((height, width), np.nan, dtype=np.float32)
    depth[row - top, column - left] = z
    image = None
    if colors is not None:
        image = np.zeros((height, width, 3), dtype=np.float32)
        image[row - top, column - left] = to_linear(colors)
    stride = int(np.ceil(np.sqrt(width * height / _GRID_PIXELS)))
    k = intrinsics.astype(np.float64).copy()
    k[0, 2] -= left
    k[1, 2] -= top
    if stride > 1:
        depth = depth[::stride, ::stride]
        image = None if image is None else image[::stride, ::stride]
        k[:2] /= stride
    return depth, image, k


def _shifted(grid: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """``grid`` moved so that entry ``(y, x)`` holds ``(y + dy, x + dx)``, clamped."""
    rows = (torch.arange(grid.shape[0]) + dy).clamp(0, grid.shape[0] - 1)
    columns = (torch.arange(grid.shape[1]) + dx).clamp(0, grid.shape[1] - 1)
    return grid[rows][:, columns]


def _smooth_depth(depth: np.ndarray, *, radius: int, passes: int) -> np.ndarray:
    """Remove the steps and the noise of a depth image, but keep its edges.

    The filter averages inverse depth, which is linear on a plane, so that flat surfaces stay
    flat. Neighbors count less the further they are from the local surface.
    """
    inverse = torch.from_numpy(np.nan_to_num(1.0 / depth, nan=0.0)).float()
    valid = (inverse > 0).float()
    width = 0.006 * inverse.clamp(min=1e-6)  # 0.6 % of the depth
    for _ in range(passes):
        for axis in (0, 1):
            total, weight = torch.zeros_like(inverse), torch.zeros_like(inverse)
            for step in range(-radius, radius + 1):
                shift = (step, 0) if axis == 0 else (0, step)
                other = _shifted(inverse, *shift)
                w = torch.exp(-(((other - inverse) / width) ** 2)) * (other > 0)
                w = w * float(np.exp(-0.5 * (2.0 * step / radius) ** 2))
                total += w * other
                weight += w
            inverse = torch.where(valid > 0, total / weight.clamp(min=1e-9), inverse)
    result = 1.0 / inverse.clamp(min=1e-9)
    return np.where(valid.numpy() > 0, result.numpy(), np.nan)


def _fill_small_holes(
    depth: np.ndarray, image: np.ndarray | None, largest: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Close the pinholes of a depth image where the surface around them is continuous."""
    missing = np.isnan(depth)
    labels, count = ndimage.label(missing)
    if count == 0:
        return depth, image
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    small = sizes <= largest
    small[0] = False
    rows, columns = ndimage.distance_transform_edt(
        missing, return_distances=False, return_indices=True
    )
    nearest = depth[rows, columns]
    index = np.arange(count + 1)
    low = ndimage.minimum(nearest, labels, index)
    high = ndimage.maximum(nearest, labels, index)
    small &= (high - low) < 0.04 * high
    holes = small[labels]
    depth = np.where(holes, nearest, depth)
    if image is not None:
        image = np.where(holes[..., None], image[rows, columns], image)
    return depth, image


def _blurred(values: np.ndarray, weight: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``(H, W, 3)`` values over a square window, and the share of it that has weight."""
    weight = weight.astype(np.float32)
    share = ndimage.uniform_filter(weight, size)
    total = [ndimage.uniform_filter(values[..., c] * weight, size) for c in range(3)]
    return np.stack(total, axis=-1) / np.maximum(share, 1e-6)[..., None], share


def _clean_outlines(
    depth: np.ndarray,
    image: np.ndarray | None,
    height: np.ndarray,
    band: float,
    *,
    width: int,
    softness: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Remove the fringe that a depth sensor attaches to objects, and smooth their outlines.

    A pixel within ``width`` pixels of an outline goes if its color is that of the table around
    it and not that of the object further in. ``softness`` is the scale in pixels at which
    the outline is smoothed; the pixels that this adds continue the surface next to them.
    """
    above = np.nan_to_num(height, nan=-1.0) > band
    kept = above
    if image is not None:
        table = ~np.isnan(height) & (np.abs(np.nan_to_num(height, nan=1.0)) < band)
        inside = ndimage.distance_transform_edt(above)
        zone = above & (inside <= width)
        tone = np.sqrt(image)  # distances of colors about as the eye sees them
        inner, inner_share = _blurred(tone, inside > width, 4 * width + 1)
        around, around_share = _blurred(tone, table, 6 * width + 1)
        to_inner = np.linalg.norm(tone - inner, axis=-1)
        to_table = np.linalg.norm(tone - around, axis=-1)
        fringe = zone & (inner_share > 0.01) & (around_share > 0.01) & (to_table < 0.6 * to_inner)
        kept = above & ~fringe
    disc = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3.2
    kept = ndimage.binary_opening(kept, disc)
    if not kept.any():
        return depth, image
    smooth = ndimage.gaussian_filter(kept.astype(np.float32), softness) > 0.5
    rows, columns = ndimage.distance_transform_edt(
        ~kept, return_distances=False, return_indices=True
    )
    nearest = depth[rows, columns]
    depth = np.where(above & ~smooth, np.nan, depth)
    depth = np.where(smooth, nearest, depth)
    if image is not None:
        image = np.where(smooth[..., None], image[rows, columns], image)
    return depth, image


def _edges(faces: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Edges that belong to one triangle only, as vertex pairs, and the third vertex."""
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    third = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    key = pairs.min(axis=1) * count + pairs.max(axis=1)
    order = np.argsort(key, kind="stable")
    key = key[order]
    single = np.ones(len(key), dtype=bool)
    same = key[1:] == key[:-1]
    single[1:] &= ~same
    single[:-1] &= ~same
    chosen = order[single]
    return pairs[chosen], third[chosen]


def _average(values: np.ndarray, pairs: np.ndarray, count: int) -> np.ndarray:
    """Mean over the neighbors along ``pairs``; 0 for a vertex without one."""
    index = np.concatenate([pairs[:, 0], pairs[:, 1]])
    other = np.concatenate([pairs[:, 1], pairs[:, 0]])
    degree = np.maximum(np.bincount(index, minlength=count), 1)
    return np.stack(
        [np.bincount(index, values[other, c], minlength=count) / degree for c in range(3)], axis=1
    )


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    across = np.cross(b - a, c - a)
    total = np.stack(
        [
            sum(np.bincount(faces[:, i], across[:, k], minlength=len(vertices)) for i in range(3))
            for k in range(3)
        ],
        axis=1,
    )
    return _unit(total)


def _triangulate(
    depth: np.ndarray,
    image: np.ndarray | None,
    k: np.ndarray,
    stage: Stage,
    floor_band: float,
    softness: float,
) -> Mesh | None:
    """Triangulate what stands on the floor, or everything without a floor.

    ``softness`` is the scale in pixels at which the direction of the surface is smoothed.
    """
    rows, columns = depth.shape
    v, u = np.mgrid[0:rows, 0:columns]
    rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], axis=-1)
    valid = ~np.isnan(depth)
    z = np.where(valid, depth, 0.0).astype(np.float64)
    seen_from = stage.viewpoint @ stage.axes + stage.origin
    points = stage.points((rays * z[..., None]).reshape(-1, 3) + seen_from)
    height = points[:, 2].reshape(rows, columns)

    # Two pixels are on one surface if their depth differs by no more than a steep slope would.
    limit = 14.0 / k[0, 0] * np.maximum(z, 1e-6)
    index = np.arange(rows * columns).reshape(rows, columns)
    corner = [
        (slice(0, -1), slice(0, -1)),
        (slice(0, -1), slice(1, None)),
        (slice(1, None), slice(0, -1)),
        (slice(1, None), slice(1, None)),
    ]
    faces = []
    for triple in ((0, 2, 1), (1, 2, 3)):
        parts = np.stack([z[corner[i]] for i in triple])
        good = np.logical_and.reduce([valid[corner[i]] for i in triple])
        good &= parts.max(axis=0) - parts.min(axis=0) < limit[corner[triple[0]]]
        faces.append(np.stack([index[corner[i]][good] for i in triple], axis=1))
    faces = np.concatenate(faces)
    flat_height = height.ravel()
    if stage.has_floor:
        faces = faces[(flat_height[faces] > floor_band).any(axis=1)]
    if len(faces) == 0:
        return None

    # Specks, and ripples of the table that rise above the band, are no objects.
    links = coo_matrix(
        (
            np.ones(2 * len(faces), dtype=np.int8),
            (
                np.concatenate([faces[:, 0], faces[:, 1]]),
                np.concatenate([faces[:, 1], faces[:, 2]]),
            ),
        ),
        shape=(rows * columns,) * 2,
    )
    count, part = connected_components(links, directed=False)
    area = np.bincount(part[faces[:, 0]], minlength=count)
    pitch = float(np.median(z[valid])) / k[0, 0]
    keep = 0.5 * area * pitch**2 > 1.5e-4  # a patch of 12 mm x 12 mm
    if stage.has_floor:
        top = np.full(count, -np.inf)
        np.maximum.at(top, part[faces].ravel(), flat_height[faces].ravel())
        keep &= top > 2.5 * floor_band
    faces = faces[keep[part[faces[:, 0]]]]
    if len(faces) == 0:
        return None

    used, inverse = np.unique(faces, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    vertices = points[used]
    if image is None:
        albedo = np.broadcast_to(np.float32(_CLAY), (len(used), 3)).copy()
    else:
        # The color of an outline is a mix with what lies behind it: take it from further in.
        solid = np.zeros(rows * columns, dtype=bool)
        solid[used] = True
        if stage.has_floor:
            solid &= flat_height > floor_band
        solid = solid.reshape(rows, columns)
        border, _ = _edges(faces, len(used))
        rim = np.zeros(rows * columns, dtype=bool)
        rim[used[border.ravel()]] = True
        near = ndimage.binary_dilation(rim.reshape(rows, columns), iterations=2)
        inner, share = _blurred(image, solid & ~near, 9)
        swap = near & (share > 0.02)
        albedo = np.where(swap[..., None], inner, image).reshape(-1, 3)[used]

    pairs, third = _edges(faces, len(vertices))
    on_rim = np.zeros(len(vertices), dtype=bool)
    on_rim[pairs.ravel()] = True
    outward = np.zeros_like(vertices)
    for side in (0, 1):
        for c in range(2):  # horizontal, away from the triangle at the edge
            outward[:, c] += np.bincount(
                pairs[:, side],
                vertices[pairs[:, side], c] - vertices[third, c],
                minlength=len(vertices),
            )
    for _ in range(8):  # the outline follows whole pixels: round its steps off
        mean = _average(vertices, pairs, len(vertices))
        vertices = np.where(on_rim[:, None], 0.5 * vertices + 0.5 * mean, vertices)
        outward = np.where(
            on_rim[:, None], outward + _average(outward, pairs, len(vertices)), outward
        )
    normals = _vertex_normals(vertices, faces)
    # A vertex on the outline has few triangles: it takes the normal of the surface further in.
    inward = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    inward = np.concatenate([inward, inward[:, ::-1]])
    inward = inward[on_rim[inward[:, 0]] & ~on_rim[inward[:, 1]]]
    inner = np.zeros_like(normals)
    for c in range(3):
        inner[:, c] = np.bincount(inward[:, 0], normals[inward[:, 1], c], minlength=len(normals))
    normals = np.where((np.abs(inner) > 0).any(axis=1)[:, None], _unit(inner), normals)
    field = np.zeros((rows * columns, 3), dtype=np.float32)
    field[used] = normals
    # Next to a level top: within 5 pixels of a surface that faces up.
    level = ndimage.maximum_filter(field[:, 2].reshape(rows, columns), 11).ravel()[used] > 0.97
    for c in range(3):
        channel = field[:, c].reshape(rows, columns)
        normals[:, c] = ndimage.gaussian_filter(channel, softness).ravel()[used]
    normals = _unit(normals)
    flip = (normals * (stage.viewpoint - vertices)).sum(axis=1) < 0
    normals[flip] *= -1
    if stage.has_floor:
        low = vertices[:, 2] <= floor_band
        vertices[low, 2] = np.minimum(vertices[low, 2], -0.001)  # stand in the floor, not on it
        sides = _close_sides(
            vertices, level, _unit(outward), albedo, pairs, depth, k, stage, floor_band
        )
        if sides is not None:
            extra, extra_normals, extra_albedo, extra_faces = sides
            faces = np.concatenate([faces, extra_faces + len(vertices)])
            vertices = np.concatenate([vertices, extra])
            normals = np.concatenate([normals, extra_normals])
            albedo = np.concatenate([albedo, extra_albedo])
    return Mesh(
        torch.from_numpy(vertices).float(),
        torch.from_numpy(normals).float(),
        torch.from_numpy(albedo).float(),
        torch.from_numpy(faces).long(),
    )


def _close_sides(
    vertices: np.ndarray,
    level: np.ndarray,
    outward: np.ndarray,
    albedo: np.ndarray,
    pairs: np.ndarray,
    depth: np.ndarray,
    k: np.ndarray,
    stage: Stage,
    floor_band: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Walls from the outline of the observed surface down to the floor.

    A wall is built below the edge of a level top, not below the horizon of a rounded surface,
    which curves on out of sight. It is on the side that faces away from the sensor, where the
    sensor could not have seen past it. ``level`` marks the vertices next to a level top.
    """
    pairs = pairs[(vertices[pairs, 2] > floor_band).all(axis=1)]
    if len(pairs) == 0:
        return None
    rim, inverse = np.unique(pairs, return_inverse=True)
    pairs = inverse.reshape(-1, 2)
    top = vertices[rim]
    levels = int(np.clip(np.ceil(top[:, 2].max() / 0.005), 2, 24))
    drop = np.linspace(0.0, 1.0, levels + 1)[:, None, None]
    column = np.repeat(top[None], levels + 1, axis=0)
    column[..., 2:] = top[None, :, 2:] * (1.0 - drop) - 0.001 * drop
    world = column @ stage.axes + stage.origin - (stage.viewpoint @ stage.axes + stage.origin)
    u = np.round(world[..., 0] / world[..., 2] * k[0, 0] + k[0, 2]).astype(np.int64)
    v = np.round(world[..., 1] / world[..., 2] * k[1, 1] + k[1, 2]).astype(np.int64)
    inside = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
    # Nothing measured counts as hidden, and so does the seam next to a nearer surface.
    nearest = ndimage.minimum_filter(np.nan_to_num(depth, nan=0.0), 5)
    seen = np.zeros(u.shape)
    seen[inside] = nearest[v[inside], u[inside]]
    hidden = ~(seen > world[..., 2] + 0.006)[1:]
    away = (_unit((stage.viewpoint - top)[:, :2]) * outward[rim, :2]).sum(axis=1) < 0.1
    solid = np.repeat((hidden.mean(axis=0) * away * level[rim])[:, None], 3, axis=1)
    for _ in range(300):  # decide for stretches of the outline, not for single pixels
        solid = 0.5 * solid + 0.5 * _average(solid, pairs, len(rim))
    pairs = pairs[(solid[pairs, 0] > 0.4).all(axis=1)]
    if len(pairs) == 0:
        return None
    step = np.repeat(np.arange(levels), len(pairs))
    a = step * len(rim) + np.tile(pairs[:, 0], levels)
    b = step * len(rim) + np.tile(pairs[:, 1], levels)
    faces = np.concatenate(
        [np.stack([a, b, a + len(rim)], axis=1), np.stack([b, b + len(rim), a + len(rim)], axis=1)]
    )
    used, inverse = np.unique(faces, return_inverse=True)
    return (
        column.reshape(-1, 3)[used],
        np.tile(outward[rim], (levels + 1, 1))[used],
        np.tile(albedo[rim], (levels + 1, 1))[used],
        inverse.reshape(-1, 3),
    )


# ------------------------------------------------------------------------ point cloud


def _depth_from_cloud(
    points: np.ndarray, colors: np.ndarray | None, disc_scale: float
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """A depth image of a cloud seen from the origin, as :func:`_organize` returns it.

    Every point becomes a disc in its tangent plane, large enough to meet its neighbors.
    """
    count = min(24, len(points))
    distance, neighbor = cKDTree(points).query(points, k=count, workers=torch.get_num_threads())
    spacing = distance[:, min(6, count - 1)]
    typical = max(float(np.median(spacing)), 1e-5)
    keep = spacing < 4.0 * typical
    around = points[neighbor]
    mean = around.mean(axis=1)
    centered = around - mean[:, None]
    normals = np.linalg.eigh(np.einsum("nki,nkj->nij", centered, centered))[1][:, :, 0]
    normals[(normals * points).sum(axis=1) > 0] *= -1
    normals = _unit(normals[neighbor[:, : count // 2]].mean(axis=1))
    # Move onto the local surface, which takes out most of the noise.
    centers = points - ((points - mean) * normals).sum(axis=1, keepdims=True) * normals
    centers, normals, spacing = centers[keep], normals[keep], spacing[keep]
    radii = disc_scale * np.clip(1.3 * spacing, typical, 2.5 * typical)

    # Three pixels per spacing at the median distance, within the limit of the grid.
    span = np.abs(centers[:, :2] / centers[:, 2:]).max(axis=0) * 1.02 + 1e-3
    focal = 3.0 * float(np.median(centers[:, 2])) / typical
    focal = min(focal, float(np.sqrt(_GRID_PIXELS / (4.0 * span[0] * span[1]))))
    size = (int(np.ceil(2.0 * span[0] * focal)), int(np.ceil(2.0 * span[1] * focal)))
    values = np.zeros((len(centers), 0)) if colors is None else to_linear(colors)[keep]
    values = np.concatenate([1.0 / centers[:, 2:], values], axis=1)
    pixel, blended, _ = splat(
        torch.from_numpy(centers).float(),
        torch.from_numpy(normals).float(),
        torch.from_numpy(radii).float(),
        torch.from_numpy(values).float(),
        focal,
        size,
    )
    pixel, blended = pixel.numpy(), blended.numpy()
    depth = np.full(size[1] * size[0], np.nan, dtype=np.float32)
    depth[pixel] = 1.0 / blended[:, 0]
    depth = depth.reshape(size[1], size[0])
    # The discs reach past the outline by their radius: take that back.
    reach = 0.8 * float(np.median(radii)) * focal / float(np.median(centers[:, 2]))
    padded = np.pad(~np.isnan(depth), 1)
    inside = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    depth[inside < reach] = np.nan
    image = None
    if colors is not None:
        image = np.zeros((size[1] * size[0], 3), dtype=np.float32)
        image[pixel] = blended[:, 1:]
        image = image.reshape(size[1], size[0], 3)
    k = np.array([[focal, 0.0, size[0] / 2 - 0.5], [0.0, focal, size[1] / 2 - 0.5], [0, 0, 1.0]])
    return depth, image, k


# ------------------------------------------------------------------------------ scene


def build_surfaces(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    subject: np.ndarray | None = None,
    *,
    intrinsics: np.ndarray | None = None,
    disc_scale: float = 1.0,
) -> tuple[Stage, Mesh | None, Floor | None, np.ndarray]:
    """Surfaces of a cloud in the frame of a depth sensor at the origin.

    Args:
        points: ``(N, 3)`` in the frame of the sensor (x right, y down, z forward). A cloud that
            reaches behind the origin is taken to be seen from a distance along z.
        colors: ``(N, 3)`` uint8 or float in ``[0, 1]``.
        subject: ``(K, 3)`` further points around which the floor is shown, such as grasps.
        intrinsics: ``(3, 3)`` camera matrix of the depth image that the cloud comes from.
        disc_scale: Size of the discs of any other cloud; 1 closes an evenly sampled surface.

    Returns:
        The stage frame, what stands on the floor, the floor and the ``(M, 3)`` stage positions
        of the points above the floor.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    colors = None if colors is None else np.asarray(colors)
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        points = points[finite]
        colors = None if colors is None else colors[finite]
    viewpoint = np.zeros(3)
    if len(points) and (points[:, 2] < 0.3 * np.abs(points[:, :2]).max(axis=1)).any():
        low, high = points.min(axis=0), points.max(axis=0)
        viewpoint = 0.5 * (low + high) - [0.0, 0.0, 2.0 * np.linalg.norm(high - low) + 1e-3]
        intrinsics = None
    stage = _find_stage(points, viewpoint)
    if len(points) < 8:
        return stage, None, None, stage.points(points)

    grid = None if intrinsics is None else _organize(points, colors, np.asarray(intrinsics))
    organized = grid is not None
    if grid is None:
        if len(points) > _CLOUD_POINTS:
            chosen = np.random.default_rng(0).choice(len(points), _CLOUD_POINTS, replace=False)
            chosen.sort()
            points = points[chosen]
            colors = None if colors is None else colors[chosen]
        grid = _depth_from_cloud(points - viewpoint, colors, disc_scale)
    depth, image, k = grid
    depth, image = _fill_small_holes(depth, image, largest=400)
    depth = _smooth_depth(depth, radius=4 if organized else 6, passes=3)

    def local(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stage positions of the measured pixels, and their mask."""
        measured = ~np.isnan(depth)
        v, u = np.nonzero(measured)
        rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(u))], 1)
        return stage.points(rays * depth[measured][:, None] + viewpoint), measured

    placed, measured = local(depth)
    if len(placed) == 0:
        return stage, None, None, placed
    softness = 1.2 if organized else 4.0
    if not stage.has_floor:
        return stage, _triangulate(depth, image, k, stage, 0.0, softness), None, placed

    near = np.abs(placed[:, 2])
    near = near[near < 0.006]
    noise = 1.4826 * float(np.median(near)) if len(near) else 0.0
    band = float(np.clip(3.0 * noise, 0.002, 0.006))
    height = np.full(depth.shape, np.nan)
    height[measured] = placed[:, 2]
    pitch = float(np.median(depth[measured])) / k[0, 0]
    table = np.abs(placed[:, 2]) < band
    albedo = None if image is None else image[measured]
    depth, image = _clean_outlines(
        depth,
        image,
        height,
        band,
        width=max(3, round(0.008 / pitch)),
        softness=float(np.clip(2.0 * noise, 0.0005, 0.003)) / pitch,
    )
    depth, image = _fill_small_holes(depth, image, largest=round((0.025 / pitch) ** 2))
    depth = _smooth_depth(depth, radius=4, passes=1)
    placed_kept, _ = local(depth)
    above = placed_kept[placed_kept[:, 2] > 2.5 * band]
    around = above if len(above) >= 50 else placed
    if subject is not None and len(subject):
        around = np.concatenate([around, stage.points(subject)])
    floor = _build_floor(
        placed[table, :2],
        None if albedo is None else albedo[table],
        placed[placed[:, 2] > band, :2],
        around[:, :2],
        pitch,
    )
    return stage, _triangulate(depth, image, k, stage, band, softness), floor, above
