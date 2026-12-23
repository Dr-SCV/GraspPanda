"""Rasterization and light transport for the pictures of :mod:`.render`.

Everything runs on the CPU in PyTorch and is deterministic: visibility is resolved with
maximum reductions, whose result does not depend on the order of the writes. Pixel ``i``
covers ``[i, i + 1)`` and is sampled at its center. Depth is stored as its inverse, which is
linear across a flat surface in a perspective picture.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

__all__ = ["LightMaps", "hemisphere", "rasterize", "splat", "trace_capsules"]

#: Window sizes in pixels; an element is tested against the smallest window that holds it.
_WINDOWS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024)
#: Pixel tests per batch, which bounds the memory.
_BATCH = 4_000_000


def _windows(
    low: torch.Tensor, high: torch.Tensor, size: tuple[int, int]
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield ``(element, x, y)`` pixel candidates of elements with the given pixel bounds.

    Args:
        low: ``(N, 2)`` smallest pixel ``(x, y)`` of each element, integers.
        high: ``(N, 2)`` largest pixel, inclusive.
        size: ``(width, height)`` of the picture; candidates outside are left out.
    """
    limit = torch.tensor(size) - 1
    low, high = low.clamp(min=0), torch.minimum(high, limit)
    across, down = (high - low + 1).unbind(dim=1)
    extent = torch.minimum(across, down), torch.maximum(across, down)
    smallest = 0
    for window in _WINDOWS:
        members = torch.nonzero(
            (extent[0] > 0) & (extent[1] > smallest) & (extent[1] <= window)
        ).flatten()
        smallest = window
        if len(members) == 0:
            continue
        dy, dx = torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")
        offsets = torch.stack([dx.flatten(), dy.flatten()], dim=1)
        for part in members.split(max(1, _BATCH // len(offsets))):
            pixel = low[part, None, :] + offsets
            keep = (pixel <= high[part, None, :]).all(dim=2)
            element = part[:, None].expand(-1, len(offsets))[keep]
            pixel = pixel[keep]
            yield element, pixel[:, 0], pixel[:, 1]


def rasterize(
    xy: torch.Tensor, inverse: torch.Tensor, faces: torch.Tensor, size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest triangle at every pixel.

    Args:
        xy: ``(V, 2)`` pixel coordinates of the vertices.
        inverse: ``(V,)`` inverse depth; a triangle with a vertex behind the camera
            (``inverse <= 0``) is left out.
        faces: ``(F, 3)`` vertex indices, either orientation.
        size: ``(width, height)`` of the picture.

    Returns:
        The ``P`` covered pixels as flat indexes ``(P,)``, the triangle at each ``(P,)``, the
        perspective-correct vertex weights ``(P, 3)`` and the inverse depth ``(P,)``.
    """
    width, height = size
    corners, depths = xy[faces], inverse[faces]  # (F, 3, 2), (F, 3)
    origin, second, third = corners.unbind(dim=1)
    low = torch.ceil(torch.minimum(torch.minimum(origin, second), third) - 0.5)
    high = torch.floor(torch.maximum(torch.maximum(origin, second), third) - 0.5)
    e1, e2 = second - origin, third - origin
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    usable = (depths > 0).all(dim=1) & (area.abs() > 1e-9)
    usable &= (high >= 0).all(dim=1) & (low[:, 0] < width) & (low[:, 1] < height)
    kept = torch.nonzero(usable).flatten()
    origin, e1, e2, area, depths = (t[kept] for t in (origin, e1, e2, area, depths))

    fragments = []
    buffer = torch.zeros(width * height)
    for element, x, y in _windows(low[kept].long(), high[kept].long(), size):
        px = x + 0.5 - origin[element, 0]
        py = y + 0.5 - origin[element, 1]
        b1 = (px * e2[element, 1] - py * e2[element, 0]) / area[element]
        b2 = (e1[element, 0] * py - e1[element, 1] * px) / area[element]
        inside = (b1 >= -1e-4) & (b2 >= -1e-4) & (b1 + b2 <= 1.0 + 1e-4)
        element, b1, b2 = element[inside], b1[inside], b2[inside]
        pixel = y[inside] * width + x[inside]
        weights = torch.stack([1.0 - b1 - b2, b1, b2], dim=1) * depths[element]
        near = weights.sum(dim=1)
        buffer.scatter_reduce_(0, pixel, near, "amax")
        fragments.append((pixel, element, weights, near))
    if not fragments:
        empty = torch.zeros(0, dtype=torch.long)
        return empty, empty, torch.zeros(0, 3), torch.zeros(0)
    pixel, element, weights, near = (torch.cat(column) for column in zip(*fragments))
    front = torch.nonzero(near == buffer[pixel]).flatten()
    # Equal depths occur on shared edges: the fragment with the highest index wins.
    winner = torch.full((width * height,), -1, dtype=torch.long)
    winner.scatter_reduce_(0, pixel[front], front, "amax")
    covered = torch.nonzero(winner >= 0).flatten()
    chosen = winner[covered]
    near = near[chosen]
    return covered, kept[element[chosen]], weights[chosen] / near[:, None], near


def splat(
    centers: torch.Tensor,
    normals: torch.Tensor,
    radii: torch.Tensor,
    values: torch.Tensor,
    focal: float,
    size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw oriented discs that blend into a closed surface.

    Args:
        centers: ``(N, 3)`` in the camera frame (x right, y down, z forward).
        normals: ``(N, 3)`` unit normals in the same frame.
        radii: ``(N,)`` radius of each disc.
        values: ``(N, C)`` attributes to blend.
        focal: Focal length in pixels; the principal point is the center of the picture.
        size: ``(width, height)`` of the picture.

    Returns:
        Covered pixels ``(P,)`` as flat indexes, blended values ``(P, C)`` and inverse depth
        ``(P,)``.
    """
    width, height = size
    normals = torch.where((normals * centers).sum(dim=1, keepdim=True) > 0, -normals, normals)
    # A disc seen from its edge covers no pixel: turn it towards the camera by a little.
    toward = -centers / centers.norm(dim=1, keepdim=True).clamp(min=1e-9)
    facing = (normals * toward).sum(dim=1, keepdim=True)
    normals = normals + toward * (0.3 - facing).clamp(min=0.0)
    normals = normals / normals.norm(dim=1, keepdim=True)
    ahead = torch.nonzero(centers[:, 2] > 1e-3).flatten()
    centers, normals, radii, values = (t[ahead] for t in (centers, normals, radii, values))
    middle = torch.tensor([width / 2.0, height / 2.0])
    xy = focal * centers[:, :2] / centers[:, 2:] + middle
    reach = (focal * radii / centers[:, 2])[:, None]
    offset = (normals * centers).sum(dim=1)

    fragments = []
    buffer = torch.zeros(width * height)
    low, high = torch.ceil(xy - reach - 0.5).long(), torch.floor(xy + reach - 0.5).long()
    for element, x, y in _windows(low, high, size):
        ray = torch.stack(
            [
                (x + 0.5 - middle[0]) / focal,
                (y + 0.5 - middle[1]) / focal,
                torch.ones(len(x)),
            ],
            dim=1,
        )
        near = (normals[element] * ray).sum(dim=1) / offset[element]
        hit = ray / near.clamp(min=1e-6)[:, None] - centers[element]
        spread = (hit * hit).sum(dim=1) / radii[element] ** 2
        inside = (near > 0) & (spread < 1.0)
        element, near = element[inside], near[inside]
        pixel = y[inside] * width + x[inside]
        buffer.scatter_reduce_(0, pixel, near, "amax")
        fragments.append((pixel, element, near, torch.exp(-4.0 * spread[inside])))
    if not fragments:
        return torch.zeros(0, dtype=torch.long), values[:0], torch.zeros(0)
    pixel, element, near, weight = (torch.cat(column) for column in zip(*fragments))
    # Discs of the same surface lie within a radius of the nearest one: they are averaged.
    same = 1.0 / near < 1.0 / buffer[pixel] + radii[element]
    pixel, element, weight = pixel[same], element[same], weight[same]
    order = torch.argsort(pixel, stable=True)  # sums in a fixed order
    pixel, element, weight = pixel[order], element[order], weight[order]
    covered, slot = torch.unique_consecutive(pixel, return_inverse=True)
    total = torch.zeros(len(covered)).index_add_(0, slot, weight)
    blended = torch.zeros(len(covered), values.shape[1])
    blended.index_add_(0, slot, values[element] * weight[:, None])
    return covered, blended / total[:, None], buffer[covered]


def trace_capsules(
    starts: np.ndarray, ends: np.ndarray, radii: np.ndarray, focal: float, size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest capsule (a tube with round ends) at every pixel, with its exact outline.

    Args:
        starts: ``(N, 3)`` one end of each axis in the camera frame.
        ends: ``(N, 3)`` the other end.
        radii: ``(N,)``.
        focal: Focal length in pixels.
        size: ``(width, height)`` of the picture.

    Returns:
        Covered pixels ``(P,)`` as flat indexes, the capsule at each ``(P,)``, the unit normal
        ``(P, 3)`` in the camera frame and the inverse depth ``(P,)``.
    """
    width, height = size
    middle = np.array([width / 2.0, height / 2.0])
    ahead = np.flatnonzero(np.minimum(starts[:, 2], ends[:, 2]) > radii + 1e-3)
    # Cut each tube into short pieces, whose pixel bounds hold little besides the tube.
    owners, lows, highs = [np.zeros(0, int)], [np.zeros((0, 2))], [np.zeros((0, 2))]
    for index in ahead:
        a, b, r = starts[index], ends[index], radii[index]
        pieces = int(np.ceil(np.linalg.norm(b - a) / (4.0 * r))) + 1
        knots = a + np.linspace(0.0, 1.0, pieces + 1)[:, None] * (b - a)
        reach = focal * r / (knots[:, 2:] - r) * 1.2 + 1.0  # perspective stretches the outline
        spot = focal * knots[:, :2] / knots[:, 2:] + middle
        owners.append(np.full(pieces, index))
        lows.append(np.minimum(spot[:-1] - reach[:-1], spot[1:] - reach[1:]))
        highs.append(np.maximum(spot[:-1] + reach[:-1], spot[1:] + reach[1:]))
    owner = torch.from_numpy(np.concatenate(owners))
    low = torch.from_numpy(np.floor(np.concatenate(lows))).long()
    high = torch.from_numpy(np.ceil(np.concatenate(highs))).long()

    a = torch.from_numpy(np.asarray(starts)).float()
    e = torch.from_numpy(np.asarray(ends)).float() - a
    r = torch.from_numpy(np.asarray(radii)).float()
    fragments = []
    buffer = torch.zeros(width * height)
    for piece, x, y in _windows(low, high, size):
        tube = owner[piece]
        ray = torch.stack(
            [(x + 0.5 - middle[0]) / focal, (y + 0.5 - middle[1]) / focal, torch.ones(len(x))],
            dim=1,
        ).float()
        # Ray t * ray, so that t is the depth; axis a + s * e with s in [0, 1].
        start, along, reach = a[tube], e[tube], r[tube]
        ee = (along * along).sum(dim=1)
        dd, de, da = (ray * ray).sum(dim=1), (ray * along).sum(dim=1), (ray * start).sum(dim=1)
        ea, aa = (along * start).sum(dim=1), (start * start).sum(dim=1)
        qa = (dd * ee - de * de).clamp(min=1e-12)
        qb = ea * de - ee * da
        root = qb * qb - qa * (ee * (aa - reach * reach) - ea * ea)
        t = (-qb - root.clamp(min=0).sqrt()) / qa
        s = t * de - ea
        depth = torch.where((root > 0) & (s > 0) & (s < ee) & (t > 0), t, torch.inf)
        for end in (start, start + along):
            half = (ray * end).sum(dim=1)
            root = half * half - dd * ((end * end).sum(dim=1) - reach * reach)
            t = (half - root.clamp(min=0).sqrt()) / dd
            depth = torch.where((root > 0) & (t > 0) & (t < depth), t, depth)
        hit = torch.nonzero(depth < torch.inf).flatten()
        pixel, near = y[hit] * width + x[hit], 1.0 / depth[hit]
        buffer.scatter_reduce_(0, pixel, near, "amax")
        fragments.append((pixel, tube[hit], near, ray[hit]))
    if not fragments:
        empty = torch.zeros(0, dtype=torch.long)
        return empty, empty, torch.zeros(0, 3), torch.zeros(0)
    pixel, tube, near, ray = (torch.cat(column) for column in zip(*fragments))
    front = torch.nonzero(near == buffer[pixel]).flatten()
    winner = torch.full((width * height,), -1, dtype=torch.long)
    winner.scatter_reduce_(0, pixel[front], front, "amax")
    covered = torch.nonzero(winner >= 0).flatten()
    chosen = winner[covered]
    tube, near = tube[chosen], near[chosen]
    offset = ray[chosen] / near[:, None] - a[tube]
    axis = e[tube]
    share = (offset * axis).sum(dim=1) / (axis * axis).sum(dim=1).clamp(min=1e-12)
    normal = offset - share.clamp(0, 1)[:, None] * axis
    normal = normal / normal.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return covered, tube, normal, near


def hemisphere(count: int, axis: np.ndarray, half_angle: float = 90.0) -> np.ndarray:
    """``count`` unit directions spread evenly over the cap of ``half_angle`` about ``axis``."""
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    side = np.cross(axis, helper)
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    index = np.arange(count) + 0.5
    cos = 1.0 - index / count * (1.0 - np.cos(np.radians(half_angle)))
    sin = np.sqrt(np.maximum(1.0 - cos * cos, 0.0))
    angle = np.pi * (1.0 + np.sqrt(5.0)) * index
    return (
        cos[:, None] * axis
        + (sin * np.cos(angle))[:, None] * side
        + (sin * np.sin(angle))[:, None] * other
    )


class LightMaps:
    """Shadow maps of many distant lights, which add up to soft shadows and ambient occlusion.

    Args:
        directions: ``(L, 3)`` unit vectors that point towards the lights.
        weights: ``(L, C)`` strength of each light in each of ``C`` separate sums.
        occluders: ``(N, 3)`` points on the surfaces that cast shadows, no further apart than
            ``texel``.
        texel: Edge length of a texel of the maps in meters.
        smooth: The first ``smooth`` lights are looked up between texels. They are the few that
            make a visible edge; the many dim ones of the sky do not need it.
    """

    def __init__(
        self,
        directions: np.ndarray,
        weights: np.ndarray,
        occluders: torch.Tensor,
        texel: float = 0.002,
        *,
        smooth: int = 0,
    ) -> None:
        self.smooth = smooth
        self.weights = torch.from_numpy(np.asarray(weights)).float()
        self.lights = []
        if len(occluders) == 0:
            occluders = torch.zeros(1, 3) - 1e3
        self.center = 0.5 * (occluders.amin(dim=0) + occluders.amax(dim=0))
        reach = float((occluders - self.center).norm(dim=1).max())
        self.texel = max(texel, 2.0 * reach / 1500)  # a large scene gets coarser maps
        self.side = int(np.ceil(2.0 * reach / self.texel)) + 5
        for direction in np.asarray(directions, dtype=np.float64):
            helper = np.eye(3)[np.argmin(np.abs(direction))]
            u = np.cross(direction, helper)
            u /= np.linalg.norm(u)
            frame = torch.from_numpy(np.stack([u, np.cross(direction, u), direction])).float()
            local = (occluders - self.center) @ frame.T
            cell = self._cell(local).round().long().clamp(0, self.side - 1)
            heights = torch.full((self.side * self.side,), -1e6)
            heights.scatter_reduce_(0, cell[:, 1] * self.side + cell[:, 0], local[:, 2], "amax")
            self.lights.append((frame, heights))

    def _cell(self, local: torch.Tensor) -> torch.Tensor:
        return local[:, :2] / self.texel + 0.5 * (self.side - 1)

    def light(
        self, points: torch.Tensor, normals: torch.Tensor, *, wrap: float = 0.0, stride: int = 1
    ) -> torch.Tensor:
        """Irradiance ``(P, C)`` at surface points; 1 per unit of weight facing a light.

        Args:
            points: ``(P, 3)``.
            normals: ``(P, 3)`` unit normals.
            wrap: Share by which the light reaches past the terminator of a rounded surface.
            stride: Use every ``stride``-th light, for small shapes that need less detail.
        """
        total = torch.zeros(len(points), self.weights.shape[1])
        # The start of a shadow ray leaves the surface by about a texel, against self-shadowing.
        lifted = points + 1.6 * self.texel * normals - self.center
        weights = self.weights[::stride] * (
            self.weights.sum(dim=0) / self.weights[::stride].sum(dim=0)
        )
        for number, weight in zip(range(0, len(self.lights), stride), weights):
            frame, heights = self.lights[number]
            facing = (normals @ frame[2] + wrap) / (1.0 + wrap)
            lit = torch.nonzero(facing > 0).flatten()
            local = lifted[lit] @ frame.T
            start = local[:, 2] + 0.5 * self.texel
            cell = self._cell(local).clamp(0, self.side - 1.001)
            if number >= self.smooth:
                column, row = cell.round().long().unbind(dim=1)
                open_ = (heights[row * self.side + column] <= start).float()
            else:
                base = cell.floor()
                fx, fy = (cell - base).unbind(dim=1)
                index = base[:, 1].long() * self.side + base[:, 0].long()
                open_ = torch.zeros(len(lit))
                for step, share in (
                    (0, (1 - fx) * (1 - fy)),
                    (1, fx * (1 - fy)),
                    (self.side, (1 - fx) * fy),
                    (self.side + 1, fx * fy),
                ):
                    open_ += share * (heights[index + step] <= start)
            total.index_add_(0, lit, (facing[lit] * open_)[:, None] * weight)
        return total
