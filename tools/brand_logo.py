"""Draw the GraspPanda logo: the wordmark, whose r is an industrial robot arm, and the mark.

The letters other than the r are Outfit ExtraBold (SIL Open Font License 1.1), set as
outlines from ``tools/fonts/Outfit.var.subset.ttf``, a subset of the variable font that keeps
only the glyphs of the word GraspPanda. The r is drawn as an arm in safety orange and graphite:
a graphite foot, an orange column, the stem of the r as a chamfered upper arm that leans
forward, the shoulder of the r as the elbow, its arm as the forearm, and a parallel gripper
that holds an orange block where the stroke of the r ends. Two graphite dots mark the shoulder
and the elbow.

The mark is the arm alone on a rounded graphite tile, with tapered cast links, bolted hubs, a
wrist hub and a pedestal. The small mark is drawn on a 32-unit grid for 16 and 32 px.

In the animated wordmark the r starts upright with the block on the baseline. The shoulder,
the elbow and the wrist turn in sequence to a pose above the block while the gripper opens. The
hand descends in a straight line, closes, lifts the block and turns into the final pose. Every
channel follows a damped spring. The motion is sampled and written as CSS keyframes relative to
the final pose, so the picture shows the final pose when the animation does not run
(``prefers-reduced-motion: reduce``). It plays once.

Coordinates of the arm are font units, y down, with the baseline at y = 0. Angles are degrees
clockwise from straight up, as seen on screen.

:class:`Face` and :class:`Lettering` also set the text of the pipeline figure of
``tools/make_brand_assets.py`` as outlines. A tool loads this module as ``tools.brand_logo``.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

FONT = Path(__file__).resolve().parent / "fonts" / "Outfit.var.subset.ttf"
WORD = "GraspPanda"

#: Colors of the logo: graphite, the safety orange of the arm (light pages) and its brighter
#: form (dark pages and the tiles), and the light gray of the letters on dark pages.
GRAPHITE = "#1d2025"
ORANGE = "#ef6a1a"
ORANGE_DARK = "#ff8a2e"
LIGHT = "#f1f2f4"
#: Tile of the mark on dark pages.
TILE_DARK = "#2a2e35"

#: Palettes of the wordmark on light and on dark pages.
WORD_PALETTES = {
    "light": {
        "ink": GRAPHITE,
        "link": ORANGE,
        "dot": GRAPHITE,
        "base": GRAPHITE,
        "grip": GRAPHITE,
        "obj": ORANGE,
    },
    "dark": {
        "ink": LIGHT,
        "link": ORANGE_DARK,
        "dot": GRAPHITE,
        "base": LIGHT,
        "grip": LIGHT,
        "obj": ORANGE_DARK,
    },
}
#: Palette of the arm of the mark (on both tiles).
MARK_PALETTE = {
    "link": ORANGE_DARK,
    "hub": GRAPHITE,
    "cap": ORANGE_DARK,
    "base": "#c7ccd3",
    "grip": "#e4e7eb",
    "obj": ORANGE_DARK,
}


# ----------------------------------------------------------------------------- numbers, paths


def num(value: float, digits: int = 2) -> str:
    """``value`` with at most ``digits`` decimals and no trailing zeros."""
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "", "-") else text


def circle(cx: float, cy: float, r: float) -> str:
    """Path of a circle as two arcs."""
    return (
        f"M{num(cx - r)} {num(cy)}A{num(r)} {num(r)} 0 1 1 {num(cx + r)} {num(cy)}"
        f"A{num(r)} {num(r)} 0 1 1 {num(cx - r)} {num(cy)}Z"
    )


def polygon(points: list[tuple[float, float]]) -> str:
    return "M" + "L".join(f"{num(x)} {num(y)}" for x, y in points) + "Z"


def rounded_rect(x0: float, y0: float, x1: float, y1: float, r: float = 0.0) -> str:
    """Path of an axis-aligned rectangle with corner radius ``r``."""
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    if r <= 0.01:
        return f"M{num(x0)} {num(y0)}H{num(x1)}V{num(y1)}H{num(x0)}Z"
    return (
        f"M{num(x0 + r)} {num(y0)}H{num(x1 - r)}A{num(r)} {num(r)} 0 0 1 {num(x1)} {num(y0 + r)}"
        f"V{num(y1 - r)}A{num(r)} {num(r)} 0 0 1 {num(x1 - r)} {num(y1)}H{num(x0 + r)}"
        f"A{num(r)} {num(r)} 0 0 1 {num(x0)} {num(y1 - r)}V{num(y0 + r)}"
        f"A{num(r)} {num(r)} 0 0 1 {num(x0 + r)} {num(y0)}Z"
    )


def chamfer(x0: float, y0: float, x1: float, y1: float, c: float) -> list[tuple[float, float]]:
    """Corners of an axis-aligned rectangle with 45-degree chamfers of size ``c``."""
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    c = min(c, (x1 - x0) / 2, (y1 - y0) / 2)
    return [
        (x0 + c, y0),
        (x1 - c, y0),
        (x1, y0 + c),
        (x1, y1 - c),
        (x1 - c, y1),
        (x0 + c, y1),
        (x0, y1 - c),
        (x0, y0 + c),
    ]


def place(
    points: list[tuple[float, float]], angle: float, ox: float, oy: float
) -> list[tuple[float, float]]:
    """Points rotated by ``angle`` (degrees, clockwise on screen) and moved by ``(ox, oy)``."""
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    return [(ox + x * c - y * s, oy + x * s + y * c) for x, y in points]


def link_angle(x0: float, y0: float, x1: float, y1: float) -> float:
    """Screen rotation (degrees) that maps the local +x axis onto the segment."""
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def direction(angle: float) -> tuple[float, float]:
    """Unit vector on screen of an angle measured clockwise from up."""
    r = math.radians(angle)
    return math.sin(r), -math.cos(r)


def cast_link(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    w0: float,
    w1: float,
    c: float,
    ext0: float,
    ext1: float,
) -> str:
    """Tapered bar from ``(x0, y0)`` to ``(x1, y1)``, ``w0`` wide at the start and ``w1`` at the
    end, with chamfered ends that reach ``ext0`` and ``ext1`` beyond the end points."""
    length = math.hypot(x1 - x0, y1 - y0)
    a = link_angle(x0, y0, x1, y1)
    h0, h1 = w0 / 2, w1 / 2
    points = [
        (-ext0, -h0 + c),
        (-ext0 + c, -h0),
        (length + ext1 - c, -h1),
        (length + ext1, -h1 + c),
        (length + ext1, h1 - c),
        (length + ext1 - c, h1),
        (-ext0 + c, h0),
        (-ext0, h0 - c),
    ]
    return polygon(place(points, a, x0, y0))


# ----------------------------------------------------------------------------- type


class Face:
    """A font at fixed values of its axes: advances, pair kerning (the ``kern`` feature),
    bounds and outlines. Text runs left to right, one glyph per character."""

    def __init__(self, path: Path, **axes: float) -> None:
        font = TTFont(path)
        if "fvar" in font:
            font = instancer.instantiateVariableFont(font, axes, inplace=False)
        self.font = font
        self.key = path.name.split(".")[0] + "".join(f"-{k}{v:g}" for k, v in sorted(axes.items()))
        self.upm = font["head"].unitsPerEm
        self.glyphs = font.getGlyphSet()
        self.cmap = font.getBestCmap()
        self.metrics = font["hmtx"].metrics
        self._pairs = self._kern_subtables() if "GPOS" in font else []
        self._kerned: dict[tuple[str, str], int] = {}

    def _kern_subtables(self) -> list[object]:
        """Pair-positioning subtables of the ``kern`` feature, in lookup order."""
        gpos = self.font["GPOS"].table
        indices: list[int] = []
        for record in gpos.FeatureList.FeatureRecord:
            if record.FeatureTag == "kern":
                indices += [i for i in record.Feature.LookupListIndex if i not in indices]
        found = []
        for index in sorted(indices):
            for sub in gpos.LookupList.Lookup[index].SubTable:
                sub = getattr(sub, "ExtSubTable", sub)
                if hasattr(sub, "PairSet") or hasattr(sub, "Class1Record"):
                    found.append(sub)
        return found

    def glyph(self, char: str) -> str:
        return self.cmap[ord(char)]

    def advance(self, char: str) -> int:
        return self.metrics[self.glyph(char)][0]

    def kern(self, left: str, right: str) -> int:
        """Pair adjustment of two characters in font units."""
        pair = (left, right)
        if pair not in self._kerned:
            self._kerned[pair] = self._kern(self.glyph(left), self.glyph(right))
        return self._kerned[pair]

    def _kern(self, first: str, second: str) -> int:
        for sub in self._pairs:
            if first not in sub.Coverage.glyphs:
                continue
            if sub.Format == 1:
                pairs = sub.PairSet[sub.Coverage.glyphs.index(first)].PairValueRecord
                match = next((p for p in pairs if p.SecondGlyph == second), None)
                if match is None:
                    continue
                return getattr(match.Value1, "XAdvance", 0) or 0
            one = sub.ClassDef1.classDefs.get(first, 0)
            two = sub.ClassDef2.classDefs.get(second, 0)
            return getattr(sub.Class1Record[one].Class2Record[two].Value1, "XAdvance", 0) or 0
        return 0

    def bounds(self, char: str) -> tuple[float, float, float, float]:
        pen = BoundsPen(self.glyphs)
        self.glyphs[self.glyph(char)].draw(pen)
        return pen.bounds

    def outline(self, char: str, x: float, y: float, scale: float) -> str:
        """SVG path of one letter, its origin at ``(x, y)``, ``scale`` pixels per font unit."""
        pen = SVGPathPen(self.glyphs, ntos=lambda v: num(v))
        self.glyphs[self.glyph(char)].draw(TransformPen(pen, (scale, 0, 0, -scale, x, y)))
        return pen.getCommands()

    def layout(self, text: str, tracking: float = 0.0) -> tuple[list[tuple[str, float]], float]:
        """Glyph names with their x offsets in font units, and the advance of the line.
        ``tracking`` is added between two glyphs, in ems."""
        placed: list[tuple[str, float]] = []
        x, previous = 0.0, None
        for char in text:
            if previous is not None:
                x += self.kern(previous, char) + tracking * self.upm
            placed.append((self.glyph(char), x))
            x += self.advance(char)
            previous = char
        return placed, x

    def width(self, text: str, size: float, tracking: float = 0.0) -> float:
        """Advance of a line at ``size`` pixels per em."""
        return self.layout(text, tracking)[1] * size / self.upm


@cache
def outfit() -> Face:
    """Outfit ExtraBold."""
    return Face(FONT, wght=800)


class Lettering:
    """The text of one picture as outlines. Each glyph is stored once in ``<defs>``, in font
    units, and placed with ``<use>``."""

    def __init__(self) -> None:
        self._defs: dict[str, str] = {}

    def _glyph(self, face: Face, name: str) -> str | None:
        key = f"{face.key}-{name}".replace(".", "_")
        if key not in self._defs:
            pen = SVGPathPen(face.glyphs, ntos=lambda v: num(v, 0))
            face.glyphs[name].draw(pen)
            self._defs[key] = pen.getCommands()
        return key if self._defs[key] else None

    def text(
        self,
        face: Face,
        words: str,
        x: float,
        y: float,
        size: float,
        fill: str,
        anchor: str = "start",
        tracking: float = 0.0,
    ) -> tuple[str, float]:
        """A group that draws ``words`` with the baseline at ``y``, and its width. ``anchor``
        (``start``, ``middle`` or ``end``) is the point of the line at ``x``."""
        placed, advance = face.layout(words, tracking)
        scale = size / face.upm
        width = advance * scale
        x -= {"start": 0.0, "middle": width / 2, "end": width}[anchor]
        uses = "".join(
            f'<use href="#{key}" x="{num(offset, 1)}"/>'
            for name, offset in placed
            if (key := self._glyph(face, name)) is not None
        )
        group = (
            f'<g fill="{fill}" transform="matrix({num(scale, 5)} 0 0 {num(-scale, 5)} '
            f'{num(x)} {num(y)})">{uses}</g>'
        )
        return group, width

    def defs(self) -> str:
        return (
            "<defs>"
            + "".join(f'<path id="{key}" d="{d}"/>' for key, d in self._defs.items() if d)
            + "</defs>"
        )


# ----------------------------------------------------------------------------- kinematics


@dataclass
class Arm:
    """A planar arm with three joints: shoulder, elbow and wrist."""

    S: tuple[float, float]  # shoulder pivot
    L1: float  # shoulder to elbow
    L2: float  # elbow to wrist
    D: float  # wrist to the center of the block along the gripper axis
    final: dict[str, float]  # absolute angles a1, a2, a3 of the final pose

    def fk(
        self, a1: float, a2: float, a3: float
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Elbow, wrist and block center for the absolute angles of the three links."""
        sx, sy = self.S
        u1 = direction(a1)
        elbow = (sx + self.L1 * u1[0], sy + self.L1 * u1[1])
        u2 = direction(a2)
        wrist = (elbow[0] + self.L2 * u2[0], elbow[1] + self.L2 * u2[1])
        u3 = direction(a3)
        block = (wrist[0] + self.D * u3[0], wrist[1] + self.D * u3[1])
        return elbow, wrist, block

    def ik(self, wrist: tuple[float, float], a3: float) -> dict[str, float]:
        """Absolute angles that put the wrist at ``wrist``, elbow up."""
        sx, sy = self.S
        dx, dy = wrist[0] - sx, wrist[1] - sy
        dist = math.hypot(dx, dy)
        phi = math.degrees(math.atan2(dx, -dy))
        c = (self.L1**2 + dist**2 - self.L2**2) / (2 * self.L1 * dist)
        if abs(c) > 1:
            raise ValueError(f"unreachable wrist target {wrist}, distance {dist:.0f}")
        a1 = phi - math.degrees(math.acos(c))
        u1 = direction(a1)
        elbow = (sx + self.L1 * u1[0], sy + self.L1 * u1[1])
        a2 = math.degrees(math.atan2(wrist[0] - elbow[0], -(wrist[1] - elbow[1])))
        return {"a1": a1, "a2": a2, "a3": a3}

    def ik_block(self, block: tuple[float, float], a3: float = 180.0) -> dict[str, float]:
        """Absolute angles that put the block center at ``block``."""
        u3 = direction(a3)
        return self.ik((block[0] - self.D * u3[0], block[1] - self.D * u3[1]), a3)


def wrap(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def to_joints(pose: dict[str, float]) -> dict[str, float]:
    """Joint angles (relative) of a pose given as absolute link angles."""
    return {
        "q1": pose["a1"],
        "q2": wrap(pose["a2"] - pose["a1"]),
        "q3": wrap(pose["a3"] - pose["a2"]),
    }


# ----------------------------------------------------------------------------- springs


@dataclass
class Spring:
    omega: float = 11.0  # natural frequency, rad/s
    zeta: float = 0.8  # damping ratio


Event = tuple[float, str, float, Spring]


def simulate(
    duration: float, init: dict[str, float], events: list[Event], fps: int = 60, sub: int = 40
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """One damped spring per channel. ``events`` are ``(time, channel, target, spring)``. A new
    target keeps the position and the velocity of the channel. Returns the frame times and the
    position of each channel at each frame."""
    channels = list(init)
    pos = {c: float(init[c]) for c in channels}
    vel = dict.fromkeys(channels, 0.0)
    target = dict(pos)
    springs = {c: Spring() for c in channels}
    pending = sorted(events, key=lambda e: e[0])
    n = round(duration * fps) + 1
    dt = 1.0 / fps / sub
    times = np.arange(n) / fps
    out = {c: np.zeros(n) for c in channels}
    k = 0
    t = 0.0
    for i in range(n):
        ti = times[i]
        while t < ti - 1e-12:
            while k < len(pending) and pending[k][0] <= t + 1e-12:
                _, c, value, spring = pending[k]
                target[c] = value
                springs[c] = spring
                k += 1
            for c in channels:
                w, z = springs[c].omega, springs[c].zeta
                acc = w * w * (target[c] - pos[c]) - 2 * z * w * vel[c]
                vel[c] += acc * dt
                pos[c] += vel[c] * dt
            t += dt
        while k < len(pending) and pending[k][0] <= ti + 1e-12:
            _, c, value, spring = pending[k]
            target[c] = value
            springs[c] = spring
            k += 1
        for c in channels:
            out[c][i] = pos[c]
    return times, out


def simplify(t: np.ndarray, ys: np.ndarray, tol: float) -> np.ndarray:
    """Indices of the samples that Ramer-Douglas-Peucker keeps from a series of vectors."""
    keep = np.zeros(len(t), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(t) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        w = (t[a + 1 : b] - t[a]) / (t[b] - t[a])
        interp = ys[a] + (ys[b] - ys[a]) * w[:, None]
        err = np.abs(ys[a + 1 : b] - interp).max(axis=1)
        j = int(err.argmax())
        if err[j] > tol:
            m = a + 1 + j
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.nonzero(keep)[0]


def keyframes(name: str, times: np.ndarray, values: np.ndarray, fmt, tol: float) -> str:
    """CSS ``@keyframes`` from sampled offsets to the final pose. ``fmt`` maps a row of values
    to a transform. The last frame is exactly the final pose."""
    end = times[-1]
    rows = np.array(np.atleast_2d(values.T).T if values.ndim == 1 else values, dtype=float)
    rows[-1] = 0.0
    steps = [
        f"{num(100 * times[i] / end, 3)}%{{transform:{fmt(rows[i])}}}"
        for i in simplify(times, rows, tol)
    ]
    return f"@keyframes {name}{{{''.join(steps)}}}"


# ----------------------------------------------------------------------------- SVG


def svg(width: float, height: float, body: str, label: str = WORD, style: str = "") -> str:
    label = html.escape(label, quote=True)
    css = f"<style>{style}</style>" if style else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {num(width)} {num(height)}" '
        f'width="{num(width)}" height="{num(height)}" role="img" aria-label="{label}">'
        f"<title>{label}</title>{css}{body}</svg>\n"
    )


def joint_group(name: str, cx: float, cy: float, inner: str) -> str:
    """A group that turns about ``(cx, cy)`` when the CSS class ``name`` is animated."""
    return (
        f'<g transform="translate({num(cx)} {num(cy)})"><g class="{name}">'
        f'<g transform="translate({num(-cx)} {num(-cy)})">{inner}</g></g></g>'
    )


# ----------------------------------------------------------------------------- the arm


class ArmLetter:
    """An arm drawn in font units (y down, baseline at 0), in its final pose or animated.

    Subclasses set the geometry and draw the parts. :meth:`draw_gripper` draws in the frame of
    the wrist: origin at the wrist, +y along the gripper axis.
    """

    T = 2.4  # length of the motion, s
    fps = 60
    # times of the motion, s
    t_reach = 0.24  # the shoulder starts to turn toward the block
    stagger = 0.07  # the elbow and then the wrist follow at this interval
    t_open = 0.26  # the gripper opens this long after t_reach
    t_cart = 0.84  # the hand descends in a straight line
    t_close = 1.14  # the gripper closes on the block
    t_lift = 1.30  # the block goes up toward its final position
    t_turn = 0.10  # the wrist turns into its final angle this long after t_lift
    sp_reach = Spring(12.5, 0.82)
    sp_approach = Spring(16.0, 1.0)
    sp_lift = Spring(10.5, 0.8)
    sp_turn = Spring(12.0, 0.8)
    sp_grip = Spring(28.0, 0.9)
    hover = 70.0  # height of the block center above the pick point before the descent

    arm: Arm
    R: float  # half the side of the block
    fw: float  # width of a finger
    g_hold: float  # distance from the gripper axis to a finger center when holding the block
    g_closed: float
    g_open: float
    rad_elbow: float
    rad_wrist: float
    base_half: float
    start: dict[str, float]  # absolute angles a2 and a3 of the upright r
    B0: tuple[float, float]  # block center on the baseline
    Bf: tuple[float, float]  # block center in the final pose

    # ---- parts, drawn with a palette
    def draw_base(self, t: dict) -> str:
        return ""

    def draw_upper(self, t: dict, S, E) -> str:
        raise NotImplementedError

    def draw_shoulder(self, t: dict, S) -> str:
        return ""

    def draw_forearm(self, t: dict, E, W) -> str:
        raise NotImplementedError

    def draw_elbow(self, t: dict, E) -> str:
        return ""

    def draw_gripper(self, t: dict) -> dict[str, str]:
        """Keys: body, left and right (the fingers at the holding gap), top (drawn last)."""
        raise NotImplementedError

    def hand_outline(self, gap: float) -> list[tuple[float, float]]:
        """Points on the palm and the fingertips in the frame of the wrist."""
        raise NotImplementedError

    def draw_object(self, t: dict, B) -> str:
        r = self.R
        x, y = B
        return f'<path fill="{t["obj"]}" d="{polygon(chamfer(x - r, y - r, x + r, y + r, 12))}"/>'

    # ---- motion
    def poses(self) -> tuple[dict, dict, dict]:
        """Upright r, the pose above the block, and the final pose."""
        upright = {"a1": 0.0, **self.start}
        above = self.arm.ik_block((self.B0[0], self.B0[1] - self.hover), 180.0)
        return upright, above, self.arm.final

    def events(self) -> tuple[dict[str, float], list[Event], float, float]:
        """Initial values, spring events, time of the grasp and start of the straight descent.

        The shoulder, the elbow and the wrist turn in sequence to the pose above the block and
        the gripper opens. From the descent on, the block center and the wrist angle are springs
        and the joints follow by inverse kinematics. The hand closes, lifts the block and turns
        into the final pose.
        """
        upright, above, _ = self.poses()
        j0, jh = to_joints(upright), to_joints(above)
        _, _, Bh = self.arm.fk(above["a1"], above["a2"], above["a3"])
        init = dict(j0, g=self.g_closed, bx=Bh[0], by=Bh[1], a3=180.0)
        events: list[Event] = [
            (self.t_reach + self.stagger * k, j, jh[j], self.sp_reach)
            for k, j in enumerate(("q1", "q2", "q3"))
        ]
        events += [
            (self.t_reach + self.t_open, "g", self.g_open, self.sp_grip),
            (self.t_cart, "by", self.B0[1], self.sp_approach),
            (self.t_close, "g", self.g_hold, self.sp_grip),
            (self.t_lift, "bx", self.Bf[0], self.sp_lift),
            (self.t_lift, "by", self.Bf[1], self.sp_lift),
            (self.t_lift + self.t_turn, "a3", self.arm.final["a3"], self.sp_turn),
        ]
        return init, events, self.t_close + 0.06, self.t_cart

    @property
    def sim(self) -> dict:
        """The motion, simulated once: joint channels, gripper gap and block path."""
        if getattr(self, "_sim", None) is None:
            self._sim = self._simulate()
        return self._sim

    def _simulate(self) -> dict:
        init, events, grasp, cart = self.events()
        times, ch = simulate(self.T, init, events, fps=self.fps)
        for i, t in enumerate(times):
            if t + 1e-9 < cart:
                continue
            joints = to_joints(self.arm.ik_block((ch["bx"][i], ch["by"][i]), ch["a3"][i]))
            u = min(1.0, (t - cart) / 0.15)
            u = u * u * (3 - 2 * u)  # blend from the joint springs to the inverse kinematics
            for q in ("q1", "q2", "q3"):
                ch[q][i] = ch[q][i] + (joints[q] - ch[q][i]) * u
        n = len(times)
        bx, by = np.zeros(n), np.zeros(n)
        held = None
        for i, t in enumerate(times):
            a1 = ch["q1"][i]
            a2 = a1 + ch["q2"][i]
            a3 = a2 + ch["q3"][i]
            _, _, B = self.arm.fk(a1, a2, a3)
            if t < grasp:
                bx[i], by[i] = self.B0
            else:
                if held is None:
                    held = (B[0] - self.B0[0], B[1] - self.B0[1])
                k = math.exp(-(t - grasp) / 0.08)
                bx[i], by[i] = B[0] - held[0] * k, B[1] - held[1] * k
        return {"times": times, "ch": ch, "bx": bx, "by": by}

    def frames(self, step: int = 2):
        """Elbow, wrist, absolute wrist angle, gripper gap and block center of every
        ``step``-th frame."""
        sim = self.sim
        ch = sim["ch"]
        for i in range(0, len(sim["times"]), step):
            a1 = ch["q1"][i]
            a2 = a1 + ch["q2"][i]
            a3 = a2 + ch["q3"][i]
            E, W, _ = self.arm.fk(a1, a2, a3)
            yield E, W, a3, ch["g"][i], (sim["bx"][i], sim["by"][i])

    # ---- drawing
    def build(self, t: dict, prefix: str | None = None) -> tuple[str, str]:
        """The arm in its final pose, and with ``prefix`` the CSS that animates it."""
        F = self.arm.final
        E, W, B = self.arm.fk(F["a1"], F["a2"], F["a3"])
        S = self.arm.S
        grip = self.draw_gripper(t)

        def joint(name: str, cx: float, cy: float, inner: str) -> str:
            return joint_group(f"{prefix}{name}", cx, cy, inner) if prefix else inner

        def moving(name: str, inner: str) -> str:
            return f'<g class="{prefix}{name}">{inner}</g>' if prefix else inner

        fingers = moving("fl", grip["left"]) + moving("fr", grip["right"])
        hand = (
            f'<g transform="translate({num(W[0])} {num(W[1])}) rotate({num(F["a3"] - 180.0, 3)})">'
            + grip["body"]
            + fingers
            + grip["top"]
            + "</g>"
        )
        j3 = joint("j3", W[0], W[1], hand)
        j2 = joint("j2", E[0], E[1], self.draw_forearm(t, E, W) + j3 + self.draw_elbow(t, E))
        j1 = joint("j1", S[0], S[1], self.draw_upper(t, S, E) + j2 + self.draw_shoulder(t, S))
        markup = self.draw_base(t) + moving("ob", self.draw_object(t, B)) + j1
        return markup, (self.css(prefix) if prefix else "")

    def css(self, p: str) -> str:
        """Animation rules and keyframes of the joints, the fingers and the block."""
        sim = self.sim
        t, ch = sim["times"], sim["ch"]
        final = to_joints(self.arm.final)
        rules, frames = [], []
        for c, j in (("j1", "q1"), ("j2", "q2"), ("j3", "q3")):
            frames.append(
                keyframes(
                    f"{p}k{c}", t, ch[j] - final[j], lambda r: f"rotate({num(r[0], 2)}deg)", 0.04
                )
            )
            rules.append(f".{p}{c}{{animation:{p}k{c} {self.T}s linear both}}")
        gap = ch["g"] - self.g_hold
        if np.abs(gap).max() > 0.05:
            shift = lambda r: f"translate({num(r[0], 1)}px,0)"  # noqa: E731
            frames.append(keyframes(f"{p}kfl", t, -gap, shift, 0.3))
            frames.append(keyframes(f"{p}kfr", t, gap, shift, 0.3))
            rules.append(
                f".{p}fl{{animation:{p}kfl {self.T}s linear both}}"
                f".{p}fr{{animation:{p}kfr {self.T}s linear both}}"
            )
        F = self.arm.final
        _, _, B = self.arm.fk(F["a1"], F["a2"], F["a3"])
        path = np.stack([sim["bx"] - B[0], sim["by"] - B[1]], axis=1)
        frames.append(
            keyframes(
                f"{p}kob",
                t,
                path,
                lambda r: f"translate({num(r[0], 1)}px,{num(r[1], 1)}px)",
                0.3,
            )
        )
        rules.append(f".{p}ob{{animation:{p}kob {self.T}s linear both}}")
        still = ",".join(f".{p}{c}" for c in ("j1", "j2", "j3", "fl", "fr", "ob"))
        return (
            "".join(rules)
            + "".join(frames)
            + f"@media (prefers-reduced-motion:reduce){{{still}{{animation:none}}}}"
        )

    def bbox(self) -> tuple[float, float, float, float]:
        """Bounding box of the final pose: x0, y0, x1, y1."""
        F = self.arm.final
        E, W, B = self.arm.fk(F["a1"], F["a2"], F["a3"])
        S = self.arm.S
        xs = [
            S[0] - self.base_half,
            S[0] + self.base_half,
            E[0] - self.rad_elbow,
            E[0] + self.rad_elbow,
            W[0] - self.rad_wrist,
            W[0] + self.rad_wrist,
            B[0] - self.R,
            B[0] + self.R,
        ]
        ys = [0.0, E[1] - self.rad_elbow, W[1] - self.rad_wrist, B[1] + self.R]
        for lx, ly in self.hand_outline(self.g_hold):
            x, y = place([(lx, ly)], F["a3"] - 180, W[0], W[1])[0]
            xs.append(x)
            ys.append(y)
        return min(xs), min(ys), max(xs), max(ys)


class WordArm(ArmLetter):
    """The r of the wordmark: links about as wide as a stem of Outfit ExtraBold (174 font
    units), the upper arm rising above the x-height toward the cap height, and two joint dots."""

    TOP = 645.0  # top edge of the upper arm above the baseline in the final pose
    COLUMN = 210.0  # height of the shoulder above the baseline
    LEAN = 16.0  # lean of the upper arm in the final pose
    A2, A3 = 96.0, 178.0  # absolute angles of the forearm and the gripper in the final pose
    L2 = 218.0  # elbow to wrist
    START_DX = 10.0  # the block starts this far left of its final position, on the baseline

    def __init__(self) -> None:
        self.face = outfit()
        self.w1a, self.w1b, self.w2 = 180, 166, 156  # upper arm at both ends, forearm
        self.dot = 32
        self.foot_h = 40
        self.base_half = self.w1a / 2 + 28
        self.R, self.fw = 56, 50
        self.palm_y0 = self.w2 / 2 - 26
        self.palm_y1 = self.palm_y0 + 50
        self.f_y0 = self.palm_y1 - 14
        self.g_hold = self.R + self.fw / 2
        self.g_closed = self.fw / 2 + 1
        self.g_open = self.g_hold + 20
        D = self.palm_y1 + 4 + self.R
        self.FL = D + 0.6 * self.R - self.f_y0  # finger length
        self.rad_elbow = self.rad_wrist = self.w1a / 2
        self.start = {"a2": 90.0, "a3": 180.0}
        S = (self.base_half, -self.COLUMN)
        Ey = -self.TOP + self.w1b / 2
        L1 = (S[1] - Ey) / math.cos(math.radians(self.LEAN))
        final = {"a1": self.LEAN, "a2": self.A2, "a3": self.A3}
        self.arm = Arm(S=S, L1=L1, L2=self.L2, D=D, final=final)
        self.Bf = self.arm.fk(self.LEAN, self.A2, self.A3)[2]
        self.B0 = (self.Bf[0] - self.START_DX, -self.R)
        self.space(S[0] - self.w1a / 2 - 22)

    def space(self, stem_left: float, clear: float = 30.0) -> None:
        """Space the r as a letter of the face.

        The left edge of the stem (``stem_left``) sits where the r of the font starts, and the
        rightmost point of the final pose keeps the distance of the font from n to a. Points of
        the motion below the top of the a keep ``clear`` from it.
        """
        face = self.face
        self.left = face.bounds("r")[0] - stem_left
        right = self.bbox()[2]
        n_rsb = face.advance("n") - face.bounds("n")[2]
        a_lsb = face.bounds("a")[0]
        want = right + n_rsb + face.kern("n", "a")
        top_a = -(face.bounds("a")[3] + 20)
        low = [x for x, y in self.motion_points() if y > top_a]
        self.advance = max(want, max(low) + clear - a_lsb)

    def motion_points(self) -> list[tuple[float, float]]:
        """Points on the joints, the hand and the block over the whole motion."""
        points = []
        for E, W, a3, gap, (bx, by) in self.frames():
            for (px, py), r in ((E, self.rad_elbow), (W, self.rad_wrist)):
                points += [(px - r, py), (px + r, py), (px, py - r), (px, py + r)]
            for lx, ly in self.hand_outline(gap):
                points.append(place([(lx, ly)], a3 - 180, W[0], W[1])[0])
            points += [(bx - self.R, by), (bx + self.R, by), (bx, by - self.R), (bx, by + self.R)]
        return points

    def motion_top(self) -> float:
        """Highest point (lowest y) of the joints, the hand and the block over the motion."""
        ys = []
        for E, W, a3, gap, (_, by) in self.frames():
            for (_, py), r in ((E, self.rad_elbow), (W, self.rad_wrist)):
                ys += [py - r, py + r]
            for lx, ly in self.hand_outline(gap):
                ys.append(place([(lx, ly)], a3 - 180, W[0], W[1])[0][1])
            ys.append(by - self.R)
        return min(ys)

    def draw_base(self, t: dict) -> str:
        sx, sy = self.arm.S
        h = self.w1a / 2
        foot = polygon(chamfer(sx - self.base_half, -self.foot_h, sx + self.base_half, 0, 12))
        column = polygon(
            [(sx - h, -self.foot_h + 2), (sx - h, sy), (sx + h, sy), (sx + h, -self.foot_h + 2)]
        )
        return f'<path fill="{t["base"]}" d="{foot}"/><path fill="{t["link"]}" d="{column}"/>'

    def draw_upper(self, t: dict, S, E) -> str:
        link = cast_link(S[0], S[1], E[0], E[1], self.w1a, self.w1b, 40, 0, self.w1b / 2)
        d = link + circle(S[0], S[1], self.w1a / 2)  # rounded at the shoulder
        return f'<path fill="{t["link"]}" d="{d}"/>'

    def draw_shoulder(self, t: dict, S) -> str:
        return f'<path fill="{t["dot"]}" d="{circle(S[0], S[1], self.dot)}"/>'

    def draw_forearm(self, t: dict, E, W) -> str:
        d = cast_link(E[0], E[1], W[0], W[1], self.w2, self.w2 * 0.92, 36, self.w2 / 2, 24)
        return f'<path fill="{t["link"]}" d="{d}"/>'

    def draw_elbow(self, t: dict, E) -> str:
        return f'<path fill="{t["dot"]}" d="{circle(E[0], E[1], self.dot)}"/>'

    def draw_gripper(self, t: dict) -> dict[str, str]:
        pw = self.g_hold + self.fw / 2 + 4
        palm = polygon(chamfer(-pw, self.palm_y0, pw, self.palm_y1, 14))
        return {
            "body": f'<path fill="{t["grip"]}" d="{palm}"/>',
            "left": finger(t["grip"], -self.g_hold, -1, self.fw, self.f_y0, self.FL, 18),
            "right": finger(t["grip"], self.g_hold, 1, self.fw, self.f_y0, self.FL, 18),
            "top": "",
        }

    def hand_outline(self, gap: float) -> list[tuple[float, float]]:
        y1 = self.f_y0 + self.FL
        pw = self.g_hold + self.fw / 2 + 4
        h = self.fw / 2
        return [
            (-gap - h, y1),
            (gap + h, y1),
            (-gap - h, self.f_y0),
            (gap + h, self.f_y0),
            (-pw, self.palm_y0),
            (pw, self.palm_y0),
        ]


class MarkArm(ArmLetter):
    """The arm of the 512 px mark: tapered cast links, bolted hubs, a wrist hub and a
    pedestal, in its final pose."""

    def __init__(self) -> None:
        self.w1a, self.w1b, self.w2 = 208, 176, 160  # upper arm at both ends, forearm
        self.rad_sh, self.rad_elbow, self.rad_wrist = 106, 94, 62  # hubs
        self.base_half = 168
        self.R, self.fw, self.FL = 56, 50, 92
        self.palm_y0, self.palm_y1 = 38, 94
        self.f_y0 = self.palm_y1 - 16
        D = self.palm_y1 + 4 + self.R
        self.g_hold = self.R + self.fw / 2
        S = (150.0, -134.0)
        lean = 22.0
        Ey = -(499 + 2) + self.w2 / 2  # top of the forearm 2 units above the x-height, 499
        L1 = (S[1] - Ey) / math.cos(math.radians(lean))
        self.arm = Arm(S=S, L1=L1, L2=150, D=D, final={"a1": lean, "a2": 94.0, "a3": 176.0})

    def hub(self, t: dict, center, rad: float, bolts: bool = True) -> str:
        x, y = center
        out = (
            f'<path fill="{t["link"]}" d="{circle(x, y, rad)}"/>'
            f'<path fill="{t["hub"]}" d="{circle(x, y, rad * 0.52)}"/>'
            f'<path fill="{t["cap"]}" d="{circle(x, y, rad * 0.2)}"/>'
        )
        if bolts:
            d = "".join(
                circle(
                    x + rad * 0.81 * math.cos(math.radians(a)),
                    y + rad * 0.81 * math.sin(math.radians(a)),
                    rad * 0.075,
                )
                for a in range(30, 390, 60)
            )
            out += f'<path fill="{t["hub"]}" d="{d}"/>'
        return out

    def draw_base(self, t: dict) -> str:
        sx = self.arm.S[0]
        foot = polygon(chamfer(sx - 168, -40, sx + 168, 0, 12))
        pedestal = polygon([(sx - 132, -34), (sx + 132, -34), (sx + 100, -112), (sx - 100, -112)])
        return f'<path fill="{t["base"]}" d="{foot}{pedestal}"/>'

    def draw_upper(self, t: dict, S, E) -> str:
        d = cast_link(S[0], S[1], E[0], E[1], self.w1a, self.w1b, 44, 64, 74)
        return f'<path fill="{t["link"]}" d="{d}"/>'

    def draw_shoulder(self, t: dict, S) -> str:
        return self.hub(t, S, self.rad_sh)

    def draw_forearm(self, t: dict, E, W) -> str:
        d = cast_link(E[0], E[1], W[0], W[1], self.w2, self.w2 * 0.84, 36, 44, 40)
        return f'<path fill="{t["link"]}" d="{d}"/>'

    def draw_elbow(self, t: dict, E) -> str:
        return self.hub(t, E, self.rad_elbow)

    def draw_gripper(self, t: dict) -> dict[str, str]:
        pw = self.g_hold + self.fw / 2 + 6
        body = (
            f'<path fill="{t["grip"]}" d="{polygon(chamfer(-46, 0, 46, self.palm_y0 + 8, 10))}'
            f'{polygon(chamfer(-pw, self.palm_y0, pw, self.palm_y1, 16))}"/>'
        )
        return {
            "body": body,
            "left": finger(t["grip"], -self.g_hold, -1, self.fw, self.f_y0, self.FL, 20),
            "right": finger(t["grip"], self.g_hold, 1, self.fw, self.f_y0, self.FL, 20),
            "top": self.hub(t, (0, 0), self.rad_wrist, bolts=False),
        }

    def hand_outline(self, gap: float) -> list[tuple[float, float]]:
        y1 = self.f_y0 + self.FL
        pw = self.g_hold + self.fw / 2 + 6
        h = self.fw / 2
        return [
            (-gap - h, y1),
            (gap + h, y1),
            (-gap - h, self.f_y0),
            (gap + h, self.f_y0),
            (-pw, self.palm_y0),
            (pw, self.palm_y0),
        ]


def finger(
    fill: str, cx: float, side: int, width: float, y0: float, length: float, c: float
) -> str:
    """A finger centered on ``cx`` from ``y0`` down ``length``. The inner corner of its tip is
    chamfered by ``c``. ``side`` is -1 for the left finger and 1 for the right one."""
    h = width / 2
    y1 = y0 + length
    if side < 0:
        points = [(cx - h, y0), (cx + h, y0), (cx + h, y1 - c), (cx + h - c, y1), (cx - h, y1)]
    else:
        points = [(cx - h, y0), (cx + h, y0), (cx + h, y1), (cx - h + c, y1), (cx - h, y1 - c)]
    return f'<path fill="{fill}" d="{polygon(points)}"/>'


# ----------------------------------------------------------------------------- pictures


def wordmark_svg(
    arm: WordArm,
    theme: str,
    animated: bool = False,
    label: str = WORD,
    size: float = 200,
    pad: float = 8,
) -> str:
    """The wordmark at ``size`` pixels per em on a ``theme`` page (``light`` or ``dark``).
    With ``animated`` the arm picks up the block once."""
    face = arm.face
    s = size / face.upm
    xs: list[float] = []
    x = 0.0
    for i, ch in enumerate(WORD):
        if i == 1:  # the arm takes the place of the r: its own side bearings, no kerning
            x += arm.left
            xs.append(x)
            x += arm.advance
            continue
        if i > 2:
            x += face.kern(WORD[i - 1], ch)
        xs.append(x)
        x += face.advance(ch)
    top_u = min(-max(face.bounds(c)[3] for c in "GPd"), arm.motion_top())
    bottom_u = -face.bounds("p")[1]
    left_u = min(face.bounds("G")[0], 0)
    right_u = max(x - (face.advance("a") - face.bounds("a")[2]), 0)
    width = (right_u - left_u) * s + 2 * pad
    height = (bottom_u - top_u) * s + 2 * pad
    ox = pad - left_u * s
    base = pad - top_u * s
    palette = WORD_PALETTES[theme]
    letters = "".join(
        face.outline(ch, ox + xs[i] * s, base, s) for i, ch in enumerate(WORD) if i != 1
    )
    markup, css = arm.build(palette, f"g{theme[0]}w" if animated else None)
    body = (
        f'<path fill="{palette["ink"]}" d="{letters}"/>'
        f'<g transform="translate({num(ox + xs[1] * s)} {num(base)}) scale({num(s, 5)})">'
        f"{markup}</g>"
    )
    return svg(width, height, body, label, css)


def mark_svg(arm: MarkArm, theme: str, size: int = 512) -> str:
    """The mark: the arm on a rounded tile, graphite on light pages and a lighter graphite on
    dark pages."""
    tile = GRAPHITE if theme == "light" else TILE_DARK
    fill, radius, dx = 0.60, 0.225, -0.01  # share of the tile, corner radius, shift left
    x0, y0, x1, y1 = arm.bbox()
    s = size * fill / max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tx = size / 2 - cx * s + dx * size
    ty = size / 2 - cy * s
    markup, _ = arm.build(MARK_PALETTE)
    body = (
        f'<rect width="{size}" height="{size}" rx="{num(size * radius)}" fill="{tile}"/>'
        f'<g transform="translate({num(tx)} {num(ty)}) scale({num(s, 5)})">{markup}</g>'
    )
    return svg(size, size, body)


def small_mark_svg(theme: str) -> str:
    """The mark for 16 and 32 px on a 32-unit grid: a solid orange arm, a light gripper and
    the block, on the tile of the mark."""
    tile = GRAPHITE if theme == "light" else TILE_DARK
    o, g = ORANGE_DARK, "#e4e7eb"
    S, E, W = (10.4, 22.0), (15.4, 9.6), (23.0, 10.2)
    upper = cast_link(*S, *E, 7.4, 6.4, 1.6, 2.4, 2.6)
    fore = cast_link(*E, *W, 5.8, 5.0, 1.4, 1.6, 1.4)
    body = (
        f'<rect width="32" height="32" rx="7" fill="{tile}"/>'
        f'<path fill="{g}" d="{polygon(chamfer(4.6, 25.6, 16.2, 27.6, 0.6))}'
        f'{polygon([(6.2, 25.8), (14.6, 25.8), (13.2, 22.4), (7.6, 22.4)])}"/>'
        f'<path fill="{o}" d="{upper}{fore}{circle(*S, 3.8)}{circle(*E, 3.6)}"/>'
        f'<path fill="{g}" d="{polygon(chamfer(18.0, 12.4, 28.0, 15.0, 0.8))}'
        f'{rounded_rect(18.0, 14.0, 20.4, 21.4, 0.4)}{rounded_rect(25.6, 14.0, 28.0, 21.4, 0.4)}"/>'
        f'<path fill="{o}" d="{polygon(chamfer(20.8, 15.6, 25.2, 20.0, 0.8))}"/>'
        f'<path fill="{tile}" d="{circle(*S, 1.4)}{circle(*E, 1.3)}"/>'
    )
    return svg(32, 32, body)
