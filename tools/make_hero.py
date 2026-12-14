"""Draw the leaderboard at the top of the README as animated SVG pictures.

The picture cycles through three leaderboards: GraspNet-1Billion with the RealSense camera,
GraspNet-1Billion with the Kinect camera, and GraspClutter6D. Each shows the first
:data:`ROWS` rows of :func:`tools.make_benchmark_pages.ranked` for the first collision-filter
setting of the leaderboard page (the filter off): the measured AP on test seen (on
GraspClutter6D, the AP) as a bar and a number, and the reported value of a like-for-like row
as a tick. Every row of a board has the same collision-filter setting, which its caption
names. Rows that are not ranked are not shown.

GitHub shows a README picture as an image, which runs no script and loads no font. The motion
is SMIL: springs are stepped offline at :data:`STEP` over one loop of :data:`PERIOD` seconds
per leaderboard and sampled at :data:`FPS` frames per second. Each animated attribute becomes
one ``<animate>`` or ``<animateTransform>`` whose keyframes are the samples that linear
interpolation cannot drop within a tolerance. All animations share one duration and repeat.

At each change of leaderboard, a row that stays moves to its new place, a new row enters with
a blur while its bar grows from zero, and a row that is no longer shown leaves with a blur.
Numbers and ranks roll digit by digit. The tick of the reported value drops in from above, or
fades out where a leaderboard has no reported values. Layout and value springs have a damping
ratio of 0.82, opacity, blur and digit springs 0.9.

The loop opens on the first leaderboard at rest and changes the leaderboard every
:data:`PERIOD` seconds, the first time after :data:`FIRST` seconds. Each change comes to rest
within :data:`SETTLE` seconds, the last one, back to the first leaderboard, before the loop
ends. The first frame and the last frame are the same.

There are two layouts, wide (830 px) and narrow (340 px, for phones and narrow windows), each
for light and dark pages and each animated and still. The board is the slate field of the
documentation: pale on light pages, deep slate on dark pages, in a hairline frame. The still
pictures hold the first frame, for ``prefers-reduced-motion``. The text is drawn as outlines of
Archivo (``docs/assets/fonts/Archivo.var.woff2``), so the pictures need no font.

    python -m tools.make_hero           # requires fontTools
    python -m tools.make_hero --check   # exit 1 if a picture is stale

writes ``resources/hero-board-{wide,narrow}-{light,dark}.svg`` and the same names with
``-still``. :class:`Face` and :class:`Sheet` set Archivo as outlines for the other README
pictures too.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "resources"
FONT = REPO / "docs" / "assets" / "fonts" / "Archivo.var.woff2"
STEM = "hero-board"
#: Ranked rows shown of each leaderboard.
ROWS = 6
#: Caption of each leaderboard (key of ``TABLES`` in ``tools/make_benchmark_pages.py``).
#: :data:`TICK` follows when a row of the leaderboard has a reported value.
CAPTIONS = {
    "realsense": (
        "Measured AP (%) on test seen of GraspNet-1Billion, RealSense camera, collision filter off."
    ),
    "kinect": (
        "Measured AP (%) on test seen of GraspNet-1Billion, Kinect camera, collision filter off."
    ),
    "graspclutter6d": (
        "Measured AP (%) on the GraspClutter6D test split, RealSense D435, collision filter "
        "off. The library models are trained on GraspNet-1Billion, RealSense."
    ),
}
TICK = "A tick marks the reported value."
TITLE = (
    "Measured AP of each method without the collision filter on GraspNet-1Billion with the "
    "RealSense camera, with the Kinect camera, and on GraspClutter6D. A tick marks the "
    "reported value."
)
LEGEND = ("Measured", "Reported")

# ---------------------------------------------------------------------------- timing

FPS = 60
STEP = 1 / 240  # seconds per step of the springs
#: Layout and value springs (stiffness, damping), and the opacity, blur and digit springs.
K, C = 170.0, 2 * 0.82 * math.sqrt(170)
KS, CS = 260.0, 2 * 0.9 * math.sqrt(260)
PERIOD = 5.0  # seconds per leaderboard
#: Seconds in which a change of leaderboard comes to rest: every spring within the tolerance of
#: its keyframes.
SETTLE = 1.0
#: Time of the first change. Each leaderboard stays at rest for at least this time, the first
#: one also on loading the page.
FIRST = PERIOD - SETTLE
STAGGER = 0.032  # delay between two rows
DIGIT_STAGGER = 0.024  # delay between two digits of a number


@dataclass(frozen=True)
class Theme:
    panel: str
    edge: str  # hairline frame of the board
    ink: str
    muted: str
    bar: str  # measured value
    track: str
    line: str
    seg: str
    pill: str
    pill_ink: str
    tick: str  # reported value
    tick_edge: str


#: The board is the slate field of the documentation (``docs/stylesheets/extra.css``): ink
#: text, slate blue bars for the measured values (4.8:1 on the light field, 6.4:1 on the dark
#: one) and safety orange ticks for the reported values (3.2:1 and 7.1:1).
THEMES = {
    "light": Theme(
        panel="#e9eff6",
        edge="#d1d8e1",
        ink="#191e27",
        muted="#505c6c",
        bar="#4d6b8e",
        track="#d6dde6",
        line="#d1d8e1",
        seg="#d6dde6",
        pill="#ffffff",
        pill_ink="#191e27",
        tick="#d95f19",
        tick_edge="#e9eff6",
    ),
    "dark": Theme(
        panel="#181e25",
        edge="#2d333c",
        ink="#e8edf4",
        muted="#a9b2be",
        bar="#80a3cb",
        track="#2c343d",
        line="#2d333c",
        seg="#11151b",
        pill="#323941",
        pill_ink="#e8edf4",
        tick="#ff8a2e",
        tick_edge="#181e25",
    ),
}


@dataclass(frozen=True)
class Layout:
    width: int
    pad: int
    seg_y: int
    seg_h: int
    rows_y: int
    row_h: int
    caption: int  # size of the caption


LAYOUTS = {
    "wide": Layout(width=830, pad=26, seg_y=24, seg_h=38, rows_y=82, row_h=48, caption=14),
    "narrow": Layout(width=340, pad=14, seg_y=14, seg_h=38, rows_y=66, row_h=58, caption=14),
}


def tool(name: str) -> Any:
    """Load a module of ``tools/`` from its file (``tools/`` is not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Entry:
    """One row of a leaderboard: ``text`` is the measured value right-aligned in five
    characters, ``reported`` is ``None`` where no reported value exists."""

    key: str
    name: str
    venue: str
    value: float
    text: str
    reported: float | None


@dataclass(frozen=True)
class Board:
    key: str
    tab: str
    caption: str
    rows: tuple[Entry, ...]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def boards() -> list[Board]:
    """The leaderboards in the order of the leaderboard page, each with the first
    :data:`ROWS` rows of its ranking without the collision filter. The reported value is
    that of a like-for-like row."""
    bench = tool("make_benchmark_pages")
    found = []
    for key, (heading, _, _) in bench.TABLES.items():
        ranked = bench.ranked(key, bench.FILTERS[0])[:ROWS]
        rows = tuple(
            Entry(
                key=slug(line.name),
                name=line.name,
                venue=line.venue,
                value=float(line.measured[0]),
                text=f"{line.measured[0]:>5}",
                reported=float(line.reported[0]) if bench.compared(line) else None,
            )
            for line in ranked
        )
        caption = CAPTIONS[key]
        if any(row.reported is not None for row in rows):
            caption = f"{caption} {TICK}"
        found.append(Board(key=key, tab=heading, caption=caption, rows=rows))
    return found


# ---------------------------------------------------------------------------- type


@cache
def _variable() -> Any:
    from fontTools.ttLib import TTFont

    return TTFont(FONT)


@cache
def _instance(wght: float, wdth: float) -> Any:
    from fontTools.varLib import instancer

    return instancer.instantiateVariableFont(
        _variable(), {"wght": wght, "wdth": wdth}, inplace=False
    )


class Face:
    """Archivo at one weight and width, with the pair kerning of its ``kern`` feature and the
    tabular figures of its ``tnum`` feature."""

    def __init__(self, wght: float = 400, wdth: float = 100) -> None:
        self.font = _instance(wght, wdth)
        self.upm = self.font["head"].unitsPerEm
        self.glyphs = self.font.getGlyphSet()
        self.cmap = self.font.getBestCmap()
        self.metrics = self.font["hmtx"].metrics
        self.key = f"a{wght}w{wdth}"
        self._pairs = self._kern_subtables()
        self._tnum = self._tnum_map()
        self._kern: dict[tuple[str, str], int] = {}

    def _kern_subtables(self) -> list[Any]:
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

    def _tnum_map(self) -> dict[str, str]:
        gsub = self.font["GSUB"].table
        indices = {
            index
            for record in gsub.FeatureList.FeatureRecord
            if record.FeatureTag == "tnum"
            for index in record.Feature.LookupListIndex
        }
        found: dict[str, str] = {}
        for index in sorted(indices):
            for sub in gsub.LookupList.Lookup[index].SubTable:
                sub = getattr(sub, "ExtSubTable", sub)
                found.update(getattr(sub, "mapping", {}))
        return found

    def glyph(self, char: str) -> str:
        return self.cmap.get(ord(char)) or self.cmap[ord("?")]

    def kern(self, left: str, right: str) -> int:
        """Pair adjustment of two glyphs in font units."""
        if (left, right) in self._kern:
            return self._kern[(left, right)]
        value = 0
        for sub in self._pairs:
            if left not in sub.Coverage.glyphs:
                continue
            if sub.Format == 1:
                pairs = sub.PairSet[sub.Coverage.glyphs.index(left)].PairValueRecord
                match = next((p for p in pairs if p.SecondGlyph == right), None)
                if match is None:
                    continue
                value = getattr(match.Value1, "XAdvance", 0) or 0
            else:
                first = sub.ClassDef1.classDefs.get(left, 0)
                second = sub.ClassDef2.classDefs.get(right, 0)
                record = sub.Class1Record[first].Class2Record[second]
                value = getattr(record.Value1, "XAdvance", 0) or 0
            break
        self._kern[(left, right)] = value
        return value

    def names(self, text: str, numeric: bool = False) -> list[str]:
        found = [self.glyph(char) for char in text]
        return [self._tnum.get(name, name) for name in found] if numeric else found

    def layout(
        self, text: str, tracking: float = 0.0, numeric: bool = False
    ) -> tuple[list[tuple[str, float]], float]:
        """Glyph names with their x offsets in font units, and the advance of the line.
        ``tracking`` is added after each glyph, in ems. Tabular figures are not kerned."""
        placed: list[tuple[str, float]] = []
        x, previous = 0.0, None
        for name in self.names(text, numeric):
            if previous is not None and not numeric:
                x += self.kern(previous, name)
            placed.append((name, x))
            x += self.metrics[name][0] + tracking * self.upm
            previous = name
        if placed:
            x -= tracking * self.upm
        return placed, x

    def width(self, text: str, size: float, tracking: float = 0.0, numeric: bool = False) -> float:
        return self.layout(text, tracking, numeric)[1] * size / self.upm

    def advance(self, char: str, size: float, numeric: bool = True) -> float:
        return self.metrics[self.names(char, numeric)[0]][0] * size / self.upm


class Sheet:
    """Text of one picture, each glyph outline stored once in font units and placed with
    ``<use>``."""

    def __init__(self) -> None:
        self._defs: dict[str, str] = {}

    def _glyph(self, face: Face, name: str) -> str | None:
        key = f"{face.key}{name}".replace(".", "_")
        if key not in self._defs:
            from fontTools.pens.svgPathPen import SVGPathPen

            pen = SVGPathPen(face.glyphs, ntos=lambda v: f"{v:.0f}")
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
        tracking: float = 0.0,
        anchor: str = "start",
        numeric: bool = False,
    ) -> tuple[str, float]:
        """A group that draws a line whose baseline starts at ``(x, y)``, and its width.
        ``anchor`` is ``start``, ``middle`` or ``end``."""
        placed, advance = face.layout(words, tracking, numeric)
        scale = size / face.upm
        width = advance * scale
        x -= {"start": 0.0, "middle": width / 2, "end": width}[anchor]
        uses = "".join(
            f'<use href="#{key}" x="{offset:.0f}"/>'
            for name, offset in placed
            if (key := self._glyph(face, name)) is not None
        )
        group = (
            f'<g fill="{fill}" transform="matrix({scale:.5f} 0 0 {-scale:.5f} {x:.2f} {y:.2f})">'
            f"{uses}</g>"
        )
        return group, width

    def paths(self) -> str:
        """The outlines, for the ``<defs>`` of the picture."""
        return "".join(f'<path id="{key}" d="{d}"/>' for key, d in self._defs.items() if d)


def wrap(face: Face, text: str, size: float, width: float) -> list[str]:
    """Lines of a text broken at spaces so that each fits ``width``."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if face.width(trial, size) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def caption_lines(face: Face, text: str, size: float, width: float) -> list[str]:
    """Lines of a caption. Each sentence starts a line where this takes no more lines than
    breaking at any space."""
    anywhere = wrap(face, text, size, width)
    sentences = re.split(r"(?<=\.) (?=[A-Z])", text)
    by_sentence = [line for sentence in sentences for line in wrap(face, sentence, size, width)]
    return by_sentence if len(by_sentence) <= len(anywhere) else anywhere


# ---------------------------------------------------------------------------- keyframes


class Spring:
    """A damped spring, stepped with semi-implicit Euler: ``x`` moves to the target ``t``."""

    def __init__(self, x: float, k: float = K, c: float = C) -> None:
        self.x = float(x)
        self.v = 0.0
        self.t = float(x)
        self.k = k
        self.c = c

    def step(self, dt: float) -> None:
        self.v += (-self.k * (self.x - self.t) - self.c * self.v) * dt
        self.x += self.v * dt

    def done(self, eps: float = 1e-3) -> bool:
        return abs(self.x - self.t) < eps and abs(self.v) < eps * 10


def simplify(values: Any, tol: float) -> list[int]:
    """Indices of the samples to keep so that linear interpolation between them stays within
    ``tol`` of every sample."""
    v = np.asarray(values, float)
    if v.ndim == 1:
        v = v[:, None]
    n = len(v)
    if n <= 2 or np.abs(v - v[0]).max() <= tol * 0.5:
        return [0, n - 1]
    keep, a, i = [0], 0, 2
    while i < n:
        m = i - a
        t = (np.arange(m + 1) / m)[:, None]
        line = v[a] + (v[i] - v[a]) * t
        if np.abs(v[a : i + 1] - line).max() > tol:
            keep.append(i - 1)
            a = i - 1
            i = a + 2
        else:
            i += 1
    if keep[-1] != n - 1:
        keep.append(n - 1)
    return keep


def ftime(x: float) -> str:
    return f"{round(x, 9):.5f}".rstrip("0").rstrip(".") or "0"


def num(x: float, digits: int = 2) -> str:
    s = f"{round(x, 9):.{digits}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


class Timeline:
    """The animations of one picture over ``frames`` samples, the last one at the end of the
    loop. A still timeline returns the first value of each attribute and no animation."""

    def __init__(self, frames: int, still: bool = False) -> None:
        self.n = frames
        self.duration = (frames - 1) / FPS
        self.still = still
        self.count = 0

    def _head(self, kind: str, attribute: str, extra: str = "") -> str:
        return (
            f'<{kind} attributeName="{attribute}" dur="{num(self.duration, 3)}s" '
            f'repeatCount="indefinite"{extra} '
        )

    def linear(
        self,
        attribute: str,
        series: list[Any],
        tol: float,
        fmt: Callable[[Any], str],
        kind: str = "animate",
        extra: str = "",
    ) -> tuple[str, str]:
        """The first value and the animation of an attribute (``""`` if it does not move)."""
        first = fmt(series[0])
        if self.still:
            return first, ""
        keep = simplify(series, tol)
        if len(keep) == 2 and fmt(series[keep[0]]) == fmt(series[keep[1]]):
            return first, ""
        times, values, last = [], [], -1.0
        for i in keep:
            t = i / (self.n - 1)
            if t <= last:
                continue
            times.append(ftime(t))
            values.append(fmt(series[i]))
            last = t
        times[-1] = "1"
        self.count += 1
        return first, (
            self._head(kind, attribute, extra)
            + f'keyTimes="{";".join(times)}" values="{";".join(values)}"/>'
        )

    def discrete(
        self, attribute: str, states: list[Any], mapping: dict[Any, str]
    ) -> tuple[str, str]:
        first = mapping[states[0]]
        if self.still:
            return first, ""
        runs = [(0, states[0])] + [(i, s) for i, s in enumerate(states) if i and s != states[i - 1]]
        if len(runs) == 1:
            return first, ""
        times = ";".join(ftime(i / (self.n - 1)) for i, _ in runs)
        values = ";".join(mapping[s] for _, s in runs)
        self.count += 1
        return first, (
            self._head("animate", attribute, ' calcMode="discrete"')
            + f'keyTimes="{times}" values="{values}"/>'
        )


def pool(objects: Iterable[Any]) -> list[list[Any]]:
    """Objects with ``key``, ``born`` and ``died`` (frame indices) packed into as few
    elements as possible: objects of one key that never overlap in time share an element."""
    slots: list[list[Any]] = []
    for o in sorted(objects, key=lambda o: (o.key, o.born)):
        for slot in slots:
            if slot[0].key == o.key and slot[-1].died <= o.born:
                slot.append(o)
                break
        else:
            slots.append([o])
    return slots


def fill(slot: list[Any], n: int, attribute: str, gap: float | None) -> list[float]:
    """One series per element: the samples of each object in its lifetime, and between
    objects ``gap``, or the held value when ``gap`` is ``None``."""
    out: list[float | None] = [None] * n
    for o in slot:
        for frame, value in o.rec[attribute].items():
            out[frame] = value
    if gap is not None:
        return [gap if v is None else v for v in out]
    last = next(v for v in out if v is not None)
    held = []
    for v in out:
        if v is not None:
            last = v
        held.append(last)
    return held


# ---------------------------------------------------------------------------- simulation


class Layer:
    """One digit of a rolling number."""

    def __init__(self, key: tuple, char: str, y: float, born: int, frames: int) -> None:
        self.key = (*key, char)
        self.ch = char
        self.y = Spring(y, KS, CS)
        self.op = Spring(1 if y == 0 else 0, KS, CS)
        self.y.t = 0
        self.op.t = 1
        self.at = 0.0
        self.dir = 0
        self.gone = False
        self.enter = False
        self.born, self.died = born, frames
        self.rec: dict[str, dict[int, float]] = {"y": {}, "op": {}}


class Roller:
    """A number whose digits roll up or down to a new value, one digit after the other."""

    def __init__(self, key: tuple, text: str, frames: int) -> None:
        self.key = key
        self.frames = frames
        self.slots: list[list[Layer] | None] = []
        self.all: list[Layer] = []
        self.template = text
        for i, char in enumerate(text):
            if char.isdigit() or char == " ":
                layer = Layer((*key, i), char.strip(), 0, 0, frames)
                self.slots.append([layer])
                self.all.append(layer)
            else:
                self.slots.append(None)

    def set(self, text: str, now: float, direction: int, frame: int, instant: bool = False) -> None:
        k = 0
        for i, char in enumerate(text):
            slot = self.slots[i]
            if slot is None:
                continue
            char = char.strip()
            top = slot[-1]
            if top.ch == char and not top.gone:
                continue
            at = now + k * DIGIT_STAGGER
            k += 1
            if instant:
                for layer in slot:
                    layer.died = frame
                fresh = Layer((*self.key, i), char, 0, frame, self.frames)
                self.slots[i] = [fresh]
                self.all.append(fresh)
                continue
            for layer in slot:
                if not layer.gone:
                    layer.gone = True
                    layer.at = at
                    layer.dir = direction
            fresh = Layer((*self.key, i), char, direction, frame, self.frames)
            fresh.at = at
            fresh.y.t = direction
            fresh.op.t = 0
            fresh.enter = True
            slot.append(fresh)
            self.all.append(fresh)

    def step(self, dt: float, now: float, frame: int) -> None:
        for index, slot in enumerate(self.slots):
            if slot is None:
                continue
            keep = []
            for layer in slot:
                if now >= layer.at:
                    if layer.enter:
                        layer.y.t = 0
                        layer.op.t = 1
                        layer.enter = False
                    if layer.gone:
                        layer.y.t = -layer.dir
                        layer.op.t = 0
                layer.y.step(dt)
                layer.op.step(dt)
                moving = not (layer.y.done(2e-3) and layer.op.done(4e-3)) or layer.enter
                if layer.gone and not moving and now >= layer.at:
                    layer.died = frame
                    continue
                keep.append(layer)
            self.slots[index] = keep

    def record(self, frame: int) -> None:
        for slot in self.slots:
            if slot is None:
                continue
            for layer in slot:
                layer.rec["y"][frame] = layer.y.x
                layer.rec["op"][frame] = min(1.0, max(0.0, layer.op.x))


class Row:
    """One method across the leaderboards: its place, bar, tick and numbers."""

    SERIES = ("y", "op", "blur", "rise", "bar", "tick", "tickOp", "tickY")

    def __init__(self, entry: Entry, first: tuple[int, Entry] | None, frames: int) -> None:
        self.key = entry.key
        self.name = entry.name
        self.venue = entry.venue
        slot, row = first if first is not None else (-1, entry)
        reported = row.reported if first is not None else None
        on = slot >= 0
        self.y = Spring(slot if on else 0)
        self.op = Spring(1 if on else 0, KS, CS)
        self.blur = Spring(0 if on else 4, KS, CS)
        self.rise = Spring(0, KS, CS)
        self.bar = Spring(row.value / 100)
        self.tick = Spring((reported or 0) / 100)
        self.tickOp = Spring(1 if reported is not None else 0, KS, CS)
        self.tickY = Spring(0, K, C)
        self.value = Roller((self.key, "value"), row.text, frames)
        self.rank = Roller((self.key, "rank"), str(slot + 1 if on else 1), frames)
        self.at = 0.0
        self.job: tuple[int, Entry] | None = None
        self.on = on
        self.kind: str | None = None
        self.last = self.bar.x * 100
        self.rec: dict[str, list[float]] = {name: [] for name in self.SERIES}

    def springs(self) -> list[Spring]:
        return [getattr(self, name) for name in self.SERIES]


class Caption:
    """The caption of one leaderboard."""

    def __init__(self, text: str, op: float, born: int, frames: int) -> None:
        self.key = text
        self.text = text
        self.op = Spring(op, KS, CS)
        self.op.t = 1
        self.gone = False
        self.born, self.died = born, frames
        self.rec: dict[str, dict[int, float]] = {"op": {}, "dy": {}}


@dataclass
class Motion:
    rows: dict[str, Row]
    captions: list[Caption]
    pill_x: list[float]
    pill_w: list[float]


def loop_frames(boards: int) -> int:
    """Samples of one loop, the last one at its end."""
    return round(PERIOD * boards * FPS) + 1


def simulate(found: list[Board], tabs: list[tuple[float, float]]) -> Motion:
    """Steps the springs over one loop. ``tabs`` holds the x and the width of each tab of the
    segmented control."""
    frames = loop_frames(len(found))
    info: dict[str, Entry] = {}
    for board in found:
        for entry in board.rows:
            info.setdefault(entry.key, entry)
    first = {entry.key: (i, entry) for i, entry in enumerate(found[0].rows)}
    rows = {key: Row(entry, first.get(key), frames) for key, entry in info.items()}
    captions = [Caption(found[0].caption, 1, 0, frames)]
    every = list(captions)
    pill_x, pill_w = Spring(tabs[0][0]), Spring(tabs[0][1])
    motion = Motion(rows=rows, captions=every, pill_x=[], pill_w=[])
    events = [(FIRST + (k - 1) * PERIOD, k % len(found)) for k in range(1, len(found) + 1)]
    substeps = round(1 / (FPS * STEP))

    def select(index: int, now: float, frame: int) -> None:
        board = found[index]
        pill_x.t, pill_w.t = tabs[index]
        seen = set()
        for slot, entry in enumerate(board.rows):
            r = rows[entry.key]
            seen.add(entry.key)
            if r.on:
                r.at = now + slot * STAGGER
                r.job = (slot, entry)
                r.kind = "move"
            else:
                r.y.x = r.y.t = slot
                r.y.v = 0
                r.rise.x = r.rise.t = 8
                r.bar.x = 0
                r.bar.v = 0
                r.bar.t = 0
                r.tick.x = r.tick.t = 0 if entry.reported is None else entry.reported / 100
                r.tickOp.x = r.tickOp.t = 0
                r.value.set(entry.text, now, 1, frame, instant=True)
                r.rank.set(str(slot + 1), now, 1, frame, instant=True)
                r.at = now + 0.12 + slot * STAGGER
                r.job = (slot, entry)
                r.kind = "enter"
            r.on = True
        for r in rows.values():
            if r.key not in seen and r.on:
                r.on = False
                r.kind = "leave"
                r.at = now
                r.job = None
                r.op.t = 0
                r.blur.t = 4
                r.rise.t = -6
                r.tickOp.t = 0
        for caption in captions:
            caption.op.t = 0
            caption.gone = True
        caption = Caption(board.caption, 0, frame, frames)
        captions.append(caption)
        every.append(caption)

    def apply(r: Row, now: float, frame: int) -> None:
        assert r.job is not None
        slot, entry = r.job
        previous = r.y.t
        r.job = None
        r.y.t = slot
        r.op.t = 1
        r.blur.t = 0
        r.rise.t = 0
        r.bar.t = entry.value / 100
        had, has = r.tickOp.t > 0.5, entry.reported is not None
        if has:
            assert entry.reported is not None
            if not had:
                r.tick.x = r.tick.t = entry.reported / 100
                r.tickY.x = -1
                r.tickY.v = 0
            r.tick.t = entry.reported / 100
            r.tickOp.t = 1
            r.tickY.t = 0
        else:
            r.tickOp.t = 0
            r.tickY.t = 1
        if r.kind == "move":
            r.value.set(entry.text, now + 0.06, 1 if entry.value >= r.last else -1, frame)
            r.rank.set(str(slot + 1), now + 0.06, 1 if slot <= previous else -1, frame)
        r.last = entry.value

    for frame in range(frames):
        now = frame / FPS
        for r in rows.values():
            for name in r.rec:
                v = getattr(r, name).x
                if name == "op":  # a row in motion dims with its speed
                    v = min(1.0, max(0.0, v)) * (1 - min(0.45, abs(r.y.v) * 0.06))
                r.rec[name].append(min(1.0, max(0.0, v)) if name == "tickOp" else v)
            r.value.record(frame)
            r.rank.record(frame)
        for caption in captions:
            o = min(1.0, max(0.0, caption.op.x))
            caption.rec["op"][frame] = o
            caption.rec["dy"][frame] = (-4 if caption.gone else 4) * (1 - o)
        motion.pill_x.append(pill_x.x)
        motion.pill_w.append(pill_w.x)
        if frame == frames - 1:
            break
        for when, index in events:
            if math.floor(when * FPS + 1e-6) == frame:
                select(index, when, frame)
        for sub in range(substeps):
            t = now + sub * STEP
            for r in rows.values():
                if r.job and t >= r.at:
                    apply(r, t, frame)
                for spring in r.springs():
                    spring.step(STEP)
                r.value.step(STEP, t, frame + 1)
                r.rank.step(STEP, t, frame + 1)
            pill_x.step(STEP)
            pill_w.step(STEP)
            keep = []
            for caption in captions:
                caption.op.step(STEP)
                if caption.gone and caption.op.done(4e-3):
                    caption.died = frame + 1
                    continue
                keep.append(caption)
            captions[:] = keep
    return motion


# ---------------------------------------------------------------------------- drawing


@cache
def faces() -> dict[str, Face]:
    return {
        "seg": Face(650),
        "cap": Face(450),
        "name": Face(800, 72),
        "rank": Face(700, 70),
        "val": Face(800, 70),
        "venue": Face(500),
    }


def translate(v: float) -> str:
    return f"0 {num(v, 2)}"


def svg(layout: str, theme: str, still: bool, found: list[Board], cache_: dict) -> tuple[str, int]:
    """One picture and its number of animations. ``cache_`` keeps the motion of a layout
    for its other pictures."""
    lay, c = LAYOUTS[layout], THEMES[theme]
    f = faces()
    sheet = Sheet()
    frames = loop_frames(len(found))
    tl = Timeline(frames, still)
    width, pad = lay.width, lay.pad
    x0, x1 = pad, width - pad
    wide = layout == "wide"
    out: list[str] = []
    defs: list[str] = []
    row_h, rows_y = lay.row_h, lay.rows_y
    rows_bottom = rows_y + ROWS * row_h
    captions = {b.caption: caption_lines(f["cap"], b.caption, lay.caption, x1 - x0) for b in found}
    lines = max(len(v) for v in captions.values())
    leading = lay.caption * 1.42
    caption_y = rows_bottom + 24
    height = round(caption_y + (lines - 1) * leading + (0 if wide else 32) + 22)
    out.append(
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="15.5" '
        f'fill="{c.panel}" stroke="{c.edge}"/>'
    )

    # segmented control: a pill slides under the tabs; the tab text inside it is ink
    sy, sh = lay.seg_y, lay.seg_h
    tabs = [b.tab for b in found]
    padx = 18 if wide else 12
    widths = [f["seg"].width(t, 14) + 2 * padx for t in tabs]
    if not wide:
        extra = (x1 - x0 - 8 - sum(widths)) / len(found)
        widths = [w + extra for w in widths]
    geo, x = [], 0.0
    for w in widths:
        geo.append((x, w))
        x += w
    seg_w = x + 8
    if layout not in cache_:
        cache_[layout] = simulate(found, geo)
    motion = cache_[layout]
    tx0 = x0 + 4
    out.append(
        f'<rect x="{x0}" y="{sy}" width="{round(seg_w, 6):.1f}" height="{sh}" rx="{sh / 2}" fill="{c.seg}"/>'
    )
    ph = sh - 8
    fpx, apx = tl.linear("x", motion.pill_x, 0.25, lambda v: num(v + tx0, 1))
    fpw, apw = tl.linear("width", motion.pill_w, 0.25, lambda v: num(v, 1))
    pill = (
        f'<rect x="{fpx}" y="{sy + 4}" width="{fpw}" height="{ph}" rx="{ph / 2}">{apx}{apw}</rect>'
    )
    defs.append(f'<clipPath id="inkclip">{pill}</clipPath>')
    out.append(pill.replace("<rect ", f'<rect fill="{c.pill}" ', 1))
    base = sy + sh / 2 + 14 * 0.36
    centers = [tx0 + gx + gw / 2 for gx, gw in geo]
    plain = "".join(
        sheet.text(f["seg"], t, cx, base, 14, c.muted, anchor="middle")[0]
        for t, cx in zip(tabs, centers)
    )
    inked = "".join(
        sheet.text(f["seg"], t, cx, base, 14, c.pill_ink, anchor="middle")[0]
        for t, cx in zip(tabs, centers)
    )
    out.append(f'<g>{plain}</g><g clip-path="url(#inkclip)">{inked}</g>')

    def legend(x: float, yb: float, right: bool = True) -> None:
        w1, w2 = (f["cap"].width(t, 14) for t in LEGEND)
        total = 20 + 7 + w1 + 16 + 3 + 7 + w2
        xl = x - total if right else x
        out.append(
            f'<rect x="{round(xl, 6):.1f}" y="{round(yb - 8.5, 6):.1f}" width="20" height="7" rx="3.5" fill="{c.bar}"/>'
        )
        out.append(sheet.text(f["cap"], LEGEND[0], xl + 27, yb, 14, c.muted)[0])
        xt = xl + 27 + w1 + 16
        out.append(
            f'<rect x="{round(xt, 6):.1f}" y="{round(yb - 13, 6):.1f}" width="3" height="16" rx="1.5" fill="{c.tick}"/>'
        )
        out.append(sheet.text(f["cap"], LEGEND[1], xt + 10, yb, 14, c.muted)[0])

    if wide:
        legend(x1, sy + sh / 2 + 5)

    if wide:
        cols = {
            "rank": x0,
            "name": x0 + 36,
            "venue": x0 + 36 + 244,
            "bar0": x0 + 36 + 244 + 90,
            "bar1": x1 - 104,
            "val": x1,
            "base": row_h / 2 + 10,
            "bar_y": row_h / 2 - 5,
            "bar_h": 10,
            "tick_h": 24,
        }
        sizes = {"rank": 22, "name": 27, "val": 35, "venue": 14}
    else:
        cols = {
            "rank": x0,
            "name": x0 + 24,
            "bar0": x0 + 24,
            "bar1": x1,
            "val": x1,
            "base": 27,
            "bar_y": 38,
            "bar_h": 7,
            "tick_h": 19,
        }
        sizes = {"rank": 18, "name": 21, "val": 25}

    def blur_filter(name: str, blur: list[float], tol: float, box: str) -> tuple[str, str]:
        """The ``filter`` attribute and its animation for a blur series; the filter is
        defined when the series blurs at all."""
        on = [b > 0.05 for b in blur]
        first, animation = tl.linear("stdDeviation", blur, tol, lambda v: num(v, 2))
        f_first, f_animation = tl.discrete("filter", on, {True: f"url(#{name})", False: "none"})
        if any(on):
            defs.append(
                f'<filter id="{name}" {box}><feGaussianBlur stdDeviation="{first}">'
                f"{animation}</feGaussianBlur></filter>"
            )
        return f_first, f_animation

    def roller(
        r: Roller,
        right: float | None,
        left: float | None,
        base_y: float,
        size: float,
        face: Face,
        color: str,
        tracking: float = -0.01,
    ) -> str:
        """A rolling number: each digit in its own column, masked to a soft-edged box."""
        template = r.template
        digit, point = face.advance("0", size), face.advance(".", size)
        tr = tracking * size
        advances = [digit if (ch.isdigit() or ch == " ") else point for ch in template]
        total = sum(advances) + tr * (len(advances) - 1)
        start = right - total if right is not None else left
        assert start is not None
        xs, x = [], start
        for w in advances:
            xs.append(x)
            x += w + tr
        box_h = 1.08 * size
        top = base_y - 0.9 * size
        mask = f"m{len(defs)}"
        defs.append(
            f'<mask id="{mask}" maskUnits="userSpaceOnUse" x="{round(start - 6, 6):.1f}" y="{round(top, 6):.1f}" '
            f'width="{round(total + 12, 6):.1f}" height="{round(box_h, 6):.1f}"><rect x="{round(start - 6, 6):.1f}" y="{round(top, 6):.1f}" '
            f'width="{round(total + 12, 6):.1f}" height="{round(box_h, 6):.1f}" fill="url(#fadeV)"/></mask>'
        )
        parts = []
        for i, ch in enumerate(template):
            if not (ch.isdigit() or ch == " "):
                cx = xs[i] + advances[i] / 2
                parts.append(
                    sheet.text(face, ch, cx, base_y, size, color, anchor="middle", numeric=True)[0]
                )
        for slot in pool([layer for layer in r.all if layer.ch]):
            ch, i = slot[0].ch, slot[0].key[2]
            ys = fill(slot, frames, "y", None)
            ops = fill(slot, frames, "op", 0.0)
            fy, ay = tl.linear(
                "transform",
                [y * box_h for y in ys],
                0.25,
                translate,
                kind="animateTransform",
                extra=' type="translate"',
            )
            fop, aop = tl.linear("opacity", ops, 0.008, lambda v: num(v, 3))
            blur = [min(4.0, abs(y) * 4) if o > 0.002 else 0.0 for y, o in zip(ys, ops)]
            ff, af = blur_filter(
                f"f{len(defs)}", blur, 0.1, 'x="-50%" y="-50%" width="200%" height="200%"'
            )
            glyph = sheet.text(
                face,
                ch,
                xs[i] + advances[i] / 2,
                base_y,
                size,
                color,
                anchor="middle",
                numeric=True,
            )[0]
            parts.append(
                f'<g opacity="{fop}" filter="{ff}" transform="translate({fy})">{ay}{aop}{af}{glyph}</g>'
            )
        return f'<g mask="url(#{mask})">{"".join(parts)}</g>'

    defs.append(
        '<linearGradient id="fadeV" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#000"/>'
        '<stop offset="0.12" stop-color="#fff"/><stop offset="0.88" stop-color="#fff"/>'
        '<stop offset="1" stop-color="#000"/></linearGradient>'
    )
    bw = cols["bar1"] - cols["bar0"]
    for k, r in enumerate(motion.rows.values()):
        rec = r.rec
        if max(rec["op"]) < 0.002:
            continue
        fy, ay = tl.linear(
            "transform",
            [rows_y + y * row_h + rise for y, rise in zip(rec["y"], rec["rise"])],
            0.2,
            translate,
            kind="animateTransform",
            extra=' type="translate"',
        )
        fop, aop = tl.linear("opacity", rec["op"], 0.008, lambda v: num(v, 3))
        blur = [max(0.0, b) if o > 0.002 else 0.0 for b, o in zip(rec["blur"], rec["op"])]
        ff, af = blur_filter(f"rb{k}", blur, 0.08, 'x="-5%" y="-40%" width="110%" height="180%"')
        parts = [f'<rect x="{x0}" y="0" width="{x1 - x0}" height="1" fill="{c.line}"/>']
        parts.append(
            roller(r.rank, None, cols["rank"], cols["base"], sizes["rank"], f["rank"], c.muted, 0)
        )
        parts.append(
            sheet.text(
                f["name"], r.name, cols["name"], cols["base"], sizes["name"], c.ink, tracking=-0.01
            )[0]
        )
        if wide:
            parts.append(
                sheet.text(
                    f["venue"], r.venue, cols["venue"], cols["base"] - 2, sizes["venue"], c.muted
                )[0]
            )
        by, bh = cols["bar_y"], cols["bar_h"]
        parts.append(
            f'<rect x="{cols["bar0"]}" y="{by}" width="{bw}" height="{bh}" rx="{bh / 2}" fill="{c.track}"/>'
        )
        fw, aw = tl.linear(
            "width", [max(0.0, v) * bw for v in rec["bar"]], 0.3, lambda v: num(v, 1)
        )
        parts.append(
            f'<rect x="{cols["bar0"]}" y="{by}" width="{fw}" height="{bh}" rx="{bh / 2}" fill="{c.bar}">{aw}</rect>'
        )
        th = cols["tick_h"]
        ft, at = tl.linear(
            "transform",
            [(cols["bar0"] + t * bw, ty * 14) for t, ty in zip(rec["tick"], rec["tickY"])],
            0.2,
            lambda v: f"{num(v[0], 2)} {num(v[1], 2)}",
            kind="animateTransform",
            extra=' type="translate"',
        )
        fto, ato = tl.linear("opacity", rec["tickOp"], 0.008, lambda v: num(v, 3))
        parts.append(
            f'<g opacity="{fto}" transform="translate({ft})">{at}{ato}'
            f'<rect x="-1.5" y="{by + bh / 2 - th / 2}" width="3" height="{th}" rx="1.5" '
            f'fill="{c.tick}" stroke="{c.tick_edge}" stroke-width="1.5" paint-order="stroke"/></g>'
        )
        value_y = cols["base"] + (2 if wide else 0)
        parts.append(roller(r.value, cols["val"], None, value_y, sizes["val"], f["val"], c.ink))
        out.append(
            f'<g opacity="{fop}" filter="{ff}" transform="translate({fy})">{ay}{aop}{af}{"".join(parts)}</g>'
        )
    out.append(f'<rect x="{x0}" y="{rows_bottom}" width="{x1 - x0}" height="1" fill="{c.line}"/>')

    for j, slot in enumerate(pool(motion.captions)):
        text = slot[0].text
        ops = fill(slot, frames, "op", 0.0)
        dys = fill(slot, frames, "dy", None)
        fop, aop = tl.linear("opacity", ops, 0.008, lambda v: num(v, 3))
        fy, ay = tl.linear(
            "transform", dys, 0.08, translate, kind="animateTransform", extra=' type="translate"'
        )
        blur = [(1 - o) * 4 if o > 0.002 else 0.0 for o in ops]
        ff, af = blur_filter(f"cb{j}", blur, 0.1, 'x="-5%" y="-30%" width="110%" height="160%"')
        drawn = "".join(
            sheet.text(f["cap"], line, x0, caption_y + i * leading, lay.caption, c.muted)[0]
            for i, line in enumerate(captions[text])
        )
        out.append(
            f'<g opacity="{fop}" filter="{ff}" transform="translate({fy})">{aop}{ay}{af}{drawn}</g>'
        )
    if not wide:
        legend(x0, caption_y + (lines - 1) * leading + 30, right=False)

    picture = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img"><title>{TITLE}</title>'
        f"<defs>{sheet.paths()}{''.join(defs)}</defs>{''.join(out)}</svg>\n"
    )
    return picture, tl.count


# ---------------------------------------------------------------------------- files


def names() -> list[tuple[str, str, bool]]:
    """``(layout, theme, still)`` of each picture."""
    return [
        (layout, theme, still) for layout in LAYOUTS for theme in THEMES for still in (False, True)
    ]


def path(layout: str, theme: str, still: bool) -> Path:
    return FOLDER / f"{STEM}-{layout}-{theme}{'-still' if still else ''}.svg"


def expected() -> dict[Path, str]:
    """Each picture with its content as generated now."""
    found = boards()
    motions: dict[str, Motion] = {}
    return {
        path(layout, theme, still): svg(layout, theme, still, found, motions)[0]
        for layout, theme, still in names()
    }


def stale() -> list[Path]:
    return [
        target
        for target, content in expected().items()
        if not target.is_file() or target.read_text(encoding="utf-8") != content
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit with status 1 if a picture is stale, without writing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check:
        outdated = stale()
        for target in outdated:
            print(f"stale: {target.relative_to(REPO)} (run python -m tools.make_hero)")
        return 1 if outdated else 0
    for target, content in expected().items():
        changed = not target.is_file() or target.read_text(encoding="utf-8") != content
        if changed:
            target.write_text(content, encoding="utf-8")
        size = len(content.encode()) / 1024
        print(f"{'wrote' if changed else 'unchanged'} {target.relative_to(REPO)} ({size:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
