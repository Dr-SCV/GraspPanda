"""Draw the reproductions figure of the README, measured against reported values per task family.

Each like-for-like entry of a ``reproductions/<family>/<method>/results.json`` whose headline has
a reported and a measured value is one mark at

    (measured - reported) / |reported| * 100

with the sign reversed where lower is better. The entries and their placement come from
``tools/render_reproduction_figure.py`` (:func:`load` and :func:`swarm`): retrained entries
and entries measured in a different setting are not drawn. A filled circle marks released
weights and a diamond a method without weights. Marks closer than their size share a
hexagonal grid. An entry beyond +-10 % is drawn at the end of
the axis with an arrowhead and its value. The legend names the kinds of mark that occur.

    python -m tools.make_agreement_figure           # requires fontTools
    python -m tools.make_agreement_figure --check   # exit 1 if a picture is stale

writes ``resources/agreement-{wide,narrow}-{light,dark}.svg``: 830 px wide with the family
names beside the strips, and 400 px wide for narrow screens with the names above them. The text is
drawn as outlines of Archivo (``tools/make_hero.py``), so the pictures need no font. The ink,
muted, hairline and surface colors are tokens of ``docs/stylesheets/extra.css``; the zero line
is the slate blue accent.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "resources"
STEM = "agreement"
ALT = (
    "Difference between the measured and the reported headline value of each like-for-like "
    "reproduction entry, in % of the reported value, one strip per task family."
)
MINUS = "\N{MINUS SIGN}"
#: Title of the axis in the narrow layout; the wide one takes that of
#: ``render_reproduction_figure``. Both take its texts of the ends of the axis.
AXIS_SHORT = "Difference from reported, in %"
#: Least distance between the rims of two marks of a strip.
GAP = 1.2


@dataclass(frozen=True)
class Theme:
    ink: str  # marks, family names and the axis title
    muted: str  # legend, ticks and the ends of the axis
    rule: str  # grid lines at half and all of the axis
    band: str  # the strip of a family, and the inside of a ring
    zero: str  # the line at 0


THEMES = {
    "light": Theme(ink="#191e27", muted="#5a6472", rule="#d4dae1", band="#f3f6f9", zero="#3a5d84"),
    "dark": Theme(ink="#e4e8ed", muted="#a4adb9", rule="#30363e", band="#1d2229", zero="#8cb0d8"),
}


@dataclass(frozen=True)
class Layout:
    width: int
    size: float  # text size
    radius: float  # of a mark
    x0: float  # the axis runs from x0 to x1, -LIMIT to +LIMIT %
    x1: float
    label: float  # room for the name of a family


LAYOUTS = {
    "wide": Layout(width=830, size=14, radius=3.6, x0=226, x1=800, label=190),
    "narrow": Layout(width=400, size=16.5, radius=3.8, x0=14, x1=384, label=396),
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


def signed(value: float) -> str:
    """A difference with its sign and one decimal: ``+12.5``, ``−3.0``, ``0.0``."""
    sign = MINUS if value < 0 else "+" if value > 0 else ""
    return f"{sign}{abs(value):.1f}"


def mark(kind: str, x: float, y: float, r: float, c: Theme) -> str:
    if kind == "released":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c.ink}"/>'
    if kind == "retrained":
        return (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - 0.75}" fill="{c.band}" '
            f'stroke="{c.ink}" stroke-width="1.5"/>'
        )
    d = r * 1.25
    return (
        f'<path d="M{x:.1f} {y - d:.1f}L{x + d:.1f} {y:.1f}L{x:.1f} {y + d:.1f}'
        f'L{x - d:.1f} {y:.1f}Z" fill="{c.ink}"/>'
    )


def arrow(x: float, y: float, r: float, left: bool, fill: str) -> str:
    """An arrowhead whose tip is at ``(x, y)``, pointing left or right."""
    dx = 2 * r if left else -2 * r
    return f'<path d="M{x:.1f} {y:.1f}l{dx:.1f} -{r:.1f}v{2 * r:.1f}z" fill="{fill}"/>'


def svg(layout: str, theme: str) -> str:
    rrf = tool("render_reproduction_figure")
    hero = tool("make_hero")
    lay, c = LAYOUTS[layout], THEMES[theme]
    wide = layout == "wide"
    size, r, x0, x1 = lay.size, lay.radius, lay.x0, lay.x1
    medium, regular = hero.Face(500), hero.Face(400)
    sheet = hero.Sheet()
    scale = (x1 - x0) / (2 * rrf.LIMIT)

    def x_of(value: float) -> float:
        return x0 + (max(-rrf.LIMIT, min(rrf.LIMIT, value)) + rrf.LIMIT) * scale

    def text(face: Any, words: str, x: float, y: float, s: float, fill: str, **kw: Any) -> str:
        return sheet.text(face, words, x, y, s, fill, **kw)[0]

    entries, _ = rrf.load()
    beyond_any = any(abs(entry.difference) > rrf.LIMIT for entry in entries)
    bands: list[str] = []
    grid: list[str] = []
    marks: list[str] = []
    texts: list[str] = []

    # legend: the kinds of mark that occur, wrapped to the width of the picture
    items = [
        (kind, words)
        for kind, words in rrf.WEIGHTS.items()
        if any(e.weights == kind for e in entries)
    ]
    if beyond_any:
        items.append(("edge", rrf.OUTSIDE))
    lx, ly = 0.0, 20.0
    for kind, words in items:
        w = 2 * r + 8 + regular.width(words, size) + 22
        if lx + w > lay.width and lx > 0:
            lx, ly = 0.0, ly + size + 10
        if kind == "edge":
            texts.append(arrow(lx, ly - size * 0.33, r, True, c.ink))
        else:
            texts.append(mark(kind, lx + r, ly - size * 0.33, r, c))
        texts.append(text(regular, words, lx + 2 * r + 8, ly, size, c.muted))
        lx += w

    y = ly + (22 if wide else 20)
    apart = 2 * r + GAP
    for family, title in rrf.FAMILIES:
        members = [e for e in entries if e.family == family]
        inside = [e for e in members if abs(e.difference) <= rrf.LIMIT]
        beyond = sorted(
            (e for e in members if abs(e.difference) > rrf.LIMIT), key=lambda e: e.difference
        )
        places = rrf.swarm([x_of(e.difference) for e in inside], apart)
        half = max([abs(offset) for _, offset in places] + [0]) + r + 6
        names = hero.wrap(medium, title, size, lay.label)
        label_h = 0 if wide else 22 * len(names)
        band = max(
            2 * half,
            50 if wide else 40,
            22 * len(names) + 14 if wide else 0,
            len(beyond) * (size + 4) + 12,  # the values of the entries beyond the axis
        )
        mid = y + label_h + band / 2
        if wide:  # names beside the strip, centered on it
            first = mid + 5 - (len(names) - 1) * 10
            texts += [
                text(medium, part, 0, first + 20 * j, size, c.ink) for j, part in enumerate(names)
            ]
        else:  # names above the strip
            texts += [
                text(medium, part, 0, y + 18 + 22 * j, size, c.ink) for j, part in enumerate(names)
            ]
        top, height = y + label_h + 3, band - 6
        bands.append(
            f'<rect x="{x0 - 8}" y="{top:.1f}" width="{x1 - x0 + 16}" height="{height:.1f}" rx="6" fill="{c.band}"/>'
        )
        for value in (-rrf.LIMIT, -rrf.LIMIT / 2, rrf.LIMIT / 2, rrf.LIMIT):
            grid.append(
                f'<rect x="{x_of(value) - 0.5:.1f}" y="{top:.1f}" width="1" height="{height:.1f}" fill="{c.rule}"/>'
            )
        grid.append(
            f'<rect x="{x_of(0) - 1:.1f}" y="{top:.1f}" width="2" height="{height:.1f}" fill="{c.zero}"/>'
        )
        marks += [mark(e.weights, px, mid + py, r, c) for (px, py), e in zip(places, inside)]
        for k, e in enumerate(beyond):
            ey = mid + (k - (len(beyond) - 1) / 2) * (size + 4)
            left = e.difference < 0
            ex = x0 + 2 if left else x1 - 2
            texts.append(arrow(ex, ey, r, left, c.ink))
            label_size = size - 1 if wide else size
            if left:
                texts.append(
                    text(
                        regular,
                        signed(e.difference),
                        ex + 2 * r + 5,
                        ey + size * 0.36,
                        label_size,
                        c.ink,
                    )
                )
            else:
                texts.append(
                    text(
                        regular,
                        signed(e.difference),
                        ex - 2 * r - 5,
                        ey + size * 0.36,
                        label_size,
                        c.ink,
                        anchor="end",
                    )
                )
        y += label_h + band + (4 if wide else 10)

    # axis: ticks, the ends and the title
    y += size + 6
    tick_size = size - 1 if wide else size
    half = rrf.LIMIT / 2
    ticks = (-rrf.LIMIT, -half, 0, half, rrf.LIMIT) if wide else (-rrf.LIMIT, 0, rrf.LIMIT)
    for value in ticks:
        anchor = "middle"
        if not wide and value == ticks[0]:
            anchor = "start"
        if not wide and value == ticks[-1]:
            anchor = "end"
        label = signed(value).replace(".0", "") if value else "0"
        texts.append(
            text(regular, label, x_of(value), y, tick_size, c.muted, anchor=anchor, numeric=True)
        )
    y += size + 10
    if wide:
        texts.append(text(regular, rrf.WORSE, x0, y, size - 1, c.muted))
        texts.append(text(regular, rrf.AXIS, x_of(0), y, size - 1, c.ink, anchor="middle"))
        texts.append(text(regular, rrf.BETTER, x1, y, size - 1, c.muted, anchor="end"))
    else:
        texts.append(text(regular, rrf.WORSE, x0, y, size, c.muted))
        texts.append(text(regular, rrf.BETTER, x1, y, size, c.muted, anchor="end"))
        y += size + 8
        texts.append(text(regular, AXIS_SHORT, x_of(0), y, size, c.ink, anchor="middle"))
    width, height = lay.width, round(y + 8)
    body = "".join(bands + grid + marks + texts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img"><title>{ALT}</title>'
        f"<defs>{sheet.paths()}</defs>{body}</svg>\n"
    )


def path(layout: str, theme: str) -> Path:
    return FOLDER / f"{STEM}-{layout}-{theme}.svg"


def expected() -> dict[Path, str]:
    """Each picture with its content as generated now."""
    return {path(layout, theme): svg(layout, theme) for layout in LAYOUTS for theme in THEMES}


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
            print(f"stale: {target.relative_to(REPO)} (run python -m tools.make_agreement_figure)")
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
