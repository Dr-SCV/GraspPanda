"""Draw the leaderboard of GraspNet-1Billion as a heat grid: a row per method, a tile per split.

The rows are the RealSense leaderboards of the leaderboard page
(:func:`tools.make_benchmark_pages.ranked` and ``unranked``): one ranking per collision-filter
setting, each by measured AP on test seen with ranks of its own, then the rows whose setting
differs from the default, not ranked and marked ``‡``. A rank is never assigned across
collision-filter settings. Each row names its weights (released by the authors or retrained)
and its code (the official code or GraspPanda). The columns are the test splits seen, similar
and novel. The color of a tile is its measured AP on a one-hue ramp from 0 to :data:`SCALE`
(OKLab interpolation of :attr:`Theme.stops`): slate blue for the ranked rows, neutral gray for
the others. A tile carries its measured AP and, smaller, the reported AP of a like-for-like
row.

    python -m tools.make_leaderboard_figure           # requires fontTools
    python -m tools.make_leaderboard_figure --check   # exit 1 if a file is stale

writes ``resources/leaderboard-{light,dark}.svg`` (820 px wide) and, for narrow screens,
``resources/leaderboard-narrow-{light,dark}.svg`` (340 px, measured AP only). The README shows
them; the same files are copied to ``docs/assets/``, and ``docs/includes/home_leaderboard.md``
places them on the home page of the documentation, a ``<picture>`` per color scheme whose
narrow source applies on a phone. Measured and reported values are printed as the leaderboard
page prints them, with the decimals of their source. The text is drawn as glyph outlines of
Archivo and, for numbers, JetBrains Mono (``docs/assets/fonts``, SIL Open Font License 1.1), so
the pictures load no font. Ink and muted are tokens of ``docs/stylesheets/extra.css``. The text
on a tile is white or black, whichever contrasts more with the tile, at least 4.5:1 on every
color of the ramps.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
FOLDERS = (REPO / "resources", REPO / "docs" / "assets")
INCLUDE = REPO / "docs" / "includes" / "home_leaderboard.md"
#: Media query of the narrow pictures on the home page of the documentation: the phone
#: breakpoint of ``docs/stylesheets/extra.css``. The README sets its own
#: (``NARROW`` of ``tools/make_readme.py``).
NARROW = "(max-width: 44.9375em)"
#: Description of the figure in the README and on the home page of the documentation.
ALT = (
    "Leaderboards of GraspNet-1Billion with the RealSense camera, one per collision-filter "
    "setting. Measured AP of each method on test seen, test similar and test novel, with the "
    "reported values of like-for-like rows, ranked by test seen within each setting."
)
FONTS = REPO / "docs" / "assets" / "fonts"
TEXT_FONT = "Archivo.var.woff2"
NUMBER_FONT = "JetBrainsMono.var.woff2"
TABLE = "realsense"
SPLITS = ("Test seen", "Test similar", "Test novel")
SHORT_SPLITS = ("Seen", "Similar", "Novel")
#: AP at the dark end of the ramp in the light scheme, at the bright end in the dark scheme.
SCALE = 80.0
TITLE = "GraspNet-1Billion, RealSense camera"
TITLE_NARROW = "GraspNet-1Billion, RealSense"
SUBTITLE = "Measured AP (%), ranked by test seen within each collision-filter setting"
SUBTITLE_NARROW = ("Measured AP (%), ranked by test seen", "within each collision-filter setting")
LEGEND = ("measured", "reported")
#: Collision-filter setting → the label of its ranking.
SECTIONS = {
    "off": ("Collision filter off", "the output of the model"),
    "on": ("Collision filter on", "the output after the collision filter"),
}
#: Label of the rows that are not ranked; ``‡`` follows their names.
UNRANKED = ("Not ranked ‡", "the setting differs from the default")
#: Header of the column that names the weights and the code of a row, and their words.
NOTE = "Weights · code"
WEIGHTS = {"released": "released", "retrained": "retrained", "none": "no weights"}
CODE = {"GraspPanda": "GraspPanda", "official": "official"}
#: Minimum contrast of the text on a tile and of ink and muted on the page.
CONTRAST = 4.5


@dataclass(frozen=True)
class Theme:
    ink: str
    muted: str
    stops: tuple[str, ...]  # ranked rows, from 0 to SCALE
    gray: tuple[str, ...]  # rows that are not ranked, from 0 to SCALE
    pages: tuple[str, ...]  # backgrounds the picture sits on: GitHub and the documentation


#: Text on a tile: white on the dark colors of a ramp, black on the light ones.
TILE_TEXT = ("#ffffff", "#000000")

#: The ramps run in OKLCH lightness from 0.965 to 0.365 (light) and from 0.255 to 0.88 (dark) at one
#: hue, slate blue for the ranked rows and no chroma for the others.
THEMES = {
    "light": Theme(
        ink="#191e27",
        muted="#5a6472",
        stops=("#eff4fa", "#c3d5e9", "#87a6c9", "#51749c", "#27405d"),
        gray=("#f3f3f3", "#d2d2d2", "#a3a3a3", "#717171", "#3e3e3e"),
        pages=("#ffffff",),
    ),
    "dark": Theme(
        ink="#e4e8ed",
        muted="#a4adb9",
        stops=("#1b242d", "#2e4158", "#4d6d91", "#81a3ca", "#c8daee"),
        gray=("#232323", "#404040", "#6a6a6a", "#a0a0a0", "#d7d7d7"),
        pages=("#0d1117", "#0e1116"),
    ),
}

#: Width of each layout in pixels; ``""`` is the README column, ``narrow`` a phone.
WIDTHS = {"": 820, "narrow": 340}


def names() -> dict[Path, tuple[str, str]]:
    """Each picture → ``(layout, theme)``."""
    found = {}
    for layout in WIDTHS:
        for theme in THEMES:
            name = "-".join(part for part in ("leaderboard", layout, theme) if part) + ".svg"
            for folder in FOLDERS:
                found[folder / name] = (layout, theme)
    return found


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


@dataclass(frozen=True)
class Row:
    """One row of the leaderboard. ``measured_text`` and ``reported_text`` hold the values as
    the leaderboard page prints them, with the decimals of their source, ``None`` where no
    reported value exists; ``measured`` and ``reported`` hold the same values as numbers, for
    color and layout."""

    name: str
    venue: str
    measured: tuple[float, float, float]
    reported: tuple[float | None, float | None, float | None]
    measured_text: tuple[str, str, str]
    reported_text: tuple[str | None, str | None, str | None]
    setting: bool  # not ranked
    group: str  # collision-filter setting of the ranking of the row, "" for a row not ranked
    note: str  # weights and code of the row


def filters() -> tuple[str, ...]:
    """The collision-filter settings with a ranking, in the order of the leaderboard page."""
    return tuple(tool("make_benchmark_pages").FILTERS)


def rows() -> list[Row]:
    """The rows of the RealSense leaderboards of the leaderboard page, in its order: the
    ranking of each collision-filter setting, then the rows that are not ranked. The reported
    values are those of a like-for-like row."""
    bench = tool("make_benchmark_pages")
    found = []

    def add(line: Any, group: str) -> None:
        reported: tuple[str | None, ...] = (None, None, None)
        if bench.compared(line):
            reported = tuple(line.reported)
        found.append(
            Row(
                name=line.name,
                venue=line.venue,
                measured=tuple(float(value) for value in line.measured),  # type: ignore[arg-type]
                reported=tuple(None if value is None else float(value) for value in reported),  # type: ignore[arg-type]
                measured_text=tuple(line.measured),  # type: ignore[arg-type]
                reported_text=reported,  # type: ignore[arg-type]
                setting=not group,
                group=group,
                note=f"{WEIGHTS[line.weights]} · {CODE[line.implementation]}",
            )
        )

    for collision in bench.FILTERS:
        for line in bench.ranked(TABLE, collision):
            add(line, collision)
    for line in bench.unranked(TABLE):
        add(line, "")
    return found


def alt_text(found: list[Row]) -> str:
    """The description of the picture: what it shows and the values of each row."""
    other = [row for row in found if row.setting]

    def values(row: Row) -> str:
        return f"{row.name} ({row.note.replace(' · ', ', ')}): " + " / ".join(row.measured_text)

    text = (
        "GraspNet-1Billion leaderboards, RealSense camera, measured AP (%) on test seen, "
        "test similar and test novel, ranked by test seen within each collision-filter setting."
    )
    for collision in filters():
        ranked = [row for row in found if row.group == collision]
        if ranked:
            text += f" {SECTIONS[collision][0]}: "
            text += "; ".join(f"{index}. {values(row)}" for index, row in enumerate(ranked, 1))
            text += "."
    if other:
        text += " Not ranked, with a setting that differs from the default: "
        text += "; ".join(values(row) for row in other) + "."
    return text


# ------------------------------------------------------------------------------------ color
def _linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def _gamma(channel: float) -> float:
    channel = max(0.0, min(1.0, channel))
    return 12.92 * channel if channel <= 0.0031308 else 1.055 * channel ** (1 / 2.4) - 0.055


def _rgb(color: str) -> tuple[float, float, float]:
    code = color.lstrip("#")
    return tuple(_linear(int(code[i : i + 2], 16) / 255) for i in (0, 2, 4))  # type: ignore[return-value]


def _oklab(color: str) -> tuple[float, float, float]:
    r, g, b = _rgb(color)
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)  # noqa: E741
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )


def _hex(lab: tuple[float, float, float]) -> str:
    lightness, a, b = lab
    l = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3  # noqa: E741
    m = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = (
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    )
    return "#" + "".join(f"{round(_gamma(value) * 255):02x}" for value in rgb)


def ramp(stops: tuple[str, ...], t: float) -> str:
    """The color at ``t`` in [0, 1] of a ramp, interpolated in OKLab between its stops."""
    t = max(0.0, min(1.0, t)) * (len(stops) - 1)
    index = min(int(t), len(stops) - 2)
    start, end = _oklab(stops[index]), _oklab(stops[index + 1])
    part = t - index
    return _hex(tuple(a + (b - a) * part for a, b in zip(start, end)))  # type: ignore[arg-type]


def contrast(first: str, second: str) -> float:
    """WCAG 2 contrast ratio of two colors."""

    def luminance(color: str) -> float:
        r, g, b = _rgb(color)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def tile_text(fill: str) -> str:
    """White or black, whichever contrasts more with ``fill``."""
    return max(TILE_TEXT, key=lambda color: contrast(color, fill))


def worst_contrast(theme: Theme) -> float:
    """Lowest contrast of the text on a tile, over both ramps in steps of 0.01 AP."""
    steps = int(SCALE * 100)
    return min(
        contrast(tile_text(fill), fill)
        for stops in (theme.stops, theme.gray)
        for fill in {ramp(stops, step / steps) for step in range(steps + 1)}
    )


# ------------------------------------------------------------------------------------- type
@cache
def _variable(file: str) -> Any:
    from fontTools.ttLib import TTFont

    return TTFont(FONTS / file)


class Font:
    """An instance of a variable font of ``docs/assets/fonts``: ``Font(TEXT_FONT, wght=600)``.

    A line is laid out with the pair kerning of the font (the ``kern`` feature of its GPOS
    table); with ``numeric`` its figures are the tabular ones (``tnum``) and are not kerned.
    """

    def __init__(self, file: str, **axes: float) -> None:
        from fontTools.varLib import instancer

        base = _variable(file)
        present = {axis.axisTag for axis in base["fvar"].axes}
        self.font = instancer.instantiateVariableFont(
            base, {tag: value for tag, value in axes.items() if tag in present}, inplace=False
        )
        stem = "".join(char for char in Path(file).stem if char.isalnum())[:4].lower()
        self.key = stem + "".join(f"{value:g}" for _, value in sorted(axes.items())) + "-"
        self.upm = self.font["head"].unitsPerEm
        self.glyphs = self.font.getGlyphSet()
        self.cmap = self.font.getBestCmap()
        self.metrics = self.font["hmtx"].metrics
        self._subtables = self._pairs()
        self._kern: dict[tuple[str, str], int] = {}
        self._tabular = self._tnum()

    def _pairs(self) -> list[Any]:
        """Pair-positioning subtables of the ``kern`` feature, in lookup order."""
        if "GPOS" not in self.font:
            return []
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

    def _tnum(self) -> dict[str, str]:
        """Glyph → its tabular form, from the single substitutions of the ``tnum`` feature."""
        if "GSUB" not in self.font:
            return {}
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
                found.update(getattr(sub, "mapping", None) or {})
        return found

    def kern(self, left: str, right: str) -> int:
        """Pair adjustment of two glyphs in font units."""
        key = (left, right)
        if key in self._kern:
            return self._kern[key]
        value = 0
        for sub in self._subtables:
            if left not in sub.Coverage.glyphs:
                continue
            if sub.Format == 1:
                pairs = sub.PairSet[sub.Coverage.glyphs.index(left)].PairValueRecord
                match = next((pair for pair in pairs if pair.SecondGlyph == right), None)
                if match is None:
                    continue
                value = getattr(match.Value1, "XAdvance", 0) or 0
            else:
                first = sub.ClassDef1.classDefs.get(left, 0)
                second = sub.ClassDef2.classDefs.get(right, 0)
                record = sub.Class1Record[first].Class2Record[second]
                value = getattr(record.Value1, "XAdvance", 0) or 0
            break
        self._kern[key] = value
        return value

    def layout(self, text: str, numeric: bool = False) -> tuple[list[tuple[str, float]], float]:
        """Glyph names with their x offsets in font units, and the advance of the line."""
        names = [self.cmap.get(ord(char)) or self.cmap[ord("?")] for char in text]
        figures: set[str] = set()
        if numeric:
            names = [self._tabular.get(name, name) for name in names]
            figures = set(self._tabular.values())
        placed, x, previous = [], 0.0, None
        for name in names:
            if previous is not None and not (previous in figures or name in figures):
                x += self.kern(previous, name)
            placed.append((name, x))
            x += self.metrics[name][0]
            previous = name
        return placed, x

    def width(self, text: str, size: float, numeric: bool = False) -> float:
        return self.layout(text, numeric)[1] * size / self.upm


@cache
def fonts() -> dict[str, Font]:
    """The cuts of the picture: Archivo for text, JetBrains Mono for the values."""
    return {
        "semi": Font(TEXT_FONT, wght=600, wdth=100),
        "regular": Font(TEXT_FONT, wght=400, wdth=100),
        "value": Font(NUMBER_FONT, wght=700),
        "number": Font(NUMBER_FONT, wght=400),
    }


def _n(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


class Canvas:
    """Elements of one picture; text as ``<use>`` of glyph outlines stored once in ``<defs>``."""

    def __init__(self, width: float) -> None:
        self.width = width
        self.out: list[str] = []
        self._defs: dict[str, str] = {}

    def _glyph(self, font: Font, name: str) -> str | None:
        from fontTools.pens.svgPathPen import SVGPathPen

        key = f"{font.key}{name}".replace(".", "_")
        if key not in self._defs:
            pen = SVGPathPen(font.glyphs, ntos=lambda value: f"{value:.0f}")
            font.glyphs[name].draw(pen)
            self._defs[key] = pen.getCommands()
        return key if self._defs[key] else None

    def text(
        self,
        font: Font,
        words: str,
        x: float,
        y: float,
        size: float,
        fill: str,
        anchor: str = "start",
        numeric: bool = False,
    ) -> float:
        """Draw a line whose baseline starts at ``(x, y)``; return its width."""
        placed, advance = font.layout(words, numeric)
        scale = size / font.upm
        width = advance * scale
        x -= {"start": 0.0, "middle": width / 2, "end": width}[anchor]
        uses = "".join(
            f'<use href="#{key}" x="{offset:.0f}"/>'
            for name, offset in placed
            if (key := self._glyph(font, name)) is not None
        )
        self.out.append(
            f'<g fill="{fill}" transform="matrix({scale:.5f} 0 0 {-scale:.5f} {x:.2f} {y:.2f})">'
            f"{uses}</g>"
        )
        return width

    def rect(self, x: float, y: float, w: float, h: float, fill: str, rx: float = 0.0) -> None:
        corner = f' rx="{_n(rx)}"' if rx else ""
        self.out.append(
            f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" '
            f'fill="{fill}"{corner}/>'
        )

    def svg(self, height: float, label: str) -> str:
        defs = "".join(f'<path id="{key}" d="{d}"/>' for key, d in self._defs.items() if d)
        label = label.replace("&", "&amp;").replace('"', "&quot;")
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_n(self.width)} '
            f'{_n(height)}" width="{_n(self.width)}" height="{_n(height)}" role="img" '
            f'aria-label="{label}"><defs>{defs}</defs>' + "".join(self.out) + "</svg>\n"
        )


def wrap(font: Font, text: str, size: float, width: float) -> list[str]:
    """``text`` on one line, or on two lines broken after a hyphen or at a space, when it is
    wider than ``width``."""
    if font.width(text, size) <= width:
        return [text]
    best = None
    for index, char in enumerate(text):
        if char in "- ":
            head = text[: index + 1].rstrip() if char == " " else text[: index + 1]
            tail = text[index + 1 :].lstrip()
            if font.width(head, size) <= width and (best is None or len(head) > len(best[0])):
                best = (head, tail)
    return list(best) if best else [text]


def scale_strip(
    canvas: Canvas, theme: Theme, left: float, right: float, top: float, height: float, size: int
) -> None:
    """The ramp from 0 to :data:`SCALE` in 32 steps, labeled every 20 AP below it."""
    steps = 32
    for step in range(steps):
        x = left + (right - left) * step / steps
        canvas.rect(
            x, top, (right - left) / steps + 0.6, height, ramp(theme.stops, (step + 0.5) / steps)
        )
    for value in range(0, int(SCALE) + 1, 20):
        x = left + (right - left) * value / SCALE
        anchor = "start" if value == 0 else ("end" if value == SCALE else "middle")
        canvas.text(fonts()["number"], str(value), x, top + height + 18, size, theme.muted, anchor)


def wide(theme: Theme) -> str:
    """The README column: rank, method, weights and code, and a tile per split with both
    values; one ranking per collision-filter setting, then the rows that are not ranked."""
    F = fonts()
    left, right = 8, 812
    small, text_size = 13, 15
    row_height, tile_height, gap = 34, 32, 2
    rank_right, name_x, venue_x, tiles_x = 26, 38, 222, 372
    tile_width = (right - tiles_x - 2 * gap) / 3
    canvas = Canvas(WIDTHS[""])
    found = rows()
    other = [row for row in found if row.setting]
    for row in found:
        name = row.name + (" ‡" if row.setting else "")
        if F["semi"].width(name, text_size) > venue_x - name_x - 6:
            raise SystemExit(f"{row.name}: the name does not fit its column")
        if F["regular"].width(row.note, small) > tiles_x - venue_x - 6:
            raise SystemExit(f"{row.name}: {row.note!r} does not fit its column")

    canvas.text(F["semi"], TITLE, left, 22, text_size, theme.ink)
    canvas.text(F["regular"], SUBTITLE, left, 42, small, theme.muted)
    scale_strip(canvas, theme, 560, right, 14, 10, small)
    head = 80
    for column, label in enumerate(SPLITS):
        x = tiles_x + column * (tile_width + gap)
        canvas.text(F["semi"], label, x + 12, head - 18, small, theme.ink)
        canvas.text(F["regular"], LEGEND[0], x + 12, head, small, theme.muted)
        canvas.text(F["regular"], LEGEND[1], x + tile_width - 12, head, small, theme.muted, "end")
    canvas.text(F["regular"], "Method", name_x, head, small, theme.muted)
    canvas.text(F["regular"], NOTE, venue_x, head, small, theme.muted)

    def draw(row: Row, rank: int | None, top: float) -> None:
        middle = top + row_height / 2
        baseline = middle + 5
        if rank is not None:
            canvas.text(
                F["regular"], str(rank), rank_right, baseline, text_size, theme.muted, "end", True
            )
        name = row.name + (" ‡" if row.setting else "")
        canvas.text(F["semi"], name, name_x, baseline, text_size, theme.ink)
        canvas.text(F["regular"], row.note, venue_x, baseline, small, theme.muted)
        stops = theme.gray if row.setting else theme.stops
        for column in range(3):
            x = tiles_x + column * (tile_width + gap)
            fill = ramp(stops, row.measured[column] / SCALE)
            canvas.rect(x, middle - tile_height / 2, tile_width, tile_height, fill, rx=4)
            ink = tile_text(fill)
            canvas.text(F["value"], row.measured_text[column], x + 12, baseline, text_size, ink)
            reported = row.reported_text[column]
            if reported is not None:
                canvas.text(
                    F["number"],
                    reported,
                    x + tile_width - 12,
                    baseline - 0.5,
                    small,
                    ink,
                    "end",
                )

    def section(label: tuple[str, str], top: float) -> float:
        """The label of a group of rows; returns the top of its first row."""
        baseline = top + 28
        width = canvas.text(F["semi"], label[0], name_x, baseline, small, theme.ink)
        canvas.text(F["regular"], label[1], name_x + width + 8, baseline, small, theme.muted)
        return top + 40

    top = head - 4
    for collision in filters():
        ranked = [row for row in found if row.group == collision]
        if not ranked:
            continue
        top = section(SECTIONS[collision], top)
        for rank, row in enumerate(ranked, 1):  # ranks of this collision-filter setting only
            draw(row, rank, top)
            top += row_height
    if other:
        top = section(UNRANKED, top)
        for row in other:
            draw(row, None, top)
            top += row_height
    return canvas.svg(top + 6, alt_text(found))


def narrow(theme: Theme) -> str:
    """A phone: rank, method with its weights and code, and a tile per split with the
    measured value; one ranking per collision-filter setting."""
    F = fonts()
    left, right = 4, 336
    size = 14
    note_size, note_line = 12, 16
    row_height, gap, line = 32, 2, 18
    rank_right, name_x, tiles_x = 20, 26, 168
    tile_width = (right - tiles_x - 2 * gap) / 3
    canvas = Canvas(WIDTHS["narrow"])
    found = rows()
    other = [row for row in found if row.setting]

    canvas.text(F["semi"], TITLE_NARROW, left, 20, 16, theme.ink)
    canvas.text(F["regular"], SUBTITLE_NARROW[0], left, 42, size, theme.muted)
    canvas.text(F["regular"], SUBTITLE_NARROW[1], left, 60, size, theme.muted)
    scale_strip(canvas, theme, left, right, 76, 8, size)
    head = 136
    for column, label in enumerate(SHORT_SPLITS):
        x = tiles_x + column * (tile_width + gap) + tile_width / 2
        canvas.text(F["semi"], label, x, head, size, theme.ink, "middle")

    def draw(row: Row, rank: int | None, top: float) -> float:
        name = row.name + (" ‡" if row.setting else "")
        lines = wrap(F["semi"], name, size, tiles_x - name_x - 8)
        if F["regular"].width(row.note, note_size) > tiles_x - name_x - 4:
            raise SystemExit(f"{row.name}: {row.note!r} does not fit its column")
        height = row_height + line * (len(lines) - 1) + note_line
        middle = top + height / 2
        baseline = middle + 5 - (line * (len(lines) - 1) + note_line) / 2
        if rank is not None:
            canvas.text(
                F["regular"], str(rank), rank_right, baseline, size, theme.muted, "end", True
            )
        for index, words in enumerate(lines):
            canvas.text(F["semi"], words, name_x, baseline + line * index, size, theme.ink)
        canvas.text(
            F["regular"],
            row.note,
            name_x,
            baseline + line * (len(lines) - 1) + note_line,
            note_size,
            theme.muted,
        )
        stops = theme.gray if row.setting else theme.stops
        for column in range(3):
            x = tiles_x + column * (tile_width + gap)
            fill = ramp(stops, row.measured[column] / SCALE)
            canvas.rect(x, top + 1, tile_width, height - 2, fill, rx=4)
            canvas.text(
                F["value"],
                row.measured_text[column],
                x + tile_width / 2,
                middle + 5,
                size,
                tile_text(fill),
                "middle",
            )
        return height

    def section(label: tuple[str, str], top: float) -> float:
        """The label of a group of rows on two lines; returns the top of its first row."""
        canvas.text(F["semi"], label[0], name_x, top + 30, size, theme.ink)
        words = label[1][0].upper() + label[1][1:] + "."
        canvas.text(F["regular"], words, name_x, top + 50, size, theme.muted)
        return top + 60

    top = head - 8
    for collision in filters():
        ranked = [row for row in found if row.group == collision]
        if not ranked:
            continue
        top = section(SECTIONS[collision], top)
        for rank, row in enumerate(ranked, 1):  # ranks of this collision-filter setting only
            top += draw(row, rank, top)
    if other:
        top = section(UNRANKED, top)
        for row in other:
            top += draw(row, None, top)
    return canvas.svg(top + 6, alt_text(found))


def svg(layout_name: str, theme: str) -> str:
    """The picture in one layout (``""`` or ``"narrow"``) and one color scheme."""
    colors = THEMES[theme]
    for role in ("ink", "muted"):
        for page in colors.pages:
            ratio = contrast(getattr(colors, role), page)
            if ratio < CONTRAST:
                raise SystemExit(f"{theme} {role} on {page}: {ratio:.2f}:1 < {CONTRAST}:1")
    if worst_contrast(colors) < CONTRAST:
        raise SystemExit(f"{theme}: the text on a tile drops below {CONTRAST}:1")
    return narrow(colors) if layout_name == "narrow" else wide(colors)


def _dimensions(picture: str) -> tuple[int, int]:
    head = picture.split(">", 1)[0]
    width = head.split(' width="', 1)[1].split('"', 1)[0]
    height = head.split(' height="', 1)[1].split('"', 1)[0]
    return round(float(width)), round(float(height))


def size(layout_name: str = "") -> tuple[int, int]:
    """Width and height in pixels of the picture in a layout (both schemes have the same)."""
    return _dimensions(svg(layout_name, "light"))


def include(width: int, height: int) -> str:
    """The figure on the home page of the documentation: a ``<picture>`` per color scheme.
    On a phone its ``<source>`` replaces the figure by the narrow one; the ``#only-<scheme>``
    suffix of the ``<img>`` hides the picture of the other scheme."""
    alt = ALT.replace('"', "&quot;")
    lines = ["<!-- Generated by tools/make_leaderboard_figure.py. Do not edit by hand. -->", ""]
    lines.append('<div class="gp-board-figure">')
    for theme in THEMES:
        lines.append(
            f'<picture><source media="{NARROW}" srcset="assets/leaderboard-narrow-{theme}.svg">'
            f'<img src="assets/leaderboard-{theme}.svg#only-{theme}" alt="{alt}" '
            f'class="gp-figure" width="{width}" height="{height}"></picture>'
        )
    lines.append("</div>")
    return "\n".join(lines) + "\n"


def expected() -> dict[Path, str]:
    """Each generated file with its content as generated now."""
    drawn: dict[tuple[str, str], str] = {}
    found = {}
    for path, key in names().items():
        if key not in drawn:
            drawn[key] = svg(*key)
        found[path] = drawn[key]
    found[INCLUDE] = include(*_dimensions(drawn["", "light"]))
    return found


def stale() -> list[Path]:
    return [
        path
        for path, content in expected().items()
        if not path.is_file() or path.read_text(encoding="utf-8") != content
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if a file is stale")
    args = parser.parse_args(argv)
    if args.check:
        found = stale()
        for path in found:
            print(f"stale: {path.relative_to(REPO)} (run python -m tools.make_leaderboard_figure)")
        return 1 if found else 0
    for path, content in expected().items():
        changed = not path.is_file() or path.read_text(encoding="utf-8") != content
        if changed:
            path.write_text(content, encoding="utf-8")
        print(f"{'wrote' if changed else 'unchanged'} {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
