"""Generate the logo, the wordmarks and the pipeline figure.

The logo and the wordmarks are drawn by :mod:`tools.brand_logo`: the wordmark sets
"GraspPanda" in Outfit ExtraBold with the r drawn as an industrial robot arm that holds a block,
and the mark is the arm alone on a graphite tile. All letters are outlines, so no font is needed
to show the pictures. The tool writes:

* ``resources/logo.svg`` and ``resources/logo-dark.svg``, the mark for light and for dark pages,
  with PNG exports at 512 px and copies under ``docs/assets/``;
* ``docs/assets/favicon.svg``, the mark simplified for 16 and 32 px;
* ``docs/assets/wordmark.svg`` and ``docs/assets/wordmark-dark.svg``, the still wordmark of the
  header and the footer of the documentation;
* ``resources/wordmark-animated.svg`` and ``resources/wordmark-animated-dark.svg``, the wordmark
  of the README, in which the arm picks up the block once when the picture loads;
* the pipeline figure (light and dark) of the documentation and its PNG exports, copied to
  ``docs/assets/``.

The colors of the pipeline figure are the tokens of ``docs/stylesheets/extra.css``. Its text is
drawn as outlines of Archivo and JetBrains Mono (``docs/assets/fonts``), so the PNG export needs
no installed font. Its lanes, methods and slots are read from :mod:`tools.docs_chips` (the
method metafiles and the slots of each method).

    python -m tools.make_brand_assets            # requires fontTools, numpy and cairosvg
    python -m tools.make_brand_assets --check    # exit 1 if a generated SVG is stale
"""

from __future__ import annotations

import argparse
import html
import importlib
import math
import shutil
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "resources"
DOCS_ASSETS = REPO / "docs" / "assets"
FONTS = DOCS_ASSETS / "fonts"
#: The description of the project (``pyproject.toml``), the label of the animated wordmark.
TAGLINE = "An open-source toolbox and benchmark for robotic grasping"
DATASETS = ("GraspNet-1Billion", "GraspClutter6D")
SHARED = "Shared by all methods"


def brand_logo() -> ModuleType:
    """:mod:`tools.brand_logo` (requires fontTools and numpy)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    return importlib.import_module("tools.brand_logo")


@cache
def face(weight: int, mono: bool = False) -> Any:
    """Archivo at normal width, or JetBrains Mono with ``mono``, at ``weight``."""
    logo = brand_logo()
    if mono:
        return logo.Face(FONTS / "JetBrainsMono.var.woff2", wght=weight)
    return logo.Face(FONTS / "Archivo.var.woff2", wght=weight, wdth=100)


# -------------------------------------------------------------------------- content


@dataclass(frozen=True)
class Box:
    """One box of the pipeline figure.

    Attributes:
        lines: The label, one or two lines.
        key: The slot as ``--set`` names it; ``""`` for a fixed part of a method.
    """

    lines: tuple[str, ...]
    key: str = ""


#: Slot → its label in the figure, on two lines where the title of its page is long.
LABELS = {
    "backbone": ("Scene", "encoder"),
    "proposal": ("Seed", "proposal"),
    "view": ("View",),
    "assigner": ("Assigner",),
    "grouper": ("Grouper",),
    "head": ("Head", "bundle"),
    "loss": ("Losses",),
    "image_encoder": ("Image", "encoder"),
    "post": ("Post-processing",),
}
#: Fixed parts of HGGD, in the order of the data.
HGGD_FIXED = (Box(("Heat-map", "stage")), Box(("Region", "stage")))
#: Slots of the training recipe, drawn as one band.
RECIPE = ("optimizer", "schedule", "hooks", "augment")


@dataclass(frozen=True)
class Lanes:
    """Content of the figure, read from the methods and their slots."""

    seed_methods: tuple[str, ...]
    own_methods: tuple[str, ...]
    seed_boxes: tuple[Box, ...]  # stages in the order of the data, without the losses
    losses: Box | None
    own_boxes: tuple[Box, ...]
    shared: tuple[str, ...]  # slots of all methods
    own_inputs: str  # input of the methods of the second lane


def lanes() -> Lanes:
    """Lanes of the figure: the seed-based skeleton, HGGD, and the slots of all methods."""
    sys.path.insert(0, str(REPO))
    from tools import docs_chips

    infos = docs_chips.methods()
    seed = tuple(info.name for info in infos if info.family == "seed-based")
    own = tuple(info.name for info in infos if info.family != "seed-based")
    by_scope: dict[str, list[str]] = {}
    for slot in docs_chips.SLOT_ORDER:
        if slot == "recipe" or not docs_chips.slot_methods(slot):
            continue
        by_scope.setdefault(docs_chips.scope(slot), []).append(slot)
    stages = [slot for slot in by_scope.get("seed-based", []) if slot != "loss"]
    return Lanes(
        seed_methods=seed,
        own_methods=own,
        seed_boxes=tuple(Box(LABELS[slot], slot) for slot in stages),
        losses=Box(LABELS["loss"], "loss") if "loss" in by_scope.get("seed-based", []) else None,
        own_boxes=tuple(Box(LABELS[slot], slot) for slot in by_scope.get("hggd", [])) + HGGD_FIXED,
        shared=tuple(by_scope.get("all", [])),
        own_inputs=next(info.inputs for info in infos if info.family != "seed-based"),
    )


# -------------------------------------------------------------------------- pipeline

#: Tokens of the documentation site (docs/stylesheets/extra.css): page, surface, line, ink,
#: muted text, the link color for the keys of the slots, and the slate blue accent with its tint for
#: the slots shared by all methods.
LIGHT = {
    "card": "#ffffff",
    "card_line": "#d4dae1",
    "lane": "#f3f6f9",
    "lane_line": "#d4dae1",
    "ink": "#191e27",
    "muted": "#5a6472",
    "box": "#ffffff",
    "box_line": "#191e27",
    "key": "#3a5d84",
    "shared": "#e7eff9",
    "shared_line": "#3a5d84",
    "fixed": "#f3f6f9",
    "fixed_line": "#8a939f",
    "arrow": "#5a6472",
    "pill": "#ffffff",
}
DARK = {
    "card": "#15191f",
    "card_line": "#30363e",
    "lane": "#1d2229",
    "lane_line": "#30363e",
    "ink": "#e4e8ed",
    "muted": "#a4adb9",
    "box": "#15191f",
    "box_line": "#c3cad3",
    "key": "#8cb0d8",
    "shared": "#1d2936",
    "shared_line": "#8cb0d8",
    "fixed": "#1d2229",
    "fixed_line": "#5d6673",
    "arrow": "#a4adb9",
    "pill": "#15191f",
}


def centered_dashes(w: float, h: float, rx: float, period: float = 9.0) -> str:
    """Stroke attributes of a dashed rounded box with a dash centered on the middle of its
    left edge and of its right edge, where the connectors meet it.

    The period is adjusted so that half the outline holds a whole number of dashes.
    """
    outline = 2 * (w - 2 * rx) + 2 * (h - 2 * rx) + 2 * math.pi * rx
    step = outline / 2 / max(1, round(outline / 2 / period))
    dash = step * 5 / 9
    right_middle = (w - 2 * rx) + math.pi * rx / 2 + (h - 2 * rx) / 2  # a rect starts top left
    offset = (dash / 2 - right_middle) % step
    return f'stroke-dasharray="{dash:.3f} {step - dash:.3f}" stroke-dashoffset="{offset:.3f}"'


def pipeline_svg(dark: bool = False) -> str:
    """The pipeline figure of the documentation."""
    return pipeline_figure(dark)[0]


def pipeline_words() -> list[str]:
    """The lines of text that the pipeline figure draws, in the order of drawing."""
    return pipeline_figure()[1]


def pipeline_figure(dark: bool = False) -> tuple[str, list[str]]:
    """The pipeline figure and its lines of text: the datasets on a rail into two lanes (the
    seed-based skeleton with its losses, HGGD), a rail from both lanes into the
    post-processing shared by all methods, and the training recipe beside it.

    Each slot box carries the key of the slot. The canvas is 680 units wide, so that the keys
    are 11 px or larger at the width of a page.
    """
    c = DARK if dark else LIGHT
    found = lanes()
    sheet = brand_logo().Lettering()
    words: list[str] = []

    def text(
        x: float,
        y: float,
        string: str,
        size: float,
        fill: str,
        weight: int = 400,
        anchor: str = "start",
        mono: bool = False,
        tracking: float = 0.0,
    ) -> tuple[str, float]:
        """``string`` as outlines with its baseline at ``y``, and its width."""
        words.append(string)
        return sheet.text(face(weight, mono), string, x, y, size, fill, anchor, tracking)

    def label(x: float, y: float, string: str, size: float, fill: str, **style: Any) -> str:
        return text(x, y, string, size, fill, **style)[0]

    def key(x: float, y: float, string: str) -> str:
        return label(x, y, string, 10.5, c["key"], anchor="middle", mono=True)

    width = 680
    rail_left, rail_right = 14, 666  # the rails run outside the lanes
    lane_x, lane_w = 26, 628
    inner = lane_x + 10
    box_w, box_h, gap = 93, 70, 10
    seed_y, seed_h = 122, 160
    own_y, own_h = 294, 114
    shared_y, shared_h = 420, 98
    legend_y = 546
    height = 568
    seed_top, own_top, shared_top = seed_y + 32, own_y + 32, shared_y + 32
    seed_mid, own_mid = seed_top + box_h / 2, own_top + box_h / 2

    def line(d: str, arrow: bool = False) -> str:
        end = ' marker-end="url(#a)"' if arrow else ""
        return (
            f'<path d="{d}" fill="none" stroke="{c["arrow"]}" stroke-width="1.4" '
            f'stroke-linejoin="round"{end}/>'
        )

    def lane(y: float, h: float, title: str, note: str = "") -> str:
        head, head_w = text(inner + 2, y + 21, title, 14, c["ink"], weight=700)
        tail = label(inner + 2 + head_w + 10, y + 21, note, 12, c["muted"]) if note else ""
        return (
            f'<rect x="{lane_x}" y="{y}" width="{lane_w}" height="{h}" rx="11" '
            f'fill="{c["lane"]}" stroke="{c["lane_line"]}" stroke-width="1.2"/>' + head + tail
        )

    def box(item: Box, x: float, y: float, w: float = box_w, h: float = box_h) -> str:
        """A slot (ink outline, its key in the link color) or a fixed part (gray, dashed)."""
        center = x + w / 2
        if not item.key:
            first = y + h / 2 + 4.5 - (len(item.lines) - 1) * 8
            lines = "".join(
                label(center, first + i * 16, string, 13, c["muted"], anchor="middle")
                for i, string in enumerate(item.lines)
            )
            return (
                f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="9" '
                f'fill="{c["fixed"]}" stroke="{c["fixed_line"]}" stroke-width="1.4" '
                f"{centered_dashes(w, h, 9)}/>" + lines
            )
        compact = h < 60  # the losses: one line and the key
        first = y + 17 if compact else y + (23 if len(item.lines) == 2 else 31)
        lines = "".join(
            label(center, first + i * 16, string, 13.5, c["ink"], weight=600, anchor="middle")
            for i, string in enumerate(item.lines)
        )
        return (
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="9" fill="{c["box"]}" '
            f'stroke="{c["box_line"]}" stroke-width="1.6"/>'
            + lines
            + key(center, y + h - (8 if compact else 11), item.key)
        )

    def row(items: tuple[Box, ...], top: float) -> float:
        """Boxes from left to right with a connector between two. Returns the right edge."""
        for index, item in enumerate(items):
            x = inner + index * (box_w + gap)
            parts.append(box(item, x, top))
            if index:
                parts.append(line(f"M{x - gap} {top + box_h / 2:g} H{x}"))
        return inner + len(items) * (box_w + gap) - gap

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-label="{html.escape(alt_text(found), quote=True)}">',
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="9.2" refY="5" markerWidth="8" '
        f'markerHeight="8" markerUnits="userSpaceOnUse" orient="auto-start-reverse">'
        f'<path d="M1.5 1.6 L9.6 5 L1.5 8.4 z" fill="{c["arrow"]}"/></marker></defs>',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="14" fill="{c["card"]}" '
        f'stroke="{c["card_line"]}" stroke-width="1.5"/>',
        label(24, 40, "Detector pipeline", 22, c["ink"], weight=700),
    ]
    # the subtitle: text, the option in mono, a period
    x = 24.0
    for string, size, mono in (
        ("A box with a key is a slot. Its component is replaced with ", 13, False),
        ("--set <slot>=<option>", 12, True),
        (".", 13, False),
    ):
        drawn, w = text(x, 63, string, size, c["muted"], mono=mono)
        parts.append(drawn)
        x += w

    # the datasets, joined on a rail that runs down the left into both lanes
    x, centers = float(inner), []
    for name in DATASETS:
        pill_w = 26 + 7.3 * len(name)
        parts.append(
            f'<rect x="{x:g}" y="78" width="{pill_w:g}" height="26" rx="13" fill="{c["pill"]}" '
            f'stroke="{c["card_line"]}" stroke-width="1.4"/>'
        )
        parts.append(label(x + pill_w / 2, 95.5, name, 12.5, c["ink"], weight=600, anchor="middle"))
        centers.append(x + pill_w / 2)
        x += pill_w + 10

    # the lanes are drawn before the rails, which run into them
    own = " · ".join(found.own_methods)
    parts.append(lane(seed_y, seed_h, "Seed-based skeleton"))
    parts.append(lane(own_y, own_h, own, f"{found.own_inputs} input"))
    parts.append(lane(shared_y, shared_h, SHARED))
    parts += [line(f"M{center:g} 104 V112") for center in centers]
    parts.append(line(f"M{centers[-1]:g} 112 H{rail_left} V{own_mid:g} H{inner}", arrow=True))
    parts.append(line(f"M{rail_left} {seed_mid:g} H{inner}", arrow=True))

    # lane 1: the seed-based skeleton, its losses under the head bundle, its methods beside them
    seed_end = row(found.seed_boxes, seed_top)
    if found.losses is not None:
        x, y = seed_end - box_w, seed_top + box_h + 10
        parts.append(line(f"M{x + box_w / 2:g} {seed_top + box_h} V{y}"))
        parts.append(box(found.losses, x, y, h=40))
    names_y = seed_top + box_h + 34
    parts.append(label(inner + 2, names_y, " · ".join(found.seed_methods), 12, c["muted"]))

    # lane 2: HGGD
    own_end = row(found.own_boxes, own_top)

    # shared by all methods: the recipe, and the post-processing both lanes run into
    recipe = [slot for slot in RECIPE if slot in found.shared]
    recipe_w, post_w, shared_box_h = 318, 160, 54
    post_x = inner + recipe_w + gap
    for x, w, title, keys in (
        (inner, recipe_w, "Training recipe", " · ".join(recipe)),
        (post_x, post_w, LABELS["post"][0], "post"),
    ):
        parts.append(
            f'<rect x="{x:g}" y="{shared_top}" width="{w}" height="{shared_box_h}" rx="9" '
            f'fill="{c["shared"]}" stroke="{c["shared_line"]}" stroke-width="1.6"/>'
        )
        parts.append(
            label(x + w / 2, shared_top + 23, title, 13.5, c["ink"], weight=600, anchor="middle")
        )
        parts.append(key(x + w / 2, shared_top + 41, keys))
    gutter = (own_y + own_h + shared_y) / 2  # between the lanes
    parts.append(
        line(
            f"M{seed_end} {seed_mid:g} H{rail_right} V{gutter:g} H{post_x + post_w / 2:g} "
            f"V{shared_top}",
            arrow=True,
        )
    )
    parts.append(line(f"M{own_end} {own_mid:g} H{rail_right}"))
    out_x = post_x + post_w + 22
    out_w = seed_end - out_x
    out_mid = shared_top + shared_box_h / 2
    parts.append(line(f"M{post_x + post_w} {out_mid:g} H{out_x:g}", arrow=True))
    parts.append(
        f'<rect x="{out_x:g}" y="{out_mid - 14:g}" width="{out_w:g}" height="28" rx="14" '
        f'fill="{c["pill"]}" stroke="{c["card_line"]}" stroke-width="1.4"/>'
    )
    parts.append(
        label(
            out_x + out_w / 2,
            out_mid + 4.5,
            "6-DoF grasps",
            12.5,
            c["ink"],
            weight=600,
            anchor="middle",
        )
    )

    # legend
    entries = [
        ("slot", f'fill="{c["box"]}" stroke="{c["box_line"]}" stroke-width="1.6"'),
        (
            "slot shared by all methods",
            f'fill="{c["shared"]}" stroke="{c["shared_line"]}" stroke-width="1.6"',
        ),
        (
            "fixed part of a method",
            f'fill="{c["fixed"]}" stroke="{c["fixed_line"]}" stroke-width="1.4" '
            'stroke-dasharray="4 3"',
        ),
    ]
    x = float(lane_x)
    for name, style in entries:
        parts.append(
            f'<rect x="{x:g}" y="{legend_y - 10}" width="18" height="12" rx="3.5" {style}/>'
        )
        parts.append(label(x + 26, legend_y, name, 12, c["muted"]))
        x += 26 + 5.9 * len(name) + 20
    parts.insert(1, sheet.defs())
    parts.append("</svg>\n")
    return "\n".join(parts), words


def alt_text(found: Lanes | None = None) -> str:
    """The pipeline figure in words: its ``aria-label`` and the alt text of the pages."""
    found = found or lanes()
    seed = ", ".join(" ".join(box.lines).lower() for box in found.seed_boxes)
    own = ", ".join(" ".join(box.lines).lower() for box in found.own_boxes)
    return (
        f"Detector pipeline. {' and '.join(DATASETS)} are the inputs of two detector "
        f"structures. The seed-based skeleton has the slots {seed}, and losses. "
        f"{' and '.join(found.own_methods)} has the parts {own}. Post-processing and the "
        "training recipe are shared by all methods."
    )


# ----------------------------------------------------------------------------- main


def svgs() -> dict[Path, str]:
    """Each generated text file and its content."""
    logo = brand_logo()
    word, mark = logo.WordArm(), logo.MarkArm()
    light, dark = logo.mark_svg(mark, "light"), logo.mark_svg(mark, "dark")
    label = f"GraspPanda: {TAGLINE}"
    return {
        OUT / "logo.svg": light,
        OUT / "logo-dark.svg": dark,
        DOCS_ASSETS / "logo.svg": light,
        DOCS_ASSETS / "logo-dark.svg": dark,
        DOCS_ASSETS / "favicon.svg": logo.small_mark_svg("light"),
        DOCS_ASSETS / "wordmark.svg": logo.wordmark_svg(word, "light"),
        DOCS_ASSETS / "wordmark-dark.svg": logo.wordmark_svg(word, "dark"),
        OUT / "wordmark-animated.svg": logo.wordmark_svg(word, "light", True, label),
        OUT / "wordmark-animated-dark.svg": logo.wordmark_svg(word, "dark", True, label),
        OUT / "pipeline.svg": pipeline_svg(dark=False),
        OUT / "pipeline-dark.svg": pipeline_svg(dark=True),
    }


#: PNG exports under ``resources/`` and their width in pixels.
EXPORTS = {"logo.svg": 512, "logo-dark.svg": 512, "pipeline.svg": 2040, "pipeline-dark.svg": 2040}
#: PNG exports that the documentation site serves as copies under ``docs/assets/``.
COPIES = ("pipeline.png", "pipeline-dark.png")


def stale() -> list[Path]:
    """Generated text files that are missing or differ from the generated content."""
    return [
        path
        for path, content in svgs().items()
        if not path.is_file() or path.read_text(encoding="utf-8") != content
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if an SVG is stale")
    args = parser.parse_args(argv)
    if args.check:
        found = stale()
        for path in found:
            print(f"stale: {path.relative_to(REPO)}")
        return 1 if found else 0

    import cairosvg

    for path, content in svgs().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    for name, width in EXPORTS.items():
        target = OUT / name.replace(".svg", ".png")
        cairosvg.svg2png(url=str(OUT / name), write_to=str(target), output_width=width)
        print(f"wrote {target.relative_to(REPO)}")
    for name in COPIES:
        shutil.copyfile(OUT / name, DOCS_ASSETS / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
