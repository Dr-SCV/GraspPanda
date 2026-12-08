"""Draw the overview figure of the README: the library and the reproductions.

The left column shows the library: the datasets, the stages of a detector, the commands for
training, evaluation and inference, and the methods of the model zoo. The right column shows
the reproductions: one group per task family with its benchmarks. The columns stand apart by
whitespace and share one grid of rows; a light-blue rule opens each column and a 1 px rule
separates two groups. The stages of a detector form a row with an arrow between two stages.

A portrait variant sets the same content in one column, the library above the reproductions,
the stages on two rows, for narrow screens: 356 px wide, its smallest text 13 px, so that it
keeps 13 px or more at the 358 px of a 390 px phone.

    python -m tools.make_overview_figure            # requires matplotlib and brotli
    python -m tools.make_overview_figure --list     # print the content and write nothing
    python -m tools.make_overview_figure --check    # exit 1 if a picture is stale

writes ``resources/overview-{light,dark}.png``, 820 px wide at 2x (1640 px), and
``resources/overview-portrait-{light,dark}.png``, 356 px wide at 2x. The content is read
from the repository:

* datasets: the titles of the dataset classes of the package (``grasppanda.registry.DATASETS``);
* stages and methods: the slots of the seed-based skeleton and the ported methods
  (``tools/docs_chips.py``);
* commands: the subcommands of ``grasppanda`` (``grasppanda.cli.main.build_parser``);
* task families and benchmarks: ``FAMILIES`` and ``BENCHMARKS`` of
  ``tools/make_reproduction_pages.py``. A benchmark is drawn if the ``benchmark`` text of an
  entry of a ``results.json`` of the family contains it.

Dependencies: ``pip install matplotlib brotli``, in addition to Pillow, NumPy and fontTools.
matplotlib 3.11 or later applies the kerning of the fonts. Fonts, colors and the PNG writer are
those of ``tools/render_reproduction_figure.py``. The command exits with 1, after writing, if
two texts overlap or a text leaves its group.

Each picture stores the SHA-256 of its content and colors in the PNG text chunk
``Data-SHA256``.
``--check`` compares that value with the repository and requires Pillow only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import render_reproduction_figure as figure  # noqa: E402

TARGETS = {variant: REPO / "resources" / f"overview-{variant}.png" for variant in figure.VARIANTS}
PORTRAIT_TARGETS = {
    variant: REPO / "resources" / f"overview-portrait-{variant}.png" for variant in figure.VARIANTS
}

LIBRARY = ("Library", "6-DoF grasp detection in clutter", "grasppanda/")
REPRODUCTIONS = (
    "Reproductions",
    "Published methods by task family and benchmark",
    "reproductions/",
)
DATASETS, STAGES, ZOO = "Datasets", "Detector stages", "Model zoo"
#: Title of a box and the subcommand of ``grasppanda`` it names.
COMMANDS = (("Training", "train"), ("Evaluation", "test"), ("Inference", "demo"))
#: ``name`` of the dataset classes in the order they are drawn. Other datasets follow by title.
DATASET_ORDER = ("graspnet1b", "graspclutter6d")
#: Texts of the figure that are not read from the repository.
TEXTS = (*LIBRARY, *REPRODUCTIONS, DATASETS, STAGES, ZOO, *(title for title, _ in COMMANDS))

# ------------------------------------------------------------------------------ data


@dataclass(frozen=True)
class Content:
    """Content of the figure, read from the repository."""

    datasets: tuple[str, ...]
    skeleton: str  # name of the detector structure the stages belong to
    stages: tuple[str, ...]
    commands: tuple[tuple[str, str], ...]  # title of the box, command line
    methods: tuple[str, ...]
    families: tuple[tuple[str, tuple[str, ...]], ...]  # title, benchmarks


def _datasets() -> tuple[str, ...]:
    from grasppanda.registry import DATASETS as registry

    found = [registry.get(name) for name in registry.names()]
    found = [dataset for dataset in found if dataset.__module__.startswith("grasppanda.")]
    rank = {name: index for index, name in enumerate(DATASET_ORDER)}
    found.sort(key=lambda dataset: (rank.get(dataset.name, len(rank)), dataset.title))
    return tuple(dataset.title for dataset in found)


def _commands() -> tuple[tuple[str, str], ...]:
    from grasppanda.cli.main import build_parser

    parser = build_parser()
    known = {name for action in parser._subparsers._group_actions for name in action.choices}
    missing = [command for _, command in COMMANDS if command not in known]
    if missing:
        raise SystemExit(f"grasppanda has no command {', '.join(missing)}")
    return tuple((title, f"{parser.prog} {command}") for title, command in COMMANDS)


def _families() -> tuple[tuple[str, tuple[str, ...]], ...]:
    from tools import make_reproduction_pages as pages

    found = []
    for family, (title, _) in pages.FAMILIES.items():
        texts = " ".join(
            entry["benchmark"]
            for path in sorted((REPO / "reproductions" / family).glob("*/results.json"))
            for entry in json.loads(path.read_text(encoding="utf-8"))["entries"]
        )
        missing = [name for name in pages.BENCHMARKS[family] if name not in texts]
        if missing:
            raise SystemExit(f"reproductions/{family}: no entry names {', '.join(missing)}")
        found.append((title, tuple(pages.BENCHMARKS[family])))
    return tuple(found)


def content() -> Content:
    """Read the content of the figure from the repository."""
    from tools import docs_chips

    stages = tuple(
        docs_chips.SLOT_TITLES[slot]
        for slot in docs_chips.SLOT_ORDER
        if slot not in ("recipe", "loss") and docs_chips.scope(slot) == "seed-based"
    )
    for folder in (LIBRARY[2], REPRODUCTIONS[2]):
        if not (REPO / folder).is_dir():
            raise SystemExit(f"{folder} is not a folder of the repository")
    return Content(
        datasets=_datasets(),
        skeleton=docs_chips.FAMILY_NAMES["seed-based"],
        stages=stages,
        commands=_commands(),
        methods=tuple(info.name for info in docs_chips.methods()),
        families=_families(),
    )


def digest(found: Content) -> str:
    """SHA-256 of the texts, the content and the colors of the figure."""
    data = json.dumps([TEXTS, asdict(found), figure.palette()], ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def stale(found: Content | None = None) -> list[Path]:
    """Pictures that are missing or were drawn from other content."""
    from PIL import Image

    want = digest(found or content())
    old = []
    for path in [*TARGETS.values(), *PORTRAIT_TARGETS.values()]:
        if not path.is_file():
            old.append(path)
            continue
        with Image.open(path) as image:
            if image.text.get(figure.DIGEST) != want:
                old.append(path)
    return old


def _series(items: list[str]) -> str:
    """``a, b and c``."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def alt_text(found: Content | None = None, columns: bool = True) -> str:
    """The figure in words, for the ``alt`` attribute of the pages that show it. Without
    ``columns`` the words fit both layouts (the documentation shows the portrait variant on
    narrow screens)."""
    found = found or content()
    stages = _series([stage.lower() for stage in found.stages])
    commands = _series([title.lower() for title, _ in found.commands])
    families = ", ".join(title[0].lower() + title[1:] for title, _ in found.families)
    head, part = (
        ("Structure of GraspPanda in two columns.", "column")
        if columns
        else (
            "Structure of GraspPanda.",
            "part",
        )
    )
    return (
        f"{head} The library {part} lists the datasets "
        f"{_series(list(found.datasets))}, the detector stages {stages}, the commands for "
        f"{commands}, and the model zoo. The reproductions {part} lists the task families "
        f"with their benchmarks: {families}."
    )


# ---------------------------------------------------------------------------- layout

WIDTH, PAD = figure.WIDTH, figure.PAD
GUTTER = 44  # whitespace between the two columns
COLUMN = (WIDTH - 2 * PAD - GUTTER) // 2
HEAD = 52  # from the top margin to the rule that opens a column
EDGE = 11  # from a rule to the text of a group, and from the text to the next rule
TITLE, LINE = 17, 15  # from the title of a group to its first line, and between two lines
CAP, DESCENT = 9, 3  # height of a capital and depth of a descender of the title, in px
STAGES_ROWS = 2  # rows of the grid that the group of the stages takes
STAGE = 52  # widest line of the name of a stage
STAGE_GAP = 12  # from the line above the stages to their row


def spread(items: list[str], room: float, width: Callable[[str], float]) -> list[str]:
    """``items`` joined by commas on the fewest lines no wider than ``room``. With more than
    one line, the breaks that make the longest line shortest are taken."""
    words = [f"{item}," for item in items[:-1]] + items[-1:]

    def line(start: int, end: int) -> str:
        return " ".join(words[start:end])

    for count in range(1, len(words) + 1):
        best: dict[tuple[int, int], tuple[float, list[int]]] = {}
        for end in range(1, len(words) + 1):
            if width(line(0, end)) <= room:
                best[(end, 1)] = (width(line(0, end)), [])
        for lines in range(2, count + 1):
            for end in range(lines, len(words) + 1):
                for start in range(lines - 1, end):
                    if (start, lines - 1) not in best or width(line(start, end)) > room:
                        continue
                    longest = max(best[(start, lines - 1)][0], width(line(start, end)))
                    if (end, lines) not in best or longest < best[(end, lines)][0]:
                        best[(end, lines)] = (longest, [*best[(start, lines - 1)][1], start])
        if (len(words), count) in best:
            breaks = [0, *best[(len(words), count)][1], len(words)]
            return [line(a, b) for a, b in itertools.pairwise(breaks)]
    raise SystemExit(f"{items[0]!r} does not fit in {room:.0f} px")


@dataclass(frozen=True)
class Group:
    """One group of a column: its title, the lines under it and the rows of the grid it
    takes."""

    title: str
    lines: tuple[str, ...] = ()
    code: bool = False  # the lines are a command
    cells: tuple[str, ...] = ()  # a row of components under the lines
    rows: int = 1


def draw(
    found: Content, theme: figure.Theme, faces: figure.Faces, portrait: bool = False
) -> tuple[bytes, list[str]]:
    """The figure of ``found`` in ``theme`` as PNG bytes, and the problems of its layout."""
    import matplotlib

    with matplotlib.rc_context({"text.hinting": "no_hinting", "text.antialiased": True}):
        canvas = (_draw_portrait if portrait else _draw)(found, theme, faces)
        return canvas.png({figure.DIGEST: digest(found)}), canvas.overlaps()


def _draw(found: Content, theme: figure.Theme, faces: figure.Faces) -> figure.Canvas:
    t = theme
    probe = figure.Canvas(100, theme, faces)  # measures text before the height is known

    def lines(items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(spread(list(items), COLUMN, lambda words: probe.width(words, "regular", 11)))

    def measure(part: str) -> float:
        return probe.width(part, "medium", 11)

    def text_height(group: Group) -> float:
        """From the first line of a group to the bottom of its text."""
        height = CAP + TITLE + LINE * (len(group.lines) - 1) + DESCENT
        if group.cells:
            height += STAGE_GAP + stage_height(group.cells) - DESCENT
        return height

    def stage_names(cells: tuple[str, ...]) -> list[list[str]]:
        return [
            figure.wrap(words, max(STAGE, *map(measure, words.split())), measure) for words in cells
        ]

    def stage_height(cells: tuple[str, ...]) -> float:
        return CAP + LINE * (max(len(names) for names in stage_names(cells)) - 1) + DESCENT

    # the two columns share one grid of rows: a group takes one row, the stages take the rows
    # that the other groups of the library leave, and at least two
    families = [Group(title, lines(benchmarks)) for title, benchmarks in found.families]
    library = [
        Group(DATASETS, lines(found.datasets)),
        *(Group(title, (command,), code=True) for title, command in found.commands),
        Group(ZOO, lines(found.methods)),
    ]
    spare = max(STAGES_ROWS, len(families) - len(library))
    library.insert(1, Group(STAGES, (found.skeleton,), cells=found.stages, rows=spare))
    columns = (library, families)
    count = sum(group.rows for group in library)
    if count != sum(group.rows for group in families):
        raise SystemExit("the two columns of the overview need the same number of rows")

    # a row is as tall as the tallest group that starts in it; a group over several rows
    # widens them evenly when it needs more room
    heights = [0.0] * count
    for column in columns:
        at = 0
        for group in column:
            if group.rows == 1:
                heights[at] = max(heights[at], text_height(group) + 2 * EDGE)
            at += group.rows
    for column in columns:
        at = 0
        for group in column:
            span = range(at, at + group.rows)
            need = text_height(group) + 2 * EDGE - sum(heights[r] for r in span)
            if group.rows > 1 and need > 0:
                for r in span:
                    heights[r] += need / group.rows
            at += group.rows

    top = PAD + HEAD
    canvas = figure.Canvas(math.ceil(top + sum(heights) + PAD - EDGE), theme, faces)
    canvas.card()

    def stages(x: float, y: float, cells: tuple[str, ...]) -> None:
        """The stages in the order of the data on one row, an arrow between two stages. The
        distance between two stages is the same along the row."""
        parts = stage_names(cells)
        widths = [max(measure(part) for part in names) for names in parts]
        between = (COLUMN - sum(widths)) / (len(cells) - 1)
        if between < 14:
            raise SystemExit(f"the stages leave {between:.0f} px between two of them")
        middle = y + stage_height(cells) / 2
        at = x
        for i, (names, wide) in enumerate(zip(parts, widths)):
            if i:
                tip = at - between / 2 + 2
                canvas.line(
                    (tip - 4, tip, tip - 4), (middle - 4, middle, middle + 4), t.muted, 1.2, 4
                )
            first = middle + 4 - (len(names) - 1) * 7.5
            for j, part in enumerate(names):
                canvas.text(at + wide / 2, first + j * LINE, part, "medium", 11, t.ink, "center")
            at += wide + between

    for x, (title, words, path), column in zip(
        (PAD, PAD + COLUMN + GUTTER), (LIBRARY, REPRODUCTIONS), columns
    ):
        canvas.text(x, PAD + 15, title, "semibold", 17, t.ink)
        canvas.text(x + COLUMN, PAD + 15, path, "mono", 11, t.muted, "right")
        canvas.text(x, PAD + 35, words, "regular", 12, t.muted)
        canvas.line((x, x + COLUMN), (top - 1, top - 1), t.signal, 2, 3)
        y, row = float(top), 0
        for index, group in enumerate(column):
            h = sum(heights[row : row + group.rows])
            if index:
                canvas.line((x, x + COLUMN), (y, y), t.grid, 1, 2)
            frame = (x - 2, y + 2, x + COLUMN + 2, y + h - 2)
            first = y + EDGE + CAP
            canvas.text(x, first, group.title, "semibold", 12.5, t.ink, inside=frame)
            for i, words in enumerate(group.lines):
                cut, size, color = (
                    ("mono", 10.5, t.accent) if group.code else ("regular", 11, t.muted)
                )
                canvas.text(x, first + TITLE + i * LINE, words, cut, size, color, inside=frame)
            if group.cells:
                below = first + TITLE + LINE * (len(group.lines) - 1) + STAGE_GAP
                stages(x, below, group.cells)
            y += h
            row += group.rows
    return canvas


# -------------------------------------------------------------------------- portrait

#: The portrait variant: width, margin, and the sizes of its texts (none under 13 px).
P_WIDTH, P_PAD = 356, 20
P_HEAD, P_TITLE, P_TEXT, P_GROUP = 18, 13, 13, 14  # sizes of column title, lines, group title
P_EDGE, P_CAP, P_GAP, P_LINE, P_DESCENT = 10, 10, 19, 18, 3
P_PART = 34  # whitespace between the library and the reproductions


def _draw_portrait(found: Content, theme: figure.Theme, faces: figure.Faces) -> figure.Canvas:
    t = theme
    probe = figure.Canvas(100, theme, faces, P_WIDTH)
    room = P_WIDTH - 2 * P_PAD

    def lines(items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(spread(list(items), room, lambda words: probe.width(words, "regular", P_TEXT)))

    half = math.ceil(len(found.stages) / 2)
    rows = (found.stages[:half], found.stages[half:])
    library = [
        Group(DATASETS, lines(found.datasets)),
        Group(STAGES, (found.skeleton,), cells=found.stages),
        *(Group(title, (command,), code=True) for title, command in found.commands),
        Group(ZOO, lines(found.methods)),
    ]
    families = [Group(title, lines(benchmarks)) for title, benchmarks in found.families]

    def height(group: Group) -> float:
        extra = len(rows) * P_LINE + 6 if group.cells else 0
        return P_CAP + P_GAP + P_LINE * (len(group.lines) - 1) + P_DESCENT + extra + 2 * P_EDGE

    head = 52
    total = 2 * (head + 2) + sum(map(height, library)) + sum(map(height, families)) + P_PART
    canvas = figure.Canvas(math.ceil(2 * P_PAD + total - P_EDGE), theme, faces, P_WIDTH)
    canvas.card()
    x, y = P_PAD, float(P_PAD)
    for index, ((title, words, path), column) in enumerate(
        zip((LIBRARY, REPRODUCTIONS), (library, families))
    ):
        if index:
            y += P_PART - P_EDGE
        canvas.text(x, y + 16, title, "semibold", P_HEAD, t.ink)
        canvas.text(x + room, y + 16, path, "mono", P_TITLE, t.muted, "right")
        canvas.text(x, y + 38, words, "regular", P_TEXT, t.muted)
        y += head
        canvas.line((x, x + room), (y - 1, y - 1), t.signal, 2, 3)
        y += 2
        for number, group in enumerate(column):
            h = height(group)
            if number:
                canvas.line((x, x + room), (y, y), t.grid, 1, 2)
            frame = (x - 2, y + 2, x + room + 2, y + h - 2)
            first = y + P_EDGE + P_CAP
            canvas.text(x, first, group.title, "semibold", P_GROUP, t.ink, inside=frame)
            for i, text in enumerate(group.lines):
                cut, color = ("mono", t.accent) if group.code else ("regular", t.muted)
                canvas.text(x, first + P_GAP + i * P_LINE, text, cut, P_TEXT, color, inside=frame)
            if group.cells:
                base = first + P_GAP + P_LINE * (len(group.lines) - 1) + P_LINE + 6
                for r, cells in enumerate(rows):
                    at, line = x, base + r * P_LINE
                    for i, cell in enumerate(cells):
                        at = canvas.text(at, line, cell, "medium", P_TEXT, t.ink, inside=frame)
                        if i < len(cells) - 1 or r < len(rows) - 1:
                            tip = at + 10
                            middle = line - 4.5
                            canvas.line(
                                (tip - 3.5, tip, tip - 3.5),
                                (middle - 3.5, middle, middle + 3.5),
                                t.muted,
                                1.2,
                                4,
                            )
                            at += 18
            y += h
    return canvas


# ------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print the content and write nothing")
    parser.add_argument("--check", action="store_true", help="exit 1 if a picture is stale")
    args = parser.parse_args(argv)
    found = content()
    if args.check:
        old = stale(found)
        for path in old:
            print(f"stale: {path.relative_to(REPO)}; run `python -m tools.make_overview_figure`")
        return 1 if old else 0
    if args.list:
        print(f"datasets: {', '.join(found.datasets)}")
        print(f"stages ({found.skeleton}): {', '.join(found.stages)}")
        print(f"commands: {', '.join(command for _, command in found.commands)}")
        print(f"methods: {', '.join(found.methods)}")
        for title, benchmarks in found.families:
            print(f"{title}: {', '.join(benchmarks)}")
        print(f"alt: {alt_text(found)}")
        return 0
    missing = [name for name in ("matplotlib", "brotli") if importlib.util.find_spec(name) is None]
    if missing:
        print(
            f"not installed: {', '.join(missing)} (pip install matplotlib brotli)", file=sys.stderr
        )
        return 2
    problems = []
    with tempfile.TemporaryDirectory() as folder:
        faces = figure.Faces(Path(folder))
        for theme in figure.THEMES:
            for portrait, targets in ((False, TARGETS), (True, PORTRAIT_TARGETS)):
                png, issues = draw(found, theme, faces, portrait)
                problems += [f"{theme.name}: {issue}" for issue in issues]
                targets[theme.name].write_bytes(png)
                print(f"wrote {targets[theme.name].relative_to(REPO)} ({len(png) // 1024} KB)")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
