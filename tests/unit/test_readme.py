"""Tests of the README files, ``README.md`` and ``README_zh-CN.md``.

Covered: the generated blocks of ``tools/make_readme.py`` and the rows of its tables, the
pictures of the README (their sources, descriptions, sizes and the files of
``tools/make_hero.py`` and ``tools/make_agreement_figure.py``), the section structure and the
numbers of the two languages, links, the command lines of the code blocks, the counts of
methods, and the versions and names that the text states.
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import itertools
import math
import re
import shlex
import sys
from pathlib import Path

import pytest
from PIL import Image

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the backport, installed with pytest
    import tomli as tomllib

from grasppanda.cli.main import build_parser
from grasppanda.config import configs_root
from grasppanda.hub import load_metafiles

from .conftest import REPO


def tool(name: str):
    """Load a module of ``tools/`` from its file (``tools/`` is not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


README = tool("make_readme")
PAGES = tool("make_reproduction_pages")
CHIPS = tool("docs_chips")
HERO = tool("make_hero")
AGREEMENT = tool("make_agreement_figure")

ENGLISH = "README.md"
READMES = sorted(path.name for path in REPO.glob("README*.md"))
#: Level-2 sections of the English README, in order. The Chinese README has the same sections
#: at the same positions.
SECTIONS = ("Leaderboard", "Reproductions", "Installation", "Quick start")
#: The pictures of a README in order: the stem of their files in ``resources/``.
PICTURES = ("wordmark-animated", "film", "hero-board", "leaderboard", "families", "agreement")
#: Pictures with a narrow version for phones and narrow windows: stem → ``(wide, narrow)`` infixes of the files.
NARROW_PICTURES = {"leaderboard": ("", "-narrow"), "agreement": ("-wide", "-narrow")}
MAX_LINES = 163
#: Chinese words of the patterns below, as code points: the numerals 2 to 10 and 100, measure
#: words, and the nouns method, reproduction, paper, model and detector.
ZH_NUMERALS = "二两三四五六七八九十百"
ZH_UNITS = "个|种|项|篇|类|套"
ZH_NOUNS = "方法|复现|论文|模型|检测器"
TAGLINE = "An open-source toolbox and benchmark for robotic grasping"
PROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?\s*\)|\b(?:href|src|srcset)=\"([^\"]+)\"")
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.S | re.M)
PICTURE = re.compile(r"<picture>\s*(.*?)\s*</picture>", re.S)
SOURCE = re.compile(r'<source media="([^"]+)" srcset="([^"]+)">')
IMAGE = re.compile(r"<img ([^>]+)>")


def text(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def prose(name: str) -> str:
    """A README without its code blocks."""
    return FENCE.sub("", text(name))


def headings(name: str) -> list[tuple[int, str]]:
    """Level and title of each heading of a README outside code blocks."""
    return [
        (len(match.group(1)), match.group(2).strip())
        for match in re.finditer(r"^(#{1,6}) (.+)$", prose(name), re.M)
    ]


def preamble(name: str) -> str:
    """The header and the introduction of a README: the text before the first section."""
    return text(name).split("\n## ", 1)[0]


def section(name: str, title: str) -> str:
    """Body of the level-2 section at the position of ``title`` in :data:`SECTIONS`."""
    parts = re.split(r"^## .+$", text(name), flags=re.M)[1:]
    assert len(parts) == len(SECTIONS), f"{name}: {len(parts)} sections, expected {len(SECTIONS)}"
    return parts[SECTIONS.index(title)]


def links(page: str) -> list[str]:
    """Targets of the links and pictures of a page."""
    return [match.group(1) or match.group(2) for match in LINK.finditer(page)]


def block(name: str, which: str) -> str:
    """Content of a generated block of a README."""
    found = README.block_of(text(name), which)
    assert found is not None, f"{name}: no block {which}"
    return found


def rows(table: str) -> list[list[str]]:
    """Cells of the data rows of the first Markdown table of a text."""
    lines = [line for line in table.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def pictures(name: str) -> list[tuple[list[tuple[str, str]], dict[str, str]]]:
    """Sources ``(media, file)`` and attributes of the ``<img>`` of each picture of a README."""
    found = []
    for picture in PICTURE.findall(text(name)):
        (image,) = IMAGE.findall(picture)
        attributes = {
            key: html.unescape(value) for key, value in re.findall(r'(\w+)="([^"]*)"', image)
        }
        found.append((SOURCE.findall(picture), attributes))
    return found


def svg_size(path: Path) -> tuple[float, float, float, float]:
    """Width and height attributes and the size of the viewBox of an SVG file."""
    head = path.read_text(encoding="utf-8")[:2000]
    tag = re.match(r"<svg [^>]+>", head).group(0)
    width = float(re.search(r' width="([\d.]+)"', tag).group(1))
    height = float(re.search(r' height="([\d.]+)"', tag).group(1))
    box = [float(v) for v in re.search(r' viewBox="([^"]+)"', tag).group(1).split()]
    return width, height, box[2], box[3]


# ------------------------------------------------------------------------- commands


def commands(code: str) -> list[list[str]]:
    """Command lines of a shell block as words: continuation lines joined, comments removed
    and the variables assigned in the block substituted."""
    variables: dict[str, str] = {}
    found = []
    for line in re.sub(r"\\\n\s*", " ", code).splitlines():
        words = shlex.split(line, comments=True)
        if not words:
            continue
        if len(words) == 1 and (match := re.fullmatch(r"([A-Z_][A-Z0-9_]*)=(\S+)", words[0])):
            variables[match.group(1)] = match.group(2)
            continue
        for variable, value in variables.items():
            words = [word.replace(f"${variable}", value) for word in words]
        found.append(words)
    return found


def shell_blocks(name: str) -> list[list[list[str]]]:
    """Commands of each ``bash`` block of a README."""
    return [commands(code) for language, code in FENCE.findall(text(name)) if language == "bash"]


def subcommands() -> dict[str, argparse.ArgumentParser]:
    """Subcommands of ``grasppanda`` with their parsers."""
    (action,) = [
        action
        for action in build_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    ]
    return dict(action.choices)


def parsed(words: list[str]) -> argparse.Namespace:
    """Arguments of a ``grasppanda`` command as its parser reads them."""
    assert words[0] == "grasppanda" and words[1] in subcommands(), shlex.join(words)
    try:
        return build_parser().parse_args(words[1:])
    except SystemExit:
        pytest.fail(f"the parser rejects: {shlex.join(words)}")


def config_of(arguments: argparse.Namespace) -> str | None:
    """Config argument of a parsed ``grasppanda`` command."""
    return getattr(arguments, "config", None) or getattr(arguments, "base", None)


def script_stages(script: Path) -> set[str]:
    """Stage names of a reproduction script: the stages of ``reproductions/common.sh`` and
    those in the usage line of the script."""
    usage = re.search(r"^# Usage: .*?run\.sh \[([^\]]+)", script.read_text(encoding="utf-8"), re.M)
    assert usage, f"{script.relative_to(REPO)}: no usage line"
    return {"help", "check", "all"} | {stage.split()[0] for stage in usage.group(1).split("|")}


def weights_urls() -> set[str]:
    return {
        weights.url
        for meta in load_metafiles()
        for model in meta.models
        for weights in (model.weights, model.author_weights)
        if weights is not None and weights.url
    }


def command_problem(words: list[str], state: dict, monkeypatch) -> str | None:
    """The problem of one command line of a README or a documentation page, if any. ``state``
    holds the folder of the block, the files written by earlier commands and the CUDA build of
    the PyTorch install."""
    line = shlex.join(words)
    extras = PROJECT["optional-dependencies"]
    repository = PROJECT["urls"]["Repository"]
    if words[0] == "grasppanda":
        arguments = parsed(words)
        config = config_of(arguments)
        if config and config not in state["written"]:
            files = [REPO / config, configs_root() / config, configs_root() / f"{config}.yaml"]
            if not any(path.is_file() for path in files):
                return f"{line}: no config {config}"
        if getattr(arguments, "output", None):
            state["written"].add(arguments.output)
        if words[1] == "prepare" and arguments.dataset not in ("graspnet1b", "graspclutter6d"):
            return f"{line}: unknown dataset"
        return None
    if words[:2] == ["python", "-m"]:
        module = REPO / (words[2].replace(".", "/") + ".py")
        if not module.is_file():
            return f"{line}: no module {words[2]}"
        try:
            tool(module.stem).build_parser().parse_args(words[3:])
        except SystemExit:
            return f"{line}: the parser of {words[2]} rejects the arguments"
        return None
    if words[0] == "bash" and Path(words[1]).name == "run.sh":
        script = state["folder"] / words[1]
        if not script.is_file():
            return f"{line}: no such script in {state['folder'].relative_to(REPO).as_posix()}"
        return None if words[2] in script_stages(script) else f"{line}: unknown stage"
    if words[0] == "cd":
        if words[1] == repository.rsplit("/", 1)[1]:  # the clone
            state["folder"] = REPO
        else:
            state["folder"] = state["folder"] / words[1]
        return None if state["folder"].is_dir() else f"{line}: no such folder"
    if words[:2] == ["git", "clone"]:
        return None if words[2] == f"{repository}.git" else f"{line}: not the repository URL"
    if words[:2] == ["curl", "-LO"]:
        return None if words[2] in weights_urls() else f"{line}: not a weights URL of a metafile"
    if words[:3] == ["pip", "install", "torch"]:
        index = words[words.index("--index-url") + 1]
        state["build"] = index.rsplit("/", 1)[1]
        prefix = "https://download.pytorch.org/whl/"
        return None if index.startswith(prefix) else f"{line}: not a PyTorch index"
    # The clone (``-e ".[extra]"``) or the package on PyPI (``"<name>[extra]"``).
    package = (
        re.fullmatch(rf"{PROJECT['name']}(\[[\w,-]+\])", words[2]) if len(words) == 3 else None
    )
    if words[:3] == ["pip", "install", "-e"] or (words[:2] == ["pip", "install"] and package):
        target = "." + package.group(1) if package else words[3]
        named = set(re.fullmatch(r"\.\[([\w,-]+)\]", target).group(1).split(","))
        if not named <= set(extras):
            return f"{line}: no extra {sorted(named - set(extras))}"
        build = "spconv-" + state.get("build", "")
        sparse = {extra for extra in named if extra.startswith("spconv-")}
        return None if sparse <= {build} else f"{line}: {sparse} with a PyTorch build {build}"
    if words[0] == "conda":
        versions = [word.split("=")[1] for word in words if word.startswith("python=")]
        classifiers = PROJECT["classifiers"]
        missing = [
            v for v in versions if f"Programming Language :: Python :: {v}" not in classifiers
        ]
        known = words[1] in ("create", "activate")
        return None if known and not missing else f"{line}: Python {missing} or subcommand"
    if words[0] == "export":
        from grasppanda.utils.paths import cache_root, dataset_root

        variable, _, value = words[1].partition("=")
        monkeypatch.setenv(variable, value)
        read = {cache_root(), dataset_root("graspnet1b"), dataset_root("graspclutter6d")}
        read |= {root.parent for root in read}
        monkeypatch.delenv(variable)
        return None if Path(value) in read else f"{line}: the package does not read {variable}"
    return f"{line}: a command that this test does not know"


# ------------------------------------------------------------------------- generated blocks


def test_the_generated_blocks_are_current():
    stale = [path.name for path in README.stale()]
    assert not stale, f"stale: {stale}. Run `python -m tools.make_readme`."
    assert README.main(["--check"]) == 0


def test_every_readme_has_its_texts_in_the_generator():
    assert sorted(texts["file"] for texts in README.TEXTS.values()) == READMES
    keys = [set(texts) for texts in README.TEXTS.values()]
    assert all(found == keys[0] for found in keys), "the languages of TEXTS differ in their keys"


@pytest.mark.parametrize("name", READMES)
def test_a_readme_has_each_block_once(name):
    for which in README.BLOCKS:
        assert README.block_of(text(name), which) is not None, f"{name}: block {which}"


def test_the_family_table_links_the_tables_of_each_family():
    table = rows(block(ENGLISH, "reproduction-families"))
    assert len(table) == len(PAGES.FAMILIES)
    for cells, (family, (title, _)) in zip(table, PAGES.FAMILIES.items(), strict=True):
        assert cells[0] == title
        assert cells[1].replace("\\", "") == ", ".join(PAGES.BENCHMARKS[family])
        assert links(cells[2]) == [
            f"reproductions/{family}/",
            f"{PAGES.SITE}reproductions/{family}/",
        ]


def test_a_translated_readme_names_every_task_family():
    """A language other than English has its own title for each family folder, in the order
    of the families. The family table of its README shows these titles."""
    english = [title for title, _ in PAGES.FAMILIES.values()]
    translated = [texts for texts in README.TEXTS.values() if texts["file"] != ENGLISH]
    assert translated
    for texts in translated:
        assert list(texts["families"]) == list(PAGES.FAMILIES), texts["file"]
        titles = list(texts["families"].values())
        assert len(set(titles)) == len(titles) and not set(titles) & set(english), texts["file"]
        table = rows(block(texts["file"], "reproduction-families"))
        assert [cells[0] for cells in table] == titles, texts["file"]


@pytest.mark.parametrize("name", READMES)
def test_the_result_links_of_a_family_stay_on_one_line(name):
    """The cell with the two links of a family has no place where a browser breaks the line:
    no space and no two adjacent CJK characters."""
    for cells in rows(block(name, "reproduction-families")):
        shown = re.sub(r"\]\([^)]*\)", "]", cells[2])
        assert not re.search(r"\s|[一-鿿]{2}", shown), f"{name}: {cells[2]}"


def test_the_status_line_counts_the_methods_and_the_rows_of_the_family_tables():
    counts = README.counts()
    assert counts.library == len(CHIPS.methods())
    names = {PAGES._base(method.name) for method in PAGES.methods()}
    assert counts.methods == len(names)
    table = [row for family in PAGES.FAMILIES for row in PAGES.family_rows(family, lambda _: "")]
    assert sum(counts.entries.values()) == len(table)
    for status in ("pending", "unavailable"):
        measured = PAGES.TABLE.index("Measured")
        assert counts.entries[status] == sum(row[measured] == status for row in table)
    line = block(ENGLISH, "status")
    shown = [int(number) for number in re.findall(r"\d+", line)]
    present = {status: number for status, number in counts.entries.items() if number}
    assert shown == [counts.library, counts.methods, len(table), *present.values()]
    # a status without entries is not named
    for status, number in counts.entries.items():
        assert (f" {status}" in line) == bool(number), status
    stage = README.development_stage()
    assert any(
        re.fullmatch(rf"Development Status :: \d - {stage}", item)
        for item in PROJECT["classifiers"]
    )
    assert README.TEXTS["en"]["stages"][stage] in line


# ------------------------------------------------------------------------- pictures


@pytest.mark.parametrize("name", READMES)
def test_the_pictures_of_a_readme_have_a_light_and_a_dark_version(name):
    """The wordmark, the film, the hero, the leaderboard, the sheet of the task families and the
    reproductions figure, in this order. Each has a dark source; the hero, the leaderboard and
    the reproductions figure have a narrow one for windows narrower than 1280 px, and the sheet
    one for windows narrower than 768 px, the first source that fits."""
    found = pictures(name)
    assert len(found) == len(PICTURES), name
    for (sources, image), stem in zip(found, PICTURES, strict=True):
        assert image["src"].startswith(f"resources/{stem}"), (name, stem)
        assert image["alt"], (name, stem)
        if stem == "wordmark-animated":
            assert sources == [(README.DARK, f"resources/{stem}-dark.svg")]
            assert image["src"] == f"resources/{stem}.svg"
        elif stem == "film":
            still = "(prefers-reduced-motion: reduce)"
            assert sources == [
                (f"{still} and {README.DARK}", "resources/film-dark-still.webp"),
                (still, "resources/film-light-still.webp"),
                (README.DARK, "resources/film-dark.webp"),
            ]
            assert image["src"] == "resources/film-light.webp"
        elif stem == "families":
            phone = "(max-width: 47.9375em)"
            assert sources == [
                (f"{README.DARK} and {phone}", "resources/families-narrow-dark.webp"),
                (phone, "resources/families-narrow-light.webp"),
                (README.DARK, "resources/families-wide-dark.webp"),
            ]
            assert image["src"] == "resources/families-wide-light.webp"
        elif stem == "hero-board":
            assert sources == README.hero_sources()
            assert image["src"] == f"resources/{stem}-wide-light.svg"
        else:
            wide, narrow = NARROW_PICTURES[stem]
            assert sources == [
                (f"{README.DARK} and {README.NARROW}", f"resources/{stem}{narrow}-dark.svg"),
                (README.NARROW, f"resources/{stem}{narrow}-light.svg"),
                (README.DARK, f"resources/{stem}{wide}-dark.svg"),
            ], (name, stem)
            assert image["src"] == f"resources/{stem}{wide}-light.svg"
    assert not re.search(r"<a [^>]*>\s*<picture>", text(name)), (
        "GitHub drops the dark source in a link"
    )


@pytest.mark.parametrize("name", READMES)
def test_the_size_of_a_picture_is_that_of_its_file(name):
    """A picture with a width shows its file at the width of the file; the wordmark has a width
    only, so it keeps the proportions of its file. A picture with a narrow source has no width:
    each of its files keeps its own, and a narrow file is not stretched to the column. The film
    fills the column; its files have one size, and the animated ones loop."""
    for sources, image in pictures(name):
        path = REPO / image["src"]
        if path.name.startswith("families"):
            assert "width" not in image and "height" not in image
            for file in (path, *(REPO / other for _, other in sources)):
                with Image.open(file) as picture:
                    assert picture.width == (900 if "narrow" in file.name else 1660), file.name
            continue
        if path.suffix == ".webp":
            assert "width" not in image and "height" not in image
            for file in (path, *(REPO / other for _, other in sources)):
                with Image.open(file) as film:
                    assert film.size == (880, 462), file.name
                    assert film.is_animated == ("still" not in file.name), file.name
                    assert "still" in file.name or film.info["loop"] == 0, file.name
            continue
        width, height, box_width, box_height = svg_size(path)
        for _, other in sources:
            other_width, other_height, _, _ = svg_size(REPO / other)
            if "narrow" not in other:
                assert (other_width, other_height) == (width, height), other
        narrow = any("narrow" in other for _, other in sources)
        assert ("width" in image) != narrow, image["src"]
        if narrow:
            assert "height" not in image, image["src"]
            continue
        if "height" in image:
            shown = float(image["width"]) * box_height / box_width
            assert abs(shown - float(image["height"])) < 1, image["src"]
        elif "wordmark" not in image["src"]:
            assert float(image["width"]) == width, image["src"]


def test_the_descriptions_of_the_pictures_are_those_of_the_generators():
    english = dict(zip(PICTURES, (image["alt"] for _, image in pictures(ENGLISH)), strict=True))
    assert english["wordmark-animated"] == "GraspPanda"
    assert english["agreement"] == AGREEMENT.ALT
    for texts in README.TEXTS.values():
        hero = pictures(texts["file"])[2][1]["alt"]
        assert hero == README.hero_description(texts), texts["file"]


def test_the_hero_lists_the_ranked_rows_of_each_leaderboard():
    """Each leaderboard of the hero is the ranking of the page with the collision filter off:
    its first rows, with the measured value, in rank order, and the reported value of a
    like-for-like row only. The description names each row, and the caption of each board and
    the description name the collision-filter setting, so no board ranks rows of two
    settings."""
    bench = tool("make_benchmark_pages")
    boards = HERO.boards()
    assert [board.key for board in boards] == list(bench.TABLES)
    description = README.hero_description(README.TEXTS["en"])
    collision = bench.FILTERS[0]
    assert collision == "off"
    for board in boards:
        ranked = bench.ranked(board.key, collision)[: HERO.ROWS]
        assert ranked and all(line.collision_filter == collision for line in ranked)
        assert [(row.name, row.text.strip()) for row in board.rows] == [
            (line.name, line.measured[0]) for line in ranked
        ]
        assert [row.reported is not None for row in board.rows] == [
            bench.compared(line) for line in ranked
        ]
        shown = ", ".join(f"{row.name} {row.text.strip()}" for row in board.rows)
        assert f"{README.TEXTS['en']['boards'][board.key]}: {shown}" in description
        assert (HERO.TICK in board.caption) == any(row.reported is not None for row in board.rows)
        assert f"collision filter {collision}" in board.caption, board.key
        assert f"collision filter {collision}" in README.TEXTS["en"]["boards"][board.key]
    for texts in README.TEXTS.values():
        assert list(texts["boards"]) == [board.key for board in boards], texts["file"]
    assert all("碰撞过滤关闭" in name for name in README.TEXTS["zh-CN"]["boards"].values())


def test_the_hero_pictures_are_current():
    stale = [path.name for path in HERO.stale()]
    assert not stale, f"stale: {stale}. Run `python -m tools.make_hero`."


def test_the_reproductions_figure_is_current():
    stale = [path.name for path in AGREEMENT.stale()]
    assert not stale, f"stale: {stale}. Run `python -m tools.make_agreement_figure`."


@pytest.mark.parametrize(
    "path", [HERO.path(*names) for names in HERO.names()], ids=lambda path: path.name
)
def test_a_hero_picture_loops_in_step_and_has_no_text_or_script(path):
    """Every animation of an animated hero has the duration of the loop and repeats; a still
    hero has none. Text is drawn as outlines; the picture loads nothing."""
    picture = path.read_text(encoding="utf-8")
    animations = re.findall(r"<animate(?:Transform)? [^>]+>", picture)
    if "-still" in path.name:
        assert not animations
    else:
        loop = HERO.PERIOD * len(HERO.boards())
        assert animations
        for animation in animations:
            assert f'dur="{HERO.num(loop, 3)}s" repeatCount="indefinite"' in animation
    assert not re.search(r"<(?:text|script|image|foreignObject)\b", picture)
    assert not re.search(r'href="(?!#)', picture)


def test_the_narrow_pictures_apply_in_windows_narrower_than_1280_px():
    """From a window of 1280 px, GitHub's README column is 838 px wide and holds the wide
    pictures at their size. In a narrower window the column is narrower and the narrow
    pictures apply."""
    em = float(re.fullmatch(r"\(max-width: ([\d.]+)em\)", README.NARROW).group(1))
    assert em * 16 == 1279
    wide = [
        HERO.path("wide", "light", False),
        REPO / "resources" / "leaderboard-light.svg",
        REPO / "resources" / "agreement-wide-light.svg",
    ]
    assert all(svg_size(path)[0] <= 838 for path in wide)


def test_each_change_of_the_hero_comes_to_rest_and_the_loop_ends_as_it_starts():
    """After each change of leaderboard, every row, digit and caption and the pill come to
    rest within ``SETTLE`` seconds; the last change, back to the first leaderboard, before the
    loop ends. The first frame, the frame of the still pictures, is then also the last."""
    found = HERO.boards()
    frames = HERO.loop_frames(len(found))
    motion = HERO.simulate(found, [(100.0 * k, 100.0) for k in range(len(found))])
    series = []  # (name, values, visibility or None, tolerance)
    for row in motion.rows.values():
        op = row.rec["op"]
        series.append((f"{row.key} op", op, None, 0.008))
        for name, tolerance in (("y", 1e-3), ("rise", 0.05), ("blur", 0.05), ("bar", 1e-3)):
            series.append((f"{row.key} {name}", row.rec[name], op, tolerance))
        tick = [min(a, b) for a, b in zip(op, row.rec["tickOp"])]
        series.append((f"{row.key} tickOp", row.rec["tickOp"], op, 0.008))
        series.append((f"{row.key} tick", row.rec["tick"], tick, 1e-3))
        series.append((f"{row.key} tickY", row.rec["tickY"], tick, 1e-3))
        for roller in (row.value, row.rank):
            for slot in HERO.pool([layer for layer in roller.all if layer.ch]):
                ops = HERO.fill(slot, frames, "op", 0.0)
                shown = [min(a, b) for a, b in zip(ops, op)]
                series.append((f"{slot[0].key} op", ops, op, 0.008))
                series.append((f"{slot[0].key} y", HERO.fill(slot, frames, "y", None), shown, 1e-3))
    for slot in HERO.pool(motion.captions):
        ops = HERO.fill(slot, frames, "op", 0.0)
        series.append((f"{slot[0].key} op", ops, None, 0.008))
        series.append((f"{slot[0].key} dy", HERO.fill(slot, frames, "dy", None), ops, 0.05))
    series += [("pill x", motion.pill_x, None, 0.05), ("pill w", motion.pill_w, None, 0.05)]

    def apart(values, shown, tolerance, i, j):
        if shown is not None and shown[i] < 0.002 and shown[j] < 0.002:
            return False
        return abs(values[i] - values[j]) > tolerance

    changes = [
        math.floor((HERO.FIRST + k * HERO.PERIOD) * HERO.FPS + 1e-6) for k in range(len(found))
    ]
    assert HERO.FIRST >= HERO.PERIOD - HERO.SETTLE - 1e-9
    assert changes[-1] + HERO.SETTLE * HERO.FPS <= frames - 1
    for start, end in zip(changes, [*changes[1:], frames - 1]):
        rest = start + round(HERO.SETTLE * HERO.FPS)
        moving = {
            name
            for name, values, shown, tolerance in series
            for i in range(rest, end + 1)
            if apart(values, shown, tolerance, i, end)
        }
        assert not moving, f"still moving {HERO.SETTLE} s after frame {start}: {sorted(moving)}"
    for name, values, shown, tolerance in series:
        assert not apart(values, shown, tolerance, 0, changes[0]), (
            f"{name} moves before the first change"
        )
        assert not apart(values, shown, tolerance, 0, frames - 1), f"{name}: the loop jumps"


# ------------------------------------------------------------------------- structure


def test_the_english_readme_has_the_sections_of_the_layout():
    found = headings(ENGLISH)
    assert [title for level, title in found if level == 2] == list(SECTIONS)
    assert all(level == 2 for level, _ in found)
    introduction = preamble(ENGLISH).split("</picture>", 1)[1].lstrip()
    assert introduction.startswith(f"**{TAGLINE}.**")


def test_the_readmes_have_the_same_structure():
    """Same heading levels, tables, pictures, commands and links. Of the links inside a
    README, the number is compared. The link to the other language is not compared."""

    def shape(name: str) -> dict:
        page = text(name)
        tables = re.findall(r"(?:^\|.*\n)+", page, re.M)
        return {
            "headings": [level for level, _ in headings(name)],
            "tables": [table.count("\n") for table in tables],
            "pictures": re.findall(r'(?:src|srcset)="([^"]+)"', page),
            "sizes": re.findall(r'<img [^>]*?((?: width="\d+")?(?: height="\d+")?)>', page),
            "commands": shell_blocks(name),
            "section links": sum(target.startswith("#") for target in links(prose(name))),
            "links": sorted(
                target
                for target in links(prose(name))
                if not target.startswith("#") and target not in READMES
            ),
        }

    english = shape(ENGLISH)
    for name in READMES:
        found = shape(name)
        for key, value in english.items():
            assert found[key] == value, f"{name} and {ENGLISH} differ in their {key}"


@pytest.mark.parametrize("which", README.BLOCKS)
def test_a_generated_block_has_the_same_numbers_and_links_in_every_language(which):
    def content(name: str) -> tuple[list[str], list[str]]:
        found = block(name, which)
        return re.findall(r"\d+(?:\.\d+)?", found), links(found)

    for name in READMES:
        assert content(name) == content(ENGLISH), f"{name}: block {which}"


@pytest.mark.parametrize("name", READMES)
def test_the_header_of_a_readme_links_the_other_languages(name):
    header = preamble(name)
    others = [other for other in READMES if other != name]
    assert others, "one README per language"
    for other in others:
        assert f"]({other})" in header, f"{name}: no link to {other}"


@pytest.mark.parametrize("name", READMES)
def test_a_readme_holds_the_line_limit(name):
    assert len(text(name).splitlines()) <= MAX_LINES


@pytest.mark.parametrize("name", READMES)
def test_no_text_of_a_readme_is_set_small(name):
    """GitHub sets ``<sub>`` and ``<sup>`` at 12 px, below the smallest size of the pages."""
    assert not re.search(r"<(?:sub|sup|small)\b", prose(name)), name


@pytest.mark.parametrize("name", READMES)
def test_every_relative_link_and_picture_of_a_readme_resolves(name):
    missing = []
    for target in links(prose(name)):
        path = target.partition("#")[0]
        if path and not re.match(r"[a-z]+:", path) and not (REPO / path).exists():
            missing.append(target)
    assert not missing, f"{name} links files that do not exist: {missing}"


@pytest.mark.parametrize("name", READMES)
def test_every_link_to_the_documentation_names_a_page(name):
    """A link to the documentation site names a page of ``docs/``."""
    site = PAGES.SITE.rstrip("/")
    assert PROJECT["urls"]["Documentation"] == site
    missing = []
    for target in links(prose(name)):
        if not target.startswith(site):
            continue
        page = target[len(site) :].partition("#")[0].strip("/")
        sources = [REPO / "docs" / f"{page}.md", REPO / "docs" / page / "index.md"]
        if not any(source.is_file() for source in sources):
            missing.append(target)
    assert not missing, f"{name} links pages that docs/ does not have: {missing}"


# ------------------------------------------------------------------------- commands


@pytest.mark.parametrize("name", READMES)
def test_every_command_of_a_readme_is_valid(name, monkeypatch):
    """Each command line names an existing subcommand, module, script stage, config, extra or
    URL, and its options are options of its parser."""
    blocks = shell_blocks(name)
    assert blocks, name
    problems = []
    for found in blocks:
        state = {"folder": REPO, "written": set()}
        for words in found:
            problem = command_problem(words, state, monkeypatch)
            problems += [problem] if problem else []
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("name", READMES)
def test_every_option_and_subcommand_named_in_the_text_exists(name):
    """An option in a code span is an option of a subcommand, and a code span that starts with
    ``grasppanda`` names a subcommand."""
    known = subcommands()
    options = {option for parser in known.values() for option in parser._option_string_actions}
    spans = re.findall(r"`([^`\n]+)`", prose(name))
    named = {word for span in spans for word in span.split() if word.startswith("--")}
    assert named <= options, f"{name}: no such option: {sorted(named - options)}"
    for span in spans:
        if span.startswith("grasppanda "):
            assert span.split()[1] in known, f"{name}: `{span}`"


# ------------------------------------------------------------------------- text


def numerals(page: str, nouns: str, units: str = "") -> list[str]:
    """Phrases of a page that give a number of ``nouns``: digits or a number word, at most two
    words (or one of ``units``) and the noun."""
    words = "two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozens?|hundreds?"
    english = rf"\b(?:\d+|{words})\s+(?:[\w-]+\s+){{0,2}}(?:{nouns})\b"
    chinese = rf"(?:\d+|[{ZH_NUMERALS}]+)\s*(?:{units})\s*\S{{0,4}}?(?:{nouns})"
    return re.findall(f"{english}|{chinese}", page, re.I)


@pytest.mark.parametrize("name", READMES)
def test_no_number_of_methods_outside_the_status_line(name):
    page = prose(name).replace(block(name, "status"), "")
    page = re.sub(r"<[^>]+>|\]\([^)]*\)", " ", page)
    nouns = f"methods?|reproductions?|papers?|detectors?|models?|scripts?|{ZH_NOUNS}"
    found = numerals(page, nouns, ZH_UNITS)
    assert not found, f"{name} counts methods outside the status line: {found}"


def evaluator_parity_frames() -> int:
    """Frames that ``tests/integration/test_eval_parity.py`` compares with ``graspnetAPI``. A
    dump suite holds a whole scene, a label suite the frames it lists and the edge suite one
    frame per case of ``tools/make_eval_fixtures.edge_cases`` (10). Two dump frames with tied
    scores are not compared. The documentation states this number."""
    from grasppanda.evaluation.graspnet1b import GRASPNET1B_SV_V1

    from ..integration.test_eval_parity import RECORDINGS

    edge_cases, tied_frames = 10, 2
    frames = 0
    for (suite, _, _), arguments in RECORDINGS.items():
        if suite == "dump":
            frames += GRASPNET1B_SV_V1.frames_per_scene
        elif suite == "label":
            listed = arguments[arguments.index("--frames") + 1 :]
            frames += len(list(itertools.takewhile(lambda item: not item.startswith("--"), listed)))
        else:
            assert suite == "edge", suite
            frames += edge_cases
    return frames - tied_frames


@pytest.mark.parametrize("name", READMES)
def test_the_versions_of_the_text_are_those_of_the_project(name):
    """The Python and PyTorch versions of the requirements after the installation commands."""
    python = PROJECT["requires-python"].removeprefix(">=")
    (torch,) = [item for item in PROJECT["dependencies"] if item.startswith("torch>=")]
    torch = torch.removeprefix("torch>=")
    after = section(name, "Installation").split("```")[-1]
    requirements = after.split(README.BEGIN.format(name="status"))[0]
    assert re.findall(r"\d+\.\d+", requirements) == [python, torch], name


def test_the_tagline_and_the_license_are_those_of_the_project_files():
    assert PROJECT["description"] == TAGLINE
    (title,) = re.findall(r'^title: "(.+)"$', text("CITATION.cff"), re.M)
    assert title == f"GraspPanda: {TAGLINE}"
    for path in ("LICENSE", "NOTICE", "CITATION.cff", "CONTRIBUTING.md"):
        for name in READMES:
            assert f"]({path})" in text(name), (name, path)
    assert PROJECT["license"] == "Apache-2.0" and "[Apache License 2.0](LICENSE)" in text(ENGLISH)
