"""Tests of ``docs/benchmarks/graspnet1b.md`` (``tools/make_benchmark_pages.py``).

Covered: the page is current, each result of a metafile and each result of a ``results.json``
on GraspNet-1Billion or GraspClutter6D is in All results, the leaderboard of each table and
the rule that chooses its rows, the order of the rows on each split, the differences to the
reported values, the data of the script, the links, the navigation and the budget of the page.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from decimal import Decimal
from html.parser import HTMLParser

import yaml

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


BENCH = tool("make_benchmark_pages")
PAGES = tool("make_reproduction_pages")
PAGE = "docs/benchmarks/graspnet1b.md"
DASH = PAGES.DASH
MINUS = "−"
SPLITS = ("seen", "similar", "novel")
METRICS = ("AP", "AP0.8", "AP0.4")
#: A value of a leaderboard cell: two integer places and two decimals at most (the odometer
#: of the script has no more places), and a difference with its sign.
VALUE = re.compile(r"\d{1,2}(?:\.\d{1,2})?")
DIFFERENCE = re.compile(rf"[+{MINUS}]\d{{1,2}}\.\d{{2}}|0\.00|{DASH}")


# ------------------------------------------------------------------------- HTML of the page


class Node:
    """An element of the page."""

    def __init__(self, tag: str, attrs: dict[str, str]) -> None:
        self.tag, self.attrs = tag, attrs
        self.children: list[Node | str] = []

    @property
    def classes(self) -> list[str]:
        return self.attrs.get("class", "").split()

    def text(self) -> str:
        return "".join(child if isinstance(child, str) else child.text() for child in self.children)

    def all(self, tag: str | None = None, cls: str | None = None) -> list[Node]:
        """Descendants with the tag and the class, in document order."""
        found = []
        for child in self.children:
            if isinstance(child, Node):
                if (tag is None or child.tag == tag) and (cls is None or cls in child.classes):
                    found.append(child)
                found += child.all(tag, cls)
        return found

    def one(self, tag: str | None = None, cls: str | None = None) -> Node:
        (found,) = self.all(tag, cls)
        return found

    def first(self, tag: str | None = None, cls: str | None = None) -> Node | None:
        found = self.all(tag, cls)
        return found[0] if found else None


class _Builder(HTMLParser):
    VOID = frozenset({"input", "br", "img", "hr", "meta", "link", "source", "wbr"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("", {})
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, {key: value or "" for key, value in attrs})
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        assert self.stack[-1].tag == tag, (tag, self.stack[-1].tag)
        self.stack.pop()

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def text() -> str:
    return (REPO / PAGE).read_text(encoding="utf-8")


def document() -> Node:
    builder = _Builder()
    builder.feed(re.sub(r"\A---\n.*?\n---\n", "", text(), flags=re.S))
    builder.close()
    assert builder.stack == [builder.root]
    return builder.root


def data() -> dict:
    """The JSON of the script."""
    script = document().one("script", "lb-data")
    return json.loads(script.text())


def results() -> dict[str, list[dict[str, str]]]:
    """Table of :data:`BENCH.TABLES` → the rows of its All results, each with the method link
    of its group."""
    root = document()
    found = {}
    for table in BENCH.TABLES:
        fold = root.one("details", f"lb-all-{table}")
        heads = [cell.text() for cell in fold.one("thead").all("th")]
        assert heads == BENCH.RESULT_HEADERS
        rows = []
        for body in fold.all("tbody"):
            head, *lines = body.all("tr")
            link = head.one("a").attrs["href"]
            for line in lines:
                cells = line.all("td")
                assert len(cells) == len(BENCH.RESULT_HEADERS)
                label = cells[0]
                variant, setting = label.first(cls="lb-variant"), label.first(cls="lb-set")
                rows.append(
                    {
                        "link": link,
                        "variant": variant.text() if variant else "",
                        "setting": setting.text() if setting else "",
                        "implementation": cells[1].text(),
                        "weights": cells[2].text(),
                        "filter": cells[3].text(),
                        "reported": cells[4].text(),
                        "measured": cells[5].text(),
                        "source": cells[6].one("a").attrs["href"],
                    }
                )
        found[table] = rows
    return found


def leaders() -> dict[str, list[dict]]:
    """Table of :data:`BENCH.TABLES` → the rows of its static list, in page order, and the
    place of the header of the rows that are not ranked."""
    root = document()
    found = {}
    for table in BENCH.TABLES:
        rows = []
        for row in root.one("div", f"lb-static--{table}").all("div"):
            places = dict(re.findall(r"--o(\d):(\d+)", row.attrs["style"]))
            order = [int(places[str(split)]) for split in range(3)]
            if "lb-group" in row.classes:
                rows.append({"group": True, "order": order})
                continue
            if "lb-row" not in row.classes:
                continue
            cells = row.all("span", "lb-cell")
            reported = [cell.first(cls="lb-rep") for cell in cells]
            why = row.first(cls="lb-why")
            rows.append(
                {
                    "group": False,
                    "order": order,
                    "name": row.one("span", "lb-name").one("a").text(),
                    "href": row.one("span", "lb-name").one("a").attrs["href"],
                    "venue": row.one("span", "lb-venue").text(),
                    "marked": row.first(cls="lb-mark") is not None,
                    "rank": [cell.text() for cell in row.all("span", "lb-rk")],
                    "m": [cell.one(cls="lb-v").text() for cell in cells],
                    "r": [node.text() if node else None for node in reported],
                    "d": [cell.one(cls="lb-d").text() for cell in cells],
                    "sign": [cell.classes for cell in cells],
                    "bar": [cell.one(cls="lb-bar").attrs["style"] for cell in cells],
                    "why": why.text() if why else "",
                    "ranked": "lb-row--other" not in row.classes,
                }
            )
        found[table] = rows
    return found


def value_at(cell: str, position: int | None) -> str | None:
    """The value of a Reported or Measured cell at the position of a split or metric, or the
    single value of a cell without positions."""
    if cell == DASH:
        return DASH
    values = cell.split(" / ")
    if position is None:
        return cell if len(values) == 1 else None
    return values[position] if len(values) == 3 else None


# ------------------------------------------------------------------------- All results


def test_the_page_is_current():
    assert not BENCH.stale(), "stale: run `python -m tools.make_benchmark_pages`."
    assert BENCH.main(["--check"]) == 0


def test_every_result_of_a_metafile_is_on_the_page():
    """A measured result has one row of its method with its weights and collision-filter
    setting, the record as its source and the reported result of the setting. A reported
    result is the Reported cell of a row of its method and setting."""
    found = results()
    checked = 0
    for meta in load_metafiles():
        link = f"../../methods/{meta.path.parent.name}/"
        for model in meta.models:
            (table,) = [
                key
                for key, (_, protocol, camera) in BENCH.TABLES.items()
                if (protocol, camera) == (model.protocol, model.camera)
            ]
            rows = [row for row in found[table] if row["link"] == link]
            for result in model.results:
                numbers = result.numbers()
                if model.protocol == "graspclutter6d-sv-v1":
                    values = [numbers[metric]["test"] for metric in METRICS]
                else:
                    values = [numbers["AP"][split] for split in SPLITS]
                shown = " / ".join(f"{value:.2f}" for value in values)
                setting = {False: "off", True: "on", None: "not stated"}[result.collision_filter]
                same = [row for row in rows if row["filter"] == setting]
                if result.provenance == "reported":
                    assert any(row["reported"] == shown for row in same), (
                        meta.method,
                        model.name,
                        shown,
                    )
                    checked += 1
                    continue
                weights = {"author-ckpt": "released", "reproduced": "retrained"}[result.provenance]
                matches = [
                    row for row in same if row["weights"] == weights and row["measured"] == shown
                ]
                assert len(matches) == 1, (meta.method, model.name, weights, setting, shown)
                (row,) = matches
                assert row["implementation"] == "GraspPanda"
                assert row["source"].endswith(f"/configs/{meta.path.parent.name}/{result.record}")
                checked += 1
    assert checked > 50


def official_entries() -> list[tuple[object, dict, str]]:
    """``(method, entry, table)`` of each entry of a family whose benchmarks include
    GraspNet-1Billion, on the test split of GraspNet-1Billion or of GraspClutter6D."""
    found = []
    for family, benchmarks in PAGES.BENCHMARKS.items():
        if "GraspNet-1Billion" not in benchmarks:
            continue
        for method in PAGES.methods(family):
            for entry in method.entries:
                benchmark = entry["benchmark"]
                camera = re.search(r"\b(RealSense|Kinect)\b", benchmark)
                if benchmark.startswith("GraspClutter6D test split"):
                    found.append((method, entry, "graspclutter6d"))
                elif benchmark.startswith("GraspNet-1Billion test split"):
                    assert camera, entry["name"]
                    found.append((method, entry, camera.group(1).lower()))
    return found


def test_every_result_of_a_reproduction_is_on_the_page():
    """Each measured value of an entry on the test split of GraspNet-1Billion (AP, or the
    metric of an entry without AP) or of GraspClutter6D (AP, AP0.8, AP0.4) is in a row of its
    method in the table of its camera, at the position of its split or metric, with its
    reported value. An entry without measured values has a row with its status."""
    found = results()
    entries = official_entries()
    assert {method.id for method, _, _ in entries} >= {"pcr", "m2t2", "grare", "gsnet"}
    checked = 0
    for method, entry, table in entries:
        link = f"../../reproductions/{method.family}/#{method.id}"
        rows = [row for row in found[table] if row["link"] == link]
        assert rows and all(row["implementation"] == "official" for row in rows), method.id
        assert all(row["source"].endswith(f"/{method.where}/results.json") for row in rows)
        if entry["status"] != "measured":
            assert any(row["measured"] == entry["status"] for row in rows), method.id
            continue
        metrics = [row["metric"] for row in entry["results"]]
        metric = "AP" if "AP" in metrics else metrics[0]
        for result in entry["results"]:
            if result["measured"] is None:
                continue
            if table == "graspclutter6d":
                position = METRICS.index(result["metric"])
            elif result["metric"] != metric:
                continue
            else:
                split = re.match(r"test (seen|similar|novel)\b", result["setting"])
                position = SPLITS.index(split.group(1)) if split else None
            reported, measured = PAGES.result_cells(entry, result)
            assert any(
                value_at(row["measured"], position) == measured
                and value_at(row["reported"], position) == reported
                for row in rows
            ), (method.id, entry["name"], result["setting"], result["metric"])
            checked += 1
    assert checked > 50


def test_a_row_with_a_setting_names_it():
    """A row of a result whose setting is not a test split (an aggregate) or that restricts a
    split names that setting, and a row with one value names its aggregate."""
    found = results()
    settings = [row["setting"].casefold() for rows in found.values() for row in rows]
    for expected in (
        "test novel, 29 scenes (scene 187 excluded)",
        "width 0.08 m",
        "mean of the three test splits",
    ):
        assert any(expected in setting for setting in settings), expected
    for rows in found.values():
        for row in rows:
            if len(row["measured"].split(" / ")) == 1 and row["measured"] not in (
                DASH,
                "pending",
                "unavailable",
            ):
                assert "mean" in row["setting"], row


def test_the_rows_follow_the_leaderboard_with_the_library_first():
    """Within a table, the methods of All results come in the order of the leaderboard, then
    the others by name; the library rows of a method come first."""
    lines = BENCH.lines()
    found = results()
    for table in BENCH.TABLES:
        rank = {line.name: index for index, line in enumerate(BENCH.leaderboard(table))}
        shown = [line for line in lines if line.table == table]
        order = [
            (rank.get(line.name, len(rank)), line.name.casefold(), not line.library)
            for line in shown
        ]
        assert order == sorted(order), table
        assert len(found[table]) == len(shown), table
        assert [row["link"] for row in found[table]] == [BENCH.url(line.link) for line in shown]


# ------------------------------------------------------------------------- leaderboard


def line(weights: str, measured: tuple, split_setting: str = "", metric: str = "AP", **kw):
    """A row of the page with the values that the rules of the leaderboard read."""
    fields = {
        "table": "realsense",
        "name": "m",
        "library": False,
        "method": "m",
        "link": "x.md#m",
        "venue": "v",
        "implementation": BENCH.OFFICIAL,
        "weights": weights,
        "collision_filter": "off",
        "setting": split_setting,
        "split_setting": split_setting,
        "metric": metric,
        "reported": ("1",) * 3,
        "measured": measured,
        "status": "measured",
        "source": ("", ""),
    }
    return BENCH.Line(**{**fields, **kw})


TRIPLE, PARTIAL = ("1.00", "2.00", "3.00"), (DASH, DASH, "3.00")


def test_the_official_row_of_a_method_follows_the_rule():
    """Rows with a reported value on each split first; among them released weights with AP on
    the three splits and no setting of the splits, then the first row with AP on the three
    splits. Other metrics, incomplete rows and library rows are not chosen."""
    hpm = line("released", TRIPLE, metric="HPM mAP")
    retrained = line("retrained", TRIPLE)
    restricted = line("released", TRIPLE, "test novel, 29 scenes")
    released = line("released", TRIPLE)
    assert BENCH.choose_official([hpm, retrained, restricted, released]) is released
    assert BENCH.choose_official([hpm, retrained, restricted]) is retrained
    assert BENCH.choose_official([restricted, retrained]) is restricted
    assert BENCH.choose_official([hpm, line("released", PARTIAL)]) is None
    unreported = line("released", TRIPLE, reported=(DASH,) * 3)
    assert BENCH.choose_official([unreported, retrained]) is retrained
    assert BENCH.choose_official([unreported]) is unreported
    library = line("retrained", TRIPLE, library=True, implementation=BENCH.LIBRARY)
    assert BENCH.choose_official([library]) is None


def test_the_library_row_of_a_method_follows_the_rule():
    """Retrained before released weights, a reported value before none, the collision filter
    off before on; rows without a value on each split are not chosen."""

    def library(weights: str, measured: tuple = TRIPLE, **kw):
        return line(weights, measured, library=True, implementation=BENCH.LIBRARY, **kw)

    released = library("released")
    on = library("retrained", collision_filter="on")
    off = library("retrained")
    unreported = library("retrained", reported=(DASH,) * 3)
    assert BENCH.choose_library([released, on, off]) is off
    assert BENCH.choose_library([released, on]) is on
    assert BENCH.choose_library([unreported, on]) is on
    assert BENCH.choose_library([released]) is released
    assert BENCH.choose_library([library("retrained", PARTIAL)]) is None


def test_a_leaderboard_has_one_row_per_method():
    """Each method of a table with a value on each split (or metric) has one row. The rows in
    the default setting come first, the rows with a setting of their own follow under one
    header, with the mark, no rank and the setting. On each split each group is ordered by
    the value of the split, highest first, and the ranks count the first group. The row
    repeats the measured and the reported values of a row of All results of the method."""
    found, boards = results(), leaders()
    for table in BENCH.TABLES:
        board = boards[table]
        rows = [row for row in board if not row["group"]]
        names = [row["name"] for row in rows]
        assert names == [line.name for line in BENCH.leaderboard(table)], table
        assert len(set(names)) == len(names), table
        complete = {line.name for line in BENCH.lines() if line.table == table and line.triple}
        assert set(names) == complete, table
        ranked = [row for row in rows if row["ranked"]]
        assert rows[: len(ranked)] == ranked, table
        groups = [row for row in board if row["group"]]
        assert len(groups) == (len(ranked) < len(rows)), table
        others = len(rows) - len(ranked)
        for split in range(3):
            ordered = sorted(board, key=lambda row, split=split: row["order"][split])
            assert [row["order"][split] for row in ordered] == list(range(1, len(board) + 1))
            kinds = [row["group"] for row in ordered]
            assert kinds == [False] * len(ranked) + [True] * len(groups) + [False] * others
            for group in (ordered[: len(ranked)], ordered[len(ranked) + len(groups) :]):
                values = [float(row["m"][split]) for row in group]
                assert values == sorted(values, reverse=True), (table, split)
            assert [row["rank"][split] for row in ordered[: len(ranked)]] == [
                str(rank) for rank in range(1, len(ranked) + 1)
            ]
        for row in rows:
            assert row["marked"] == (not row["ranked"]) == bool(row["why"]), row["name"]
            if not row["ranked"]:
                assert row["rank"] == ["", "", ""], row["name"]
            reported = " / ".join(value or DASH for value in row["r"]) if any(row["r"]) else DASH
            matches = [
                result
                for result in found[table]
                if result["link"] == row["href"]
                and result["measured"] == " / ".join(row["m"])
                and result["reported"] == reported
            ]
            assert matches, (table, row["name"])
            if row["why"]:
                assert any(result["setting"] == row["why"] for result in matches), row["name"]


def test_the_differences_are_exact_and_fit_the_odometer():
    """A difference is measured minus reported, exact to 0.01, with its sign; a cell without
    a reported value has a dash. Every value has at most two integer places and two decimals,
    and a bar places the measured value and the reported tick on 0 to 80 AP."""
    for table, board in leaders().items():
        rows = [row for row in board if not row["group"]]
        assert len(rows) < 100, table
        for row in rows:
            for split in range(3):
                measured, reported = row["m"][split], row["r"][split]
                shown, sign = row["d"][split], row["sign"][split]
                assert VALUE.fullmatch(measured), (table, row["name"], measured)
                assert DIFFERENCE.fullmatch(shown), (table, row["name"], shown)
                bar = dict(re.findall(r"--(\w+):([\d.]+)", row["bar"][split]))
                assert float(bar["m"]) == round(min(float(measured), 80) / 80, 5)
                if reported is None:
                    assert shown == DASH and "r" not in bar
                    continue
                assert VALUE.fullmatch(reported), (table, row["name"], reported)
                assert float(bar["r"]) == round(min(float(reported), 80) / 80, 5)
                exact = Decimal(measured) - Decimal(reported)
                assert Decimal(shown.replace(MINUS, "-")) == exact, (table, row["name"], split)
                assert ("lb-pos" in sign) == (exact > 0) and ("lb-neg" in sign) == (exact < 0)
                assert shown.startswith("+") == (exact > 0)
                assert shown.startswith(MINUS) == (exact < 0)


def test_the_script_has_the_rows_of_the_static_lists():
    """The JSON of the script holds the rows of each static list, in the same order and with
    the same values, and the texts of the captions."""
    found, boards = data(), leaders()
    assert found["order"] == list(BENCH.TABLES)
    assert (found["scale"], found["span"], found["dash"]) == (BENCH.SCALE, BENCH.SPAN, DASH)
    assert found["values"] == BENCH.VALUES
    assert "</" not in document().one("script", "lb-data").text()
    for table, board in boards.items():
        bench = found["benches"][table]
        assert bench["tab"] == " ".join(BENCH.TAB[table])
        assert bench["labels"] == list(BENCH.LABELS[table])
        rows = [row for row in board if not row["group"]]
        assert len({row["id"] for row in bench["rows"]}) == len(bench["rows"])
        assert len(bench["rows"]) == len(rows), table
        for script, shown in zip(bench["rows"], rows, strict=True):
            assert script["name"] == shown["name"] and script["href"] == shown["href"]
            assert script["venue"] == shown["venue"] and script["ranked"] == shown["ranked"]
            assert script["m"] == shown["m"]
            reported = [None if value == DASH else value for value in script["r"] or [DASH] * 3]
            assert reported == shown["r"], table
            assert (script["d"] or [DASH] * 3) == shown["d"], table
            assert re.sub(r"<[^>]+>", "", script["why"]) == shown["why"]


def test_every_link_of_the_page_resolves():
    """Links inside the raw HTML are URLs of the built site, relative to the page: each
    names a page of ``docs/`` and, with an anchor, a heading of that page. A link to the
    repository names a file of it."""
    checked = 0
    for link in document().all("a"):
        href = link.attrs["href"]
        if href.startswith("https://"):
            prefix = f"{PAGES.GITHUB}/blob/main/"
            assert href.startswith(prefix) and (REPO / href[len(prefix) :]).is_file(), href
            continue
        assert href.startswith("../../"), href
        path, _, anchor = href[len("../../") :].partition("#")
        assert path == "" or path.endswith("/"), href
        candidates = [REPO / "docs" / f"{path.rstrip('/')}.md", REPO / "docs" / path / "index.md"]
        target = next((file for file in candidates if file.is_file()), None)
        assert target is not None, href
        if anchor:
            assert f"{{#{anchor}}}" in target.read_text(encoding="utf-8"), href
        checked += 1
    assert checked > 50


def test_the_leaderboard_figure_draws_the_realsense_leaderboard():
    """The figure of the README and the home page lists the rows of the RealSense leaderboard
    in order, with their measured values."""
    figure = tool("make_leaderboard_figure")
    rows = figure.rows()
    board = BENCH.leaderboard("realsense")
    assert [row.name for row in rows] == [line.name for line in board]
    for row, shown in zip(rows, board, strict=True):
        assert [f"{value:.2f}" for value in row.measured] == list(shown.measured)
        assert row.setting == bool(shown.setting)


def test_the_page_is_the_first_page_of_the_benchmarks():
    """Its title is its label in the navigation, it has a kind in the page budgets, and it
    takes the width of the page. A tab per table. Its stylesheet and script are listed in
    mkdocs.yml, and the stylesheet sets text in the fonts of the site."""
    config = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
    nav = yaml.safe_load("nav:\n" + config.split("\nnav:\n", 1)[1])["nav"]
    (section,) = [item["Benchmarks"] for item in nav if "Benchmarks" in item]
    assert section[0] == {"Leaderboard": "benchmarks/graspnet1b.md"}
    page = text()
    assert page.startswith("---\ntitle: Leaderboard\nhide:\n  - navigation\n  - toc\n---\n")
    assert re.findall(r"^# (.+)$", page, re.M) == ["Leaderboard"]
    tabs = [tab.text() for tab in document().all("label", "lb-tab")]
    assert tabs == [" ".join(parts) for parts in BENCH.TAB.values()]
    assert list(BENCH.TAB) == list(BENCH.TABLES)
    assert tool("check_page_budgets").KINDS["benchmarks/graspnet1b.md"] == "benchmark"
    assert "  - stylesheets/lb.css\n" in config and "  - javascripts/lb.js\n" in config
    style = (REPO / "docs/stylesheets/lb.css").read_text(encoding="utf-8")
    assert (REPO / "docs/javascripts/lb.js").is_file()
    assert "@font-face" not in style
    families = re.findall(r"font-family:\s*([^;}]+)", style)
    assert families and all(
        family.strip() in ("var(--md-code-font-family)", "inherit") for family in families
    ), families
