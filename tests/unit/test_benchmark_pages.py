"""Tests of ``docs/benchmarks/graspnet1b.md`` (``tools/make_benchmark_pages.py``).

Covered: the page is current, each result of a metafile and each result of a ``results.json``
on GraspNet-1Billion or GraspClutter6D is in All results with its comparison class, the
leaderboards of each table (one ranking per collision-filter setting, no rank across settings,
no rank for a row measured in a different setting) and the rule that chooses their rows, the
order of the rows on each split, the differences to the reported values of like-for-like rows,
the rules as the page states them, the data of the script, the links, the navigation and the
budget of the page.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import sys
from decimal import Decimal
from html.parser import HTMLParser

import pytest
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
FILTERS = ("off", "on")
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
                variant, reason = label.first(cls="lb-variant"), label.first(cls="lb-reason")
                setting = [
                    node for node in label.all(cls="lb-set") if "lb-reason" not in node.classes
                ]
                assert len(setting) <= 1
                rows.append(
                    {
                        "link": link,
                        "variant": variant.text() if variant else "",
                        "setting": setting[0].text() if setting else "",
                        "reason": reason.text() if reason else "",
                        "implementation": cells[1].text(),
                        "weights": cells[2].text(),
                        "filter": cells[3].text(),
                        "reported": cells[4].text(),
                        "measured": cells[5].text(),
                        "comparison": cells[6].text(),
                        "source": cells[7].one("a").attrs["href"],
                    }
                )
        found[table] = rows
    return found


def leaders() -> dict[tuple[str, str], list[dict]]:
    """``(table, collision-filter setting)`` → the rows of its static list, in page order, and
    the place of the header of the rows that are not ranked."""
    root = document()
    found = {}
    for table in BENCH.TABLES:
        panels = root.all("div", f"lb-static--{table}")
        assert len(panels) == len(FILTERS), table
        for collision in FILTERS:
            (panel,) = [node for node in panels if f"lb-filter--{collision}" in node.classes]
            rows = []
            for row in panel.all("div"):
                places = dict(re.findall(r"--o(\d):(\d+)", row.attrs["style"]))
                order = [int(places[str(split)]) for split in range(3)]
                if "lb-group" in row.classes:
                    rows.append({"group": True, "ranked": False, "order": order})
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
                        "tags": row.one("span", "lb-tags").text(),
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
            found[table, collision] = rows
    return found


def is_paired(row: dict[str, str]) -> bool:
    """Whether a row of All results has a reported value beside each measured value."""
    return (
        DASH not in row["reported"]
        and DASH not in row["measured"]
        and row["measured"] not in ("pending", "unavailable")
        and len(row["reported"].split(" / ")) == len(row["measured"].split(" / "))
    )


def tags_of(result: dict[str, str]) -> str:
    """The tags of the leaderboard row of a row of All results."""
    collision = result["filter"]
    if collision in (*FILTERS, BENCH.NOT_STATED):
        collision = f"collision filter {collision}"
    return " · ".join(
        [
            BENCH.IMPLEMENTATION_TAGS.get(result["implementation"], ""),
            BENCH.WEIGHT_TAGS.get(result["weights"], ""),
            collision,
        ]
    )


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
    result is the Reported cell of a row of its method and setting. A row with a reported
    value is like-for-like with released and retrained with retrained weights, or has no
    class (:func:`test_a_reported_value_has_one_class_on_the_page`)."""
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
                label = {"released": "like-for-like", "retrained": "retrained"}[weights]
                assert row["comparison"] in ((label, DASH) if is_paired(row) else (DASH,)), row
                not_compared = is_paired(row) and row["comparison"] == DASH
                assert row["reason"] == (BENCH.NOT_COMPARED if not_compared else ""), row
                checked += 1
    assert checked > 50
    # The reported rows of these two have the setting of the test command of the official
    # implementation, because their sources state none.
    for folder, expected in (("hggd", "on"), ("economicgrasp", "off")):
        link = f"../../methods/{folder}/"
        rows = [row for row in found["realsense"] if row["link"] == link and is_paired(row)]
        assert {row["filter"] for row in rows} == {expected}, folder
        assert {row["comparison"] for row in rows} == {"like-for-like", "retrained"}, folder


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
    reported value. An entry without measured values has a row with its status. A row with a
    reported value beside each measured value has the comparison class of its entry, and its
    reason unless it is like-for-like."""
    found = results()
    entries = official_entries()
    assert {method.id for method, _, _ in entries} >= {"pcr", "m2t2", "grare", "gsnet"}
    checked, classes = 0, set()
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
            shown = [
                row
                for row in rows
                if value_at(row["measured"], position) == measured
                and value_at(row["reported"], position) == reported
            ]
            assert shown, (method.id, entry["name"], result["setting"], result["metric"])
            if entry["comparison"] is not None:
                found_class = entry["comparison"]["class"]
                label = PAGES.COMPARISONS[found_class]
                assert any(
                    row["comparison"] == (label if is_paired(row) else DASH)
                    and bool(row["reason"]) == (is_paired(row) and found_class != "like_for_like")
                    for row in shown
                ), (method.id, entry["name"], result["setting"])
                classes.add(found_class)
            checked += 1
    assert checked > 50
    assert classes == set(PAGES.COMPARISONS)
    for rows in found.values():
        for row in rows:
            assert (row["comparison"] != DASH) <= is_paired(row), row
            if row["reason"] == BENCH.NOT_COMPARED:
                assert row["implementation"] == "GraspPanda" and row["comparison"] == DASH, row
            elif row["reason"]:
                assert row["comparison"] in ("retrained", "different setting"), row
                assert row["reason"].startswith(f"{row['comparison'].capitalize()}: "), row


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
        rank: dict[str, int] = {}
        for line in BENCH.leaderboard(table):
            rank.setdefault(line.name, len(rank))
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


def library_line(weights: str, measured: tuple = TRIPLE, **kw):
    return line(weights, measured, library=True, implementation=BENCH.LIBRARY, **kw)


def test_the_ranked_row_of_a_method_follows_the_rule():
    """Within one collision-filter setting: released weights before retrained ones, the
    official code before GraspPanda, a row with reported values before one without. A row of
    the other setting is never taken, so no rank compares two collision-filter settings."""
    released, retrained = line("released", TRIPLE), line("retrained", TRIPLE)
    own_released, own_retrained = library_line("released"), library_line("retrained")
    rows = [own_retrained, retrained, own_released, released]
    assert BENCH.choose_ranked(rows, "off") is released
    assert BENCH.choose_ranked(rows[:3], "off") is own_released
    assert BENCH.choose_ranked(rows[:2], "off") is retrained
    assert BENCH.choose_ranked(rows[:1], "off") is own_retrained
    unreported = library_line("released", reported=(DASH,) * 3)
    assert BENCH.choose_ranked([unreported, own_released], "off") is own_released
    assert BENCH.choose_ranked([unreported, own_retrained], "off") is unreported
    on = line("released", TRIPLE, collision_filter="on")
    assert BENCH.choose_ranked([on, own_retrained], "off") is own_retrained
    assert BENCH.choose_ranked([on, own_retrained], "on") is on
    assert BENCH.choose_ranked([on], "off") is None
    assert BENCH.choose_ranked(rows, "on") is None
    with pytest.raises(ValueError, match="collision filter"):
        BENCH.ranked("realsense", BENCH.NOT_STATED)


def test_a_row_outside_the_default_setting_has_no_rank():
    """Not rankable: another metric, a setting of its own, no value on each split, a collision
    filter that is neither off nor on, a run that is not measured, a reported value without
    an implementation, and a row that its reproduction classes as measured in a different
    setting. A retrained row is rankable."""
    assert BENCH.rankable(line("released", TRIPLE))
    assert BENCH.rankable(line("retrained", TRIPLE, comparison=BENCH.RETRAINED))
    assert BENCH.rankable(line("released", TRIPLE, comparison=BENCH.LIKE_FOR_LIKE))
    others = [
        line("released", TRIPLE, metric="HPM mAP"),
        line("released", TRIPLE, "test novel, 29 scenes"),
        line("released", PARTIAL),
        line("released", TRIPLE, collision_filter=BENCH.NOT_STATED),
        line("released", TRIPLE, collision_filter="model-free collision detection"),
        line("released", TRIPLE, status="pending"),
        line(DASH, TRIPLE, implementation=DASH),
        line("released", TRIPLE, comparison=BENCH.DIFFERENT, reason="Another protocol."),
    ]
    for other in others:
        assert not BENCH.rankable(other), other
        for collision in FILTERS:
            assert BENCH.choose_ranked([other, other], collision) is None


def test_the_row_of_a_method_that_is_not_ranked_follows_the_rule():
    """A measured row with AP on the three splits: the official code before GraspPanda,
    released before retrained weights, a reported value before none, no setting of the splits
    before one. Other metrics and incomplete rows are not chosen."""
    hpm = line("released", TRIPLE, metric="HPM mAP")
    different = line("released", TRIPLE, comparison=BENCH.DIFFERENT, reason="Another protocol.")
    retrained = line("retrained", TRIPLE, comparison=BENCH.DIFFERENT, reason="Another protocol.")
    restricted = line("released", TRIPLE, "test novel, 29 scenes", comparison=BENCH.DIFFERENT)
    unreported = line("released", TRIPLE, reported=(DASH,) * 3)
    own = library_line("released", collision_filter=BENCH.NOT_STATED)
    assert BENCH.choose_unranked([own, hpm, retrained, restricted, different]) is different
    assert BENCH.choose_unranked([own, hpm, retrained, restricted]) is restricted
    assert BENCH.choose_unranked([own, hpm, retrained]) is retrained
    assert BENCH.choose_unranked([own, hpm]) is own
    assert BENCH.choose_unranked([unreported, restricted]) is restricted
    assert BENCH.choose_unranked([hpm, line("released", PARTIAL)]) is None


def test_a_reported_value_has_one_class_on_the_page():
    """A library row with a reported value beside each measured value is like-for-like with
    released weights and retrained with retrained weights. Where the reproduction of the
    method with the official code is classed as a different setting in the table, and has no
    like-for-like entry there, the library rows of the method have no class: they show no
    reported value and no difference on a leaderboard, in either collision-filter setting,
    and All results says why. Such a row keeps its rank."""
    official = line("released", TRIPLE, comparison=BENCH.DIFFERENT, reason="Another protocol.")
    off = library_line("released", ("4.00",) * 3, comparison=BENCH.LIKE_FOR_LIKE)
    on = dataclasses.replace(off, reported=("2",) * 3, collision_filter="on")
    retrained = library_line("retrained", comparison=BENCH.RETRAINED)
    elsewhere = dataclasses.replace(off, table="kinect")
    unreported = library_line("released", reported=(DASH,) * 3)
    rows = [off, on, retrained, elsewhere, unreported]
    kept = BENCH._consistent(rows, [official])
    assert [found.comparison for found in kept] == ["", "", "", BENCH.LIKE_FOR_LIKE, ""]
    assert [found.reason for found in kept] == [*[BENCH.NOT_COMPARED] * 3, "", ""]
    assert not BENCH.compared(kept[0]) and BENCH.compared(kept[3])
    assert BENCH.rankable(kept[0]) and BENCH.paired(kept[0])
    like = line("released", TRIPLE, comparison=BENCH.LIKE_FOR_LIKE, reason="Released weights.")
    assert BENCH._consistent(rows, [official, like]) == rows
    assert BENCH._consistent(rows, [dataclasses.replace(official, name="other")]) == rows
    lines = BENCH.all_lines()
    classes: dict[tuple[str, str], set[str]] = {}
    for found in lines:
        if not found.library and found.comparison:
            classes.setdefault((found.table, found.name), set()).add(found.comparison)
    expected = {"released": BENCH.LIKE_FOR_LIKE, "retrained": BENCH.RETRAINED}
    blanked = set()
    for found in lines:
        official_classes = classes.get((found.table, found.name), set())
        different = BENCH.DIFFERENT in official_classes
        different = different and BENCH.LIKE_FOR_LIKE not in official_classes
        if found.library and BENCH.paired(found):
            assert found.comparison == ("" if different else expected[found.weights]), found
            assert found.reason == (BENCH.NOT_COMPARED if different else ""), found
            if different:
                blanked.add((found.name, found.collision_filter))
        elif found.library:
            assert not found.comparison and not found.reason, found
        assert (found.comparison == BENCH.LIKE_FOR_LIKE) <= (found.weights != "retrained"), found
        assert BENCH.compared(found) == (
            BENCH.paired(found) and found.comparison == BENCH.LIKE_FOR_LIKE
        )
    names = ("FineGrasp", "Scale-Balanced-Grasp")
    assert blanked == {(name, setting) for name in names for setting in ("off", "on")}


def test_a_leaderboard_has_one_row_per_method():
    """Each collision-filter setting of a table has its own list: the ranked rows of the
    setting, one per method, then under one header the rows that are not ranked, with the
    mark, no rank and the setting. A method with AP on each split (or metric) has a row in at
    least one list, and a method with a ranked row is not listed as not ranked. On each split
    each group is ordered by the value of the split, highest first, and the ranks count the
    first group. The row repeats the measured values of a row of All results of the method
    with the same implementation, weights and collision filter, and its reported values only
    if that row is like-for-like."""
    found, boards = results(), leaders()
    assert list(boards) == [(table, collision) for table in BENCH.TABLES for collision in FILTERS]
    for table in BENCH.TABLES:
        listed: set[str] = set()
        for collision in FILTERS:
            board = boards[table, collision]
            rows = [row for row in board if not row["group"]]
            names = [row["name"] for row in rows]
            expected = [*BENCH.ranked(table, collision), *BENCH.unranked(table)]
            assert names == [line.name for line in expected], (table, collision)
            assert len(set(names)) == len(names), (table, collision)
            listed |= set(names)
            ranked = [row for row in rows if row["ranked"]]
            assert rows[: len(ranked)] == ranked, (table, collision)
            assert len(ranked) == len(BENCH.ranked(table, collision))
            groups = [row for row in board if row["group"]]
            assert len(groups) == (len(ranked) < len(rows)), (table, collision)
            others = len(rows) - len(ranked)
            for split in range(3):
                ordered = sorted(board, key=lambda row, split=split: row["order"][split])
                assert [row["order"][split] for row in ordered] == list(range(1, len(board) + 1))
                kinds = [row["group"] for row in ordered]
                assert kinds == [False] * len(ranked) + [True] * len(groups) + [False] * others
                for group in (ordered[: len(ranked)], ordered[len(ranked) + len(groups) :]):
                    values = [float(row["m"][split]) for row in group]
                    assert values == sorted(values, reverse=True), (table, collision, split)
                assert [row["rank"][split] for row in ordered[: len(ranked)]] == [
                    str(rank) for rank in range(1, len(ranked) + 1)
                ]
            for row in rows:
                assert row["marked"] == (not row["ranked"]) == bool(row["why"]), row["name"]
                if not row["ranked"]:
                    assert row["rank"] == ["", "", ""], row["name"]
                matches = [
                    result
                    for result in found[table]
                    if result["link"] == row["href"]
                    and result["measured"] == " / ".join(row["m"])
                    and tags_of(result) == row["tags"]
                ]
                assert matches, (table, collision, row["name"], row["tags"])
                like = [result for result in matches if result["comparison"] == "like-for-like"]
                if any(row["r"]):
                    reported = " / ".join(value or DASH for value in row["r"])
                    assert any(result["reported"] == reported for result in like), row["name"]
                else:
                    assert not like, (table, row["name"])
                if row["why"] and not row["why"].startswith("Different setting: "):
                    assert any(
                        result["setting"] and row["why"].startswith(result["setting"])
                        for result in matches
                    ), row["name"]
        not_ranked = {line.name for line in BENCH.unranked(table)}
        in_a_ranking = {line.name for c in FILTERS for line in BENCH.ranked(table, c)}
        assert not not_ranked & in_a_ranking, table
        complete = {
            line.name
            for line in BENCH.lines()
            if line.table == table
            and line.triple
            and line.metric == "AP"
            and line.implementation in BENCH.IMPLEMENTATION_TAGS
        }
        assert listed == complete == not_ranked | in_a_ranking, table
        same = [
            [
                {key: value for key, value in row.items() if key != "order"}
                for row in boards[table, collision]
                if not row["ranked"]
            ]
            for collision in FILTERS
        ]
        assert same[0] == same[1], table  # the rows that are not ranked are in both lists


def test_a_rank_is_assigned_among_rows_with_the_same_collision_filter_setting():
    """No rank across settings: every ranked row of the list of a collision-filter setting is
    measured with that setting, and every row names its implementation, its weights and its
    collision filter. A method has retrained weights in a ranking only if it has no rankable
    row with released weights in that setting. Both settings have a ranking, a method
    measured in both has a row in both, and its values differ between them."""
    assert BENCH.FILTERS == FILTERS
    boards = leaders()
    for (table, collision), board in boards.items():
        for row in (row for row in board if not row["group"]):
            implementation, weights, setting = row["tags"].split(" · ")
            assert implementation in BENCH.IMPLEMENTATION_TAGS.values(), row
            assert weights in BENCH.WEIGHT_TAGS.values(), row
            if row["ranked"]:
                assert setting == f"collision filter {collision}", (table, row["name"])
                assert all(row["rank"]), row
        for line in BENCH.ranked(table, collision):
            assert line.collision_filter == collision and BENCH.rankable(line), line
            if line.weights != "released":
                same = [
                    other
                    for other in BENCH.all_lines()
                    if (other.table, other.name) == (table, line.name)
                    and other.collision_filter == collision
                    and BENCH.rankable(other)
                ]
                assert all(other.weights != "released" for other in same), line.name
        assert [row for row in board if row["ranked"]], (table, collision)
    off = {row["name"]: row for row in boards["realsense", "off"] if row["ranked"]}
    on = {row["name"]: row for row in boards["realsense", "on"] if row["ranked"]}
    both = set(off) & set(on)
    assert len(both) >= 4 and set(off) - set(on) and set(on) - set(off)
    assert all(off[name]["m"] != on[name]["m"] for name in both)
    assert BENCH.leaderboard("realsense") == [
        *BENCH.ranked("realsense", "off"),
        *BENCH.ranked("realsense", "on"),
        *BENCH.unranked("realsense"),
    ]


def test_a_row_measured_in_a_different_setting_is_not_ranked():
    """A row whose reproduction is classed as ``different_setting`` has no rank in any list.
    Where it is the row of its method, each list states the reason and shows no reported
    value."""
    different = [line for line in BENCH.all_lines() if line.comparison == BENCH.DIFFERENT]
    assert len(different) >= 5 and not any(BENCH.rankable(line) for line in different)
    assert all(line.reason.endswith(".") and not line.library for line in different)
    boards, stated = leaders(), 0
    for table in BENCH.TABLES:
        for collision in FILTERS:
            assert not set(BENCH.ranked(table, collision)) & set(different), (table, collision)
        for line in BENCH.unranked(table):
            if line.comparison != BENCH.DIFFERENT:
                continue
            for collision in FILTERS:
                (row,) = [
                    row
                    for row in boards[table, collision]
                    if not row["group"] and row["name"] == line.name
                ]
                assert not row["ranked"] and row["marked"], row
                assert "Different setting: " in row["why"], row
                assert row["r"] == [None] * 3 and row["d"] == [DASH] * 3, row
            stated += 1
    assert stated >= 2


def test_the_page_states_how_the_rows_are_chosen():
    """The rules are on the page in plain words, outside any fold: one ranking per
    collision-filter setting, which rows are ranked, released before retrained weights, what
    is not ranked, where a difference to the reported value is shown and the run-to-run
    variation. The spread is the larger one of the notes of the model zoo. The control of
    the collision filter has a button per setting, and the stylesheet hides the list of the
    other setting without the script."""
    root = document()
    section = root.one("section", "lb-rules")
    assert section.one("h2").text() == "How the rows are chosen"
    items = [" ".join(item.text().split()) for item in section.all("li")]
    assert len(items) == len(BENCH.RULES) == 6
    for item, rule in zip(items, BENCH.RULES, strict=True):
        title = re.match(r"\*\*(.+?)\*\*", rule).group(1)
        assert item.startswith(title), title
    text = " ".join(items)
    for words in (
        "A rank compares rows with the same collision-filter setting only.",
        "released weights with the official code, released weights with GraspPanda, retrained "
        "weights with the official code and retrained weights with GraspPanda",
        "Weights released by the authors therefore come before retrained weights.",
        "Each row names its implementation, its weights and its collision-filter setting",
        "classed as different setting",
        "Reported values and differences are shown for like-for-like rows only",
        f"differ by up to {BENCH.RUN_TO_RUN} AP",
        "is within run-to-run variation",
    ):
        assert words in text, words
    assert not any(node.all("section", "lb-rules") for node in root.all("details"))
    zoo = " ".join((REPO / "docs" / "model_zoo.md").read_text(encoding="utf-8").split())
    spreads = re.findall(r"differ by up to ([\d.]+) AP", zoo)
    assert len(spreads) == 2 and max(spreads, key=float) == BENCH.RUN_TO_RUN
    radios = [node for node in root.all("input") if node.attrs.get("name") == "lb-filter"]
    assert [node.attrs["value"] for node in radios] == list(FILTERS)
    assert ["checked" in node.attrs for node in radios] == [True, False]
    buttons = [label.text() for label in root.one("div", "lb-seg-filter").all("label")]
    assert buttons == [BENCH.FILTER_BUTTONS[collision] for collision in FILTERS]
    caption = root.one("p", "lb-caption")
    assert [node.text() for node in caption.all("span", "lb-cap-filter")] == [
        BENCH.FILTER_CAPTIONS[collision] for collision in FILTERS
    ]
    assert "like-for-like" in BENCH.VALUES["compare"]
    assert "Comparison" in [node.text() for node in root.all("dt")]
    style = (REPO / "docs/stylesheets/lb.css").read_text(encoding="utf-8")
    for collision, other in (FILTERS, FILTERS[::-1]):
        assert f"#lb-f-{collision}:checked) .lb-static.lb-filter--{other}" in style, collision


def test_the_differences_are_exact_and_fit_the_odometer():
    """A difference is measured minus reported, exact to 0.01, with its sign; a cell without
    a reported value has a dash. Every value has at most two integer places and two decimals,
    and a bar places the measured value and the reported tick on 0 to 80 AP. A row with
    retrained weights shows no reported value and no difference."""
    for (table, _), board in leaders().items():
        rows = [row for row in board if not row["group"]]
        assert len(rows) < 100, table
        for row in rows:
            if "retrained" in row["tags"]:
                assert row["r"] == [None] * 3, (table, row["name"])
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
    assert found["filterOrder"] == list(FILTERS) and found["filters"] == BENCH.FILTER_CAPTIONS
    assert "</" not in document().one("script", "lb-data").text()
    for (table, collision), board in boards.items():
        bench = found["benches"][table]
        assert bench["tab"] == " ".join(BENCH.TAB[table])
        assert bench["labels"] == list(BENCH.LABELS[table])
        assert list(bench["rows"]) == list(FILTERS)
        listed = bench["rows"][collision]
        rows = [row for row in board if not row["group"]]
        assert len({row["id"] for row in listed}) == len(listed)
        assert len(listed) == len(rows), table
        for script, shown in zip(listed, rows, strict=True):
            assert list(script) == list(BENCH.ROW_KEYS)
            assert script["name"] == shown["name"] and script["href"] == shown["href"]
            assert script["venue"] == shown["venue"] and script["ranked"] == shown["ranked"]
            assert script["tags"] == shown["tags"]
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
    """The figure of the README and the home page lists the rows of the RealSense
    leaderboards in order, with their measured values: a section per collision-filter
    setting with its own ranks, then the rows that are not ranked. Each row names its weights
    and its code, and a reported value is drawn for a like-for-like row only."""
    figure = tool("make_leaderboard_figure")
    rows = figure.rows()
    assert figure.filters() == FILTERS and list(figure.SECTIONS) == list(FILTERS)
    board = [
        *((line, c) for c in FILTERS for line in BENCH.ranked("realsense", c)),
        *((line, "") for line in BENCH.unranked("realsense")),
    ]
    assert [row.name for row in rows] == [line.name for line, _ in board]
    for row, (shown, collision) in zip(rows, board, strict=True):
        assert [f"{value:.2f}" for value in row.measured] == list(shown.measured)
        assert row.group == collision and row.setting == (not collision)
        assert row.note == f"{figure.WEIGHTS[shown.weights]} · {figure.CODE[shown.implementation]}"
        assert any(row.reported_text) == BENCH.compared(shown), row.name
    for collision in FILTERS:
        values = [row.measured[0] for row in rows if row.group == collision]
        assert values and values == sorted(values, reverse=True), collision
    assert "within each collision-filter setting" in figure.SUBTITLE
    assert "one per collision-filter setting" in figure.ALT and "like-for-like" in figure.ALT
    alt = figure.alt_text(rows)
    assert all(f"ollision filter {collision}" in alt for collision in FILTERS)
    assert all(row.note.replace(" · ", ", ") in alt for row in rows)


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
