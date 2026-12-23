"""Generate the leaderboard page of the documentation.

``docs/benchmarks/graspnet1b.md`` lists every result on GraspNet-1Billion (one table per
camera) and on GraspClutter6D:

* Library rows, from ``configs/*/metafile.yaml`` (:mod:`grasppanda.hub`): one row per model,
  weights and collision-filter setting, with the reported result of the same setting. A
  reported result without a measured row of its setting has a row of its own.
* Official rows, from the ``results.json`` of the families whose benchmarks include
  GraspNet-1Billion (``tools/make_reproduction_pages.py``): one row per entry and setting group
  (:func:`entry_lines`).

Each table has one leaderboard per collision-filter setting (:data:`FILTERS`,
:func:`ranked`): a rank is assigned among rows with the same setting only. A method has at
most one row per setting (:func:`choose_ranked`): released weights before retrained ones, the
official code before GraspPanda. Methods without a ranked row follow, unranked
(:func:`unranked`): rows whose setting differs from the default, and official rows whose
``comparison`` in ``results.json`` is ``different_setting``. Every row names its
implementation, its weights and its collision-filter setting (:func:`tags`).

The page shows one table at a time, chosen by three tabs, and one collision-filter setting,
chosen in a segmented control. It ranks the leaderboard by the split chosen in a second
control. A third control switches the values between measured AP and measured minus reported
AP, which is shown for like-for-like rows only (:func:`compared`). A list under the
leaderboard states these rules. A fold holds every row of the table, the methods in the order
of the leaderboard and the library rows first within a method.
``tools/make_leaderboard_figure.py`` draws the RealSense leaderboards for the README and the
home page.

The page is raw HTML with two renderings of each leaderboard:

* static lists, one per table and collision-filter setting, switched by the radio inputs of
  the controls through ``:has()`` in ``docs/stylesheets/lb.css``. They rank by the chosen split with CSS ``order``
  and show the differences in the second state. A reader without JavaScript gets these.
* a JSON copy of the same rows (``script.lb-data``), from which ``docs/javascripts/lb.js``
  builds one animated list keyed by method.

MkDocs does not rewrite links inside raw HTML, so the links of the page are the URLs of the
built site, relative to ``benchmarks/graspnet1b/`` (:func:`url`).

    python -m tools.make_benchmark_pages           # write the page
    python -m tools.make_benchmark_pages --check   # exit 1 if the page is stale

``tests/unit/test_benchmark_pages.py`` runs the check.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import html
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from grasppanda.hub import PROTOCOL_SPLITS, Metafile, ModelEntry, Result, load_metafiles  # noqa: E402

PAGE = REPO / "docs" / "benchmarks" / "graspnet1b.md"
#: One benchmark frame: the highest-ranked grasps of each detector and how many of them hold
#: (tools/showcase/compare_data.py).
SCENE = REPO / "tools" / "showcase" / "scene.json"
#: Table → ``(heading, protocol, camera of the metafiles)``, in page order.
TABLES: dict[str, tuple[str, str, str]] = {
    "realsense": ("RealSense", "graspnet1b-sv-v1", "realsense"),
    "kinect": ("Kinect", "graspnet1b-sv-v1", "kinect"),
    "graspclutter6d": ("GraspClutter6D", "graspclutter6d-sv-v1", "realsense-d435"),
}
#: Datasets that the ``benchmark`` of an entry names first.
DATASETS = ("GraspNet-1Billion", "GraspClutter6D")
#: Values of a row: the test splits of GraspNet-1Billion, the metrics of GraspClutter6D.
SPLITS = ("seen", "similar", "novel")
METRICS = ("AP", "AP0.8", "AP0.4")
#: Columns of All results.
RESULT_HEADERS = [
    "Method and setting",
    "Implementation",
    "Weights",
    "Collision filter",
    "Reported",
    "Measured",
    "Comparison",
    "Source",
]
#: Table → the headers of the values of its leaderboard.
LABELS = {
    "realsense": ("Seen", "Similar", "Novel"),
    "kinect": ("Seen", "Similar", "Novel"),
    "graspclutter6d": ("AP", "AP0.8", "AP0.4"),
}
#: Mark of a leaderboard row whose input or protocol differs from the default.
SETTING_MARK = "‡"
NOT_RANKED = "The setting of each row differs from the default. The row states it."
LIBRARY, OFFICIAL = "GraspPanda", "official"
NOT_STATED = "not stated"
#: Reason of a library row with reported values and without a comparison class.
NOT_COMPARED = (
    "Not compared: the reproduction of this method with the official code classes the "
    "reported values as a different setting."
)
WEIGHTS = {"author-ckpt": "released", "reproduced": "retrained"}
FILTER = {False: "off", True: "on", None: NOT_STATED}
#: Collision-filter settings with a ranking of their own, in page order. The first is the
#: setting of the page as it loads and of the pictures of the README and the home page.
FILTERS = ("off", "on")
#: Comparison classes of ``results.json`` (``tools/make_reproduction_pages.py``). A library
#: row with a reported value has the first with released weights, the second with retrained.
LIKE_FOR_LIKE, RETRAINED, DIFFERENT = "like_for_like", "retrained", "different_setting"
#: Implementation and weights of a row → their words on a leaderboard row.
IMPLEMENTATION_TAGS = {LIBRARY: "GraspPanda", OFFICIAL: "official code"}
WEIGHT_TAGS = {
    "released": "released weights",
    "retrained": "retrained weights",
    "none": "no weights",
}
#: ``evaluator`` of an entry → the Setting that names it. The evaluator of GraspPanda is the
#: default and is not named.
EVALUATORS = {
    None: "",
    "GraspPanda (equal to graspnetAPI)": "",
    "official": "evaluator of the official implementation",
}
#: ``gt_assisted`` of a library config → what the input of its rows is.
GT_ASSISTED = {
    "workspace": "crop the input to the workspace with the segmentation masks of the dataset",
    "none": "read the full image",
}
SPLIT = re.compile(r"test (seen|similar|novel)(?:, (.+))?")
SWITCH = re.compile(r"collision filter (on|off)(?: \([^()]*\))?")
CAMERA = re.compile(r"(RealSense|Kinect)(?: D435)?\b")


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


def pages() -> Any:
    """``tools/make_reproduction_pages.py``: method folders, Markdown and number helpers."""
    return tool("make_reproduction_pages")


# ------------------------------------------------------------------------- rows


@dataclass(frozen=True)
class Line:
    """One row of a table of the page.

    Attributes:
        table: Key of :data:`TABLES`.
        name: Method name, the sort key.
        library: Whether the row comes from a metafile.
        method: Text of the method cell: the method name, or for an official row the name of
            its entry without the camera, after the method name if it does not start with it.
        link: Target of the method link, relative to ``docs/``.
        venue: Venue of the paper.
        implementation: ``GraspPanda``, ``official`` or a dash for a reported value only.
        weights: ``released``, ``retrained``, ``none`` or a dash.
        collision_filter: ``off``, ``on``, ``not stated`` or the filter named by the setting.
        setting: Settings of the row that differ from the complete test split, or ``""``.
        split_setting: The part of ``setting`` that comes from the settings of the result rows.
        metric: Metric of the values (``AP`` for GraspNet-1Billion rows of the library).
        reported: Reported values, one per split or one for an aggregate; a dash where absent.
        measured: Measured values, as ``reported``.
        status: ``measured``, ``pending`` or ``unavailable``.
        source: ``(label, URL)`` of the record, metafile or ``results.json``.
        comparison: How the measured values relate to the reported ones: ``like_for_like``,
            ``retrained`` or ``different_setting``; ``""`` without a comparison. An official
            row has the class of its entry, a library row with a reported value
            ``like_for_like`` with released and ``retrained`` with retrained weights
            (:func:`_consistent` gives the exception).
        reason: The reason of the comparison of an official row, one sentence; for a library
            row without a class by :func:`_consistent`, :data:`NOT_COMPARED`.
    """

    table: str
    name: str
    library: bool
    method: str
    link: str
    venue: str
    implementation: str
    weights: str
    collision_filter: str
    setting: str
    split_setting: str
    metric: str
    reported: tuple[str, ...]
    measured: tuple[str, ...]
    status: str
    source: tuple[str, str]
    comparison: str = ""
    reason: str = ""

    @property
    def triple(self) -> bool:
        """Whether the row has a measured value for each of its three splits or metrics."""
        dash = pages().DASH
        return len(self.measured) == 3 and dash not in self.measured


def parts(value: str) -> list[str]:
    """The comma-separated parts of a text outside parentheses."""
    found, depth, start = [], 0, 0
    for index, char in enumerate(value):
        depth += (char == "(") - (char == ")")
        if char == "," and depth == 0:
            found.append(value[start:index])
            start = index + 1
    found.append(value[start:])
    return [part.strip() for part in found if part.strip()]


def joined(*texts: str) -> str:
    """Non-empty texts joined by semicolons."""
    return "; ".join(text for text in texts if text)


def number(value: float) -> str:
    return f"{value:.2f}"


# ------------------------------------------------------------------------- library rows


def _values(result: Result, protocol: str) -> tuple[str, ...]:
    """AP on the splits of GraspNet-1Billion, or AP, AP0.8 and AP0.4 of GraspClutter6D."""
    if protocol == "graspclutter6d-sv-v1":
        found = result.numbers()
        return tuple(number(found[metric]["test"]) for metric in METRICS)
    return tuple(number(result.ap[split]) for split in PROTOCOL_SPLITS[protocol])


def gt_assisted(result: Result) -> str | None:
    """``gt_assisted`` that the ``inputs`` of a measured result names, if any."""
    found = re.search(r"\(gt_assisted: (\w+)\)", result.inputs)
    return found.group(1) if found else None


def model_lines(meta: Metafile, model: ModelEntry, table: str) -> list[Line]:
    """Rows of one model: per collision-filter setting the released and the retrained
    result with the reported result of the setting, then each reported result without a
    measured result of its setting."""
    folder = meta.path.parent.name
    dash = pages().DASH
    github = f"{pages().GITHUB}/blob/main/configs/{folder}"
    reported: dict[bool | None, list[Result]] = {}
    for result in model.results:
        if result.provenance == "reported":
            reported.setdefault(result.collision_filter, []).append(result)
    for setting, found in reported.items():
        if setting is not None and len(found) > 1:
            raise SystemExit(
                f"{meta.path}: {model.name} has two reported results with the "
                f"collision filter {FILTER[setting]}"
            )

    def line(result: Result, paired: Result | None) -> Line:
        measured = result.provenance in WEIGHTS
        comparison = ""
        if measured and paired is not None:
            comparison = LIKE_FOR_LIKE if result.provenance == "author-ckpt" else RETRAINED
        return Line(
            table=table,
            name=meta.method,
            library=True,
            method=meta.method,
            link=f"methods/{folder}.md",
            venue=meta.venue,
            implementation=LIBRARY if measured else dash,
            weights=WEIGHTS[result.provenance] if measured else dash,
            collision_filter=FILTER[result.collision_filter],
            setting="",
            split_setting="",
            metric="AP",
            reported=_values(paired, model.protocol) if paired else (dash,) * 3,
            measured=_values(result, model.protocol) if measured else (dash,) * 3,
            status="measured",
            source=("record", f"{github}/{result.record}")
            if measured
            else ("metafile", f"{github}/metafile.yaml"),
            comparison=comparison,
        )

    found: list[Line] = []
    used: set[int] = set()
    for setting in (False, True):
        for provenance in WEIGHTS:
            for result in model.results:
                if result.provenance == provenance and result.collision_filter is setting:
                    paired = (reported.get(setting) or [None])[0]
                    if paired is not None:
                        used.add(id(paired))
                    found.append(line(result, paired))
    for result in model.results:
        if result.provenance == "reported" and id(result) not in used:
            found.append(line(result, result))
    return found


def library_lines() -> list[Line]:
    """Rows of the library methods in every table."""
    found = []
    for meta in load_metafiles():
        for model in meta.models:
            for table, (_, protocol, camera) in TABLES.items():
                if model.protocol == protocol and model.camera == camera:
                    found += model_lines(meta, model, table)
    return found


# ------------------------------------------------------------------------- official rows


@dataclass
class _Group:
    """Result rows of one setting of an entry.

    Attributes:
        qualifier: The setting of the rows without the split (GraspNet-1Billion) or the whole
            setting (GraspClutter6D); ``None`` for rows of a bare split.
        rows: Split or metric → result row. A group of one value has the key ``""``.
        settings: The settings of the rows, in row order.
        single: Whether the group is one row without a split (an aggregate).
        merged: The settings of the rows that complete the splits of the group.
    """

    qualifier: str | None
    rows: dict[str, dict[str, Any]]
    settings: list[str]
    single: bool = False
    merged: list[str] = field(default_factory=list)


def benchmark_of(entry: dict[str, Any]) -> tuple[str, str | None, list[str]]:
    """``(table, collision filter, other settings)`` of the ``benchmark`` of an entry, or
    ``("", None, [])`` for an entry on another benchmark.

    The first part of the benchmark names the dataset, a part that starts with the camera
    names the camera, and a part ``collision filter on|off`` the collision-filter setting of
    every row. The other parts are settings of the entry."""
    first, *rest = parts(entry["benchmark"])
    dataset = next((name for name in DATASETS if first.startswith(f"{name} ")), None)
    if dataset is None:
        return "", None, []
    cameras = [found.group(1) for part in rest if (found := CAMERA.match(part))]
    switches = [found.group(1) for part in rest if (found := SWITCH.fullmatch(part))]
    other = [part for part in rest if not CAMERA.match(part) and not part.startswith("collision")]
    if dataset == "GraspClutter6D":
        table = "graspclutter6d"
    elif cameras:
        table = cameras[0].lower()
    else:
        raise SystemExit(f"{entry['name']}: the benchmark names no camera")
    return table, (switches or [None])[0], other


def _groups(entry: dict[str, Any], table: str, metric: str) -> list[_Group]:
    """Setting groups of the result rows of ``metric`` (GraspNet-1Billion) or of the three
    metrics (GraspClutter6D), in the order of the rows.

    A GraspNet-1Billion row ``test <split>, <qualifier>`` joins the group of its qualifier. A
    row without a split forms a group of one value. A group of the splits without qualifier
    that lacks some splits takes the first group that holds exactly the missing splits."""
    groups: dict[str | None, _Group] = {}
    singles: list[_Group] = []
    for row in entry["results"]:
        if table == "graspclutter6d":
            if row["metric"] not in METRICS:
                continue
            key, qualifier = row["metric"], row["setting"]
        else:
            if row["metric"] != metric:
                continue
            split = SPLIT.fullmatch(row["setting"])
            if split is None:
                singles.append(_Group(row["setting"], {"": row}, [row["setting"]], True))
                continue
            key, qualifier = split.group(1), split.group(2)
        group = groups.setdefault(qualifier, _Group(qualifier, {}, []))
        if key in group.rows:
            raise SystemExit(f"{entry['name']}: two rows for {key!r} of {row['setting']!r}")
        group.rows[key] = row
        group.settings.append(row["setting"])
    base = groups.get(None)
    if base is not None and table != "graspclutter6d":
        missing = {split for split in SPLITS if split not in base.rows}
        for qualifier, group in list(groups.items()):
            if missing and qualifier is not None and set(group.rows) == missing:
                base.rows.update(group.rows)
                base.merged = list(dict.fromkeys(group.settings))
                del groups[qualifier]
                break
    return [*groups.values(), *singles]


def _filter_and_setting(group: _Group, switch: str | None, complete: bool) -> tuple[str, str]:
    """Collision filter and Setting of a group (see :func:`entry_lines`)."""
    if group.single:
        return switch or NOT_STATED, group.settings[0]
    found = parts(group.qualifier or "")
    switches = [match.group(1) for part in found if (match := SWITCH.fullmatch(part))]
    rest = [part for part in found if not SWITCH.fullmatch(part)]
    if switches:
        collision = switches[0]
    elif switch:
        collision = switch
    elif rest:
        collision, rest = ", ".join(rest), []
    else:
        collision = NOT_STATED
    if group.merged:
        return collision, joined(*group.merged)
    if not complete:
        texts = (", ".join(p for p in parts(s) if not SWITCH.fullmatch(p)) for s in group.settings)
        return collision, joined(*dict.fromkeys(texts))
    return collision, ", ".join(rest)


def entry_lines(method: Any, entry: dict[str, Any]) -> list[Line]:
    """Rows of one entry of a ``results.json``: one per setting group.

    The collision filter of a group is the ``collision filter on|off`` of its rows or of the
    benchmark. Without either, the qualifier of the rows names the filter (``NMS only``), and
    rows without qualifier have ``not stated``. The Setting holds the other parts of the
    benchmark, the settings of the rows that are not the split or the collision filter, the
    metric if it is not AP, and the evaluator if it is not the evaluator of GraspPanda. Every
    row has the ``comparison`` of the entry."""
    helpers = pages()
    table, switch, other = benchmark_of(entry)
    if not table:
        return []
    metrics = [row["metric"] for row in entry["results"]]
    metric = "AP" if "AP" in metrics or table == "graspclutter6d" else metrics[0]
    keys = METRICS if table == "graspclutter6d" else SPLITS
    if entry["evaluator"] not in EVALUATORS:
        raise SystemExit(f"{entry['name']}: add a text for {entry['evaluator']!r} to EVALUATORS")
    evaluator = EVALUATORS[entry["evaluator"]]
    name = ", ".join(part for part in parts(entry["name"]) if not CAMERA.fullmatch(part))
    comparison = entry.get("comparison") or {}
    base = helpers._base(method.name)
    if not re.match(re.escape(base) + r"(?![A-Za-z0-9])", name):
        name = f"{base} · {name}"
    found = []
    for group in _groups(entry, table, metric):
        order = [""] if group.single else list(keys)
        complete = group.single or all(key in group.rows for key in order)
        collision, split_setting = _filter_and_setting(group, switch, complete)
        reported, measured = [], []
        for key in order:
            row = group.rows.get(key)
            cells = helpers.result_cells(entry, row) if row else (helpers.DASH, helpers.DASH)
            reported.append(cells[0])
            measured.append(cells[1] if entry["status"] == "measured" else helpers.DASH)
        found.append(
            Line(
                table=table,
                name=base,
                library=False,
                method=name,
                link=f"reproductions/{method.family}.md#{method.id}",
                venue=method.data["paper"]["venue"],
                implementation=OFFICIAL,
                weights=entry["weights"],
                collision_filter=collision,
                setting=joined(
                    ", ".join(other),
                    split_setting,
                    "" if metric == "AP" else f"{metric} (%)",
                    evaluator,
                ),
                split_setting=split_setting,
                metric=metric,
                reported=tuple(reported),
                measured=tuple(measured),
                status=entry["status"],
                source=("results.json", f"{helpers.GITHUB}/blob/main/{method.where}/results.json"),
                comparison=comparison.get("class", ""),
                reason=comparison.get("reason", ""),
            )
        )
    return found


def families() -> list[str]:
    """Families whose benchmarks include GraspNet-1Billion."""
    return [
        family
        for family, benchmarks in pages().BENCHMARKS.items()
        if "GraspNet-1Billion" in benchmarks
    ]


def official_methods() -> list[Any]:
    """Method folders of :func:`families`."""
    return [method for family in families() for method in pages().methods(family)]


def official_lines() -> list[Line]:
    """Rows of every entry of :func:`official_methods` on GraspNet-1Billion or
    GraspClutter6D."""
    return [
        line
        for method in official_methods()
        for entry in method.entries
        for line in entry_lines(method, entry)
    ]


def _consistent(library: list[Line], official: list[Line]) -> list[Line]:
    """The library rows, without a comparison class for a method whose reproduction with the
    official code is classed as a different setting in the same table and has no
    like-for-like entry there: the reported values of a method are not like-for-like on one
    page and a different setting on another. Such a library row keeps its reported values in
    All results, with :data:`NOT_COMPARED` as its reason, and shows none on a leaderboard."""
    classes: dict[tuple[str, str], set[str]] = {}
    for line in official:
        if line.comparison:
            classes.setdefault((line.table, line.name), set()).add(line.comparison)
    different = {
        key for key, found in classes.items() if DIFFERENT in found and LIKE_FOR_LIKE not in found
    }
    return [
        dataclasses.replace(line, comparison="", reason=NOT_COMPARED)
        if line.comparison and (line.table, line.name) in different
        else line
        for line in library
    ]


def all_lines() -> tuple[Line, ...]:
    """Every row of every table, library rows first, unsorted."""
    if not _CACHE:
        official = official_lines()
        _CACHE.append((*_consistent(library_lines(), official), *official))
    return _CACHE[0]


_CACHE: list[tuple[Line, ...]] = []


# ------------------------------------------------------------------------- leaderboard


def paired(line: Line) -> bool:
    """Whether the row has a reported value beside each of its measured values."""
    dash = pages().DASH
    return (
        len(line.reported) == len(line.measured)
        and dash not in line.reported
        and dash not in line.measured
    )


def compared(line: Line) -> bool:
    """Whether the page sets the reported values of a row beside its measured ones and shows
    measured minus reported: only for a like-for-like row. A retrained row and a row measured
    in a different setting show their measured values alone; All results lists their reported
    values with the comparison class."""
    return paired(line) and line.comparison == LIKE_FOR_LIKE


def rankable(line: Line) -> bool:
    """Whether a row can have a rank: measured AP on each of the three splits (or the three
    metrics of GraspClutter6D) in the default setting, the collision filter ``off`` or ``on``,
    and no ``different_setting`` comparison in its ``results.json``."""
    return (
        line.implementation in IMPLEMENTATION_TAGS
        and line.status == "measured"
        and line.metric == "AP"
        and line.triple
        and not line.setting
        and line.collision_filter in FILTERS
        and line.comparison != DIFFERENT
    )


def choose_ranked(found: list[Line], collision: str) -> Line | None:
    """The row of a method in the ranking of one collision-filter setting, among its rows of
    one table; ``None`` for a method without a rankable row of the setting.

    Released weights come before retrained ones, and the official code before GraspPanda: the
    row is the first that exists of released weights with the official code, released weights
    with GraspPanda, retrained weights with the official code and retrained weights with
    GraspPanda. If several rows remain, a row with reported values comes first, then the
    first row of the file."""
    rows = [line for line in found if rankable(line) and line.collision_filter == collision]
    return min(
        rows,
        key=lambda line: (line.weights != "released", line.library, not paired(line)),
        default=None,
    )


def choose_unranked(found: list[Line]) -> Line | None:
    """The row of a method without a ranked row, among its rows of one table: a measured row
    with AP on the three splits, of the official code if one is. Rows with released weights
    come first, then rows with a reported value on each split, then rows without a setting of
    the splits. A method without such a row has none."""
    rows = [
        line
        for line in found
        if line.implementation in IMPLEMENTATION_TAGS and line.metric == "AP" and line.triple
    ]
    return min(
        rows,
        key=lambda line: (
            line.library,
            line.weights != "released",
            not paired(line),
            bool(line.split_setting),
        ),
        default=None,
    )


def _methods(table: str) -> dict[str, list[Line]]:
    """Method name → its rows of a table."""
    methods: dict[str, list[Line]] = {}
    for line in all_lines():
        if line.table == table:
            methods.setdefault(line.name, []).append(line)
    return methods


def _by_value(line: Line) -> tuple[float, str]:
    return -float(line.measured[0]), line.name.casefold()


def ranked(table: str, collision: str) -> list[Line]:
    """The ranking of a table for one collision-filter setting: the row of
    :func:`choose_ranked` of each method that has one, sorted by the first measured value (AP
    on test seen, or AP on GraspClutter6D), highest first. The rank of a row is its place in
    this list, so a rank is only assigned among rows with the same setting."""
    if collision not in FILTERS:
        raise ValueError(f"collision filter {collision!r}: expected one of {FILTERS}")
    found = [
        row
        for rows in _methods(table).values()
        if (row := choose_ranked(rows, collision)) is not None
    ]
    return sorted(found, key=_by_value)


def unranked(table: str) -> list[Line]:
    """The rows of a table that are not ranked: the row of :func:`choose_unranked` of each
    method without a ranked row in any collision-filter setting, sorted as :func:`ranked`."""
    found = []
    for rows in _methods(table).values():
        if any(choose_ranked(rows, collision) for collision in FILTERS):
            continue
        if (row := choose_unranked(rows)) is not None:
            found.append(row)
    return sorted(found, key=_by_value)


def leaderboard(table: str) -> list[Line]:
    """Every leaderboard row of a table: the ranking of each collision-filter setting in the
    order of :data:`FILTERS`, then the rows that are not ranked. A method with a row in two
    rankings is listed twice."""
    return [
        *(line for collision in FILTERS for line in ranked(table, collision)),
        *unranked(table),
    ]


def why(line: Line) -> str:
    """Why a row is not ranked, as plain text with code spans: its setting, or its collision
    filter if that is neither off nor on, and for a row measured in a different setting the
    reason of its ``results.json``."""
    found = []
    if line.setting:
        found.append(sentence(line.setting))
    elif line.collision_filter not in FILTERS:
        found.append(f"Collision filter {line.collision_filter}")
    if line.comparison == DIFFERENT and line.reason:
        found.append(f"Different setting: {line.reason}")
    return ". ".join(found)


def tags(line: Line) -> list[str]:
    """Implementation, weights and collision-filter setting of a leaderboard row, in words."""
    collision = line.collision_filter
    if collision in (*FILTERS, NOT_STATED):
        collision = f"collision filter {collision}"
    return [
        IMPLEMENTATION_TAGS[line.implementation],
        WEIGHT_TAGS[line.weights],
        collision,
    ]


def lines() -> list[Line]:
    """Every row of the page in page order: table by table, the methods in the order of the
    leaderboard and then by name, the library rows first within a method."""
    found = all_lines()
    order = {id(line): index for index, line in enumerate(found)}
    out: list[Line] = []
    for table in TABLES:
        rank: dict[str, int] = {}
        for line in leaderboard(table):
            rank.setdefault(line.name, len(rank))
        out += sorted(
            (line for line in found if line.table == table),
            key=lambda line: (
                rank.get(line.name, len(rank)),
                line.name.casefold(),
                not line.library,
                order[id(line)],
            ),
        )
    return out


# ------------------------------------------------------------------------- page texts

INTRO = (
    "Measured AP (%) of the library models and of the official implementations of published "
    "methods on GraspNet-1Billion and GraspClutter6D."
)
#: Minus sign of a difference (U+2212).
MINUS = "\u2212"
#: In the first state of the value switch every bar spans 0 to ``SCALE`` AP; in the second a
#: bar spans ``SPAN`` AP either side of the reported value.
SCALE, SPAN = 80, 10
#: Table → the label of its tab, in two parts: the dataset and the camera.
TAB = {
    "realsense": ("GraspNet-1Billion", "RealSense"),
    "kinect": ("GraspNet-1Billion", "Kinect"),
    "graspclutter6d": ("GraspClutter6D", "RealSense D435"),
}
#: Family of a table → the buttons of the ranking split.
SPLIT_BUTTONS = {
    "g1b": ("Test seen", "Test similar", "Test novel"),
    "gc6d": ("AP", "AP0.8", "AP0.4"),
}
#: Collision-filter setting → its button and its part of the caption.
FILTER_BUTTONS = {"off": "Filter off", "on": "Filter on"}
FILTER_CAPTIONS = {
    "off": "Collision filter off: the output of the model.",
    "on": "Collision filter on: the output after the collision filter.",
}
#: Largest difference in AP between three trainings of one config with one seed, as the
#: notes of the model zoo state it (``configs/economicgrasp/README.md``, Repeated training).
RUN_TO_RUN = "1.75"
#: How the rows of a leaderboard are chosen and ranked, in Markdown.
RULES = [
    "**One ranking per collision-filter setting.** A rank compares rows with the same "
    "collision-filter setting only. `Filter off` and `Filter on` each have their own ranking, "
    "and a method with a measured value in both settings has a row in both.",
    "**Ranked rows.** A ranked row is measured AP on every frame of the complete test split "
    "in the default setting (Columns and notes, Setting), with the collision filter `off` or "
    "`on`.",
    "**One row per method.** In each ranking a method has one row: the first that exists of "
    "released weights with the official code, released weights with GraspPanda, retrained "
    "weights with the official code and retrained weights with GraspPanda. Weights released "
    "by the authors therefore come before retrained weights. If several rows remain, the row "
    "with reported values comes first. Each row names its implementation, its weights and "
    "its collision-filter setting, and All results lists the other rows.",
    "**Not ranked.** A method without such a row is listed under Not ranked with the setting "
    "that differs. An official row whose reproduction is classed as `different setting` "
    "([Reproductions](reproductions/index.md#table-columns)) is not ranked either: its "
    "measured setting is not the one of the reported value.",
    "**Measured minus reported.** Reported values and differences are shown for "
    "like-for-like rows only: released weights measured in the setting of the reported "
    "value. A retrained row shows its measured values alone. All results lists every "
    "reported value with its comparison class.",
    f"**Run-to-run variation.** Three trainings of one config with one seed differ by up to "
    f"{RUN_TO_RUN} AP ([Model zoo](model_zoo.md)). A smaller difference between two rows is "
    "within run-to-run variation.",
]
#: Family of a table → the ranking part of the caption, per split.
RANKED = {
    "g1b": (
        "Ranked by measured AP on test seen.",
        "Ranked by measured AP on test similar.",
        "Ranked by measured AP on test novel.",
    ),
    "gc6d": ("Ranked by measured AP.", "Ranked by measured AP0.8.", "Ranked by measured AP0.4."),
}
#: Table → the scope part of the caption.
SCOPE = {
    "realsense": "GraspNet-1Billion, RealSense camera.",
    "kinect": "GraspNet-1Billion, Kinect camera.",
    "graspclutter6d": "GraspClutter6D test split, RealSense D435. The library models are trained "
    "on GraspNet-1Billion, RealSense.",
}
#: State of the value switch → the first part of the caption.
VALUES = {
    "measured": f"Measured AP (%). Bars span 0 to {SCALE} AP.",
    "compare": f"Measured minus reported AP (%) of like-for-like rows. Bars span ±{SPAN} AP "
    "around the reported value.",
}
#: Columns of All results → their definition, in Markdown.
DEFINITIONS = [
    (
        "Setting",
        "The input, weights, protocol, frames, metric or evaluator of the row where they differ "
        "from the default. The default is the captured input of the camera of the table, weights "
        "for that camera, every frame of the complete test split, AP and the evaluator of "
        "GraspPanda. A row with one value names its aggregate.",
    ),
    (
        "Implementation",
        "`GraspPanda` is a model of the library, evaluated with `grasppanda test`. `official` is "
        "the official implementation, run by the `run.sh` of its folder under `reproductions/`.",
    ),
    (
        "Weights",
        "`released` are the weights published with the method. `retrained` are weights trained "
        "with the config of the library or with the `train` stage of `run.sh`. `none` means the "
        "method has no weights or none are released.",
    ),
    (
        "Collision filter",
        "`off` is the output of the model. `on` is the output after the collision filter. "
        "`not stated` marks a value whose source does not state the setting. Any other value "
        "names the filter of the row.",
    ),
    (
        "Reported",
        "Value from the paper or from the README of the official implementation. A library row "
        "has the reported value of its collision-filter setting.",
    ),
    (
        "Measured",
        "Value measured with the implementation of the row. `pending` marks a run that has not "
        "finished. `unavailable` marks a value whose required file, weight or tool is not "
        "publicly released.",
    ),
    (
        "Comparison",
        "How the measured values relate to the reported ones. `like-for-like`: released weights "
        "measured in the setting of the reported values. `retrained`: weights trained with the "
        "config of the library or with the `train` stage of `run.sh`, measured in that setting. "
        "`different setting`: the reproduction records a difference of weights, variant, test "
        "data, protocol or inference settings, stated below the setting of the row; the two "
        "values do not measure the same thing. For an official row the class is the "
        "`comparison` of its `results.json` "
        "([Reproductions](reproductions/index.md#table-columns)). A library row has no class "
        "where the reproduction of its method with the official code is classed "
        "`different setting`.",
    ),
    (
        "Source",
        "`record` is the result record of the measured value. `metafile` is the metafile row of "
        "a reported value. `results.json` holds the results of a reproduction.",
    ),
]
#: Related pages, relative to ``docs/``.
RELATED = [
    ("Model zoo", "model_zoo.md"),
    ("Library methods", "methods/index.md"),
    ("Parallel-jaw grasp detection in clutter", "reproductions/parallel_jaw.md"),
    ("Running a reproduction", "reproductions/run.md"),
    ("Cross-dataset evaluation", "user_guides/cross_dataset.md"),
]


def names(found: list[str]) -> str:
    """``a, b and c``."""
    return found[0] if len(found) == 1 else ", ".join(found[:-1]) + " and " + found[-1]


def notes() -> list[str]:
    """Notes of the page, in Markdown with links relative to ``docs/``: the evaluators of the
    library rows and of the official rows, and the input of the library rows."""
    evaluators: dict[str, dict[str, None]] = {}
    inputs: dict[str, dict[str, None]] = {}
    for meta in load_metafiles():
        for model in meta.models:
            gc6d = model.protocol == TABLES["graspclutter6d"][1]
            dataset = "GraspClutter6D" if gc6d else "GraspNet-1Billion"
            for result in model.results:
                if result.provenance not in WEIGHTS:
                    continue
                evaluators.setdefault(dataset, {})[f"`{result.evaluator}`"] = None
                if (key := gt_assisted(result)) is not None:
                    inputs.setdefault(key, {})[meta.method] = None
    listed = [f"{dataset} with {names(list(found))}" for dataset, found in evaluators.items()]
    found = [
        "Library rows are evaluated with `grasppanda test` on every frame of the test split, "
        f"{names(listed)}. Each measured value has a result record.",
    ]
    for key, methods in inputs.items():
        if key not in GT_ASSISTED:
            raise SystemExit(f"gt_assisted: {key!r} has no text in GT_ASSISTED")
        found.append(
            f"The library rows of {names(list(methods))} {GT_ASSISTED[key]} (`gt_assisted: {key}`)."
        )
    found += [
        "Official rows are evaluated with the evaluator named in their `results.json`. It is "
        "the evaluator of GraspPanda unless the setting of the row names another.",
        "The section of each official row on "
        "[Parallel-jaw grasp detection in clutter](reproductions/parallel_jaw.md) gives its "
        "benchmark, its differences from the paper, and AP0.8 and AP0.4.",
    ]
    return found


# ------------------------------------------------------------------------- page data


def variant(line: Line) -> str:
    """The label of an official row without the method name (``GraRe on RNGNet`` → ``on
    RNGNet``), or ``""`` when the label is the method name."""
    if line.method == line.name:
        return ""
    rest = line.method[len(line.name) :] if line.method.startswith(line.name) else line.method
    return rest.strip(" ,·")


def url(link: str) -> str:
    """The URL of a page of ``docs/`` (``methods/gsnet.md#x``), relative to the built page
    ``benchmarks/graspnet1b/``."""
    path, _, anchor = link.partition("#")
    path = re.sub(r"(?:^|(?<=/))index\.md$", "", path)
    path = re.sub(r"\.md$", "/", path)
    return "../../" + path + (f"#{anchor}" if anchor else "")


def esc(text: str) -> str:
    """HTML of a plain text with ``code`` spans in backticks."""
    out = []
    for index, part in enumerate(re.split(r"`([^`]*)`", text)):
        out.append(f"<code>{html.escape(part)}</code>" if index % 2 else html.escape(part))
    return "".join(out)


def inline(text: str) -> str:
    """HTML of a Markdown line: ``code``, ``**bold**`` and links to pages of ``docs/``."""
    out, last = [], 0
    for found in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", text):
        out.append(esc(text[last : found.start()]))
        target = found.group(2)
        href = target if target.startswith("http") else url(target)
        out.append(f'<a href="{href}">{esc(found.group(1))}</a>')
        last = found.end()
    out.append(esc(text[last:]))
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", "".join(out))


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")


def difference(measured: str, reported: str) -> str:
    """Measured minus reported with two decimals and a typographic minus, ``0.00`` for no
    difference, or a dash if either value is absent. Computed exactly from the two texts."""
    dash = pages().DASH
    if dash in (measured, reported):
        return dash
    value = (Decimal(measured) - Decimal(reported)).quantize(Decimal("0.01"))
    if value == 0:
        return "0.00"
    return ("+" if value > 0 else MINUS) + f"{abs(value):.2f}"


def fraction(value: str) -> float:
    """Position of a value on a bar of the first state, 0 to 1."""
    return round(min(float(value), SCALE) / SCALE, 5)


def _row(line: Line, is_ranked: bool) -> dict[str, Any]:
    """A leaderboard row as the page shows it. The reported values and the differences are
    those of a like-for-like row (:func:`compared`)."""
    reported = list(line.reported) if compared(line) else None
    differences = None
    if reported:
        differences = [difference(m, r) for m, r in zip(line.measured, reported)]
    return {
        "id": slug(line.name),
        "name": line.name,
        "href": url(line.link),
        "venue": line.venue,
        "tags": " · ".join(tags(line)),
        "why": "" if is_ranked else esc(why(line)),
        "m": list(line.measured),
        "r": reported,
        "d": differences,
        "ranked": is_ranked,
        "rank": [None] * 3,
        "order": [0] * 3,
    }


@functools.cache
def boards() -> dict[str, dict[str, Any]]:
    """Table → its leaderboards and the groups of All results, as the page shows them.

    ``views`` maps a collision-filter setting to the rows of its leaderboard: the ranked rows
    of the setting, then the rows that are not ranked (the same in every setting). A row
    holds per split its measured value, reported value and difference, its rank and its
    place in the list: the ranked rows first, then the header of the rows that are not
    ranked, then those rows, each group by the measured value of the split, highest first."""
    found = lines()
    tables = {}
    for key in TABLES:
        views = {}
        for collision in FILTERS:
            rows = [_row(line, True) for line in ranked(key, collision)]
            rows += [_row(line, False) for line in unranked(key)]
            for split in range(3):

                def by_value(row: dict[str, Any], split: int = split) -> tuple[float, str]:
                    return -float(row["m"][split]), row["name"].casefold()

                first = sorted((row for row in rows if row["ranked"]), key=by_value)
                other = sorted((row for row in rows if not row["ranked"]), key=by_value)
                for place, row in enumerate(first):
                    row["rank"][split] = place + 1
                for place, row in enumerate([*first, None, *other]):  # None: the group header
                    if row is not None:
                        row["order"][split] = place + 1
            views[collision] = {
                "rows": rows,
                "group_at": sum(row["ranked"] for row in rows) + 1,
            }
        groups: list[dict[str, Any]] = []
        seen: dict[str, dict[str, Any]] = {}
        for line in (line for line in found if line.table == key):
            if line.link not in seen:
                seen[line.link] = {
                    "name": line.name,
                    "href": url(line.link),
                    "venue": line.venue,
                    "rows": [],
                }
                groups.append(seen[line.link])
            seen[line.link]["rows"].append(line)
        family = "gc6d" if key == "graspclutter6d" else "g1b"
        tables[key] = {
            "key": key,
            "family": family,
            "labels": list(LABELS[key]),
            "views": views,
            "groups": groups,
        }
    return tables


# ------------------------------------------------------------------------- page HTML


def bar(measured: str, reported: str | None) -> str:
    """Bar of a value: track, measured fill (gray, and ink on the ranking split), the
    difference to the reported value (below and above) and the reported tick."""
    style = f"--m:{fraction(measured)}"
    tick = ""
    if reported and reported != pages().DASH:
        style += f";--r:{fraction(reported)}"
        tick = '<i class="lb-tick"></i>'
    return (
        f'<span class="lb-bar" aria-hidden="true" style="{style}">'
        '<i class="lb-fill"></i><i class="lb-fill lb-fill--ink"></i>'
        '<i class="lb-gap lb-gap--neg"></i><i class="lb-gap lb-gap--pos"></i>'
        f"{tick}</span>"
    )


def static_cell(row: dict[str, Any], split: int) -> str:
    """A value of a static row: the reported value, the measured value and the difference
    (the second state shows the first and the third), and the bar."""
    dash = pages().DASH
    measured = row["m"][split]
    reported = row["r"][split] if row["r"] else None
    diff = row["d"][split] if row["d"] else dash
    sign = {"+": "lb-pos", MINUS: "lb-neg"}.get(diff[:1], "")
    shown = f'<span class="lb-rep">{reported}</span>' if reported and reported != dash else ""
    return (
        f'<span class="lb-cell {sign}" role="cell" data-i="{split}">'
        f'<span class="lb-line">{shown}<span class="lb-num"><span class="lb-v">{measured}</span>'
        f'<span class="lb-d">{diff}</span></span></span>{bar(measured, reported)}</span>'
    )


def static_row(row: dict[str, Any]) -> str:
    """A row of a static list. Its place on each split is a CSS ``order``."""
    order = ";".join(f"--o{split}:{row['order'][split]}" for split in range(3))
    rank = "".join(
        f'<span class="lb-rk" data-i="{split}">{row["rank"][split] or ""}</span>'
        for split in range(3)
    )
    mark = f'<span class="lb-mark" title="Not ranked">&nbsp;{SETTING_MARK}</span>'
    why = f'<span class="lb-why">{row["why"]}</span>' if row["why"] else ""
    other = "" if row["ranked"] else " lb-row--other"
    return (
        f'<div class="lb-row{other}" role="row" style="{order}">'
        f'<span class="lb-rank" role="cell">{rank}</span>'
        f'<span class="lb-method" role="rowheader"><span class="lb-name"><a href="{row["href"]}">'
        f"{html.escape(row['name'])}</a>{'' if row['ranked'] else mark}</span>"
        f'<span class="lb-venue">{html.escape(row["venue"])}</span>'
        f'<span class="lb-tags">{html.escape(row["tags"])}</span></span>'
        + "".join(static_cell(row, split) for split in range(3))
        + why
        + "</div>"
    )


def group_row(order: int) -> str:
    """The header of the rows that are not ranked, at the same place on every split."""
    return (
        f'<div class="lb-group" role="row" style="--o0:{order};--o1:{order};--o2:{order}">'
        f'<span role="cell"><b>Not ranked {SETTING_MARK}</b> {NOT_RANKED}</span></div>'
    )


def panel(table: dict[str, Any], collision: str) -> str:
    """The static list of a table for one collision-filter setting."""
    view = table["views"][collision]
    rows = view["rows"]
    body = [static_row(row) for row in rows if row["ranked"]]
    if any(not row["ranked"] for row in rows):
        body.append(group_row(view["group_at"]))
        body += [static_row(row) for row in rows if not row["ranked"]]
    return (
        f'<div class="lb-list lb-static lb-static--{table["key"]} lb-filter--{collision}" '
        'role="rowgroup">' + "".join(body) + "</div>"
    )


def controls() -> str:
    """Tabs, segmented controls (ranking split, collision filter, values), legend, caption
    and the header of the table."""
    tabs = "".join(
        f'<label class="lb-tab"><input type="radio" name="lb-bench" value="{key}" id="lb-b-{key}"'
        f"{' checked' if index == 0 else ''}><span><b>{dataset}</b> {camera}</span></label>"
        for index, (key, (dataset, camera)) in enumerate(TAB.items())
    )
    splits = "".join(
        f'<label><input type="radio" name="lb-split" value="{split}" id="lb-s{split}"'
        f"{' checked' if split == 0 else ''}><span>"
        f'<i class="lb-g1b">{SPLIT_BUTTONS["g1b"][split]}</i>'
        f'<i class="lb-gc6d">{SPLIT_BUTTONS["gc6d"][split]}</i></span></label>'
        for split in range(3)
    )
    filters = "".join(
        f'<label><input type="radio" name="lb-filter" value="{collision}" id="lb-f-{collision}"'
        f"{' checked' if index == 0 else ''}><span>{FILTER_BUTTONS[collision]}</span></label>"
        for index, collision in enumerate(FILTERS)
    )
    modes = (
        '<label><input type="radio" name="lb-mode" value="measured" id="lb-m-measured" checked>'
        "<span>Measured</span></label>"
        '<label><input type="radio" name="lb-mode" value="compare" id="lb-m-compare">'
        f"<span>Measured {MINUS} reported</span></label>"
    )
    caption = (
        '<p class="lb-caption" data-caption>'
        + "".join(
            f'<span class="lb-cap-values lb-cap--{mode}">{text}</span>'
            for mode, text in VALUES.items()
        )
        + " "
        + "".join(f'<span class="lb-cap-scope lb-cap--{key}">{SCOPE[key]}</span>' for key in TABLES)
        + " "
        + "".join(
            f'<span class="lb-cap-filter lb-cap--f-{collision}">{FILTER_CAPTIONS[collision]}</span>'
            for collision in FILTERS
        )
        + " "
        + "".join(
            f'<span class="lb-cap-rank lb-cap--{family}{split}">{RANKED[family][split]}</span>'
            for family in RANKED
            for split in range(3)
        )
        + "</p>"
    )
    legend = (
        '<p class="lb-legend" aria-hidden="true" data-legend>'
        '<span class="lb-leg lb-leg--measured">'
        '<span><i class="lb-key lb-key--fill"></i>Measured</span>'
        '<span><i class="lb-key lb-key--tick"></i>Reported</span></span>'
        '<span class="lb-leg lb-leg--compare">'
        '<span><i class="lb-key lb-key--pos"></i>Measured above reported</span>'
        '<span><i class="lb-key lb-key--neg"></i>Measured below reported</span>'
        '<span><i class="lb-key lb-key--tick"></i>Reported</span></span>'
        "</p>"
    )
    heads = "".join(
        f'<span class="lb-hcell" role="columnheader" data-i="{split}">'
        f'<i class="lb-g1b">{LABELS["realsense"][split]}</i>'
        f'<i class="lb-gc6d">{LABELS["graspclutter6d"][split]}</i></span>'
        for split in range(3)
    )
    return (
        '<div class="lb-tabs" role="radiogroup" aria-label="Benchmark">'
        f'{tabs}<i class="lb-tabline" aria-hidden="true"></i></div>'
        '<div class="lb-sticky">'
        '<div class="lb-bar-row">'
        '<div class="lb-seg lb-seg-split" role="radiogroup" aria-label="Ranking split">'
        f"{splits}</div>"
        '<div class="lb-seg lb-seg-filter" role="radiogroup" aria-label="Collision filter">'
        f"{filters}</div>"
        f'<div class="lb-seg lb-seg-mode" role="radiogroup" aria-label="Values">{modes}</div>'
        f"{legend}</div>"
        f"{caption}"
        '<div class="lb-head" role="row" aria-hidden="true">'
        '<span class="lb-hcell lb-hrank">#</span><span class="lb-hcell lb-hmethod">Method</span>'
        f'{heads}<span class="lb-hcell lb-hcell--focus"></span></div>'
        "</div>"
    )


def values_text(values: tuple[str, ...]) -> str:
    """``a / b / c``, or a dash if every value is absent."""
    dash = pages().DASH
    return dash if all(value == dash for value in values) else " / ".join(values)


def all_results(table: dict[str, Any]) -> str:
    """The fold of All results of a table: a group per method with a row per result."""
    name = html.escape(" ".join(TAB[table["key"]]))
    dash = pages().DASH
    right = ' class="lb-r"'
    head = "".join(
        f'<th scope="col"{right if header in ("Reported", "Measured") else ""}>{header}</th>'
        for header in RESULT_HEADERS
    )
    out = [
        f'<details class="lb-fold lb-all-{table["key"]}"><summary>All results, {name}'
        "<span>All implementations, weights and collision-filter settings</span></summary>",
        f'<div class="lb-scroll" tabindex="0" role="region" aria-label="All results, {name}">',
        f'<table class="lb-all"><thead><tr>{head}</tr></thead>',
    ]
    for group in table["groups"]:
        out.append(
            f'<tbody><tr class="lb-ahead"><th colspan="{len(RESULT_HEADERS)}" scope="rowgroup">'
            f'<a href="{group["href"]}">{html.escape(group["name"])}</a>'
            f"<span>{html.escape(group['venue'])}</span></th></tr>"
        )
        for line in group["rows"]:
            label = []
            if sub := variant(line):
                label.append(f'<span class="lb-variant">{esc(sentence(sub))}</span>')
            if line.setting:
                label.append(f'<span class="lb-set">{esc(sentence(line.setting))}</span>')
            comparison = dash
            if paired(line) and line.comparison:
                comparison = pages().COMPARISONS[line.comparison]
                if line.comparison != LIKE_FOR_LIKE and line.reason:
                    label.append(
                        f'<span class="lb-set lb-reason">{esc(sentence(comparison))}: '
                        f"{esc(line.reason)}</span>"
                    )
            elif paired(line) and line.reason:
                label.append(f'<span class="lb-set lb-reason">{esc(line.reason)}</span>')
            measured = (
                values_text(line.measured)
                if line.status == "measured"
                else f'<span class="lb-status">{line.status}</span>'
            )
            source, link = line.source
            out.append(
                f'<tr><td class="lb-indent">{"".join(label)}</td>'
                f"<td>{html.escape(line.implementation)}</td><td>{html.escape(line.weights)}</td>"
                f"<td>{html.escape(line.collision_filter)}</td>"
                f'<td class="lb-r lb-dim">{values_text(line.reported)}</td>'
                f'<td class="lb-r">{measured}</td>'
                f"<td>{html.escape(comparison)}</td>"
                f'<td><a href="{html.escape(link)}">{html.escape(source)}</a></td></tr>'
            )
        out.append("</tbody>")
    out.append("</table></div></details>")
    return "".join(out)


#: Keys of a leaderboard row in the JSON of the page.
ROW_KEYS = ("id", "name", "href", "venue", "tags", "why", "m", "r", "d", "ranked")


def data_json() -> str:
    """The rows of every table for ``docs/javascripts/lb.js``, safe inside a script element."""
    tables = boards()
    out: dict[str, Any] = {
        "scale": SCALE,
        "span": SPAN,
        "dash": pages().DASH,
        "order": list(TABLES),
        "filterOrder": list(FILTERS),
        "benches": {},
    }
    for key, table in tables.items():
        family = table["family"]
        out["benches"][key] = {
            "tab": " ".join(TAB[key]),
            "family": family,
            "labels": table["labels"],
            "buttons": list(SPLIT_BUTTONS[family]),
            "scope": SCOPE[key],
            "ranked": list(RANKED[family]),
            "rows": {
                collision: [
                    {name: row[name] for name in ROW_KEYS}
                    for row in table["views"][collision]["rows"]
                ]
                for collision in FILTERS
            },
        }
    out["filters"] = FILTER_CAPTIONS
    out["values"] = VALUES
    out["notRanked"] = NOT_RANKED
    text = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    return text.replace("</", "<\\/")


def scene() -> str:
    """The section with one frame of GraspNet-1Billion and the grasps of each detector of
    :data:`SCENE`, in the order of the leaderboard."""
    found = json.loads(SCENE.read_text(encoding="utf-8"))
    names = [line.name for line in ranked("realsense", FILTERS[0]) if line.name in found["methods"]]
    missing = set(found["methods"]) - set(names)
    if missing:
        raise SystemExit(f"{SCENE.relative_to(REPO)}: not on the leaderboard: {sorted(missing)}")
    switch = tool("scene_switch")
    choices = []
    for name in names:
        hold, grasps = found["methods"][name]["hold"], found["methods"][name]["grasps"]
        choices.append(
            switch.Choice(
                key=re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"),
                name=name,
                alt=(
                    "Path-traced scene of eleven objects on a table with the highest-ranked "
                    f"grasps of {name} drawn as grippers, blue if the grasp passes both tests and "
                    "orange if it does not."
                ),
                value=f"{hold} of {grasps}",
                share=hold / grasps,
            )
        )
    line = (
        f"The 50 ranked grasps of each detector on one RealSense frame of scene {found['scene']} of "
        'GraspNet-1Billion, collision filter off. <span class="gp-scene__hold">Blue</span> grasps '
        "are free of collisions and have force closure at a friction coefficient of "
        f'{found["friction"]}. <span class="gp-scene__fail">Orange</span> grasps fail at least one '
        f"of the two tests. {', '.join(found['retrained'])} uses retrained weights, the other "
        "detectors released weights."
    )
    block = switch.markup("../../assets/home/scene-", (1500, 900), choices, [line], "Detector")
    return (
        '<section class="lb-scene" aria-labelledby="lb-scene"><h2 id="lb-scene">Detections on one '
        f"scene</h2>{''.join(part.strip() for part in block)}</section>"
    )


def page() -> str:
    """``docs/benchmarks/graspnet1b.md``."""
    tables = boards()
    sources = [f"reproductions/{family}/*/results.json" for family in families()]
    definitions = "".join(f"<dt>{term}</dt><dd>{inline(text)}</dd>" for term, text in DEFINITIONS)
    listed = "".join(f"<li>{inline(note)}</li>" for note in notes())
    table = (
        '<div class="lb-table" role="table" aria-label="Leaderboard">'
        '<div class="lb-sr" role="row"><span role="columnheader">Rank</span>'
        '<span role="columnheader">Method</span>'
        + "".join(f'<span role="columnheader">{label}</span>' for label in LABELS["realsense"])
        + "</div>"
        + "".join(panel(tables[key], collision) for key in TABLES for collision in FILTERS)
        + "</div>"
    )
    rules = "".join(f"<li>{inline(rule)}</li>" for rule in RULES)
    return "\n".join(
        [
            "---",
            "title: Leaderboard",  # MkDocs takes no title from a heading below a comment
            "hide:",
            "  - navigation",
            "  - toc",
            "---",
            "",
            "<!-- Generated by tools/make_benchmark_pages.py from configs/*/metafile.yaml and",
            f"     {' and '.join(sources)}.",
            "     Do not edit by hand. -->",
            "",
            "# Leaderboard",
            "",
            f'<p class="lb-lede">{esc(INTRO)}</p>',
            "",
            '<div class="lb" data-lb>'
            + controls()
            + table
            + '<p class="lb-sr" aria-live="polite" data-live></p>'
            + f'<script type="application/json" class="lb-data">{data_json()}</script>'
            + "</div>",
            "",
            '<div class="lb-after">'
            + scene()
            + '<section class="lb-rules" aria-label="How the rows are chosen">'
            f"<h2>How the rows are chosen</h2><ul>{rules}</ul></section>"
            + "".join(all_results(tables[key]) for key in TABLES)
            + '<details class="lb-fold"><summary>Columns and notes<span>'
            "Definitions of the columns of All results, and the evaluators and inputs of the rows"
            "</span></summary>"
            f'<div class="lb-refbody"><dl>{definitions}</dl><ul>{listed}</ul></div></details>'
            '<nav class="lb-related" aria-label="Related pages"><h2>Related pages</h2><ul>'
            + "".join(f'<li><a href="{url(link)}">{label}</a></li>' for label, link in RELATED)
            + "</ul></nav></div>",
            "",
        ]
    )


def stale() -> bool:
    return not PAGE.is_file() or PAGE.read_text(encoding="utf-8") != page()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit with status 1 if the page is stale, without writing",
    )
    args = parser.parse_args(argv)
    relative = PAGE.relative_to(REPO)
    if args.check:
        if stale():
            print(f"stale: {relative} (run python -m tools.make_benchmark_pages)")
            return 1
        return 0
    content = page()
    changed = not PAGE.is_file() or PAGE.read_text(encoding="utf-8") != content
    if changed:
        PAGE.parent.mkdir(parents=True, exist_ok=True)
        PAGE.write_text(content, encoding="utf-8")
    print(f"{'wrote' if changed else 'unchanged'} {relative}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
