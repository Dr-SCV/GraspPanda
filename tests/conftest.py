"""The order of the tests when they run in several processes."""

from __future__ import annotations

import pytest


def _minutes(item: pytest.Item) -> float:
    """Minutes that the marker ``slow(minutes=...)`` of a test states, 0 without them."""
    marker = item.get_closest_marker("slow")
    return float(marker.kwargs.get("minutes", 0)) if marker else 0.0


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Spread the tests that run for minutes over the list, the longest first.

    This applies in a worker process of pytest-xdist. pytest-xdist gives each process a
    run of consecutive tests, and a process that has none left takes tests from the end of
    another's run (``--dist worksteal``). As collected, most of the long tests are in two
    files: one process gets them all, and the longest one starts late, in a process that
    then runs alone. The tests marked ``slow(minutes=...)`` are therefore placed at even
    distances, from the longest at the front to the shortest. The other tests keep their
    order, which keeps the tests of a file in one process and their fixtures built once.
    """
    if not hasattr(config, "workerinput"):  # set by pytest-xdist in its worker processes
        return
    long = sorted((item for item in items if _minutes(item) > 0), key=_minutes, reverse=True)
    if long:
        distance = len(items) / len(long)
        order = [item for item in items if _minutes(item) == 0]
        for place, item in enumerate(long):
            order.insert(int(place * distance), item)
        items[:] = order
