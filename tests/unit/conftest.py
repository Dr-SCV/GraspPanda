"""Shared fixtures: a tiny set of registered components and a config writer."""

from __future__ import annotations

import contextlib
import os
import shlex
import signal
import subprocess
import textwrap
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import pytest
from torch import nn
from torch.utils.data import DataLoader, Dataset

from grasppanda.engine.builders import worker_socket_problem
from grasppanda.models import Backbone, BaseGraspDetector, HeadBundle
from grasppanda.registry import BACKBONES, DETECTORS, HEADS, INJECTED, Cfg

REPO = Path(__file__).resolve().parents[2]

#: Seconds a test waits for one batch from loader workers before it fails.
LOADER_TIMEOUT = 120.0

#: Seconds a test waits for a program it starts before it fails. The limit ends a program
#: that hangs; it is not a bound on speed. When it was chosen, the slowest program of the
#: suite, a two-process ``torchrun``, took 9 s alone and 25 s on four CPUs shared with
#: eight busy processes: a slow machine stays far below 15 minutes.
PROGRAM_TIMEOUT = 900.0


def _processes_below(root: int) -> list[int]:
    """Ids of the processes started by ``root`` and by their children, read from ``/proc``."""
    parents: dict[int, int] = {}
    for entry in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            # "pid (name) state parent ...": the name may contain spaces and parentheses
            parents[int(entry.parent.name)] = int(entry.read_text().rsplit(")", 1)[1].split()[1])
    found: list[int] = []
    level = [root]
    while level:
        level = [pid for pid, parent in parents.items() if parent in level]
        found += level
    return found


def _stop(pid: int, how: signal.Signals, wait: float) -> None:
    """Send a signal to a process and wait until the process has ended, at most ``wait`` s."""
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, how)
    end = time.monotonic() + wait
    while time.monotonic() < end:
        try:  # "Z": ended, an entry of the process table that its parent has not collected
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return
        except OSError:
            return
        time.sleep(0.05)


def run_program(
    command: Sequence[str], *, timeout: float = PROGRAM_TIMEOUT, **options: Any
) -> subprocess.CompletedProcess:
    """Run a program that starts processes of its own and capture its output as text.

    When the time is up, ``subprocess.run`` kills the program, leaves the processes the
    program started and drops what they printed. This function stops the program and
    every process below it, and fails the test with their output. It stops them with
    ``SIGABRT``: a Python process started with ``PYTHONFAULTHANDLER=1`` in its
    environment then prints the stack of each of its threads, which says where it hung.
    It stops one process after the other: processes that print at once mix their lines.
    """
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **options
    )
    with contextlib.suppress(subprocess.TimeoutExpired):
        stdout, stderr = process.communicate(timeout=timeout)
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    family = [process.pid, *_processes_below(process.pid)]
    for pid in family:
        _stop(pid, signal.SIGABRT, wait=10.0)
    for pid in family:  # what did not end on SIGABRT
        _stop(pid, signal.SIGKILL, wait=0.0)
    try:
        stdout, stderr = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:  # a process outside the list holds the output open
        stdout = stderr = "(no output: a process of the program is still running)"
    pytest.fail(
        f"`{shlex.join(map(str, command))}` did not end within {timeout:.0f} s.\n"
        f"--- end of its standard output\n{stdout[-4000:]}\n"
        f"--- end of its standard error\n{stderr[-12000:]}",
        pytrace=False,
    )


def worker_loader(dataset: Dataset, context: str, **options: Any) -> DataLoader:
    """A loader with two worker processes started by ``context``, for a test.

    A batch that a worker fails to hand over is lost without an error in the main
    process; the timeout turns that into a failed test instead of a suite that waits
    forever. Where workers cannot hand over anything (a ``TMPDIR`` too deep for their
    sockets), the test fails at once with the reason. Tests about what workers deliver
    start them with ``spawn``; only tests about fork itself use ``fork``.
    """
    problem = worker_socket_problem()
    if problem is not None:
        pytest.fail(problem)
    return DataLoader(
        dataset, num_workers=2, multiprocessing_context=context, timeout=LOADER_TIMEOUT, **options
    )


@BACKBONES.register()
class TBackbone(Backbone):
    output = "dense"

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 32,
        norm: Literal["bn", "ln"] = "bn",
        dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.layer = nn.Linear(in_channels, out_channels)


@HEADS.register()
class THead(HeadBundle):
    in_axes = ("seed", "channel")

    def __init__(
        self, num_angle: int, in_channels: int = INJECTED, loss_weight: float = 1.0
    ) -> None:
        super().__init__()
        self.num_angle, self.in_channels = num_angle, in_channels


@DETECTORS.register()
class TDetector(BaseGraspDetector):
    def __init__(self, backbone: Cfg[Backbone], head: Cfg[HeadBundle], seeds: int = 8) -> None:
        super().__init__()
        self.backbone = BACKBONES.build(backbone)
        self.head = HEADS.build(head, in_channels=self.backbone.out_channels)

    @classmethod
    def check_config(cls, node: dict[str, Any]) -> Iterator[str]:
        if node.get("seeds", 8) > 4096:
            yield "seeds must be at most 4096."


MODEL = {
    "type": "TDetector",
    "backbone": {"type": "TBackbone", "out_channels": 16},
    "head": {"type": "THead", "num_angle": 12},
}


@pytest.fixture
def write(tmp_path: Path):
    """Write dedented YAML files below a temporary directory and return their paths."""

    def _write(name: str, text: str) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    return _write
