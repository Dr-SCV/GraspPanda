"""Exercise the env stages with stub commands and a temporary conda folder."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPRO = Path(__file__).resolve().parents[2] / "reproductions"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

# No real installer, Python, or child script can run after PATH is cleared.
STUBS = r"""
set -euo pipefail
source ./common.sh
WORK=$PWD/method
HERE=$PWD/method
C=$PWD/code
CU=$PWD/cuda
REPRO_ENV_PREFIX=t-
SBG=$PWD/sbg
unset REPRO_CONDA_ENVS
CONDA_ENVS_DIRS="$PWD/custom envs"
PATH=
grep() { command -p grep "$@"; }
touch() { : > "$1"; }
conda() {
  case "$1" in
    info) echo "$PWD" ;;
    env)
      [ "$FAIL" != list ] || return 1
      for env in "$CONDA_ENVS_DIRS"/*; do
        [ ! -d "$env" ] || echo "${env##*/}  $env"
      done ;;
    create)
      echo create
      [ "$3" = -n ] || return 2
      local prefix=$CONDA_ENVS_DIRS/$4
      command -p mkdir -p "$prefix"
      if [ "$5" = --clone ]; then
        command -p cp -R "$CONDA_ENVS_DIRS/$6/." "$prefix"
      fi ;;
    activate)
      CONDA_PREFIX=$CONDA_ENVS_DIRS/$2
      [ -d "$CONDA_PREFIX" ] ;;
    *) return 2 ;;
  esac
}
pip() { echo install; [ "${FAIL:-}" != pip ]; }
python() { echo probe >> "$WORK/probes"; [ "${FAIL:-}" != probe ]; }
bash() { echo "$2"; [ "$FAIL" != "$2" ]; }
"""


@pytest.fixture
def stage(tmp_path):
    shutil.copyfile(REPRO / "common.sh", tmp_path / "common.sh")
    for file in (
        "etc/profile.d/conda.sh",
        "rngnet/run.sh",
        "economicgrasp/run.sh",
        "code/robo_orchard_lab/version.py",
    ):
        path = tmp_path / file
        path.parent.mkdir(parents=True)
        path.touch()
    (tmp_path / "method").mkdir()
    (tmp_path / "sbg/pointnet2").mkdir(parents=True)

    def run(method, fail="", status=0):
        # Take only these functions. Never run the script or its other stages.
        script = (REPRO / "parallel_jaw" / method / "run.sh").read_text(encoding="utf-8")
        functions = re.findall(r"^(?:activate|base_env|do_env)\(\) \{.*?^}", script, re.M | re.S)
        code = "\n".join([STUBS, *functions, f"FAIL={fail}", "do_env"])
        result = subprocess.run(
            [BASH, "--noprofile", "--norc", "-c", code],
            cwd=tmp_path,
            env={**os.environ, "BASH_ENV": "", "HOME": str(tmp_path)},
            text=True,
            capture_output=True,
            timeout=15,
        )
        assert result.returncode == status, result.stderr
        return result.stdout.splitlines()

    return run


def test_pcr_retries_installation_after_the_first_package_failed(stage, tmp_path):
    (tmp_path / "code/.git").mkdir()
    assert stage("pcr", fail="pip", status=1) == ["create", "install"]
    assert stage("pcr", fail="pip", status=1) == ["install"]


def test_retry_after_a_failed_install_reuses_the_shared_environment(stage):
    assert stage("pointnetgpd", fail="pip", status=1) == ["create", "install"]
    assert stage("rgb-matters") == ["install"] * 3
    assert stage("pointnetgpd") == []


def test_shared_packages_do_not_skip_the_fgc_extension_check(stage, tmp_path):
    stage("rgb-matters")
    assert stage("fgc-graspnet", fail="probe", status=1) == []
    assert stage("fgc-graspnet") == []
    probes = (tmp_path / "method/probes").read_text(encoding="utf-8")
    assert probes.splitlines() == ["probe", "probe"]


def test_dependent_method_retries_its_incomplete_base(stage):
    stage("rngnet", fail="pip", status=1)
    assert stage("hggd") == ["env"]
    stage("rngnet")
    assert stage("hggd") == []


def test_retry_a_clone_after_the_final_import_failed(stage, tmp_path):
    # The base's marker is copied into the new environment by conda create --clone.
    base = tmp_path / "custom envs/t-economicgrasp"
    base.mkdir(parents=True)
    (base / ".repro-ready-economicgrasp").touch()
    assert stage("finegrasp", fail="probe", status=1) == ["create", "install", "install"]
    assert stage("finegrasp") == ["install", "install"]
    assert stage("finegrasp") == []


def test_do_not_create_a_clone_if_its_base_failed(stage):
    assert stage("finegrasp", fail="env", status=1) == ["code", "env"]


def test_retry_an_incomplete_base_without_resetting_its_checkout(stage, tmp_path):
    (tmp_path / "custom envs/t-economicgrasp").mkdir(parents=True)
    (tmp_path / "economicgrasp/code/.git").mkdir(parents=True)
    assert stage("finegrasp", fail="env", status=1) == ["env"]


def test_do_not_create_after_a_failed_listing_or_over_an_unknown_folder(stage, tmp_path):
    assert stage("rgb-matters", fail="list", status=1) == []
    (tmp_path / "envs/t-pn2").mkdir(parents=True)
    assert stage("rgb-matters", status=1) == []
