"""Tests of what a new user starts with: the picture and the badges of the README, the Colab
notebook and the Docker image.

Covered: the picture of the quick start (its copies, its size, the command and the numbers
that the README states for it), the badges, ``notebooks/quickstart.ipynb`` (no outputs, the
pinned release, the weights of the metafile, its commands and links) and the Docker files
(``docker/Dockerfile``, ``docker/quickstart.sh``, ``.dockerignore``, the workflow
``.github/workflows/docker.yml`` and ``docs/get_started/docker.md``). The statements of these
files are compared with the metafile, the parsers, ``pyproject.toml`` and each other.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import struct
import subprocess

import pytest
import yaml

from grasppanda.hub import load_metafiles

from . import test_readme as readme_tests
from .conftest import REPO

PROJECT = readme_tests.PROJECT
READMES = readme_tests.READMES
SITE = PROJECT["urls"]["Documentation"]
REPOSITORY = PROJECT["urls"]["Repository"]
#: The method of the quick start, and its config.
METHOD = "EconomicGrasp"
CONFIG = "economicgrasp/economicgrasp_sunet14_g1b-realsense_10e"
PICTURE = "quickstart-grasps.png"
#: The limit of the hook ``check-added-large-files`` is 500 KiB; the picture stays below 500 kB.
PICTURE_BYTES = 500_000
NOTEBOOK = "notebooks/quickstart.ipynb"
COLAB = f"https://colab.research.google.com/github/Dr-SCV/GraspPanda/blob/main/{NOTEBOOK}"
QUICK_START = "docs/get_started/index.md"
DOCKER_PAGE = "docs/get_started/docker.md"
DOCKERFILE = "docker/Dockerfile"
SCRIPT = "docker/quickstart.sh"
WORKFLOW = ".github/workflows/docker.yml"
#: Options of ``docker run`` and ``docker build`` that the pages use, and whether a value follows.
DOCKER_OPTIONS = {
    "--rm": False,
    "-it": False,
    "--gpus": True,
    "--shm-size": True,
    "--user": True,
    "-v": True,
    "-e": True,
    "-f": True,
    "-t": True,
    "--build-arg": True,
}


def text(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def flat(words: str) -> str:
    return " ".join(words.split())


def table(page: str, header: str) -> list[list[str]]:
    """Cells of the data rows of the table with the header row ``header``."""
    lines = page.splitlines()
    assert header in lines, f"no table with the header {header}"
    rows = []
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def released_weights():
    """The weights entry of the authors for the config of the quick start."""
    (entry,) = [
        model.author_weights
        for meta in load_metafiles()
        for model in meta.models
        if model.config == f"{CONFIG}.yaml" and model.author_weights is not None
    ]
    return entry


def measured_demo() -> tuple[int, int]:
    """Predicted grasps and grasps after the collision filter of the measured demo runs."""
    runs = json.loads(text("docs/methods/five_minutes.json"))["methods"][METHOD]
    assert runs["config"] == CONFIG
    found = {
        (demo["predicted"], demo["after"][-1][1]) for run in runs["runs"] for demo in run["demo"]
    }
    (numbers,) = found
    return numbers


def build_arguments() -> dict[str, str]:
    """Build arguments of the Dockerfile with their defaults."""
    found = re.findall(r"^ARG (\w+)(?:=(\S*))?$", text(DOCKERFILE), re.M)
    return {name: default.strip('"') for name, default in found}


def workflow() -> dict:
    return yaml.safe_load(text(WORKFLOW))


def variants() -> list[str]:
    return workflow()["jobs"]["image"]["strategy"]["matrix"]["variant"]


def image() -> str:
    return workflow()["env"]["IMAGE"]


def pushed_tags(ref: str) -> dict[str, list[str]]:
    """Tags that the workflow gives the image of each variant for a ref, by the table in the
    header of the workflow."""
    rows = re.findall(r"^#   (\S+) {2,}(.+?) {2,}(.+)$", text(WORKFLOW), re.M)
    listed = {row[0]: [cell.split(", ") for cell in row[1:]] for row in rows[1:]}
    return dict(zip(variants(), listed[ref], strict=True))


# ------------------------------------------------------------------------- picture


@pytest.mark.parametrize("name", READMES)
def test_the_readme_shows_the_picture_of_the_quick_start(name):
    """The picture stands below the commands of the quick start, with a description and a
    caption that names the method, the weights and the scene. It is no ``<picture>``: it has
    one version."""
    page = text(name)
    (tag,) = re.findall(rf'<img src="resources/{PICTURE}" alt="([^"]+)" width="(\d+)">', page)
    assert tag[0] and int(tag[1]) <= 838, "the README column of GitHub is 838 px wide"
    assert page.index("--example --collision-filter") < page.index(PICTURE)
    caption = page.split(f"{PICTURE}", 1)[1].split(COLAB)[0]
    assert METHOD in caption and "30" in caption
    if name == readme_tests.ENGLISH:
        caption = flat(caption)
        assert "released weights of its authors" in caption
        assert "synthetic example scene" in caption and "collision filter" in caption


def test_the_picture_is_the_file_that_the_demo_writes():
    """A PNG of the default size of ``grasppanda demo``, below the size limit, with the same
    bytes in ``resources/`` (README) and ``docs/assets/`` (documentation)."""
    data = (REPO / "resources" / PICTURE).read_bytes()
    assert data == (REPO / "docs" / "assets" / PICTURE).read_bytes()
    assert len(data) < PICTURE_BYTES
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    size = struct.unpack(">II", data[16:24])
    parser = readme_tests.subcommands()["demo"]
    assert size == tuple(parser.get_default("size"))
    assert parser.get_default("top_k") == 30
    assert f"](../assets/{PICTURE})" in text(QUICK_START)


@pytest.mark.parametrize("name", READMES)
def test_the_commands_of_the_quick_start_write_the_picture(name):
    """The last block of the README downloads the released weights of the metafile, converts
    them with the command of the metafile and runs the demo that the caption describes."""
    weights = released_weights()
    download, convert, demo = readme_tests.shell_blocks(name)[-1]
    assert download == ["curl", "-LO", weights.url]
    assert shlex.join(convert) == weights.convert
    arguments = readme_tests.parsed(demo)
    assert arguments.config == CONFIG and arguments.weights == weights.converted_name
    assert arguments.example and arguments.collision_filter
    assert arguments.out is None and arguments.top_k == 30


def test_the_numbers_of_the_quick_start_are_those_of_the_measured_runs():
    predicted, kept = measured_demo()
    folder = f"`work_dirs/{CONFIG.split('/')[1]}/demo/`"
    for name in READMES:
        page = text(name)
        assert str(predicted) in page and str(kept) in page and folder in page, name
    sentence = f"`demo` reports {predicted} predicted grasps and {kept} after the collision filter"
    assert sentence in flat(text(readme_tests.ENGLISH))
    assert f"`demo` reports {predicted} predicted grasps and {kept} after the collision" in flat(
        text(QUICK_START)
    )
    license_text = released_weights().license
    assert "GraspNet-1Billion (CC BY-NC-SA 4.0)" in license_text
    assert "GraspNet-1Billion, CC BY-NC-SA 4.0" in flat(text(readme_tests.ENGLISH))


# ------------------------------------------------------------------------- badges


@pytest.mark.parametrize("name", READMES)
def test_the_badges_state_what_the_project_files_state(name):
    """Tests, documentation, PyPI, Python versions, license, DOI and the notebook, in this
    order, before the links of the header. The DOI is that of ``CITATION.cff``."""
    header = readme_tests.preamble(name)
    badges = re.findall(r"^\[!\[([^\]]+)\]\(([^)]+)\)\]\(([^)]+)\)$", header, re.M)
    pictures = [picture for _, picture, _ in badges]
    (doi,) = re.findall(r'^doi: "(10\.5281/zenodo\.\d+)"$', text("CITATION.cff"), re.M)
    assert [target for _, _, target in badges] == [
        f"{REPOSITORY}/actions/workflows/test.yml",
        f"{SITE}/",
        f"https://pypi.org/project/{PROJECT['name']}/",
        "pyproject.toml",
        "LICENSE",
        f"https://doi.org/{doi}",
        COLAB,
    ]
    assert pictures[2] == f"https://img.shields.io/pypi/v/{PROJECT['name']}"
    assert pictures[5] == f"https://zenodo.org/badge/DOI/{doi}.svg"
    for workflow_file, picture in zip(("test.yml", "docs.yml"), pictures):
        assert picture == f"{REPOSITORY}/actions/workflows/{workflow_file}/badge.svg?branch=main"
        assert (REPO / ".github" / "workflows" / workflow_file).is_file()
    versions = [
        item.rsplit(" ", 1)[1]
        for item in PROJECT["classifiers"]
        if re.fullmatch(r"Programming Language :: Python :: \d+\.\d+", item)
    ]
    assert badges[3][0] == "Python " + " | ".join(versions)
    assert f"python-{'%20%7C%20'.join(versions)}-" in pictures[3]
    assert f"license-{PROJECT['license'].replace('-', '--')}-" in pictures[4]
    assert (REPO / NOTEBOOK).is_file()
    assert f"]({COLAB})" in text(QUICK_START)


# ------------------------------------------------------------------------- notebook


def notebook() -> dict:
    return json.loads(text(NOTEBOOK))


def code_of_the_notebook() -> str:
    cells = [cell for cell in notebook()["cells"] if cell["cell_type"] == "code"]
    return "\n".join("".join(cell["source"]) for cell in cells)


def notebook_commands() -> list[list[str]]:
    """Shell commands of the notebook as words, with the variables of its cells substituted."""
    code = code_of_the_notebook()
    values = dict(re.findall(r'^([A-Z_0-9]+) = f?"([^"]*)"$', code, re.M))

    def substituted(line: str) -> str:
        while re.search(r"\{\w+\}", line):  # a value may name another variable
            line = re.sub(r"\{(\w+)\}", lambda match: values[match.group(1)], line)
        return line

    return [shlex.split(substituted(line)) for line in re.findall(r"^\s*[!%](.+)$", code, re.M)]


def test_the_notebook_is_stored_without_outputs():
    """Outputs hold pictures and the paths of a machine. The file is a version 4 notebook
    that ends with a line break, as the hooks of ``pre-commit`` require."""
    found = notebook()
    assert found["nbformat"] == 4
    assert text(NOTEBOOK).endswith("}\n")
    kinds = [cell["cell_type"] for cell in found["cells"]]
    assert kinds[0] == "markdown" and "code" in kinds
    identifiers = [cell["id"] for cell in found["cells"]]
    assert len(set(identifiers)) == len(identifiers)
    for cell in found["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None, cell["id"]


def test_the_notebook_installs_a_release_with_the_cpu_build_of_spconv():
    """The clone is pinned to a release tag of the repository, the PyTorch build of the runtime
    is kept, and every command that runs the model names the CPU."""
    commands = notebook_commands()
    (clone,) = [words for words in commands if words[:2] == ["git", "clone"]]
    assert clone[-1] == f"{REPOSITORY}.git"
    tag = clone[clone.index("--branch") + 1]
    assert re.fullmatch(r"v\d+\.\d+\.\d+", tag)
    assert f"release `{tag}`" in "".join(notebook()["cells"][1]["source"])
    installs = [words for words in commands if words[0] == "pip"]
    assert installs == [["pip", "install", "--quiet", "-e", ".[spconv-cpu]"]]
    assert "spconv-cpu" in PROJECT["optional-dependencies"]
    demos = [
        readme_tests.parsed(words) for words in commands if words[:2] == ["grasppanda", "demo"]
    ]
    assert len(demos) == 2 and demos[0].example and demos[1].depth
    for arguments in demos:
        assert arguments.config == CONFIG and arguments.device == "cpu"
        assert arguments.collision_filter
    assert 'GraspInferencer(CONFIG, WEIGHTS, device="cpu")' in code_of_the_notebook()


def test_the_notebook_verifies_the_weights_of_the_metafile():
    weights = released_weights()
    code = code_of_the_notebook()
    assert f'WEIGHTS_URL = "{weights.url}"' in code
    assert f'WEIGHTS_SHA256 = "{weights.sha256}"' in code
    assert "assert digest == WEIGHTS_SHA256" in code
    commands = notebook_commands()
    (download,) = [words for words in commands if words[0] == "curl"]
    assert download[-1] == weights.url and "--fail" in download
    (convert,) = [words for words in commands if words[:2] == ["python", "-m"]]
    assert shlex.join(convert) == weights.convert
    assert f'WEIGHTS = "{weights.converted_name}"' in code
    words = flat(" ".join("".join(cell["source"]) for cell in notebook()["cells"]))
    assert "MIT license" in words and "CC BY-NC-SA 4.0" in words


def test_every_link_of_the_notebook_to_the_documentation_names_a_page():
    cells = [cell for cell in notebook()["cells"] if cell["cell_type"] == "markdown"]
    targets = readme_tests.links("\n".join("".join(cell["source"]) for cell in cells))
    pages = [target for target in targets if target.startswith(SITE)]
    assert len(pages) >= 4
    for target in pages:
        page = target[len(SITE) :].partition("#")[0].strip("/")
        sources = [REPO / "docs" / f"{page}.md", REPO / "docs" / page / "index.md"]
        assert any(source.is_file() for source in sources), target


# ------------------------------------------------------------------------- Docker


def docker_problem(words: list[str], state: dict, monkeypatch, check) -> str | None:
    """The problem of a ``docker`` command line of a page, if any. ``check`` examines the
    command that runs in the container (``command_problem`` of the page tests)."""
    line = shlex.join(words)
    if words[1] not in ("run", "build"):
        return f"{line}: a docker command that this test does not know"
    options: dict[str, list[str]] = {}
    rest = words[2:]
    while rest and rest[0].startswith("-"):
        option = rest.pop(0)
        if option not in DOCKER_OPTIONS:
            return f"{line}: an option that this test does not know: {option}"
        value = rest.pop(0) if DOCKER_OPTIONS[option] else ""
        options.setdefault(option, []).append(value)
    arguments = build_arguments()
    local = [f"grasppanda:{variant}" for variant in variants()]
    if words[1] == "build":
        if rest != ["."] or options.get("-f") != [DOCKERFILE]:
            return f"{line}: the build context is the repository and the file {DOCKERFILE}"
        given = dict(item.split("=", 1) for item in options.get("--build-arg", []))
        if not set(given) <= set(arguments):
            return f"{line}: no build argument {sorted(set(given) - set(arguments))}"
        variant = given.get("VARIANT", arguments["VARIANT"])
        return None if options.get("-t") == [f"grasppanda:{variant}"] else f"{line}: tag"
    name, command = rest[0], rest[1:]
    repository, _, tag = name.rpartition(":")
    known = {tag for tags in pushed_tags("v0.1.0").values() for tag in tags}
    if name not in local and not (repository == image() and tag in known):
        return f"{line}: no image {name}"
    if "--gpus" in options and not tag.endswith(tuple(v for v in variants() if v != "cpu")):
        return f"{line}: --gpus with an image without CUDA"
    if command[:1] == ["bash"] and len(command) > 1:
        return None if (REPO / command[1]).is_file() else f"{line}: no file {command[1]}"
    if command and command != ["bash"]:
        return check(command, state, monkeypatch)
    return None


def test_the_variants_of_the_image_are_builds_with_an_extra():
    """Each variant names a PyTorch index and the ``spconv-*`` extra of that build. The
    Dockerfile builds the CPU variant by default, and the README installs a built variant."""
    arguments = build_arguments()
    assert set(arguments) == {"PYTHON_VERSION", "VARIANT", "VERSION"}
    assert arguments["VARIANT"] == "cpu" and arguments["VERSION"] == ""
    assert variants()[0] == "cpu" and len(variants()) == len(set(variants()))
    for variant in variants():
        assert f"spconv-{variant}" in PROJECT["optional-dependencies"], variant
    dockerfile = text(DOCKERFILE)
    assert (
        'pip install torch --index-url "https://download.pytorch.org/whl/${VARIANT}"' in dockerfile
    )
    assert 'pip install -e ".[spconv-${VARIANT}]"' in dockerfile
    install = readme_tests.shell_blocks(readme_tests.ENGLISH)[0]
    (index,) = [words[-1] for words in install if words[:3] == ["pip", "install", "torch"]]
    assert index.rsplit("/", 1)[1] in variants()
    python = arguments["PYTHON_VERSION"]
    assert f"Programming Language :: Python :: {python}" in PROJECT["classifiers"]
    assert 'CMD ["grasppanda", "env"]' in dockerfile


def test_the_version_argument_reaches_the_build_of_the_package():
    """The build context has no git history, so ``VERSION`` is passed in the variable that
    hatch-vcs reads. The form with the name of a distribution has no effect there, and the
    workflow fails when the image does not report the version of the tag."""
    dockerfile = text(DOCKERFILE)
    assert 'SETUPTOOLS_SCM_PRETEND_VERSION="${VERSION}" pip install --no-deps -e .' in dockerfile
    assert "PRETEND_VERSION_FOR" not in dockerfile
    scripts = [step.get("run", "") for step in workflow()["jobs"]["image"]["steps"]]
    check = 'grasppanda --version | grep --fixed-strings "GraspPanda $VERSION "'
    assert any(check in script for script in scripts)
    assert any('--build-arg "VERSION=$VERSION"' in script for script in scripts)
    assert workflow()["defaults"]["run"]["shell"] == "bash"


def test_no_weights_enter_the_image():
    """The build context leaves out the history and every file type of weights that
    ``.gitignore`` names, and the Dockerfile downloads nothing but packages."""
    ignored = text(".dockerignore").splitlines()
    assert ".git" in ignored and "work_dirs" in ignored and "data" in ignored
    weights = re.findall(r"^\*\.(pth|pt|tar|ckpt|safetensors)$", text(".gitignore"), re.M)
    assert len(weights) == 5
    for suffix in weights:
        assert f"**/*.{suffix}" in ignored, suffix
    dockerfile = text(DOCKERFILE)
    assert "curl " not in re.sub(r"^#.*$|install -y[^\n]*curl", "", dockerfile, flags=re.M)
    assert "releases/download" not in dockerfile


def test_the_script_of_the_image_runs_the_quick_start_with_the_weights_of_the_metafile():
    weights = released_weights()
    script = text(SCRIPT)
    assert script.startswith("#!/usr/bin/env bash\n") and "\r" not in script
    assert "set -euo pipefail" in script
    values = dict(re.findall(r"^([A-Z0-9]+)=(\S+)$", script, re.M))
    assert values == {"URL": weights.url, "SHA256": weights.sha256, "CONFIG": CONFIG}
    assert 'echo "$SHA256  $download" | sha256sum --check\n' in script
    code = re.sub(r"\\\n\s*", " ", script)
    (convert,) = re.findall(r"^python -m tools\.convert_checkpoint (.+)$", code, re.M)
    converter = readme_tests.tool("convert_checkpoint")
    parsed = converter.build_parser().parse_args(shlex.split(convert))
    expected = converter.build_parser().parse_args(shlex.split(weights.convert)[3:])
    assert (parsed.source_format, parsed.camera) == (expected.source_format, expected.camera)
    (demo,) = re.findall(r"^grasppanda demo (.+)$", code, re.M)
    words = [word for word in shlex.split(demo) if word != "$@"]
    arguments = readme_tests.subcommands()["demo"].parse_args(words)
    assert arguments.example and arguments.collision_filter and arguments.out == "$out"
    assert "*.sh text eol=lf" in text(".gitattributes").splitlines()


def test_the_workflow_pushes_the_tags_of_its_table():
    """The workflow runs for a release tag and by hand, pushes with the token of the run, and
    its script gives the tags that the table in its header lists."""
    found = workflow()
    triggers = found[True]  # YAML reads the key `on` as a boolean
    assert triggers["push"] == {"tags": ["v*"]} and "workflow_dispatch" in triggers
    assert found["permissions"] == {"contents": "read", "packages": "write"}
    assert image() == "ghcr.io/" + REPOSITORY.removeprefix("https://github.com/").lower()
    release = pushed_tags("v0.1.0")
    assert release["cpu"] == ["0.1.0-cpu", "0.1.0", "cpu", "latest"]
    for variant in variants()[1:]:
        assert release[variant] == [f"0.1.0-{variant}", variant]
    assert pushed_tags("v0.2.0rc1")["cpu"] == ["0.2.0rc1-cpu", "0.2.0rc1"]
    for variant in variants():
        assert pushed_tags("v0.2.0rc1")[variant][0] == f"0.2.0rc1-{variant}"
        assert pushed_tags("main")[variant] == [f"edge-{variant}"]
    steps = found["jobs"]["image"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "meta")
    for expression in (
        '"$IMAGE:$version-$VARIANT"',
        '"$IMAGE:$VARIANT"',
        '"$IMAGE:$version")',
        '"$IMAGE:latest")',
        '"$IMAGE:edge-$VARIANT"',
    ):
        assert expression in script, expression
    runs = "\n".join(step.get("run", "") for step in steps)
    assert "docker push" in runs and "--password-stdin" in runs
    assert "${{" not in runs, "values reach a script through env, not through an expression"


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("ref", ["v0.1.0", "v0.2.0rc1", "main"])
def test_the_script_of_the_workflow_gives_the_tags_of_the_table(ref, tmp_path):
    """The step of the workflow, run as the runner runs it, for each ref of the table."""
    steps = workflow()["jobs"]["image"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "meta")
    for variant in variants():
        output = tmp_path / f"{variant}.txt"
        environment = {"REF": ref, "VARIANT": variant, "LATEST": "", "IMAGE": image()}
        subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
            env=os.environ | environment | {"GITHUB_OUTPUT": str(output)},
            check=True,
            capture_output=True,
        )
        outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
        tags = [tag.removeprefix(f"{image()}:") for tag in outputs["tags"].split()]
        assert tags == pushed_tags(ref)[variant], (ref, variant)
        assert outputs["version"] == (ref[1:] if ref.startswith("v") else "")


def test_the_docker_page_names_the_images_the_arguments_and_the_fallback_version():
    page = text(DOCKER_PAGE)
    rows = table(page, "| Image | PyTorch build | Size | Requires |")
    assert [row[0] for row in rows] == [f"`{image()}:{variant}`" for variant in variants()]
    assert "`latest` is the CPU image" in flat(page)
    assert "`<version>-cpu` and `<version>-cu126`" in flat(page)
    arguments = build_arguments()
    rows = table(page, "| Build argument | Default | Meaning |")
    assert {row[0].strip("`"): row[1].strip("`") for row in rows} == {
        name: default or "none" for name, default in arguments.items()
    }
    fallback = readme_tests.tomllib.loads(text("pyproject.toml"))["tool"]["hatch"]["version"][
        "raw-options"
    ]["fallback_version"]
    assert f"reports the version `{fallback}`" in flat(page)
    assert f"bash {SCRIPT} /out" in flat(page) and (REPO / SCRIPT).is_file()
    assert "WORKDIR /opt/grasppanda" in text(DOCKERFILE) and "`/opt/grasppanda`" in page
    assert f"`{WORKFLOW}`" in page
    for name in READMES:
        assert f"]({SITE}/get_started/docker/)" in text(name), name
