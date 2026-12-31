# Changelog

The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

#### Documentation and project files

- Quick start in the README: the commands that install the library, download the released EconomicGrasp weights, convert them and predict grasps on the example scene, with the picture that they write.
- Colab notebook `notebooks/quickstart.ipynb`: installation, released weights with SHA-256 verification, grasps on the example scene, on a depth image and on a point cloud. It runs on a CPU runtime without an account.
- Docker images `ghcr.io/dr-scv/grasppanda` for the CPU (`cpu`, `latest`) and for CUDA 12.6 (`cu126`), built from `docker/Dockerfile` with the build argument `VARIANT`. `docker/quickstart.sh` runs the quick start in a container and writes the picture to a mounted folder.
- Workflow `docker.yml` builds and pushes the images of each release.
- Documentation page [Docker](https://dr-scv.github.io/GraspPanda/get_started/docker/).
- Badges for tests, PyPI, license, DOI and Colab in the README. `CITATION.cff` carries the DOI of the Zenodo record, and the installation instructions name the package on PyPI.

#### Weights

- Retrained weights of the library configs in the folder `library/` of the Hugging Face repository [IkariShinji/GraspPanda](https://huggingface.co/IkariShinji/GraspPanda). `configs/<method>/metafile.yaml` lists their URL and SHA-256. `grasppanda demo` and `GraspInferencer` download them when no weights are given.
- Retrained weights of the reproduction scripts in the folder `reproductions/` of the same repository. `weights_source` in `results.json` links them.

#### Reproductions

- FineGrasp: `run.sh` runs the official implementation with normal maps computed from the depth images. The leaderboard no longer compares FineGrasp with its reported values.
- DexGraspNet 2.0: results on ShapeNet objects.
- GSNet: config `gsnet_sunet14_g1b-kinect_10e` with results on GraspNet-1Billion.

#### Rendered pictures

- Pictures rendered with SAPIEN from predictions of the methods: a film of a robot arm that executes grasps of the detectors, one test scene with the grasps of each detector, the stages of GSNet, and one scene per task family. The scripts are in `tools/showcase/`.
- The page of depth restoration compares the depth of a sensor with the restored depth.

### Changed

#### Leaderboard and reproductions

- Leaderboard: a rank is assigned among rows with the same collision-filter setting only. Each table has a ranking for the collision filter off and one for the collision filter on, and each row names its implementation, its weights and its collision filter.
- Leaderboard: weights released by the authors come before retrained weights. A row measured in a different setting from its reported value is not ranked. The page states how the rows are chosen.
- Leaderboard: reported values and the difference between measured and reported values are shown for like-for-like rows only. "All results" has a Comparison column.
- The leaderboard figure, the hero of the README, the home page and the social card show one collision-filter setting per ranking and name it.
- `results.json` has schema 2: each measured entry with a reported value has `comparison` with the class `like_for_like`, `retrained` or `different_setting` and a reason of one sentence.
- Reproduction tables: the columns Difference (like-for-like entries) and Comparison (class and reason of the other entries). The agreement figures draw like-for-like entries only.
- Reproduction tables: an entry on test seen, test similar and test novel shows the three splits in the summary.
- `tools/check_page_budgets.py` does not count the JSON data of a page script as words.

#### Pictures of `grasppanda demo`

- `grasps.png` and `grasps.gif` show the observed surface with shadows and the grasps as solid grippers, colored by score rank from slate to orange. `grasppanda.visualization.SceneRenderer` draws one scene from several viewpoints.

#### Tests

- Continuous integration runs the unit tests in one process per CPU with `pytest-xdist` (`pytest -n auto --dist worksteal`), which is part of the `dev` extra. Tests with the marker `serial` run alone in a second step.
- Markers `serial` and `slow(minutes=...)` for tests, described in `CONTRIBUTING.md`. A program that a test starts is stopped after 15 minutes, and the failure prints the stacks of its processes.

### Fixed

- The `env` stage of parallel-jaw reproductions retries an incomplete installation in the existing conda environment.
- `grasppanda demo` prints a message of one line for an invalid option of `--post`, and rejects a negative `--top-k`.
- Run training cleanup hooks after an epoch-loop failure without masking the original exception.
- `grasppanda.engine.distributed.shutdown` keeps the gloo backend of the process group until the process exits. With PyTorch 2.1, a run of several CPU processes could otherwise wait forever at its end.
- HGGD: the reported rows "In repo" are listed under the collision filter on, the setting of the test script of the official implementation. The metafile and `results.json` stated different settings. EconomicGrasp: the reported rows state that the setting is that of the released test command.
- SuctionNet-1Billion baseline: a note that Table IV of the paper prints 28.31 for both RGB-D rows on test seen; the values are recorded as printed.
- Model zoo: a statement that the Scale-Balanced-Grasp rows are measured without object-balanced sampling.

## [0.1.0] - 2026-12-13

### Added

#### Library

- Detectors for GraspNet-baseline, GSNet, Scale-Balanced-Grasp, EconomicGrasp, FineGrasp and HGGD, with configs in `configs/<method>/`.
- Dataset pipelines for GraspNet-1Billion and GraspClutter6D. `grasppanda prepare` verifies a dataset tree and builds the label assets.
- AP evaluators for GraspNet-1Billion and GraspClutter6D, and evaluation of GraspNet-1Billion models on GraspClutter6D.
- `grasppanda train`, `grasppanda test` and `grasppanda infer` for training, evaluation and prediction dumps from a config.
- `grasppanda demo` and the Python class `GraspInferencer` for inference on a dataset frame, a depth image or a point cloud.
- `tools/convert_checkpoint.py` converts released weights of the supported methods to GraspPanda checkpoints.
- Model zoo with reported and measured AP per method in `configs/<method>/metafile.yaml`. Each measured number has a result record in `configs/<method>/records/`.
- Component registry with presets for image encoders, scene encoders, seed proposal, view, assigner, grouper, heads, losses, post-processing and training recipes.
- `grasppanda compose` builds and checks a config from a method config and presets. `grasppanda probe` trains it for a few iterations on dataset frames, or on a synthetic scene with `--synthetic`.
- `grasppanda sweep` runs a grid of config overrides and tabulates the results. `--gpus` distributes the runs over several GPUs.
- `grasppanda analyze` breaks down the AP of a result and compares two results scene by scene.
- `grasppanda explore` serves a browser page that composes a config and runs a method on a frame.
- `grasppanda env`, `grasppanda components` and `grasppanda print-config` print the environment report, the registered components and a resolved config.
- Config options `runtime.tf32` (default `false`) and `runtime.gpu_memory_fraction`.
- Optional extras for sparse convolution (`spconv-cu118`, `spconv-cu121`, `spconv-cu124`, `spconv-cu126`, `spconv-cpu`), model libraries, loggers and visualization.
- Wheel that includes the configs. `grasppanda <command> <config name>` resolves a shipped config from any directory.
- Example projects in `projects/`: `example_project`, `encoder_comparison`, `finegrasp_ablation`, `hggd_labels`.

#### Reproductions

- `reproductions/<family>/<method>/run.sh` runs the official implementation of a published method at a pinned commit.
- Task families: parallel-jaw grasp detection in clutter, clutter removal in simulation, object-level grasp generation, suction grasping, dexterous grasping, planar and language-conditioned grasping, depth restoration for transparent objects.
- Stages `help`, `check` and `all` in every script. `check` lists the required data and tools, writes nothing and exits with status 1 if a requirement is missing. An unknown stage exits with status 2.
- SHA-256 verification of downloaded weights.
- `results.json` per method with reported and measured values, the code commit, the license and the differences from the paper. `status` is `measured`, `pending` or `unavailable`. `weights` is `released`, `retrained` or `none`.
- Environment variables `GRASPPANDA_DATA`, `GRASPPANDA_REPRO`, `REPRO_ENV_PREFIX` and `REPRO_CONDA_ENVS` for the data folder, the work folder and the conda environments of the scripts.
- Result tables in the READMEs and the documentation, generated by `tools/make_reproduction_pages.py`.
- Figure of measured against reported values, drawn by `tools/render_reproduction_figure.py`.

#### Documentation and project files

- Documentation site at <https://dr-scv.github.io/GraspPanda>: installation, quick start, guides, method pages, component pages, model zoo, reproduction tables and API reference.
- Home page of the documentation. Its first section shows the leaderboards of GraspNet-1Billion (RealSense and Kinect cameras) and GraspClutter6D in turn (`tools/make_home_page.py`).
- Leaderboard of GraspNet-1Billion and GraspClutter6D. Each table ranks one row per method. Rows whose setting differs from the default follow, unranked and marked ‡. A collapsible section under each table lists all results. `tools/make_leaderboard_figure.py` draws the RealSense leaderboard for the README and the home page of the documentation.
- Logo, favicon and wordmarks in `resources/` and `docs/assets/`, drawn by `tools/make_brand_assets.py`.
- `README.md` with the leaderboards of GraspNet-1Billion and GraspClutter6D as an animated picture (`tools/make_hero.py`), the RealSense leaderboard, and the figure of measured against reported values of the reproductions (`tools/make_agreement_figure.py`). These pictures have light, dark and narrow versions. The animated picture has still versions for `prefers-reduced-motion`.
- `README_zh-CN.md`, the Chinese counterpart of `README.md`.
- Social card of the repository and the documentation, `resources/social-preview.png` and `docs/assets/social-card.png`, drawn by `tools/make_social_card.py` from the RealSense leaderboard.
- `CONTRIBUTING.md`, `SECURITY.md`, issue forms and a pull-request template.
- `NOTICE` and `THIRD_PARTY_NOTICES.md` with the license, commit and copyright line of adapted code and of every repository cloned by a reproduction.
- Continuous integration on Python 3.10 and 3.12: unit tests, lint, documentation build and a wheel installation test.
- Search metadata of the documentation: a title and a description per page in `tools/page_metadata.yaml`, the verification tag of Google Search Console and structured data on the home page.
- Page [Adding a method](https://dr-scv.github.io/GraspPanda/benchmarks/submit/) and the issue form `Leaderboard submission` for requests to list a published method.
- Release workflow: a tag `v*` runs the tests, checks the built package, publishes it to PyPI and creates the GitHub release. The description on PyPI is `README.md` with absolute URLs.
- `CITATION.cff` and the package metadata name the author.
