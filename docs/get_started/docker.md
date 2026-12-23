# Docker

The images hold GraspPanda with PyTorch and sparse convolution. A container starts in
`/opt/grasppanda`, a copy of the repository with an editable install, so the commands of the
documentation run as in a clone. The images hold no weights and no datasets.

## Images

<div class="gp-keys" markdown>

| Image | PyTorch build | Size | Requires |
|---|---|---|---|
| `ghcr.io/dr-scv/grasppanda:cpu` | CPU | 1.4 GB | Docker |
| `ghcr.io/dr-scv/grasppanda:cu126` | CUDA 12.6 | 7.5 GB | An NVIDIA GPU and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |

</div>

```bash
docker run --rm ghcr.io/dr-scv/grasppanda:cpu
docker run --rm --gpus all ghcr.io/dr-scv/grasppanda:cu126
```

The default command is `grasppanda env`. It prints the versions of GraspPanda, PyTorch and
spconv and the visible GPUs. `latest` is the CPU image. The images of a release also have the
tags `<version>-cpu` and `<version>-cu126`, for example `0.1.0-cpu`, and `<version>` is the
CPU image of that release.

## Quick start in a container

```bash
docker run --rm -v "$PWD/quickstart:/out" ghcr.io/dr-scv/grasppanda:cpu \
    bash docker/quickstart.sh /out
```

`docker/quickstart.sh` runs the commands of the [quick start](index.md#inference-with-released-weights):
it downloads the released weights of EconomicGrasp, verifies their SHA-256, converts them and
predicts grasps on the example scene. The folder `quickstart/` of the host receives the files
of `grasppanda demo`.

<div class="gp-keys" markdown>

| File | Content |
|---|---|
| `grasps.png`, `grasps.gif` | Observed surface with the 30 grasps of highest score |
| `grasps.npy` | Grasps after the collision filter ([Output](run_a_method.md#output)) |
| `weights/` | The download and the converted checkpoint. A second run does not download again. |

</div>

- The weights are released by the authors of EconomicGrasp under the MIT license of their
  repository and are trained on GraspNet-1Billion (CC BY-NC-SA 4.0).
- Options after the folder are passed to `grasppanda demo`.
- On Linux, the container writes the files as root. To write them as the user of the host,
  create the folder first and add `docker run --user "$(id -u):$(id -g)"`.
- With `docker run --gpus all` and the `cu126` image, the model runs on the GPU.

## Interactive use

```bash
docker run --rm -it --gpus all --shm-size 8g \
    -v "$PWD/work_dirs:/opt/grasppanda/work_dirs" \
    -v /path/to/graspnet1b:/data/graspnet1b \
    -e GRASPPANDA_GRASPNET1B_ROOT=/data/graspnet1b \
    ghcr.io/dr-scv/grasppanda:cu126 bash
```

- `demo`, `train` and `test` write to `/opt/grasppanda/work_dirs`. The first mount keeps these
  files on the host.
- The second mount provides a dataset, and `GRASPPANDA_GRASPNET1B_ROOT` names its folder
  ([Datasets](../user_guides/datasets.md)).
- The worker processes of a data loader pass batches through shared memory. Docker provides
  64 MB by default, and `docker run --shm-size 8g` provides 8 GB.

## Building the images

```bash
docker build -f docker/Dockerfile -t grasppanda:cpu .
docker build -f docker/Dockerfile --build-arg VARIANT=cu126 -t grasppanda:cu126 .
```

<div class="gp-keys" markdown>

| Build argument | Default | Meaning |
|---|---|---|
| `VARIANT` | `cpu` | `cpu` or `cu126`: the PyTorch build and the `spconv-*` extra |
| `PYTHON_VERSION` | `3.12` | Tag of the `python` base image |
| `VERSION` | none | Version of the package in the image. The build context holds no git history, so an image built without it reports the version `0.1.0.dev0`. |

</div>

- The CUDA libraries of the `cu126` image are those of the PyTorch wheels. The host provides
  the driver.
- The images hold no C++ compiler. The operators run their PyTorch implementation
  ([Compiled operators](installation.md#compiled-operators)).
- The workflow `.github/workflows/docker.yml` builds and pushes the images of each release.

## Further pages

<div class="gp-keys" markdown>

| Page | Content |
|---|---|
| [Quick start](index.md) | Commands for inference, training, evaluation and component replacement |
| [Installation](installation.md) | Installation from source, extras and compiled operators |
| [Inference with released weights](run_a_method.md) | Released weights of each library method |

</div>
