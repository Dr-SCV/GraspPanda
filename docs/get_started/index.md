# Quick start

The commands run from the root of a clone of the repository. Each section links the page with
the options and the commands of each method.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dr-SCV/GraspPanda/blob/main/notebooks/quickstart.ipynb)

The Colab notebook runs the installation and the inference with released weights in a
browser. [Docker](docker.md) describes images that hold the installation.

## Installation

```bash
conda create -n grasppanda python=3.12 -y
conda activate grasppanda
pip install torch --index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/Dr-SCV/GraspPanda.git
cd GraspPanda
pip install -e ".[spconv-cu126]"
grasppanda env    # installed versions, visible GPUs, optional backends
```

GraspPanda requires Linux, Python 3.10 or later and PyTorch 2.1 or later. The `spconv-*` extra
installs sparse convolution, which GSNet, EconomicGrasp and FineGrasp require. On a machine without a
GPU, replace `cu126` with `cpu` in both commands.
[Installation](installation.md) lists the extra of each CUDA version and all optional extras.

## Inference with released weights

```bash
curl -LO https://github.com/iSEE-Laboratory/EconomicGrasp/releases/download/v1/economicgrasp_realsense.tar
python -m tools.convert_checkpoint economicgrasp_realsense.tar economicgrasp_realsense.pth \
    --source-format economicgrasp --camera realsense
grasppanda demo economicgrasp/economicgrasp_sunet14_g1b-realsense_10e \
    --weights economicgrasp_realsense.pth --example --collision-filter
```

![Objects of the example scene with the 30 grasps of highest score drawn as grippers, colored from slate to orange by score](../assets/quickstart-grasps.png){ width="560" }

The commands download the released weights of EconomicGrasp, convert them to a GraspPanda
checkpoint and predict grasps on the bundled synthetic example scene. `demo` reports 1024
predicted grasps and 725 after the collision filter. It writes `grasps.npy`, `grasps.gif` and
`grasps.png`, the picture above, to `work_dirs/<config name>/demo/`.
[Inference with released weights](run_a_method.md) covers the other methods, depth images,
point clouds and the Python API.

## Training and evaluation

```bash
export GRASPPANDA_GRASPNET1B_ROOT=/path/to/graspnet1b
export GRASPPANDA_CACHE=/path/to/cache
CONFIG=economicgrasp/economicgrasp_sunet14_g1b-realsense_10e
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --graspness --camera realsense
grasppanda prepare graspnet1b --compact-labels --config $CONFIG
grasppanda train $CONFIG --opts runtime.run_id=run1
grasppanda test $CONFIG \
    --weights work_dirs/economicgrasp_sunet14_g1b-realsense_10e/run1/checkpoints/epoch_0010.pth
```

`GRASPPANDA_GRASPNET1B_ROOT` is the folder of the [GraspNet-1Billion](https://graspnet.net/)
download, and `GRASPPANDA_CACHE` is the folder for generated label assets. `test` evaluates on
test seen, test similar and test novel with and without the collision filter.
[Training and evaluation](train_test.md) lists the label assets of each method and the files
of a run.

## Reproducing a published method

```bash
cd reproductions/clutter_removal/edgegrasp
bash run.sh help     # stages, data, run time, GPU memory, options
bash run.sh check    # resolved paths and missing requirements, writes nothing
bash run.sh all      # all stages in order
```

The example evaluates EdgeGraspNet with the released weights in PyBullet and requires no
dataset. Each script requires `git`, `curl` and `conda` and creates its conda environments.
[Running a reproduction](../reproductions/run.md) lists the environment variables, the stages
and the licenses.

## Replacing a component

```bash
grasppanda compose graspnet_baseline/graspnet-baseline_pointnet2_g1b-realsense_18e \
    --set backbone=ptv3 -o baseline_ptv3.yaml
grasppanda probe baseline_ptv3.yaml --synthetic
```

`compose` replaces the scene encoder of GraspNet-baseline with Point Transformer V3, checks
the contracts between the stages and writes the composed config. `probe --synthetic` trains a
few iterations on a synthetic scene and reports whether the stages connect.
[Replacing a component](swap.md) covers the slots, probes on dataset frames and training.

## Further pages

<div class="gp-keys" markdown>

| Page | Content |
|---|---|
| [Configuration tour](quickstart.md) | Validation, resolved defaults and error messages of a config |
| [Datasets](../user_guides/datasets.md) | Folder layout of GraspNet-1Billion and GraspClutter6D, label assets of each method |
| [Library methods](../methods/index.md) | Configs, weights and results of each method of the library |
| [Model zoo](../model_zoo.md) | AP on GraspNet-1Billion and GraspClutter6D |
| [Leaderboard](../benchmarks/graspnet1b.md) | AP of the library methods and of the official implementations |
| [Reproductions](../reproductions/index.md) | Result tables of each task family |

</div>
