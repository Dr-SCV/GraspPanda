# FineGrasp

[FineGrasp: Towards Robust Grasping for Delicate Objects](https://arxiv.org/abs/2507.05978)
(arXiv 2025) · [official implementation](https://github.com/HorizonRobotics/robo_orchard_lab) at `221ec0e`
(`projects/finegrasp_graspnet1b`) · Apache-2.0

FineGrasp predicts 6-DoF parallel-jaw grasps from a single-view point cloud with surface
normals. It extends EconomicGrasp with graspness normalized within each object, crops at four
radii fused by attention, and surface normals as input features. This reproduction runs the
official implementation with the released RealSense weights on the RealSense test split of
GraspNet-1Billion.

## Results

<!-- results:start -->

| Setting | Metric | Reported | Measured |
|---|---|---:|---:|
| test seen, collision filter off | AP (%) | 71.67 | 71.61 |
| test seen, collision filter off | AP0.8 (%) | — | 83.66 |
| test seen, collision filter off | AP0.4 (%) | — | 66.08 |
| test similar, collision filter off | AP (%) | 62.83 | 62.70 |
| test similar, collision filter off | AP0.8 (%) | — | 75.74 |
| test similar, collision filter off | AP0.4 (%) | — | 54.42 |
| test novel, collision filter off | AP (%) | 27.40 | 27.31 |
| test novel, collision filter off | AP0.8 (%) | — | 33.78 |
| test novel, collision filter off | AP0.4 (%) | — | 15.14 |
| test seen, collision filter on | AP (%) | 73.71 | 73.74 |
| test seen, collision filter on | AP0.8 (%) | — | 86.26 |
| test seen, collision filter on | AP0.4 (%) | — | 67.73 |
| test similar, collision filter on | AP (%) | 64.56 | 64.52 |
| test similar, collision filter on | AP0.8 (%) | — | 78.08 |
| test similar, collision filter on | AP0.4 (%) | — | 55.62 |
| test novel, collision filter on | AP (%) | 28.14 | 28.08 |
| test novel, collision filter on | AP0.8 (%) | — | 34.72 |
| test novel, collision filter on | AP0.4 (%) | — | 15.38 |

Comparison with the reported values: **different setting**. The normal maps that the dataset loader reads are not released. They are computed from the depth images.

<!-- results:end -->

Reported values: Table I of the paper, rows "FineGrasp" and "FineGrasp + CD".

## Usage

The commands run from this folder.

```bash
export GRASPPANDA_DATA=/path/to/datasets   # contains graspnet1b/
bash run.sh check                          # lists missing data and tools, writes nothing
bash run.sh all
```

| Stage | Action | Time (one RTX 3090) |
|---|---|---|
| `code` | Clones robo_orchard_lab at `221ec0e` and Scale-Balanced-Grasp at `995d6f8`, whose `pointnet2` sources the README of the project uses. | — |
| `env` | Creates the conda environment `repro-finegrasp` as a clone of `repro-economicgrasp` and installs the packages of the project. | — |
| `weights` | Downloads `model.safetensors` and `model.config.json` from [HorizonRobotics/FineGrasp](https://huggingface.co/HorizonRobotics/FineGrasp) and verifies their SHA-256. | — |
| `normals` | Computes the normal maps of the test split from the depth images ([`make_normals.py`](make_normals.py), CPU). | 0.6 h with 8 workers |
| `infer [SCENES]` | Writes the predictions of all scenes, or of a range such as `100-129`, with the collision filter off and on ([`predict.py`](predict.py)). Finished frames are skipped. | 1.2 h with three processes on one GPU |
| `score` | Scores the three test splits with `python -m tools.compare_with_official` on the CPU. Writes AP, AP0.8 and AP0.4 to `out/score_<raw or cd>_<split>.json`. | about 2 min per split and filter setting |

`all` runs `infer` in one process. Three processes on one GPU:

```bash
for scenes in 100-129 130-159 160-189; do bash run.sh infer $scenes & done; wait
```

### Requirements

- Data: [GraspNet-1Billion](https://graspnet.net/datasets.html) in `$GRASPPANDA_DATA/graspnet1b`
  or in `$GRASPPANDA_GRASPNET1B_ROOT`, in the layout of the official download
  ([dataset guide](../../../docs/user_guides/datasets.md)). `normals` and `infer` read the
  RealSense images of scenes 100-189. `score` reads `models/` and `dex_models/`.
- Environment: conda environment `repro-finegrasp`, cloned from `repro-economicgrasp`. If that
  environment does not exist, `env` first runs the `code` and `env` stages of the
  [EconomicGrasp reproduction](../economicgrasp/), which need a CUDA 12.x toolkit.
- GraspPanda: installed in the active environment for `score` and `all`. Run `pip install -e .`
  from the repository root ([installation](../../../docs/get_started/installation.md)).
- GPU memory: 1.4 GB per process of `infer`.
- Disk: `data/` 64 GB (normal maps) and `out/dump/` 2.5 GB in `$GRASPPANDA_REPRO/finegrasp/`.
  The conda environment takes about 8 GB.

### Options

| Variable | Default | Description |
|---|---|---|
| `GRASPPANDA_GRASPNET1B_ROOT` | `$GRASPPANDA_DATA/graspnet1b` | GraspNet-1Billion folder. |
| `NORMAL_WORKERS` | `8` | Processes of the `normals` stage. |
| `SCORE_WORKERS` | `8` | Processes of the `score` stage. |

Variables common to all scripts:
[`reproductions/README.md`](../../README.md#environment-variables).

## Differences from the paper

- Normal maps computed from the depth images with the estimator of the paper (equation 5) and the
  opposite sign: the normals point towards the camera, and equation 5 in the camera frame gives
  normals that point away from it. The dataset loader reads `normal/<frame>.npy`, and the maps are
  not released. The maps are stored as 8-bit images. The paper does not state the encoding. Sign
  and encoding were selected by the AP of the released weights on 20 frames of the test split.
- Predictions written by `predict.py` with the dataset, network, grasp decoding and collision
  filter of the official implementation. `train.py --eval_only` reads accelerate checkpoints,
  and the released weights are a `safetensors` file.
- The module `robo_orchard_lab.ops.knn.knn_modules`, which the code imports and the repository
  does not contain, is the wrapper of the `knn_pytorch` extension in `predict.py`.
- Collision filter on: `collision_thresh` 0.01, the commented value in the project configuration
  (active value: -1, filter off), and `voxel_size_cd` 0.01, the active value.
- PyTorch 2.5.1+cu121, MinkowskiEngine 0.5.4 and NumPy 1.23.4 of the environment of the
  EconomicGrasp reproduction. The README installs NumPy 1.26.4 and a PyTorch build for CUDA 11.8.
- Evaluation with the GraspPanda evaluator. The evaluator returns the same result as graspnetAPI
  on 1,592 recorded frames ([test](../../../tests/integration/test_eval_parity.py)).

## Notes

- License: Apache-2.0. The [FineGrasp metafile](../../../configs/finegrasp/metafile.yaml) of the
  library records that the FineGrasp sources derive from EconomicGrasp and GraspNet-baseline.
  The license of GraspNet-baseline permits non-commercial research use only.
- Library method: [FineGrasp](../../../configs/finegrasp/README.md). The
  [model zoo](https://dr-scv.github.io/GraspPanda/model_zoo/) lists its results with the same
  weights and the same estimator of the normals.

## Citation

```bibtex
@misc{du2025finegrasp,
  title         = {FineGrasp: Towards Robust Grasping for Delicate Objects},
  author        = {Du, Yun and Zhao, Mengao and Lin, Tianwei and Jin, Yiwei and
                   Huang, Chaodong and Su, Zhizhong},
  year          = {2025},
  eprint        = {2507.05978},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```
