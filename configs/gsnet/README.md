# GSNet

[Graspness Discovery in Clutters for Fast and Accurate Grasp Detection](https://openaccess.thecvf.com/content/ICCV2021/html/Wang_Graspness_Discovery_in_Clutters_for_Fast_and_Accurate_Grasp_Detection_ICCV_2021_paper.html)
(ICCV 2021) · third-party implementation
[graspnet/graspness_unofficial](https://github.com/graspnet/graspness_unofficial) at `b5abf5a` ·
academic, non-commercial license

GSNet predicts 6-DoF parallel-jaw grasps from the point cloud of a depth image. It predicts a
graspness score for each point, samples 1024 seed points with high graspness and selects one of
300 approach views per seed. A cylinder is cropped along the view, and the head regresses grasp
score and width over a grid of in-plane angles and depths.

Documentation: [quick start](https://dr-scv.github.io/GraspPanda/methods/gsnet/#run-in-five-minutes) ·
[component options](https://dr-scv.github.io/GraspPanda/methods/gsnet/#the-slots)

## Results and models

`off` is the output of the model (variant `raw`). `on` is the output after the collision
filter of the config (variant `cd`). Released weights are converted with
`tools/convert_checkpoint.py`. Retrained weights are trained with `grasppanda train` and the
config of the row.

### GraspNet-1Billion

AP (%) on the complete test split of GraspNet-1Billion, 90 scenes and 23,040 frames per camera.
Protocol `graspnet1b-sv-v1`.

| Config | Collision filter | Result | Weights | Test seen | Test similar | Test novel | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`gsnet_sunet14_g1b-realsense_10e`](gsnet_sunet14_g1b-realsense_10e.yaml) | off | Reported | — | 65.70 | 53.75 | 23.98 | paper |
|  | off | Measured | retrained | 68.83 | 60.35 | 25.20 | [record](records/gsnet_sunet14_g1b-realsense_10e_reproduced_test_raw.json) |
|  | on | Reported | — | 67.12 | 54.81 | 24.31 | paper |
|  | on | Measured | retrained | 71.23 | 62.29 | 26.42 | [record](records/gsnet_sunet14_g1b-realsense_10e_reproduced_test_cd.json) |
| [`gsnet_sunet14_g1b-kinect_10e`](gsnet_sunet14_g1b-kinect_10e.yaml) | off | Reported | — | 61.19 | 47.39 | 19.01 | paper |
|  | off | Measured | retrained | 60.76 | 49.87 | 18.48 | [record](records/gsnet_sunet14_g1b-kinect_10e_reproduced_test_raw.json) |
|  | on | Reported | — | 63.50 | 49.18 | 19.78 | paper |
|  | on | Measured | retrained | 62.94 | 52.25 | 19.07 | [record](records/gsnet_sunet14_g1b-kinect_10e_reproduced_test_cd.json) |

### GraspClutter6D

AP, AP0.8 and AP0.4 (%) on the complete test split of GraspClutter6D, 235 scenes and 3,055 frames
of the RealSense D435. Protocol `graspclutter6d-sv-v1`. The weights are those of the
GraspNet-1Billion RealSense config.

| Config | Collision filter | Result | Weights | AP | AP0.8 | AP0.4 | Source |
|---|:---:|---|---|---:|---:|---:|---|
| [`gsnet_sunet14_g1b-realsense-to-gc6d-d435_10e`](gsnet_sunet14_g1b-realsense-to-gc6d-d435_10e.yaml) | off | Measured | retrained | 25.58 | 31.38 | 19.42 | [record](records/gsnet_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_test_raw.json) |
|  | on | Measured | retrained | 26.87 | 33.00 | 20.05 | [record](records/gsnet_sunet14_g1b-realsense-to-gc6d-d435_10e_reproduced_test_cd.json) |

The GraspClutter6D paper reports no value for GSNet.

### Repeated training

AP (%) on GraspNet-1Billion of 3 trainings of `gsnet_sunet14_g1b-realsense_10e` with seed 0.
Training 1 is the retrained row of the first table.

| Training | Collision filter | Test seen | Test similar | Test novel | Record |
|:---:|:---:|---:|---:|---:|---|
| 1 | off | 68.83 | 60.35 | 25.20 | [record](records/gsnet_sunet14_g1b-realsense_10e_reproduced_test_raw.json) |
| 1 | on | 71.23 | 62.29 | 26.42 | [record](records/gsnet_sunet14_g1b-realsense_10e_reproduced_test_cd.json) |
| 2 | off | 68.34 | 60.35 | 25.57 | [record](repeats/gsnet_sunet14_g1b-realsense_10e_run2_test_raw.json) |
| 2 | on | 70.89 | 62.71 | 26.83 | [record](repeats/gsnet_sunet14_g1b-realsense_10e_run2_test_cd.json) |
| 3 | off | 69.46 | 60.71 | 25.42 | [record](repeats/gsnet_sunet14_g1b-realsense_10e_run3_test_raw.json) |
| 3 | on | 71.69 | 62.77 | 26.59 | [record](repeats/gsnet_sunet14_g1b-realsense_10e_run3_test_cd.json) |

Config without a recorded result:
[`gsnet_sunet14_gc6d-d435_10e`](gsnet_sunet14_gc6d-d435_10e.yaml), training and evaluation on
GraspClutter6D, RealSense D435.

## Weights

Retrained weights. The configs `gsnet_sunet14_g1b-realsense_10e` and
`gsnet_sunet14_g1b-realsense-to-gc6d-d435_10e` load them without conversion:

- File: [`gsnet_sunet14_g1b-realsense_10e_seed0.pth`](https://huggingface.co/IkariShinji/GraspPanda/blob/main/library/gsnet/gsnet_sunet14_g1b-realsense_10e_seed0.pth) on Hugging Face
- SHA-256: `829ad72d130d7bb8f5bcc28b61c5f9f32675530383b0c5be8ad6f6cb7a0d75d7`
- License: CC BY-NC-SA 4.0. The weights are trained on GraspNet-1Billion (CC BY-NC-SA 4.0).

`grasppanda demo` and `GraspInferencer` download the file of a config when no weights are
given and check its SHA-256. Evaluation with the downloaded file:

```bash
curl -LO https://huggingface.co/IkariShinji/GraspPanda/resolve/0b0be2d7adaf8c138f74a19a8a618a7006d5d333/library/gsnet/gsnet_sunet14_g1b-realsense_10e_seed0.pth
grasppanda test gsnet/gsnet_sunet14_g1b-realsense_10e \
    --weights gsnet_sunet14_g1b-realsense_10e_seed0.pth
```

The config `gsnet_sunet14_g1b-kinect_10e` has no download. The retrained weights are not released.

The repository `graspnet/graspness_unofficial` links weights for RealSense:

- File: [`minkuresunet_realsense.tar`](https://drive.google.com/file/d/1RfdpEM2y0x98rV28d7B2Dg8LLFKnBkfL/view?usp=sharing) on Google Drive
- SHA-256: `a0b9d85b300e40c76b66d092de62138d74757d6b7c2037f0d364f33960c54aa9`
- License: academic, non-commercial. The weights are trained on GraspNet-1Billion
  (CC BY-NC-SA 4.0).

```bash
python -m tools.convert_checkpoint minkuresunet_realsense.tar gsnet_realsense.pth \
    --source-format graspness-unofficial --camera realsense
```

Run the command from the root of the repository. It writes the GraspPanda checkpoint
`gsnet_realsense.pth`. The tables hold no result for this file.

## Usage

```bash
grasppanda prepare graspnet1b --labels
grasppanda prepare graspnet1b --graspness --camera realsense
grasppanda train gsnet/gsnet_sunet14_g1b-realsense_10e
grasppanda test  gsnet/gsnet_sunet14_g1b-realsense_10e --weights <checkpoint>
```

For the Kinect config, replace `realsense` with `kinect`.

`prepare` builds the label assets of the config under `$GRASPPANDA_CACHE`. `test` evaluates the
variants `raw` and `cd` and writes one result record per variant.
`grasppanda compose gsnet/gsnet_sunet14_g1b-realsense_10e --list` lists the options of each slot.
[Cross-dataset evaluation](https://dr-scv.github.io/GraspPanda/user_guides/cross_dataset/) lists the commands for GraspClutter6D.

## Notes

- The official training code of GSNet is not released. `graspnet/graspness_unofficial` is a
  third-party implementation.
- The test pipeline crops the point cloud to the workspace with the segmentation masks of the
  dataset (`gt_assisted: workspace`). On GraspClutter6D the crop is the image rectangle around
  the masks.
- The variant `cd` applies `ModelFreeCollisionFilter` with a voxel size of 0.01 m.
- The graspness labels are generated by `grasppanda prepare graspnet1b --graspness`.
- Training recipe of `graspnet/graspness_unofficial`: 10 epochs, batch size 4, Adam with learning
  rate 1e-3, multiplied by 0.95 after each epoch.
- Training time: 3.4 h on one RTX A6000 for the RealSense config, 6.3 h on one RTX 3090 for the
  Kinect config.
- Each measured row is one evaluation with seed 0.
- [`tests/integration/test_gsnet_parity.py`](../../tests/integration/test_gsnet_parity.py)
  compares the output of each stage with `graspnet/graspness_unofficial`, with the same weights
  loaded into both.

## Citation

```bibtex
@inproceedings{wang2021graspness,
  title     = {Graspness Discovery in Clutters for Fast and Accurate Grasp Detection},
  author    = {Wang, Chenxi and Fang, Hao-Shu and Gou, Minghao and Fang, Hongjie and Gao, Jin and Lu, Cewu},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021}
}
```
