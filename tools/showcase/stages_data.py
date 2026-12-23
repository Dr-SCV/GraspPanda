"""The intermediate results of a seed-based detector on one benchmark frame.

    python tools/showcase/stages_data.py CONFIG WEIGHTS OUT.npz SCENE [--camera realsense]

Stored in the table frame: the input points with their predicted graspness and objectness, the
seeds, the approach direction of each seed and the predicted grasps (17 values, camera frame).
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from grasppanda.apis import GraspInferencer
from grasppanda.utils.paths import dataset_root

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("weights")
ap.add_argument("out", type=Path)
ap.add_argument("scene", type=int)
ap.add_argument("--camera", default="realsense")
ap.add_argument("--frame", type=int, default=0)
a = ap.parse_args()
model = GraspInferencer(a.config, a.weights, device="cuda")
kept = {}
detector, stages = model.model, model.model.run_stages


def record(*args, **kwargs):
    kept["points"] = args[0].points.coords
    kept["out"] = out = stages(*args, **kwargs)
    return out


detector.run_stages = record
grasps = model(frame=f"graspnet1b:scene_{a.scene:04d}/{a.camera}/{a.frame:04d}")
folder = Path(dataset_root("graspnet1b")) / "scenes" / f"scene_{a.scene:04d}" / a.camera
m = np.load(folder / "cam0_wrt_table.npy") @ np.load(folder / "camera_poses.npy")[a.frame]


def table(x):
    return x.detach().float().cpu().numpy() @ m[:3, :3].T + m[:3, 3]


out = kept["out"]
scores = out.point_scores
objectness = torch.softmax(scores.objectness.float(), -1)[:, 1]
np.savez_compressed(
    a.out,
    points=table(kept["points"]),
    graspness=scores.graspness.detach().float().cpu().numpy(),
    objectness=objectness.detach().cpu().numpy(),
    seeds=table(out.seeds.points.coords),
    approach=out.approach.direction.detach().float().cpu().numpy() @ m[:3, :3].T,
    grasps=grasps.to_graspnet_array(),
    camera=m,
)
print({k: v.shape for k, v in np.load(a.out).items()})
