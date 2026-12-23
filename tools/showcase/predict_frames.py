"""Raw predictions of a config on single benchmark frames, in the layout of `grasppanda test`.

python tools/showcase/predict_frames.py CONFIG WEIGHTS OUT 100,101,102 [--camera realsense]
"""

import argparse
from pathlib import Path

import numpy as np

from grasppanda.apis import GraspInferencer

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("weights")
ap.add_argument("out", type=Path)
ap.add_argument("scenes")
ap.add_argument("--camera", default="realsense")
a = ap.parse_args()
model = GraspInferencer(a.config, a.weights, device="cuda")
for scene in map(int, a.scenes.split(",")):
    path = a.out / f"scene_{scene:04d}" / a.camera / "0000.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    grasps = model(frame=f"graspnet1b:scene_{scene:04d}/{a.camera}/0000")
    np.save(path, grasps.to_graspnet_array().astype(np.float32))
    print(scene, len(grasps), flush=True)
