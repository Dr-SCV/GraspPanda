"""The highest-ranked grasps of several detectors on one benchmark frame, with their scores.

    python tools/showcase/compare_data.py OUT SCENES name=PREDICTIONS [name=PREDICTIONS ...]

PREDICTIONS is a folder in the layout that `grasppanda test` writes. For each scene the script
runs the evaluator of GraspNet-1Billion on frame 0 of the RealSense camera and stores, for the
50 grasps that enter AP, the pose of the Panda hand in the table frame, the width and the
smallest friction coefficient with force closure (-1: none, or the gripper collides).
"""

import sys
from pathlib import Path

import numpy as np

from grasppanda.evaluation.graspnet1b.evaluator import GraspNet1BEvaluator
from grasppanda.evaluation.graspnet1b.frame import evaluate_frame

TIP = 0.1124
out, scenes, runs = Path(sys.argv[1]), sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
out.mkdir(parents=True, exist_ok=True)
evaluator = GraspNet1BEvaluator()
protocol, camera, frame = evaluator.constants, "realsense", 0


def hand(t_table_camera, g):
    """Panda hand (z approach, y closing) whose finger tips reach the tip of the grasp."""
    r = t_table_camera[:3, :3] @ g[4:13].reshape(3, 3)
    x, y = r[:, 0] / np.linalg.norm(r[:, 0]), r[:, 1]
    y = y - x * (x @ y)
    y /= np.linalg.norm(y)
    m = np.eye(4)
    m[:3, :3] = np.stack([np.cross(y, x), y, x], 1)
    m[:3, 3] = t_table_camera[:3, :3] @ g[13:16] + t_table_camera[:3, 3] + (g[3] - TIP) * x
    return m


cache = evaluator._open_cache()
root = Path(evaluator.data_root)
for scene in map(int, scenes.split(",")):
    truth = evaluator.truth(str(root), scene, camera, cache, protocol)
    poses, table = truth.frame(frame)
    folder = root / "scenes" / f"scene_{scene:04d}" / camera
    to_table = np.load(folder / "cam0_wrt_table.npy") @ np.load(folder / "camera_poses.npy")[frame]
    data = {
        "ids": np.array([a.object_id for a in truth.objects]),
        "poses": np.array([to_table @ p for p in poses]),
        "camera": to_table,
    }
    line = []
    for name, folder in runs.items():
        prediction = np.load(Path(folder) / f"scene_{scene:04d}" / camera / f"{frame:04d}.npy")
        result = evaluate_frame(prediction, truth.objects, poses, table, protocol)
        top = result.ranking[: protocol.top_k]
        rows = prediction[result.kept[top]].astype(np.float64)
        data[f"{name}_hand"] = np.array([hand(to_table, g) for g in rows])
        data[f"{name}_width"], data[f"{name}_score"] = rows[:, 1], rows[:, 0]
        data[f"{name}_friction"] = result.friction[top]
        data[f"{name}_owner"] = result.kept_owner[top]
        good = result.friction[top]
        line.append(f"{name} {int(((good > 0) & (good <= 0.8)).sum())}/{len(top)}")
    np.savez_compressed(out / f"scene_{scene:04d}.npz", **data)
    print(scene, len(data["ids"]), " ".join(line), flush=True)
