"""Surface points of the ShapeNet objects for the evaluation of DexGraspNet 2.0.

    python make_surface_points.py MODELS OUT SCENES [SCENES ...]

``src/eval/evaluate_dexterous.py`` reads ``<object>/surface_points_1000.npy`` (float32, 1000 x 3,
object frame, meters) to check that the hand does not penetrate the scene before the grasp. The
dataset has these files for the GraspNet-1Billion objects and not for the ShapeNet objects.

The points are a farthest point sample of 10,000 area-uniform points on the mesh that the
simulator loads (``scaled.obj``). The released files of the GraspNet-1Billion objects have the point
spacing of this sampling. MODELS is ``acronym/meshes/models`` of the dataset, SCENES the folders of the test
scenes. Existing files are kept.
"""

import argparse
import zlib
from pathlib import Path

import numpy as np
import pytorch3d.ops
import pytorch3d.structures
import torch
import trimesh


def sample(path: Path, seed: int, dense: int = 10000, count: int = 1000) -> np.ndarray:
    mesh = trimesh.load(path, process=False, force="mesh")
    torch.manual_seed(seed)
    surface = pytorch3d.structures.Meshes(
        torch.tensor(np.asarray(mesh.vertices), dtype=torch.float)[None],
        torch.tensor(np.asarray(mesh.faces), dtype=torch.long)[None],
    )
    cloud = pytorch3d.ops.sample_points_from_meshes(surface, num_samples=dense)
    points = pytorch3d.ops.sample_farthest_points(cloud, K=count, random_start_point=True)[0]
    return points[0].numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("scenes", type=Path, nargs="+")
    args = parser.parse_args()
    objects = set()
    for folder in args.scenes:
        for path in folder.glob("*.npz"):
            objects |= set(np.load(path, allow_pickle=True)["arr_0"][None][0])
    for name in sorted(objects):
        path = args.out / name / "surface_points_1000.npy"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            seed = zlib.crc32(name.encode()) % 2**31
            np.save(path, sample(args.models / name / "scaled.obj", seed))
    print(f"surface points of {len(objects)} objects")


if __name__ == "__main__":
    main()
