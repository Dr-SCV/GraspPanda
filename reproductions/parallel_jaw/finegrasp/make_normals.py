"""Normal maps of the GraspNet-1Billion test split for the dataset loader of FineGrasp.

    python make_normals.py GRASPNET1B OUT [--workers 8]

The loader (robo_orchard_lab/dataset/graspnet1b/ecograsp1b_dataset.py) reads
``scenes/<scene>/realsense/normal/<frame>.npy`` and divides it by 255. The maps are not
released. This script computes them from the depth images with the estimator of equation 5 of
the paper, the cross product of the two tangents of the organized cloud, with the sign that
points towards the camera. The maps are stored as ``uint8((n + 1) / 2 * 255)``
(``normal_image`` of tools/oracle/finegrasp_reference.py).

OUT/scenes receives the selected scenes. Every file except the normal maps is a symbolic link to
GRASPNET1B. The maps of the 23,040 frames take 64 GB. Existing maps are kept.
"""

import argparse
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.io
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.oracle.finegrasp_reference import normal_image

CAMERA = "realsense"


def write_scene(root: Path, out: Path, scene: int) -> int:
    source = root / "scenes" / f"scene_{scene:04d}"
    target = out / "scenes" / source.name
    (target / CAMERA / "normal").mkdir(parents=True, exist_ok=True)
    for folder in (Path(), Path(CAMERA)):
        for entry in (source / folder).iterdir():
            link = target / folder / entry.name
            if entry.name not in (CAMERA, "normal") and not os.path.lexists(link):
                link.symlink_to(entry.resolve())
    for frame in range(256):
        path = target / CAMERA / "normal" / f"{frame:04d}.npy"
        if path.exists():
            continue
        meta = scipy.io.loadmat(source / CAMERA / "meta" / f"{frame:04d}.mat")
        normals = normal_image(
            np.array(Image.open(source / CAMERA / "depth" / f"{frame:04d}.png")),
            np.asarray(meta["intrinsic_matrix"], dtype=np.float64),
            float(meta["factor_depth"].reshape(-1)[0]),
        )
        partial_file = path.with_suffix(".tmp.npy")
        np.save(partial_file, normals)
        partial_file.replace(path)
    return scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="GraspNet-1Billion folder")
    parser.add_argument("out", type=Path, help="folder with the normal maps and the links")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scenes", default="100-189", metavar="A-B")
    args = parser.parse_args()
    first, last = map(int, args.scenes.split("-"))
    with Pool(args.workers) as pool:
        work = partial(write_scene, args.root.resolve(), args.out.resolve())
        for scene in pool.imap_unordered(work, range(first, last + 1)):
            print(f"scene_{scene:04d}", flush=True)


if __name__ == "__main__":
    main()
