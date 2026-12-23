"""Object models of GraspNet-1Billion for SAPIEN: a textured mesh and convex parts.

    python objects.py MODELS OUT 12,25,68

MODELS is the folder ``models/`` of the dataset. For each object id the script writes
``<id>.glb`` (the textured model) and ``<id>_parts.obj`` (its convex decomposition, for the
simulation of ``film_log.py``), with three digits. Existing files are kept.
"""

import argparse
from pathlib import Path

import coacd
import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("ids")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for number in map(int, a.ids.split(",")):
        source, name = a.models / f"{number:03d}", f"{number:03d}"
        if not (a.out / f"{name}.glb").exists():
            trimesh.load(source / "textured.obj").export(a.out / f"{name}.glb")
        if not (a.out / f"{name}_parts.obj").exists():
            mesh = trimesh.load(source / "nontextured_simplified.ply", force="mesh")
            mesh = mesh.simplify_quadric_decimation(face_count=20000)
            parts = coacd.run_coacd(
                coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.04, max_convex_hull=24
            )
            whole = trimesh.Scene([trimesh.Trimesh(np.array(v), np.array(f)) for v, f in parts])
            whole.export(a.out / f"{name}_parts.obj")
        print(name, flush=True)


if __name__ == "__main__":
    main()
