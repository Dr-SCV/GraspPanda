# Rendered pictures

The scripts of this folder render the pictures and the film of the README and of the
documentation with [SAPIEN](https://sapien.ucsd.edu) 3. The docstring of each script gives its
command and its input files.

| Script | Output |
|---|---|
| `film_log.py`, `film.py`, `encode.py` | The film: simulation of one pick per detector, its frames, and the video and the pictures made from them. `film.json` lists the picks |
| `predict_frames.py`, `compare_data.py`, `compare.py` | One frame of GraspNet-1Billion with the grasps of each detector |
| `stages_data.py`, `stages.py` | Stages of GSNet from the point cloud to the grasps |
| `family_*.py`, `log_clutter.py` | One scene per task family |
| `stage.py`, `family.py` | Light, camera, materials and grippers shared by the scripts |

## Requirements

- `pip install sapien==3.0.3 trimesh imageio-ffmpeg`, in an environment with NumPy, SciPy and
  Pillow, and a GPU with ray tracing for SAPIEN.
- GraspPanda and a CUDA GPU for `predict_frames.py`, `compare_data.py` and `stages_data.py`.
- The object models of GraspNet-1Billion, converted with `objects.py`. It also needs
  `pip install coacd fast-simplification`.
- The Franka arm of [ManiSkill](https://github.com/mani-skill/ManiSkill)
  (`mani_skill/assets/robots/panda/panda_v2.urdf`) for the film.
- The assets of the other scenes, which each docstring names. They keep the licenses of their
  sources ([THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)).

## The film

```bash
# grasps of each detector on a frame
python tools/showcase/compare_data.py SCENES 105,115 finegrasp=PREDICTIONS gsnet=PREDICTIONS
python tools/showcase/objects.py $GRASPPANDA_DATA/graspnet1b/models MESHES OBJECT_IDS
# for each pick of film.json, with its scene, detector, yaw and first frame
python tools/showcase/film_log.py SCENES/scene_0105.npz finegrasp TURNS/turn1 --yaw 90 --meshes MESHES --urdf panda_v2.urdf
python tools/showcase/film.py TURNS/turn1 FRAMES --first 83 --meshes MESHES --urdf panda_v2.urdf
# after the frames of all picks
python tools/showcase/encode.py FRAMES film-light.mp4 --cues tools/showcase/film.json
```

`PREDICTIONS` is a folder in the layout that `grasppanda test` writes. For RNGNet it is
`out/realsense/dump` of its [reproduction](../../reproductions/parallel_jaw/rngnet/).
`film.json` holds the scene, its yaw, the rank of the executed grasp and the first frame of each pick.
