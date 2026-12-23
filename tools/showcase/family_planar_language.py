"""Picture of the planar and language-conditioned family: a prompt, one object, one rectangle.

    python family_planar_language.py view    WORK --models DIR
    python family_planar_language.py predict WORK --code DIR --weights FILE --clip FILE
    python family_planar_language.py picture WORK --models DIR --views top --out DIR

``view`` renders a tabletop as a color image and a depth map. ``predict`` runs the released
CROG model on that color image with the steps of the project's own test loop; it needs the
environment of that project and no renderer. ``picture`` lifts the best rectangle with the
rendered depth and draws it, with the gripper that it stands for, in a path-traced view of the
same table. The rectangle is projected: it covers exactly the surfaces it covers in the input.

WORK holds the files that the three steps exchange. ``--models`` is a folder of the 88
GraspNet-1Billion objects as ``000.glb`` … ``087.glb``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

#: The side of the picture that faces the viewer, in radians around z.
AZIMUTH = np.radians(-37)

#: (object, to the right, away from the viewer, height, turn and tilt in degrees). Meters.
TABLE = [
    (5, 0.005, -0.110, 0, 62, 0),
    (7, -0.165, -0.040, 0, 120, 0),
    (13, -0.105, -0.145, 0, 40, 0),
    (15, 0.150, -0.105, 0, 25, 0),
    (12, 0.020, 0.030, 0, 0, 0),
    (44, -0.090, 0.085, 0, 100, -90),
    (2, 0.005, 0.140, 0, 50, 0),
    (8, 0.175, 0.080, 0, 15, 0),
]

#: Input cameras: elevation in degrees, distance, vertical field of view.
VIEWS = {"top": (89.9, 0.85, 0.75), "steep": (68, 0.85, 0.75), "oblique": (50, 0.85, 0.75)}
SIZE = (640, 480)
INSERT = 0.018  # how far the finger tips pass the surface at the center of the rectangle


def world(right, away):
    """A point of the table from its place as the viewer sees it."""
    front = np.array([np.cos(AZIMUTH), np.sin(AZIMUTH)])
    return right * np.array([-front[1], front[0]]) - away * front


def build(stage, models: Path):
    import trimesh
    from scipy.spatial.transform import Rotation

    for number, right, away, up, turn, tilt in TABLE:
        path = models / f"{number:03d}.glb"
        m = np.eye(4)
        m[:3, :3] = Rotation.from_euler(
            "xz", [np.radians(tilt), AZIMUTH + np.radians(turn)]
        ).as_matrix()
        v = (
            trimesh.load(path, force="mesh", process=False, skip_materials=True).vertices
            @ m[:3, :3].T
        )
        middle = (v.min(0) + v.max(0)) / 2
        m[:3, 3] = [*(world(right, away) - middle[:2]), up - v[:, 2].min()]
        stage.mesh(path, m)


def input_camera(name):
    """Eye, target and OpenCV camera-to-world matrix of an input view."""
    from stage import look_at

    elevation, distance, fov = VIEWS[name]
    e, at = np.radians(elevation), np.array([0, 0, 0.02])
    eye = at + distance * np.array(
        [np.cos(e) * np.cos(AZIMUTH), np.cos(e) * np.sin(AZIMUTH), np.sin(e)]
    )
    m = look_at(eye, at)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([-m[:3, 1], -m[:3, 2], m[:3, 0]], 1)
    pose[:3, 3] = eye
    return eye, at, fov, pose


def view(a):
    from stage import Stage, tone

    stage = Stage(64)
    build(stage, a.models)
    for name in VIEWS:
        eye, at, fov, pose = input_camera(name)
        stage.camera(name, 2 * SIZE[0], 2 * SIZE[1], fov, eye, at)
        rgb = tone(stage._hdr(name), stage.look["exposure"])
        depth = -np.asarray(stage.cameras[name].get_picture("Position"))[..., 2]
        rgb = Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
        rgb.resize(SIZE, Image.LANCZOS).save(a.work / f"{name}_rgb.png")
        focal = SIZE[1] / 2 / np.tan(fov / 2)
        np.savez_compressed(
            a.work / f"{name}_depth.npz",
            depth=depth[::2, ::2].astype(np.float32),
            pose=pose,
            focal=focal,
        )


def predict(a):
    """The steps of the project's own test loop, on one image and one sentence at a time."""
    import cv2
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(a.code.resolve()))
    import utils.config as config
    from model import build_crog
    from utils.dataset import tokenize
    from utils.grasp_eval import detect_grasps

    args = config.load_cfg_from_cfg_file(str(a.code / "config/OCID-VLG/crog_multiple_r50.yaml"))
    args.clip_pretrain = str(a.clip)
    model, _ = build_crog(args)
    state = torch.load(a.weights, map_location="cpu")["state_dict"]
    model.load_state_dict({k.replace("module.", "", 1): v for k, v in state.items()}, strict=True)
    model = model.to(a.device).eval()
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    side, out = args.input_size, []
    for name in a.views.split(","):
        image = np.asarray(Image.open(a.work / f"{name}_rgb.png").convert("RGB"))
        h, w = image.shape[:2]
        scale = min(side / h, side / w)
        bias = [(side - w * scale) / 2, (side - h * scale) / 2]
        m = np.array([[scale, 0, bias[0]], [0, scale, bias[1]]], np.float32)
        back = cv2.invertAffineTransform(m)
        x = cv2.warpAffine(
            image, m, (side, side), flags=cv2.INTER_CUBIC, borderValue=(mean * 255).tolist()
        )
        x = (
            torch.from_numpy(((x / 255.0 - mean) / std).transpose(2, 0, 1))
            .float()[None]
            .to(a.device)
        )
        for sentence in a.prompt.split(","):
            word = tokenize(sentence, args.word_len, True).to(a.device)
            with torch.no_grad():
                heads, _ = model(x, word)
            heads = [torch.sigmoid(v) if k in (0, 1, 4) else v for k, v in enumerate(heads)]
            heads = [
                F.interpolate(v, size=(side, side), mode="bicubic", align_corners=True)
                for v in heads
            ]
            heads = [
                cv2.warpAffine(v[0, 0].cpu().numpy(), back, (w, h), flags=cv2.INTER_CUBIC)
                for v in heads
            ]
            mask = heads[0] > 0.35
            grasps, _ = detect_grasps(*heads[1:], num_grasps=5)
            quality = [float(heads[1][int(g[1]), int(g[0])]) for g in grasps]
            slug = sentence.lower().replace(" ", "_")
            Image.fromarray(mask.astype(np.uint8) * 255).save(a.work / f"{name}_{slug}_mask.png")
            out.append(
                {
                    "view": name,
                    "prompt": sentence,
                    "image_size": [w, h],
                    "mask_pixels": int(mask.sum()),
                    "rectangles_x_y_opening_jaw_degrees": [
                        [round(float(v), 3) for v in g] for g in grasps
                    ],
                    "quality": [round(q, 4) for q in quality],
                    "angle": "counterclockwise in the image, of the direction in which the fingers close",
                }
            )
    (a.work / "predictions.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(out), "predictions")


def lift(prediction, depth, focal, pose):
    """Pose of the gripper and its opening in meters, for the best rectangle.

    A planar grasp has no depth and no tilt of its own. The gripper comes along the axis of the
    camera, and its tips go ``INSERT`` past the surface that the depth map has at the center.
    """
    from stage import TIP

    x, y, opening, _, angle = prediction["rectangles_x_y_opening_jaw_degrees"][0]
    w, h = prediction["image_size"]
    z = float(np.median(depth[int(y) - 2 : int(y) + 3, int(x) - 2 : int(x) + 3]))
    a = np.radians(angle)
    hand = np.eye(4)
    hand[:3, 2] = pose[:3, 2]
    hand[:3, 1] = pose[:3, :3] @ [np.cos(a), -np.sin(a), 0]
    hand[:3, 0] = np.cross(hand[:3, 1], hand[:3, 2])
    surface = (
        pose[:3, :3] @ (np.array([(x - w / 2) / focal, (y - h / 2) / focal, 1]) * z) + pose[:3, 3]
    )
    hand[:3, 3] = surface + (INSERT - TIP) * hand[:3, 2]
    return hand, opening * z / focal


def project(image, points, valid, prediction, depth, focal, pose):
    """Paint the predicted rectangle on the surfaces that the input camera saw."""
    from scipy.ndimage import map_coordinates

    w, h = prediction["image_size"]
    p = (points - pose[:3, 3]) @ pose[:3, :3]
    u, v = p[..., 0] / p[..., 2] * focal + w / 2, p[..., 1] / p[..., 2] * focal + h / 2
    seen = map_coordinates(depth, [v - 0.5, u - 0.5], order=1, mode="nearest")
    valid = valid & (np.abs(seen - p[..., 2]) < 0.012)
    x, y, opening, jaw, angle = prediction["rectangles_x_y_opening_jaw_degrees"][0]
    a = np.radians(angle)
    along = (u - x) * np.cos(a) - (v - y) * np.sin(a)
    across = (u - x) * np.sin(a) + (v - y) * np.cos(a)
    side, end = opening / 2 - np.abs(along), jaw / 2 - np.abs(across)  # pixels to the border
    inside = (side > 0) & (end > 0) & valid
    border = inside & ((end < 1.5) | (side < 3.4))
    tint = np.where(border, 1.0, np.where(inside, 0.40, 0.0))[..., None]
    orange = np.array([0xE8, 0x64, 0x1B]) / 255
    alpha = tint + image[..., 3:] * (1 - tint)
    color = orange * tint + image[..., :3] * image[..., 3:] * (1 - tint)
    return np.concatenate([color / np.maximum(alpha, 1e-6), alpha], -1)


def feather(image, share=0.07):
    """Let the shadows end before the border of the picture; no object is that close to it."""
    h, w = image.shape[:2]
    y, x = (np.minimum(np.arange(n), np.arange(n)[::-1]) / (share * h) for n in (h, w))
    t = np.clip(np.minimum(y[:, None], x[None]), 0, 1)
    image[..., 3] *= t * t * (3 - 2 * t)
    return image


def picture(a):
    from stage import ORANGE, TIP, Stage, look_at, shrink

    file = json.loads((a.work / "predictions.json").read_text())
    name = a.views.split(",")[0]
    prediction = next(p for p in file if p["view"] == name and p["prompt"] == a.prompt)
    z = np.load(a.work / f"{name}_depth.npz")
    camera = z["depth"], float(z["focal"]), z["pose"]
    hand, opening = lift(prediction, *camera)
    print("opening", round(opening, 4), "tips", np.round(hand[:3, 3] + TIP * hand[:3, 2], 4))
    at = np.array([*world(*a.at[:2]), a.at[2]])
    e, d = np.radians(a.elevation), a.distance
    az = AZIMUTH + np.radians(a.turn)
    eye = at + d * np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
    a.out.mkdir(parents=True, exist_ok=True)
    for theme in a.themes.split(","):
        stage = Stage(a.spp, theme=theme)
        build(stage, a.models)
        stage.grasp(hand, opening, ORANGE, radius=0.0046, glow=0.5, finger=0.052, stem=0.060)
        stage.camera("main", 1400 * a.scale, 1050 * a.scale, a.fov, eye, at)
        image = stage.shoot("main")
        stage._hdr("main")
        view = stage.cameras["main"]
        points = np.asarray(view.get_picture("Position"))[..., :3]
        ids = np.asarray(view.get_picture("Segmentation"))[..., 1]
        marks = [m.per_scene_id for m in stage.marks]
        m = look_at(eye, at)
        # the picture has x right, y up, z back; the camera pose has x forward, y left, z up
        points = points @ np.stack([-m[:3, 1], m[:3, 2], -m[:3, 0]], 0) + m[:3, 3]
        image = project(image, points, (ids > 0) & ~np.isin(ids, marks), prediction, *camera)
        image = shrink(image, a.scale) if a.scale > 1 else image
        image = Image.fromarray((np.clip(feather(image), 0, 1) * 255 + 0.5).astype(np.uint8))
        image.save(a.out / f"planar_language_{theme}.png", optimize=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("step", choices=["view", "predict", "picture"])
    ap.add_argument("work", type=Path)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--code", type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument(
        "--clip", type=Path, help="CLIP RN50.pt, which the constructor of the model reads"
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--views", default="top,steep,oblique")
    ap.add_argument("--prompt", default="Grab the banana")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--themes", default="light,dark")
    ap.add_argument("--spp", type=int, default=96)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--at", type=float, nargs=3, default=[0.0, -0.01, 0.055])
    ap.add_argument("--elevation", type=float, default=34)
    ap.add_argument("--turn", type=float, default=0)
    ap.add_argument("--distance", type=float, default=1.33)
    ap.add_argument("--fov", type=float, default=0.31)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    {"view": view, "predict": predict, "picture": picture}[a.step](a)


if __name__ == "__main__":
    main()
