"""Depth restoration: a scene with glass, the depth of a simulated sensor and the restored depth.

    python family_depth_restoration.py sensor  WORK --models DIR
    python family_depth_restoration.py restore WORK --method cdm --code DIR --weights FILE
    python family_depth_restoration.py maps    WORK --method cdm --out DIR
    python family_depth_restoration.py picture WORK --models DIR --out DIR

``sensor`` renders the color image and simulates an active stereo camera with ray-traced
infrared images. 80 % of the infrared rays pass the glass unchanged, which is a setting of the
script. ``restore`` runs a released model with the code of its project; it needs
the environment of that project and no renderer. ``maps`` colors both depth maps. ``picture``
renders the scene from the same camera for a light and for a dark page.

WORK holds the files that the steps exchange. ``--models`` is a folder of the 88
GraspNet-1Billion objects as ``000.glb`` … ``087.glb``; the glasses are made here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PAGE = {"light": "#e9eff6", "dark": "#181e25"}
RAMP = ["#27405d", "#5b86b5", "#eff4fa"]  # near to far on a light page
WIDTH, HEIGHT = 1400, 1050
EYE, AT, FOV = [0.86, -0.40, 0.47], [0.0, 0.0, 0.088], 0.37

#: Glasses as closed profiles (radius, height) in millimeters, from the axis under the foot, up
#: the outer wall, over the rim and down the inner wall. Corners are rounded afterwards.
PROFILES = {
    "wine": [
        (0, 0),
        (33, 0),
        (35, 1.5),
        (30, 4),
        (12, 7),
        (5, 14),
        (4.2, 30),
        (4.4, 62),
        (7, 76),
        (26, 88),
        (38, 108),
        (41, 130),
        (37, 158),
        (32, 182),
        (29.6, 182),
        (34, 158),
        (38, 130),
        (35, 109),
        (24, 92),
        (9, 82),
        (0, 80),
    ],
    "tumbler": [(0, 0), (31, 0), (34, 3), (39, 92), (36, 92), (31.5, 12), (28, 9), (0, 9)],
    "bottle": [
        (0, 5),
        (24, 5),
        (30, 0),
        (37, 1),
        (38, 8),
        (38, 118),
        (35, 142),
        (18, 166),
        (14, 182),
        (14, 214),
        (17, 215),
        (17, 226),
        (10.5, 226),
        (10.5, 184),
        (14, 164),
        (31, 139),
        (34.5, 118),
        (34.5, 11),
        (0, 11),
    ],
    "bowl": [
        (0, 3),
        (24, 3),
        (26, 0),
        (30, 0),
        (32, 6),
        (56, 26),
        (72, 56),
        (69, 57),
        (53, 29.5),
        (30, 10.5),
        (0, 9),
    ],
}

#: (glass, to the right, away from the viewer)
GLASSES = [
    ("bottle", -0.092, 0.070),
    ("wine", 0.012, 0.035),
    ("tumbler", -0.045, -0.070),
    ("bowl", 0.102, -0.045),
]

#: (object, to the right, away from the viewer, height, turn in degrees)
SOLIDS = [(16, 0.098, 0.095, 0.0, 0), (13, 0.102, -0.045, 0.011, 30), (12, -0.145, -0.030, 0.0, 60)]

#: Share of the infrared rays that the glass reflects or bends; the others pass unchanged.
GLASS_IN_INFRARED = 0.2

FRONT = np.array(EYE[:2]) - np.array(AT[:2])
FRONT = FRONT / np.linalg.norm(FRONT)


def world(right, away):
    """A point of the table from its place as the viewer sees it."""
    return right * np.array([-FRONT[1], FRONT[0]]) - away * FRONT


def lathe(profile, turns=256, rounds=4):
    """Vertices, faces and smooth normals of a surface of revolution, in meters."""
    p = np.asarray(profile, float) / 1000
    for _ in range(rounds):  # corner cutting; the two ends on the axis stay
        q = np.stack([0.75 * p[:-1] + 0.25 * p[1:], 0.25 * p[:-1] + 0.75 * p[1:]], 1).reshape(-1, 2)
        p = np.concatenate([p[:1], q[1:-1], p[-1:]])
    t = np.gradient(p, axis=0)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    n[0], n[-1] = (0, -1), (0, 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    a = np.linspace(0, 2 * np.pi, turns, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    v = np.concatenate([p[:, None, :1] * ring, np.repeat(p[:, None, 1:], turns, 1)], -1).reshape(
        -1, 3
    )
    m = np.concatenate([n[:, None, :1] * ring, np.repeat(n[:, None, 1:], turns, 1)], -1).reshape(
        -1, 3
    )
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(turns), indexing="ij")
    k = (j + 1) % turns
    a, b, c, d = i * turns + j, i * turns + k, (i + 1) * turns + k, (i + 1) * turns + j
    f = np.concatenate(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    )
    return v, f, m


def studio(theme, spp, depth=16):
    """A stage lit by large glowing cards: their light passes the glass, and the glass shows them."""
    import stage as studio_module

    look = {
        "light": {
            "floor": "#eceff3",
            "ambient": [0.27, 0.285, 0.315],
            "shadow": (0.09, 0.14, 0.22),
        },
        "dark": {
            "floor": "#10151b",
            "ambient": [0.030, 0.036, 0.046],
            "shadow": (0.02, 0.025, 0.035),
        },
    }[theme]
    studio_module.LOOKS["glass"] = {**look, "exposure": 1.0, "strength": 1.0, "lights": []}
    s = studio_module.Stage(spp, depth, "glass")
    # (right, away, up), (half width, half height), color, radiance; zero makes a black card,
    # which gives clear glass its dark contour on a light page.
    cards = {
        "light": [
            ((0.9, -0.9, 1.5), (0.26, 0.26), "#fff4e6", 62.0),
            ((-1.2, -0.2, 0.9), (0.22, 0.60), "#ffffff", 7.0),
            ((0.0, 0.3, 2.4), (0.6, 0.5), "#ffffff", 5.0),
            ((-0.95, 0.55, 0.45), (0.25, 0.45), "#000000", 0.0),
            ((0.95, 0.55, 0.45), (0.25, 0.45), "#000000", 0.0),
        ],
        "dark": [
            ((0.9, -0.9, 1.4), (0.30, 0.34), "#ffeeda", 20.0),
            ((-1.2, 0.1, 0.9), (0.20, 0.80), "#dbe9ff", 14.0),
            ((1.1, 0.9, 0.8), (0.16, 0.70), "#cfe2ff", 14.0),
            ((0.0, 0.5, 2.2), (0.5, 0.4), "#ffffff", 6.0),
        ],
    }[theme]
    s.cards, s.glasses = [], []
    for (right, away, up), half, color, glow in cards:
        m = studio_module.look_at([*world(right, away), up], [0, 0, 0.1])
        c = studio_module.linear(color) * glow
        surface = studio_module.R.RenderMaterial(
            emission=[*map(float, c), 1.0], base_color=[0, 0, 0, 1]
        )
        s.cards.append(s.box([0.004, *half], m, surface))
        s.subjects.pop()  # the lights stay when the subjects are taken away
    return s


def build(s, models):
    import trimesh
    from scipy.spatial.transform import Rotation
    from stage import R

    for name, right, away in GLASSES:
        tint = [0.80, 0.90, 0.96] if name == "bottle" else [0.97, 0.985, 0.99]
        glass = R.RenderMaterial(
            base_color=[*tint, 1], roughness=0.0, specular=0.0, transmission=1.0, ior=1.5
        )
        m = np.eye(4)
        m[:3, 3] = [*world(right, away), 0.0012]
        v, f, n = lathe(PROFILES[name])
        s.glasses.append(s.triangles(v, f, glass, m, n))
    for number, right, away, up, turn in SOLIDS:
        path = Path(models) / f"{number:03d}.glb"
        m = np.eye(4)
        m[:3, :3] = Rotation.from_euler("z", np.radians(turn)).as_matrix()
        v = (
            trimesh.load(path, force="mesh", process=False, skip_materials=True).vertices
            @ m[:3, :3].T
        )
        m[:3, 3] = [*(world(right, away) - (v.min(0) + v.max(0))[:2] / 2), up - v[:, 2].min()]
        s.mesh(path, m)


def untone(color):
    """Scene radiance that the tone curve maps to a page color."""
    from scipy.optimize import fsolve
    from stage import tone

    target = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return fsolve(
        lambda x: tone(np.abs(x)[None].astype(np.float64), 1.0)[0] - target, target**2 + 0.05
    )


def shoot(s, name, page):
    """RGBA in which the bare table has the color of the page.

    Glass shows the table behind it, so a transparent floor is not enough: the radiance is
    scaled, pixel by pixel, by the factor that turns the empty table into the page color.
    """
    from scipy.ndimage import gaussian_filter
    from stage import tone

    full = s._hdr(name)
    ids = np.asarray(s.cameras[name].get_picture("Segmentation"))[..., 1]
    empty = s._empty(name)
    empty = np.stack([gaussian_filter(empty[..., k], 12) for k in range(3)], -1)
    gain = np.abs(untone(page)) / np.maximum(empty, 1e-6)
    color = tone(full * gain, 1.0)
    out = np.concatenate([color, np.ones_like(color[..., :1])], -1).astype(np.float32)
    floor = ids == s.floor.per_scene_id
    back = np.array([int(page[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    # color = alpha * ink + (1 - alpha) * page, with dark ink for shadows and white for caustics
    d = (color - back).mean(-1)
    ink = np.where((d < 0)[..., None], np.array(s.look["shadow"], np.float32), 1.0)
    alpha = np.clip(np.abs(d) - np.where(d < 0, 0.004, 0.02), 0, None) / np.maximum(
        np.abs((ink - back).mean(-1)), 1e-3
    )
    out[floor] = np.concatenate([ink, np.clip(alpha, 0, 1)[..., None]], -1)[floor]
    return out


def feather(image, share=0.07):
    """Let the shadows end before the border of the picture; no object is that close to it."""
    h, w = image.shape[:2]
    y, x = (np.minimum(np.arange(n), np.arange(n)[::-1]) / (share * h) for n in (h, w))
    t = np.clip(np.minimum(y[:, None], x[None]), 0, 1)
    image[..., 3] *= t * t * (3 - 2 * t)
    return image


def picture(a):
    from stage import shrink

    for theme in a.themes.split(","):
        s = studio(theme, a.spp)
        build(s, a.models)
        s.camera("main", WIDTH * a.scale, HEIGHT * a.scale, FOV, EYE, AT)
        image = shoot(s, "main", PAGE[theme])
        image = shrink(image, a.scale) if a.scale > 1 else image
        image = Image.fromarray((np.clip(feather(image), 0, 1) * 255 + 0.5).astype(np.uint8))
        a.out.mkdir(parents=True, exist_ok=True)
        image.save(a.out / f"depth_restoration_{theme}.png", optimize=True)


def sensor(a):
    """Color image, true depth and the depth of a simulated active stereo camera, one viewpoint."""
    import cv2
    import sapien
    from sapien.sensor import StereoDepthSensor, StereoDepthSensorConfig
    from stage import R, look_at, pose, tone

    width, height = 1280, 960
    s = studio("light", a.spp)
    build(s, a.models)
    s.camera("main", width, height, FOV, EYE, AT)
    empty, full = s._empty("main"), s._hdr("main")
    depth = -np.asarray(s.cameras["main"].get_picture("Position"))[..., 2]
    ids = np.asarray(s.cameras["main"].get_picture("Segmentation"))[..., 1]
    rgb = np.clip(
        tone(full * 0.62 * np.abs(untone(PAGE["light"])).mean() / empty.mean(), 1.0), 0, 1
    )
    Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(a.work / "rgb.png")

    config = StereoDepthSensorConfig("D435")
    focal = height / 2 / np.tan(FOV / 2)
    config.rgb_resolution = (width, height)
    config.rgb_intrinsic = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    ir = (1280, 960)
    f = (
        0.66 * focal * ir[0] / width
    )  # wider than the color camera: matching loses a band at the left
    config.ir_resolution = ir
    config.ir_intrinsic = np.array([[f, 0, ir[0] / 2], [0, f, ir[1] / 2], [0, 0, 1]])
    config.trans_pose_l = sapien.Pose([0, -0.015, 0])
    config.trans_pose_r = sapien.Pose([0, -0.065, 0])
    config.pose_rgb_irproj = sapien.Pose([0, -0.040, 0])
    config.active_light_fov = np.radians(60)
    config.min_depth, config.max_depth = 0.3, 2.5
    for entity in s.glasses:  # most of the infrared light goes straight through thin glass
        entity.find_component_by_type(R.RenderBodyComponent).visibility = GLASS_IN_INFRARED
    for card in s.cards:  # the room is dim in the infrared
        card.set_pose(sapien.Pose([0, 0, -400]))
    s.scene.set_ambient_light([0.02, 0.02, 0.02])
    R.set_ray_tracing_denoiser("none")
    mount = sapien.Entity()
    s.scene.add_entity(mount)
    mount.set_pose(pose(look_at(EYE, AT)))
    camera = StereoDepthSensor(config, mount, sapien.Pose())
    s.scene.update_render()
    camera.take_picture()
    camera.compute_depth()
    measured = np.nan_to_num(np.asarray(camera.get_depth(), np.float32), posinf=0, neginf=0)
    # the usual last step of semi-global matching: drop islands of deviating disparity
    disparity = np.where(measured > 0, f * 0.05 / np.maximum(measured, 1e-3), 0)
    fixed = (disparity * 16).astype(np.int16)
    cv2.filterSpeckles(fixed, 0, 800, 2 * 16)
    measured = np.where(fixed > 0, measured, 0).astype(np.float32)
    infrared = np.asarray(camera._cam_ir_l.get_picture("Color"))[..., 0]
    Image.fromarray((np.clip(infrared, 0, 1) * 255).astype(np.uint8)).save(a.work / "infrared.png")
    glass = np.isin(ids, [entity.per_scene_id for entity in s.glasses])
    np.savez_compressed(
        a.work / "sensor.npz",
        depth=measured,
        true=depth.astype(np.float32),
        glass=glass,
        floor=ids == s.floor.per_scene_id,
        focal=focal,
    )
    Image.fromarray((measured * 1000 + 0.5).astype(np.uint16)).save(a.work / "depth.png")


def restore(a):
    """Run the released model with the functions of its own project."""
    import os

    work, weights = a.work.resolve(), str(a.weights.resolve())
    rgb = np.asarray(Image.open(work / "rgb.png").convert("RGB"))
    depth = np.asarray(Image.open(work / "depth.png")).astype(np.float32) / 1000
    if a.method == "cdm":
        sys.path.insert(0, str((a.code / "cdm").resolve()))
        import infer

        model = infer.load_model("vitl", weights)
        inverse = np.where(depth > 0, 1 / np.maximum(depth, 1e-3), 0).astype(np.float32)
        out = 1 / model.infer_image(rgb, inverse, input_size=a.input_size)
    else:
        sys.path.insert(0, str(a.code.resolve()))
        os.chdir(a.code)
        from inference import Inferencer

        file = work / "dfnet.yaml"
        file.write_text(
            Path("configs/inference.yaml").read_text().replace("stats/checkpoint.tar", weights)
        )
        size = (depth.shape[1], depth.shape[0])
        out, _ = Inferencer(str(file)).inference(rgb.astype(np.float32), depth, target_size=size)
    np.save(work / f"restored_{a.method}.npy", np.asarray(out, np.float32))
    z = np.load(work / "sensor.npz")
    report = {}
    for name, d in (("sensor", z["depth"]), ("restored", out)):
        m = z["glass"] & (d > 0)
        e = np.abs(d - z["true"])[m]
        report[name] = {
            "glass_pixels_with_depth_pct": round(100 * float(m.sum() / z["glass"].sum()), 1),
            "glass_mean_error_mm": round(1000 * float(e.mean()), 1),
            "glass_median_error_mm": round(1000 * float(np.median(e)), 1),
        }
    (work / f"report_{a.method}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))


def maps(a):
    """Both depth maps on one slate ramp, nearest dark on a light page and light on a dark one."""
    z = {k: v[:-1, :-1] for k, v in np.load(a.work / "sensor.npz").items() if v.ndim == 2}
    restored = np.load(a.work / f"restored_{a.method}.npy")[:-1, :-1]  # no match in the last column
    near, far = (
        np.percentile(z["true"][~z["floor"]], 0.5) - 0.03,
        z["true"][~z["floor"]].max() + 0.12,
    )
    rgb = {
        c: np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)]) / 255
        for c in (*RAMP, *PAGE.values(), "#e8641b")
    }
    a.out.mkdir(parents=True, exist_ok=True)
    for theme in a.themes.split(","):
        # far surfaces end in the color of the page
        stops, at = (
            (RAMP, [0, 0.5, 1])
            if theme == "light"
            else ([*RAMP[::-1], PAGE["dark"]], [0, 0.45, 0.8, 1])
        )
        for name, depth in (("sensor", z["depth"]), ("restored", restored)):
            t = np.clip((depth - near) / (far - near), 0, 1)
            color = np.stack([np.interp(t, at, [rgb[s][k] for s in stops]) for k in range(3)], -1)
            share = {"light": 0.34, "dark": 0.46}[theme]
            color[depth <= 0] = (1 - share) * rgb[PAGE[theme]] + share * rgb["#e8641b"]
            image = Image.fromarray((np.clip(color, 0, 1) * 255 + 0.5).astype(np.uint8))
            image.resize((WIDTH, HEIGHT), Image.LANCZOS).save(
                a.out / f"depth_{name}_{theme}.png", optimize=True
            )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("step", choices=["sensor", "restore", "maps", "picture"])
    ap.add_argument("work", type=Path)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--method", default="cdm", choices=["cdm", "dfnet"])
    ap.add_argument("--code", type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--input-size", type=int, default=518, help="shorter side of the input of CDM")
    ap.add_argument("--themes", default="light,dark")
    ap.add_argument("--spp", type=int, default=128)
    ap.add_argument("--scale", type=int, default=2)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    {"sensor": sensor, "restore": restore, "maps": maps, "picture": picture}[a.step](a)


if __name__ == "__main__":
    main()
