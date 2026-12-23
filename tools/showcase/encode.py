"""Encode RGBA frames for the web.

    python encode.py FRAMES OUT.mp4 --width 1440 [--crf 27] [--poster 90 POSTER.webp]
    python encode.py FRAMES OUT.webp --width 960 --step 3 --cues film.json --names "#1b2430"

An ``.mp4`` holds the color in its upper half and the opacity in its lower half, because H.264
has no transparency; ``docs/javascripts/film.js`` puts them together. The color is premultiplied.
A ``.webp`` is an animated picture with transparency. Shadows fade out at the edge of the
frame. Without cues the film fades at both ends so that it can loop. ``--cues`` reads the turns of
the film from ``film.json``, each with the detector, the venue and the first frame: the last frame of a turn
fades into the next turn, and that of the last turn into the first. ``--names`` writes the name of
the detector into the picture in the given color, in Archivo.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
BLEND = 10  # frames of the fade between two turns
ARCHIVO = Path(__file__).parents[2] / "docs/assets/fonts/Archivo.var.woff2"


def ramp(n: int, width: int) -> np.ndarray:
    x = np.clip(np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5) / width, 0, 1)
    return (x * x * (3 - 2 * x)).astype(np.float32)


def floor(image: np.ndarray) -> np.ndarray:
    """Pixels of the floor: they all have the color of the shadow, the most frequent color of
    the half-transparent pixels."""
    seen = image[(image[..., 3] > 0.05) & (image[..., 3] < 0.6), :3]
    if not len(seen):
        return np.zeros(image.shape[:2], bool)
    return np.abs(image[..., :3] - np.median(seen, 0)).max(-1) < 0.03


def load(path: Path, size: tuple[int, int], fade: float, feather: float) -> np.ndarray:
    """Premultiplied RGBA in 0–1."""
    image = np.asarray(Image.open(path).convert("RGBA"), np.float32) / 255
    h, w = image.shape[:2]
    edge = ramp(w, int(feather * w)) * ramp(h, int(feather * w))[:, None]
    image[..., 3] *= np.where(floor(image) | (image[..., 3] < 0.05), edge, 1) * fade
    image[..., :3] *= image[..., 3:]
    channels = [Image.fromarray(image[..., c]).resize(size, Image.LANCZOS) for c in range(4)]
    return np.clip(np.stack([np.asarray(c) for c in channels], -1), 0, 1)


def straight(p: np.ndarray) -> Image.Image:
    a = p[..., 3:]
    return Image.fromarray(
        (
            np.concatenate([np.clip(p[..., :3] / np.maximum(a, 1e-4), 0, 1), a], -1) * 255 + 0.5
        ).astype(np.uint8)
    )


def lettering(size: int, weight: str):
    font = ImageFont.truetype(str(ARCHIVO), size)
    font.set_variation_by_name(weight)
    return font


def label(p: np.ndarray, cue: dict, color: str, strength: float) -> np.ndarray:
    """The premultiplied picture with the name and the venue of the detector at its left."""
    h, w = p.shape[:2]
    text = Image.new("L", (w, h))
    draw, x, y = ImageDraw.Draw(text), round(0.035 * w), round(0.60 * h)
    draw.text((x, y), cue["method"], 255, lettering(round(0.032 * w), "Bold"))
    draw.text((x, y + round(0.043 * w)), cue["venue"], 185, lettering(round(0.019 * w), "Regular"))
    cover = np.asarray(text, np.float32)[..., None] / 255 * strength
    ink = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)] + [255], np.float32) / 255
    return p * (1 - cover) + ink * cover


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--crf", type=int, default=27)
    ap.add_argument("--quality", type=int, default=72)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--range", default="0,")
    ap.add_argument("--fade", type=int, default=12, help="frames of the fade at each end")
    ap.add_argument("--feather", type=float, default=0.035, help="faded edge, share of the width")
    ap.add_argument("--cues", type=Path)
    ap.add_argument("--names", metavar="COLOR")
    ap.add_argument("--poster", nargs=2, metavar=("FRAME", "FILE"))
    a = ap.parse_args()
    paths = sorted(a.frames.glob("[0-9]*.png"))
    w0, h0 = Image.open(paths[0]).size
    size = (a.width // 2 * 2, round(a.width * h0 / w0 / 2) * 2)
    if a.poster:
        still = load(paths[int(a.poster[0])], size, 1, a.feather)
        if a.names:
            turn = [
                c for c in json.loads(a.cues.read_text())["turns"] if c["first"] <= int(a.poster[0])
            ]
            still = label(still, turn[-1], a.names, 1)
        straight(still).save(a.poster[1], quality=86, method=6)
    everything = paths
    if a.cues and len(paths) != json.loads(a.cues.read_text())["frames"]:
        raise SystemExit("FRAMES does not hold the frames of all turns of the cues")
    first, last = (int(x) if x else None for x in a.range.split(","))
    paths = paths[first:last][:: a.step]
    if a.cues:
        cues, numbers = json.loads(a.cues.read_text())["turns"], range(0, len(everything), a.step)

        def joined(number):
            turn = max(k for k, cue in enumerate(cues) if cue["first"] <= number)
            since = number - cues[turn]["first"]
            new = load(everything[number], size, 1, a.feather)
            share = min(1.0, (since + 1) / (BLEND + 1))
            share = share * share * (3 - 2 * share)
            if share < 1:
                new = share * new
                new += (1 - share) * load(everything[cues[turn]["first"] - 1], size, 1, a.feather)
            if a.names:
                if share < 1:
                    new = label(new, cues[turn - 1], a.names, 1 - share)
                new = label(new, cues[turn], a.names, share)
            return new

    n = len(paths)
    fades = [min(1.0, (min(k, n - 1 - k) + 0.5) / a.fade) if a.fade else 1.0 for k in range(n)]
    with ThreadPoolExecutor(8) as pool:
        if a.cues:
            frames = pool.map(joined, numbers)
        else:
            frames = pool.map(
                lambda item: load(item[0], size, item[1], a.feather), zip(paths, fades, strict=True)
            )
        if a.out.suffix == ".webp":
            # The transparency is stored without loss; 64 levels of it save a quarter of the file.
            levels = [min(255, 4 * round(v / 4)) for v in range(256)]
            images = [straight(f) for f in frames]
            for image in images:
                image.putalpha(image.getchannel("A").point(levels))
            images[0].save(
                a.out,
                save_all=True,
                append_images=images[1:],
                duration=round(1000 * a.step / FPS),
                loop=0,
                quality=a.quality,
                method=4,
                minimize_size=True,
            )
            return
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{size[0]}x{2 * size[1]}",
            "-r",
            str(FPS / a.step),
            "-i",
            "-",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-threads",
            "8",
            "-crf",
            str(a.crf),
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            "-an",
            str(a.out),
        ]
        pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
        for f in frames:
            stacked = np.concatenate([f[..., :3], np.repeat(f[..., 3:], 3, -1)])
            pipe.stdin.write((stacked * 255 + 0.5).astype(np.uint8).tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
