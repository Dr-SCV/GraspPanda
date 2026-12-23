"""Compose the pictures of the task families into one sheet for the README.

The sheet ``resources/families-<wide|narrow>-<light|dark>.webp`` holds the picture of each
task family from ``docs/assets/home/`` with the title of the family below it, on a transparent
ground. The wide sheet is for a README column of 830 px, the narrow one for a phone.

    python -m tools.make_family_sheet

Requires Pillow, and fontTools with brotli for the font (``pip install fonttools brotli``).
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
FONT = REPO / "docs/assets/fonts"
INK = {"light": "#191e27", "dark": "#e4e8ed"}
#: Task families of each row of a sheet.
ROWS = {
    "wide": (
        ("parallel_jaw", "dexterous", "suction"),
        ("clutter_removal", "grasp_generation", "planar_language", "depth_restoration"),
    ),
    "narrow": (
        ("parallel_jaw",),
        ("dexterous", "suction"),
        ("clutter_removal", "grasp_generation"),
        ("planar_language", "depth_restoration"),
    ),
}
WIDTH = {"wide": 1660, "narrow": 900}
SIZE = {"wide": 27, "narrow": 31}


def font(size: int) -> ImageFont.FreeTypeFont:
    """Archivo at weight 600, cut from the variable font of the documentation."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    path = next(p for p in sorted(FONT.glob("*.woff2")) if p.name.lower().startswith("archivo"))
    face = TTFont(path)
    axes = {axis.axisTag: axis.defaultValue for axis in face["fvar"].axes}
    face = instantiateVariableFont(face, {**axes, "wght": 600})
    face.flavor = None
    data = io.BytesIO()
    face.save(data)
    data.seek(0)
    return ImageFont.truetype(data, size)


def lines(words: str, face: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """``words`` broken into lines of at most ``width`` px, at spaces and after hyphens."""
    found = [""]
    for word in re.findall(r"\s*[^\s-]+-?", words):
        longer = (found[-1] + word).strip()
        if face.getlength(longer) <= width or not found[-1]:
            found[-1] = longer
        else:
            found.append(word.strip())
    return found


def sheet(kind: str, theme: str, face: ImageFont.FreeTypeFont) -> Image.Image:
    from tools.make_reproduction_pages import FAMILIES

    width, step = WIDTH[kind], round(SIZE[kind] * 1.25)
    parts, y = [], 0
    for row in ROWS[kind]:
        cell = width / len(row)
        tall = round(cell * 0.75)
        labels = [lines(FAMILIES[family][0], face, cell * 0.9) for family in row]
        for i, (family, label) in enumerate(zip(row, labels, strict=True)):
            parts.append((family, label, round(i * cell), y, round(cell), tall))
        y += tall + step * max(map(len, labels)) + round(step * 1.3)
    out = Image.new("RGBA", (width, y - step), (0, 0, 0, 0))
    draw = ImageDraw.Draw(out)
    for family, label, x, top, wide, tall in parts:
        with Image.open(REPO / f"docs/assets/home/{family}-{theme}.webp") as picture:
            small = picture.convert("RGBA").resize((wide, tall), Image.Resampling.LANCZOS)
        out.alpha_composite(small, (x, top))
        for i, line in enumerate(label):
            at = (x + wide / 2, top + tall + i * step)
            draw.text(at, line, font=face, fill=INK[theme], anchor="ma")
    return out


def main() -> None:
    for kind in ROWS:
        face = font(SIZE[kind])
        for theme in INK:
            path = REPO / f"resources/families-{kind}-{theme}.webp"
            sheet(kind, theme, face).save(path, quality=84, method=6)
            print(f"wrote {path.relative_to(REPO)} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
