"""Draw the social card: 1280 × 640, the leaderboard of GraspNet-1Billion as a tilted heat plane.

    python -m tools.make_social_card            # requires Playwright and Google Chrome
    python -m tools.make_social_card --check    # exit 1 if a picture is stale

writes ``resources/social-preview.png`` (the social preview of the repository, uploaded under
Settings → Social preview) and the same file as ``docs/assets/social-card.png``, the
``og:image`` of every page of the documentation.

The card shows the RealSense ranking without the collision filter (``rows()`` of
``tools/make_leaderboard_figure.py``, the first collision-filter setting of the leaderboard
page) on a plane in perspective: a tile per method and test split, colored by its measured AP
on the dark ramp of the leaderboard figure, with the reported AP of a like-for-like row small
at its right. Every row has the same collision-filter setting, which the caption names. The
front rows are sharp; rows farther away are blurred and darker. The wordmark
``docs/assets/wordmark-dark.svg`` (``tools/make_brand_assets.py``) stands above the
headline. Headless Chrome draws the page with Archivo and JetBrains Mono of
``docs/assets/fonts`` (SIL Open Font License 1.1).

Each picture stores the SHA-256 of its page (texts, layout, colors, data, fonts and wordmark) in
the PNG text chunk ``Data-SHA256``. ``--check`` compares that value with the repository; it
needs Pillow and no browser.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, PngImagePlugin

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "resources" / "social-preview.png"
SITE_COPY = REPO / "docs" / "assets" / "social-card.png"
WORDMARK = REPO / "docs" / "assets" / "wordmark-dark.svg"
FONTS = REPO / "docs" / "assets" / "fonts"
SIZE = (1280, 640)
#: Largest card in bytes: the limit of the ``check-added-large-files`` hook of pre-commit.
LIMIT = 500 * 1024
DIGEST = "Data-SHA256"  # PNG text chunk that holds :func:`digest`
HEADLINE = "Benchmark grasp detectors"
CAPTION = "GraspNet-1Billion, RealSense, collision filter off, measured AP (%)"
#: The dark tokens of ``docs/stylesheets/extra.css``: page, ink and muted.
GROUND, INK, MUTED = "#0e1116", "#e4e8ed", "#a4adb9"

#: Layout in CSS pixels. The plane: tile size and gap, width of the name column, rotation
#: about x then z (degrees), its offset on the card, the perspective and its origin. Depth of
#: field: blur per pixel of depth beyond ``dof_near`` from the first tile; fog: brightness lost
#: per pixel of depth, down to ``fog_min``. ``glow``: opacity of the halo of a tile at SCALE.
PLANE = {
    "tile": (380, 120),
    "gap": 10,
    "name_width": 520,
    "rotate": (60, -45),
    "offset": (640, 900),
    "perspective": 1000,
    "origin": "80% 10%",
    "value": 60,
    "reported": 28,
    "name": 40,
    "head": 30,
    "dof": 0.022,
    "dof_near": 70,
    "fog": 0.0013,
    "fog_min": 0.22,
    "glow": 0.42,
}
#: The copy at the top left: its corner, the height of the wordmark, the size of the headline
#: and of the caption with their space above, and the width of the caption.
COPY = {
    "left": 72,
    "top": 64,
    "wordmark": 46,
    "headline": 80,
    "headline_top": 26,
    "caption": 26,
    "caption_top": 22,
    "caption_width": 420,
}

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>GraspPanda</title>
<style>
@font-face { font-family: "Archivo"; src: url("$ARCHIVO") format("woff2"); font-weight: 100 900; font-stretch: 62% 125%; }
@font-face { font-family: "JetBrains Mono"; src: url("$MONO") format("woff2"); font-weight: 100 800; }
* { box-sizing: border-box; margin: 0; }
html, body { width: $Wpx; height: $Hpx; overflow: hidden; background: $GROUND; }
body { font-family: "Archivo", sans-serif; color: $INK; -webkit-font-smoothing: antialiased; }
.stage { position: absolute; inset: 0; overflow: hidden; }
.light, .scrim { position: absolute; inset: 0; pointer-events: none; }
.light { background: radial-gradient(60% 70% at 72% 88%, $LIGHT, transparent 70%); }
.scrim { background: radial-gradient(50% 72% at 16% 30%, $SCRIM, transparent 100%); }
.plane { position: absolute; left: 0; top: 0; transform-origin: 0 0; transform-style: preserve-3d; }
.tile { position: absolute; border-radius: 12px; font-family: "JetBrains Mono", monospace; }
.tile .m { position: absolute; left: 26px; bottom: 22px; font-weight: 700; letter-spacing: -0.03em; line-height: 1; }
.tile .r { position: absolute; right: 24px; bottom: 26px; font-weight: 400; opacity: 0.85; line-height: 1; }
.name { position: absolute; left: 0; font-weight: 600; letter-spacing: -0.02em; text-align: right; white-space: nowrap; }
.head { position: absolute; font-weight: 600; color: $MUTED; white-space: nowrap; }
.copy { position: absolute; }
.copy img { display: block; }
h1 { font-weight: 800; font-stretch: 80%; letter-spacing: -0.02em; line-height: 0.98; }
h1 span { display: block; }
.cap { color: $MUTED; font-weight: 450; line-height: 1.3; }
</style>
<body>
<div class="stage"><div class="light"></div><div class="plane" id="plane"></div><div class="scrim"></div></div>
<div class="copy" id="copy">
<img id="wordmark" src="$WORDMARK" alt="GraspPanda">
<h1 id="headline">$HEADLINE</h1>
<p class="cap" id="caption">$CAPTION</p>
</div>
<script>
const P = $PLANE, C = $COPY, ROWS = $ROWS, SPLITS = $SPLITS;
const plane = document.getElementById("plane"), copy = document.getElementById("copy");
const stage = document.querySelector(".stage");
stage.style.perspective = P.perspective + "px";
stage.style.perspectiveOrigin = P.origin;
copy.style.left = C.left + "px";
copy.style.top = C.top + "px";
document.getElementById("wordmark").style.height = C.wordmark + "px";
const headline = document.getElementById("headline");
headline.style.fontSize = C.headline + "px";
headline.style.marginTop = C.headline_top + "px";
const caption = document.getElementById("caption");
caption.style.fontSize = C.caption + "px";
caption.style.marginTop = C.caption_top + "px";
caption.style.maxWidth = C.caption_width + "px";

function build() {
  const [tw, th] = P.tile, items = [];
  // A name is centered on its row: the middle of its capitals on the middle of the tiles.
  const probe = document.createElement("canvas").getContext("2d");
  probe.font = `600 ${P.name}px Archivo`;
  const caps = probe.measureText("H").actualBoundingBoxAscent;
  const font = probe.measureText("Hg"), lead = P.name * 1.25;
  const baseline = (lead - font.fontBoundingBoxAscent - font.fontBoundingBoxDescent) / 2 + font.fontBoundingBoxAscent;
  SPLITS.forEach((label, s) => {
    const e = document.createElement("div");
    e.className = "head"; e.textContent = label; e.style.fontSize = P.head + "px";
    e.style.left = (P.name_width + s * (tw + P.gap) + 26) + "px"; e.style.top = "18px";
    plane.appendChild(e);
    items.push({ el: e, x: P.name_width + s * (tw + P.gap) + 120, y: 36 });
  });
  ROWS.forEach((row, i) => {
    const y = -(i + 1) * (th + P.gap);
    const n = document.createElement("div");
    n.className = "name"; n.textContent = row.name;
    n.style.fontSize = P.name + "px"; n.style.lineHeight = lead + "px";
    n.style.width = (P.name_width - 30) + "px";
    n.style.top = (y + th / 2 - (baseline - caps / 2)) + "px";
    plane.appendChild(n);
    items.push({ el: n, x: P.name_width - 140, y: y + th / 2 });
    row.tiles.forEach((tile, s) => {
      const t = document.createElement("div");
      const x = P.name_width + s * (tw + P.gap);
      t.className = "tile";
      t.style.left = x + "px"; t.style.top = y + "px";
      t.style.width = tw + "px"; t.style.height = th + "px";
      t.style.background = tile.fill; t.style.color = tile.ink;
      t.style.boxShadow = `0 0 ${tile.glow}px ${tile.halo}`;
      const m = document.createElement("span");
      m.className = "m"; m.textContent = tile.measured; m.style.fontSize = P.value + "px";
      t.appendChild(m);
      if (tile.reported) {
        const r = document.createElement("span");
        r.className = "r"; r.textContent = tile.reported; r.style.fontSize = P.reported + "px";
        t.appendChild(r);
      }
      plane.appendChild(t);
      items.push({ el: t, x: x + tw / 2, y: y + th / 2 });
    });
  });
  plane.style.transform = `translate3d(${P.offset[0]}px, ${P.offset[1]}px, 0) ` +
    `rotateX(${P.rotate[0]}deg) rotateZ(${P.rotate[1]}deg)`;
  const M = new DOMMatrix(plane.style.transform);
  const depth = (x, y) => M.transformPoint(new DOMPoint(x, y, 0)).z;
  const focus = depth(P.name_width + tw / 2, -(th + P.gap) + th / 2);
  for (const it of items) {
    const dz = depth(it.x, it.y) - focus;
    const blur = Math.min(14, Math.max(0, Math.abs(dz) - P.dof_near) * P.dof * (dz > 0 ? 0.5 : 1));
    const fog = Math.max(P.fog_min, 1 - Math.max(0, -dz) * P.fog);
    it.el.style.filter = `blur(${blur.toFixed(2)}px) brightness(${fog.toFixed(3)})`;
  }
}
window.ready = false;
Promise.all([
  document.fonts.load(`600 ${P.name}px Archivo`),
  document.fonts.load(`800 ${C.headline}px Archivo`),
  document.fonts.load(`450 ${C.caption}px Archivo`),
  document.fonts.load(`700 ${P.value}px "JetBrains Mono"`),
  document.fonts.load(`400 ${P.reported}px "JetBrains Mono"`),
  document.getElementById("wordmark").decode(),
]).then(() => { build(); return document.fonts.ready; })
  .then(() => requestAnimationFrame(() => requestAnimationFrame(() => { window.ready = true; })));
</script>
</body>
</html>
"""


def tool(name: str) -> Any:
    """Load a module of ``tools/`` from its file (``tools/`` is not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _uri(path: Path, kind: str) -> str:
    return f"data:{kind};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _rgba(color: str, alpha: float) -> str:
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red}, {green}, {blue}, {alpha:.3f})"


def data() -> list[dict[str, Any]]:
    """The rows of the ranking without the collision filter with the color, the text color
    and the halo of each tile."""
    figure = tool("make_leaderboard_figure")
    stops = figure.THEMES["dark"].stops
    first = figure.filters()[0]
    found = []
    for row in figure.rows():
        if row.group != first:
            continue
        tiles = []
        for measured, text, reported in zip(row.measured, row.measured_text, row.reported_text):
            share = min(measured, figure.SCALE) / figure.SCALE
            fill = figure.ramp(stops, share)
            tiles.append(
                {
                    "measured": text,
                    "reported": reported or "",
                    "fill": fill,
                    "ink": figure.tile_text(fill),
                    "glow": round(70 * share),
                    "halo": _rgba(fill, PLANE["glow"] * share),
                }
            )
        found.append({"name": row.name, "tiles": tiles})
    return found


def page(wordmark: Path = WORDMARK) -> str:
    """The HTML of the card, with its fonts, its wordmark and its data inline."""
    figure = tool("make_leaderboard_figure")
    headline = "".join(
        f"<span>{line}</span>" for line in (HEADLINE.split(" ", 1)[0], HEADLINE.split(" ", 1)[1])
    )
    light = figure.THEMES["dark"].stops[3]
    values = {
        "$ARCHIVO": _uri(FONTS / figure.TEXT_FONT, "font/woff2"),
        "$MONO": _uri(FONTS / figure.NUMBER_FONT, "font/woff2"),
        "$WORDMARK": _uri(wordmark, "image/svg+xml"),
        "$W": str(SIZE[0]),
        "$H": str(SIZE[1]),
        "$GROUND": GROUND,
        "$INK": INK,
        "$MUTED": MUTED,
        "$LIGHT": _rgba(light, 0.2),
        "$SCRIM": _rgba(GROUND, 0.88),
        "$HEADLINE": headline,
        "$CAPTION": CAPTION,
        "$PLANE": json.dumps(PLANE),
        "$COPY": json.dumps(COPY),
        "$ROWS": json.dumps(data()),
        "$SPLITS": json.dumps(list(figure.SPLITS)),
    }
    text = PAGE
    for key in sorted(values, key=len, reverse=True):
        text = text.replace(key, values[key])
    return text


def digest(wordmark: Path = WORDMARK) -> str:
    """SHA-256 of the page of the card: texts, layout, colors, data, fonts and wordmark."""
    return hashlib.sha256(page(wordmark).encode("utf-8")).hexdigest()


def stale() -> list[Path]:
    """Pictures that are missing or were drawn from another page."""
    want, found = digest(), []
    for path in (OUT, SITE_COPY):
        if not path.is_file():
            found.append(path)
            continue
        with Image.open(path) as image:
            if image.text.get(DIGEST) != want:
                found.append(path)
    return found


def render(html: str) -> Image.Image:
    """A screenshot of the page in headless Chrome at :data:`SIZE`, one pixel per CSS pixel."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as play:
        browser = play.chromium.launch(
            channel="chrome",
            headless=True,
            args=["--force-color-profile=srgb", "--font-render-hinting=none"],
        )
        try:
            context = browser.new_context(
                viewport={"width": SIZE[0], "height": SIZE[1]}, device_scale_factor=1
            )
            tab = context.new_page()
            tab.set_content(html, wait_until="load")
            tab.wait_for_function("window.ready === true", timeout=60_000)
            png = tab.screenshot()
        finally:
            browser.close()
    return Image.open(io.BytesIO(png)).convert("RGB")


def encode(image: Image.Image, stamp: str) -> bytes:
    """The PNG of the card with its digest: lossless, or when that is larger than
    :data:`LIMIT` with 256 colors (an octree palette, which keeps the small orange of the
    wordmark, and Floyd-Steinberg dithering, which keeps the gradients smooth)."""
    chunks = PngImagePlugin.PngInfo()
    chunks.add_text(DIGEST, stamp)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True, pnginfo=chunks)
    if buffer.tell() > LIMIT:
        palette = image.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
        buffer = io.BytesIO()
        image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG).save(
            buffer, format="PNG", optimize=True, pnginfo=chunks
        )
    if buffer.tell() > LIMIT:
        raise SystemExit(f"the card takes {buffer.tell()} bytes, more than {LIMIT}")
    return buffer.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if a picture is stale")
    parser.add_argument(
        "--wordmark", type=Path, default=WORDMARK, help="SVG of the wordmark on a dark ground"
    )
    parser.add_argument(
        "--output", type=Path, help="write the card to this file only, not to the repository"
    )
    args = parser.parse_args(argv)
    if args.check:
        found = stale()
        for path in found:
            print(f"stale: {path.relative_to(REPO)}; run `python -m tools.make_social_card`")
        return 1 if found else 0
    html = page(args.wordmark)
    content = encode(render(html), hashlib.sha256(html.encode("utf-8")).hexdigest())
    targets = [args.output] if args.output else [OUT, SITE_COPY]
    for path in targets:
        path.write_bytes(content)
    shown = [path.relative_to(REPO) if path.is_relative_to(REPO) else path for path in targets]
    print(f"wrote {', '.join(map(str, shown))} ({len(content) // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
