"""A picture and the list that chooses it, as HTML for the pages of the documentation.

``tools/make_home_page.py`` shows one picture per task family with it and
``tools/make_benchmark_pages.py`` one picture per detector. ``docs/javascripts/scene.js``
switches the pictures; without it the first one stands. Each choice has the pictures
``<base><key>-light.webp`` and ``<base><key>-dark.webp``.
"""

from __future__ import annotations

import html
from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    """One entry of the list.

    Attributes:
        key: Name of the pictures between the base and the color scheme.
        name: Text of the entry.
        alt: Description of the picture.
        value: Text at the end of the entry.
        share: Length of the line under the chosen entry, as a share of its width.
    """

    key: str
    name: str
    alt: str
    value: str = ""
    share: float = 1.0


def markup(
    base: str,
    size: tuple[int, int],
    choices: list[Choice],
    lines: list[str],
    label: str,
    template: bool = False,
    height_shown: int | None = None,
) -> list[str]:
    """Lines of the block. ``base`` is the start of the address of the pictures, below
    ``docs/`` with ``template`` (the ``url`` filter of the theme resolves it) and relative to
    the page without. ``height_shown`` crops the empty margin above the pictures. ``lines`` holds one text for all choices or one per choice, as HTML."""
    if len(lines) not in (1, len(choices)):
        raise ValueError("one line, or one per choice")
    width, height = size

    def address(name: str) -> str:
        return f"{{{{ '{name}' | url }}}}" if template else name

    first = choices[0]
    shown = "".join(
        f'<img class="gp-only-{theme}" src="{address(f"{base}{first.key}-{theme}.webp")}" '
        f'width="{width}" height="{height}" loading="lazy" alt="{html.escape(first.alt)}">'
        for theme in ("light", "dark")
    )
    entries = [
        f'<button type="button" role="radio" class="gp-scene__opt" data-key="{choice.key}" '
        f'data-alt="{html.escape(choice.alt)}" aria-checked="{"true" if index == 0 else "false"}" '
        f'tabindex="{0 if index == 0 else -1}"><b>{html.escape(choice.name)}</b>'
        + (f"<span>{html.escape(choice.value)}</span>" if choice.value else "")
        + f'<i aria-hidden="true" style="--share:{choice.share:.3f}"></i></button>'
        for index, choice in enumerate(choices)
    ]
    if len(lines) == 1:
        texts = [f"    <p>{lines[0]}</p>"]
    else:  # one cell of a grid holds every line and takes the height of the longest
        texts = [
            '    <div class="gp-scene__lines" aria-live="polite">',
            *(
                f"      <p data-gp-line{' class=' + chr(34) + 'is-shown' + chr(34) if index == 0 else ''}>{line}</p>"
                for index, line in enumerate(lines)
            ),
            "    </div>",
        ]
    return [
        '<div class="gp-scene" data-gp-scene>',
        f'  <div class="gp-scene__stage" data-gp-stage data-base="{address(base)}" '
        f'style="aspect-ratio:{width}/{height_shown or height}">{shown}</div>',
        '  <div class="gp-scene__side">',
        f'    <div role="radiogroup" aria-label="{html.escape(label)}">',
        *(f"      {entry}" for entry in entries),
        "    </div>",
        *texts,
        "  </div>",
        "</div>",
    ]
