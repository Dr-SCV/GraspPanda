"""Hooks of the documentation build (``hooks`` in mkdocs.yml).

Two rules.

A short identifier in running text or in a table stays in one piece. The theme lets inline
code break at a hyphen and draws each half as a chip of its own, so ``pointnet2-transformer``
at the end of a line reads as two options.

Each page has search metadata of its own. ``tools/page_metadata.yaml`` gives the description
of a page and the title that search results and link previews show. The front matter of a
page takes precedence. The heading and the navigation label of the page are not changed:
the title is stored as ``seo_title`` and printed by ``overrides/main.html``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

#: Page (path under ``docs/``) → ``{"title": ..., "description": ...}``.
PAGE_METADATA: dict[str, dict[str, str]] = yaml.safe_load(
    Path(__file__).with_name("page_metadata.yaml").read_text(encoding="utf-8")
)

#: Inline code without white space, up to this many characters, does not break. Longer
#: code (paths, config names with their folder) may, or it would overflow a phone.
LIMIT = 34
_SHORT = re.compile(rf"<code>([^<\s]{{1,{LIMIT}}})</code>")


def keep_short_code_together(html: str) -> str:
    return _SHORT.sub(r'<code class="gp-nowrap">\1</code>', html)


def on_page_content(html: str, **kwargs: Any) -> str:
    return keep_short_code_together(html)


def on_page_markdown(markdown: str, page: Any, **kwargs: Any) -> str:
    entry = PAGE_METADATA.get(page.file.src_uri, {})
    if "description" in entry:
        page.meta.setdefault("description", " ".join(entry["description"].split()))
    if "title" in entry:
        page.meta.setdefault("seo_title", entry["title"])
    return markdown
