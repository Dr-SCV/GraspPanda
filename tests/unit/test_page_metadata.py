"""Tests of the search metadata of the documentation (``tools/page_metadata.yaml``).

``tools/mkdocs_hooks.py`` gives each page the description and the search title of its entry,
and ``overrides/main.html`` prints them. A search result shows about 60 characters of a title
and about 160 of a description, so the entries are held to these lengths, and no two pages
share a title or a description.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO = Path(__file__).resolve().parents[2]
SITE = "GraspPanda"
#: Longest title with the name of the site after it, and the range of a description.
TITLE_LIMIT = 70
DESCRIPTION_RANGE = (50, 160)


def text(path: str) -> str:
    return (REPO / path).read_text(encoding="utf-8")


def metadata() -> dict[str, dict[str, str]]:
    return yaml.safe_load(text("tools/page_metadata.yaml"))


def pages() -> list[str]:
    """The pages of the navigation of ``mkdocs.yml``."""
    return re.findall(r"[\w/]+\.md", text("mkdocs.yml").split("\nnav:\n", 1)[1])


def test_every_page_of_the_navigation_has_an_entry():
    assert sorted(metadata()) == sorted(pages())


def test_every_page_has_a_description_of_its_own():
    low, high = DESCRIPTION_RANGE
    descriptions = {
        page: " ".join(entry["description"].split()) for page, entry in metadata().items()
    }
    for page, description in descriptions.items():
        assert low <= len(description) <= high, (page, len(description))
        assert description.endswith("."), page
        assert '"' not in description and "`" not in description, page
    assert len(set(descriptions.values())) == len(descriptions)
    assert yaml.safe_load(text("mkdocs.yml").split("\ntheme:\n", 1)[0])["site_description"] not in (
        descriptions.values()
    )


def test_every_page_but_the_home_page_has_a_title_of_its_own():
    """The home page keeps the title of its template: the name and the tagline."""
    entries = metadata()
    assert "title" not in entries["index.md"]
    titles = {page: entry["title"] for page, entry in entries.items() if page != "index.md"}
    assert sorted(titles) == sorted(page for page in entries if page != "index.md")
    for page, title in titles.items():
        assert len(f"{title} · {SITE}") <= TITLE_LIMIT, (page, title)
    assert len(set(titles.values())) == len(titles)


def test_the_hook_sets_the_metadata_and_the_front_matter_takes_precedence():
    hooks = importlib.import_module("tools.mkdocs_hooks")
    page = SimpleNamespace(file=SimpleNamespace(src_uri="faq.md"), meta={})
    assert hooks.on_page_markdown("text", page=page) == "text"
    entry = metadata()["faq.md"]
    assert page.meta == {
        "description": " ".join(entry["description"].split()),
        "seo_title": entry["title"],
    }
    page = SimpleNamespace(file=SimpleNamespace(src_uri="faq.md"), meta={"description": "Own."})
    hooks.on_page_markdown("text", page=page)
    assert page.meta["description"] == "Own."
    page = SimpleNamespace(file=SimpleNamespace(src_uri="includes/none.md"), meta={})
    hooks.on_page_markdown("text", page=page)
    assert page.meta == {}


def test_the_base_template_prints_the_search_title_and_the_verification_tag():
    template = text("overrides/main.html")
    assert "<title>{{ page.meta.seo_title }} · {{ config.site_name }}</title>" in template
    assert '{%- set title = page.meta.seo_title ~ " · " ~ config.site_name -%}' in template
    assert (
        '<meta name="google-site-verification" '
        'content="{{ config.extra.google_site_verification }}">' in template
    )
    assert '"@type": "SoftwareSourceCode"' in template
