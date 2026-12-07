"""Keep teaching charts available in source Markdown before the site is built."""

from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[2]


def test_chapter_chart_links_use_the_original_assets():
    count = 0
    for folder in (ROOT / "docs").glob("0[0-8]_*"):
        for page in folder.rglob("*.md"):
            for url in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
                path = unquote(url.split("#", 1)[0].split("?", 1)[0])
                if path.startswith(("https:", "http:")) or "/assets/" not in path:
                    continue
                target = (page.parent / path).resolve()
                assert target.is_relative_to(ROOT / "assets") and target.is_file(), (page, url)
                count += 1
    assert count


def test_chapter_images_resolve_from_markdown_in_the_repository():
    for folder in (ROOT / "docs").glob("0[0-8]_*"):
        for page in folder.rglob("*.md"):
            text = page.read_text(encoding="utf-8")
            for url in re.findall(r"!\[[^\]\n]*\]\(([^)\s]+)\)", text):
                parsed = urlsplit(url)
                if parsed.scheme or parsed.netloc:
                    continue
                path = unquote(parsed.path)
                assert path and not path.startswith("/"), (page, url)
                assert (page.parent / path).is_file(), (page, url)
