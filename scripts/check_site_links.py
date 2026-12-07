"""Check local files and HTML fragments in a built VitePress site (offline)."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.refs = []
        self.ids = set()
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if attrs.get(key):
                self.refs.append(attrs[key])


def check_site(root, base="/"):
    """Return (reference count, findings); never fetch external resources."""
    if not base.startswith("/") or not base.endswith("/"):
        raise ValueError("base must start and end with '/' (e.g. /tutorial/)")
    root = Path(root).resolve()
    paths = sorted(root.rglob("*.html"))
    if not paths:
        raise ValueError(f"no built HTML pages found in {root}")
    texts = {path: path.read_text(encoding="utf-8") for path in paths}
    pages = {path: Page(text) for path, text in texts.items()}
    checks, findings = 0, []
    for path, page in pages.items():
        for ref in page.refs:
            url = urlsplit(ref)
            if url.scheme or url.netloc:
                continue
            checks += 1
            name = unquote(url.path)
            if name.startswith("/"):
                if not name.startswith(base):
                    findings.append((str(path.relative_to(root)), ref, "outside site base"))
                    continue
                target = root / name[len(base):]
            else:
                target = path.parent / name if name else path
            target = target.resolve()
            if not target.is_relative_to(root):
                findings.append((str(path.relative_to(root)), ref, "outside build directory"))
                continue
            if target.is_dir():
                target /= "index.html"
            elif not target.is_file() and not target.suffix:
                target = target.with_suffix(".html")
            if not target.is_file():
                findings.append((str(path.relative_to(root)), ref, "missing file"))
                continue
            # Chapter README aliases and retired appendix navigation point to index.
            page_html = texts.get(target, "")
            fragment = unquote(url.fragment)
            fixed_section_redirect = re.search(
                r'<script>location\.replace\("\./([\w-]+\.html)" \+ location\.search \+ "#([^"]+)"\)</script>',
                page_html,
            )
            if fixed_section_redirect:
                target = target.with_name(fixed_section_redirect[1])
                fragment = unquote(fixed_section_redirect[2])
                if target not in pages:
                    findings.append((str(path.relative_to(root)), ref, "missing redirect target"))
                    continue
            if (
                (target.name == "README.html" and "location.replace(" in page_html)
                or (target.name in {"INDEX.html", "legacy-navigation.html"}
                    and 'location.replace("./"' in page_html)
            ):
                target = target.with_name("index.html")
                if target not in pages:
                    findings.append((str(path.relative_to(root)), ref, "missing redirect target"))
                    continue
            renamed_page = {
                "D_math_quick_reference.html": "A_math_reference.html",
                "advanced_topics.html": "window_and_filter_design.html",
                "01_why_llm_era.html": "01_overview.html",
                "03_overview.html": "01_overview.html",
                "05_how_to_use_this_tutorial.html": "03_how_to_use_this_tutorial.html",
                "02_learning_paths.html": "02_learning_plan.html",
                "task_learning_plan.html": "02_learning_plan.html",
                "04_tools_and_infrastructure.html": "03_how_to_use_this_tutorial.html",
                "02_qwen_vl.html": "03_multimodal_architecture.html",
                "03_high_resolution.html": "04_high_resolution.html",
                "04_applications.html": "05_applications.html",
                "05_case_studies.html": "06_case_studies.html",
            }.get(target.name)
            if renamed_page and f'location.replace("./{renamed_page}"' in texts.get(target, ""):
                target = target.with_name(renamed_page)
                if target not in pages:
                    findings.append((str(path.relative_to(root)), ref, "missing redirect target"))
                    continue
            if fragment and target in pages and fragment not in pages[target].ids:
                findings.append((str(path.relative_to(root)), ref, "missing anchor"))
    return checks, findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="built site directory")
    parser.add_argument("--base", default="/signal-to-intelligence/")
    args = parser.parse_args()
    try:
        checks, findings = check_site(args.root, args.base)
    except ValueError as error:
        parser.error(str(error))
    print(f"Checked {checks} local references; {len(findings)} findings")
    for page, ref, reason in findings:
        print(f"{page}: {ref} ({reason})")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
