"""Check local files and HTML fragments in a built VitePress site (offline)."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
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
            # Repository chapter README links are compatibility redirects to index.
            if target.name == "README.html" and "location.replace(" in texts.get(target, ""):
                target = target.with_name("index.html")
                if target not in pages:
                    findings.append((str(path.relative_to(root)), ref, "missing redirect target"))
                    continue
            if target.name == "INDEX.html" and 'location.replace("./legacy-navigation.html"' in texts.get(target, ""):
                target = target.with_name("legacy-navigation.html")
                if target not in pages:
                    findings.append((str(path.relative_to(root)), ref, "missing redirect target"))
                    continue
            if url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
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
