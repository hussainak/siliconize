#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Check the links of the Markdown documentation (no network access).

    python scripts/check_doc_links.py            # README.md, CONTRIBUTING.md, DISCLAIMER.md, docs/*.md, examples/README.md
    python scripts/check_doc_links.py FILE...    # just these files

* A relative link must name an existing file or directory, and its `#anchor` an existing heading.
* A link to this repository on GitHub (blob/tree/raw on `main`) is checked against the local file in the same way.
* README.md is also the PyPI project page, where relative paths do not resolve: every link in it must be
  absolute, and every image an absolute raw.githubusercontent.com URL of a PNG.

Other web links are listed with `--external` but never fetched. Exit status 1 when a link is broken.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "hussainak/siliconize"
GITHUB = re.compile(rf"https://github\.com/{REPO}/(?:blob|tree)/main/(?P<path>[^#\s]*)(?:#(?P<anchor>.*))?$")
RAW = re.compile(rf"https://raw\.githubusercontent\.com/{REPO}/main/(?P<path>[^#\s]+)$")
LINK = re.compile(r"(?P<image>!?)\[(?:[^\]\[]|\[[^\]]*\])*\]\((?P<target><[^>]*>|[^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE = re.compile(r"`[^`\n]*`")
PYPI_PAGES = {"README.md"}


def prose_lines(text: str):
    """(line number, line) outside fenced code blocks, with inline code removed."""
    fenced = False
    for number, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            yield number, line


def slugs(path: Path) -> set[str]:
    """The heading anchors GitHub generates for a Markdown file."""
    seen: dict[str, int] = {}
    out = set()
    for _, line in prose_lines(path.read_text(encoding="utf-8")):
        m = re.match(r"\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        title = re.sub(r"!?\[((?:[^\]\[]|\[[^\]]*\])*)\]\([^)]*\)", r"\1", m.group(1))   # link text only
        title = re.sub(r"[`*]|</?[a-zA-Z][^>]*>", "", title)
        slug = re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        out.add(slug if n == 0 else f"{slug}-{n}")
    return out


def check_local(source: Path, target: Path, anchor: str | None) -> str | None:
    if not target.exists():
        return f"no such file: {target.relative_to(ROOT) if target.is_relative_to(ROOT) else target}"
    if anchor and target.suffix == ".md" and anchor.lower() not in slugs(target):
        return f"no heading #{anchor} in {target.relative_to(ROOT)}"
    return None


def check_file(path: Path, external: list[str]) -> list[str]:
    errors = []
    pypi = str(path.relative_to(ROOT)) in PYPI_PAGES
    for number, line in prose_lines(path.read_text(encoding="utf-8")):
        for m in LINK.finditer(INLINE_CODE.sub("", line)):
            target = m.group("target").strip("<>")
            where = f"{path.relative_to(ROOT)}:{number}: {target}"
            error = None
            if target.startswith("mailto:"):
                continue
            if m.group("image") and pypi and not (RAW.match(target) and target.endswith(".png")):
                error = "an image on the PyPI page must be an absolute raw.githubusercontent.com PNG URL"
            elif (g := GITHUB.match(target)) or (g := RAW.match(target)):
                error = check_local(path, ROOT / g.group("path"), g.groupdict().get("anchor"))
            elif re.match(r"[a-z][a-z0-9+.-]*://", target):
                external.append(where)
            elif target.startswith("#"):
                error = check_local(path, path, target[1:])
            elif pypi:
                error = "a relative link does not resolve on the PyPI page: use the absolute GitHub URL"
            else:
                file, _, anchor = target.partition("#")
                error = check_local(path, (path.parent / file).resolve(), anchor or None)
            if error:
                errors.append(f"{where}: {error}")
    return errors


def main(argv: list[str]) -> int:
    show_external = "--external" in argv
    names = [a for a in argv if a != "--external"]
    files = [Path(n).resolve() for n in names] or (
        [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "DISCLAIMER.md", ROOT / "examples" / "README.md"]
        + sorted((ROOT / "docs").glob("*.md")))
    external: list[str] = []
    errors = [e for f in files for e in check_file(f, external)]
    for e in errors:
        print(e)
    if show_external:
        print("\n".join(["external links (not fetched):"] + external))
    print(f"{len(files)} files, {len(external)} external links not fetched, {len(errors)} broken link(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
