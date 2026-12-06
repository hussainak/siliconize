# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The documentation keeps up with the code: every command-line switch and Studio setting is documented,
the roadmap names the current version, and every link resolves."""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import siliconize
from siliconize import cli, run

ROOT = Path(__file__).resolve().parents[1]
CLI_DOCS = ("docs/REFERENCE.md", "README.md", "docs/GETTING_STARTED.md")


def _docs(*names: str) -> str:
    return "\n".join((ROOT / n).read_text() for n in names)


def _run_switches() -> set[str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit):
        run.main(["--help"])
    return set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", out.getvalue()))


def test_every_command_line_switch_is_documented():
    switches = {o for a in cli.build_parser()._actions for o in a.option_strings if o.startswith("--")}
    switches |= _run_switches()
    docs = _docs(*CLI_DOCS)
    missing = sorted(s for s in switches - {"--help"} if not re.search(re.escape(s) + r"(?![\w-])", docs))
    assert not missing, f"switches not described in {', '.join(CLI_DOCS)}: {missing}"


# the extension lives in this repository's studio/ (the public siliconize repository has it in a repository of its own)
needs_studio = pytest.mark.skipif(not (ROOT / "studio/package.json").exists(), reason="no studio/ in this checkout")


@needs_studio
def test_every_studio_setting_is_documented():
    pkg = json.loads((ROOT / "studio/package.json").read_text())
    conf = pkg["contributes"]["configuration"]
    keys = [k for c in (conf if isinstance(conf, list) else [conf]) for k in c["properties"]]
    readme = (ROOT / "studio/README.md").read_text()
    missing = [k for k in keys if k not in readme and k.split(".", 1)[1] not in readme]
    assert not missing, f"Studio settings not described in studio/README.md: {missing}"


def test_the_roadmap_names_the_current_version():
    major_minor = ".".join(siliconize.__version__.split(".")[:2])
    found = re.search(r"\(version (\d+\.\d+)\)", (ROOT / "docs/ROADMAP.md").read_text())
    assert found and found.group(1) == major_minor, "docs/ROADMAP.md: update '(version X.Y)' to the release"


def test_documentation_links_resolve():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/check_doc_links.py")], capture_output=True, text=True,
                       cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


# CLI options with no Studio setting of their own: the editor already does the job (each listed in the table of
# studio/README.md, "Every command-line switch")
STUDIO_MAPPED = {"source", "--top", "--out", "--version", "--list-boards"}


def _cli_options() -> set[str]:
    opts = {o for a in cli.build_parser()._actions for o in a.option_strings if o.startswith("--")}
    opts |= _run_switches()
    return (opts - {"--help"}) | {"source"}


def _studio_mapping() -> dict[str, str]:
    readme = (ROOT / "studio/README.md").read_text()
    table = readme.split("### Every command-line switch", 1)[1].split("\n## ", 1)[0]
    return {m.group(1): m.group(2) for m in re.finditer(r"^\| `([^`]+)` \| (.+) \|$", table, re.M)}


@needs_studio
def test_every_command_line_switch_has_a_studio_counterpart():
    pkg = json.loads((ROOT / "studio/package.json").read_text())
    settings = {k for c in pkg["contributes"]["configuration"] for k in c["properties"]}
    commands = {c["command"] for c in pkg["contributes"]["commands"]}
    table = _studio_mapping()
    missing = sorted(_cli_options() - set(table))
    assert not missing, f"options with no row in the studio/README.md table: {missing}"
    for opt, studio in table.items():
        cited = set(re.findall(r"siliconizeStudio\.\w+", studio))
        assert opt in _cli_options(), f"studio/README.md maps {opt}, which is not a CLI option"
        assert cited <= settings | commands, f"{opt}: {sorted(cited - settings - commands)} is not in package.json"
        assert cited or opt in STUDIO_MAPPED, f"{opt}: name a Studio setting or list it in STUDIO_MAPPED with its behaviour"
    assert STUDIO_MAPPED <= set(table)
