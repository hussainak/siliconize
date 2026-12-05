# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""`siliconize doctor`: which tools the package can use are installed, and what each feature needs.

The lookups are the ones the flows use (siliconize.tools, siliconize.boards.openfpgaloader,
siliconize.vendors.ise, siliconize.vendors.quartus, siliconize.vendors.vivado); this module only adds the table that maps tools to features, versions and install hints.
`siliconize doctor --json` prints :func:`report`, which is also the `doctor` method of the editor service."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .tools import _find, find_iverilog, find_verilator, find_yosys


def _pip(extra: str) -> str:
    return f'pip install "siliconize[{extra}]"'


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    locate: object                    # () -> path or None
    version_args: tuple[str, ...] = ("--version",)
    package: str | None = None        # the pip distribution that ships it (its version is the tool's)
    extra: str | None = None          # the pyproject extra that installs it
    how: str | None = None            # install hint when there is no extra
    kind: str = "open"                # "open" (pip or system), "vendor" (cannot be installed for the user)


def _first(*names):
    return lambda: next((p for p in (_find(n) for n in names) if p), None)


def _module(name: str):
    return lambda: (importlib.util.find_spec(name) and sys.executable) or None


def _ise():
    from .vendors import ise

    return "Xilinx ISE (native or Docker image)" if ise.timing_available() is None else None


def _vivado():
    from .vendors import vivado

    return vivado.vivado()


def _quartus():
    from .vendors import quartus

    return quartus.quartus_sh()


def _iverilog():
    found = find_iverilog()
    return found[0][0] if found else None


def _yosys():
    found = find_yosys()
    return found[0] if found else None


def _openfpgaloader():
    from .boards import openfpgaloader

    return openfpgaloader.find()


_SYSTEM_IVERILOG = "install Icarus Verilog with your package manager (apt install iverilog, brew install icarus-verilog)"
_VENDOR_HOW = "install it from the vendor (a licence is needed) and put it on PATH"

TOOLS: tuple[Tool, ...] = (
    Tool("verilator", "Verilator (simulate, lint)", find_verilator, package="verilator", extra="sim"),
    Tool("iverilog", "Icarus Verilog (simulate)", _iverilog, ("-V",), how=_SYSTEM_IVERILOG),
    Tool("yosys", "Yosys (synthesis, netlist, resource counts)", _yosys, ("-V",), package="yowasp-yosys", extra="synth"),
    Tool("nextpnr-ice40", "nextpnr for iCE40", _first("nextpnr-ice40", "yowasp-nextpnr-ice40"),
         package="yowasp-nextpnr-ice40", extra="place"),
    Tool("nextpnr-ecp5", "nextpnr for ECP5", _first("nextpnr-ecp5", "yowasp-nextpnr-ecp5"),
         package="yowasp-nextpnr-ecp5", extra="place"),
    Tool("nextpnr-gowin", "nextpnr (himbaechel) for Gowin", _first("nextpnr-himbaechel", "yowasp-nextpnr-himbaechel-gowin"),
         package="yowasp-nextpnr-himbaechel-gowin", extra="place"),
    Tool("icepack", "icepack (iCE40 bitstream)", _first("icepack", "yowasp-icepack"), package="yowasp-nextpnr-ice40",
         extra="place"),
    Tool("ecppack", "ecppack (ECP5 bitstream)", _first("ecppack", "yowasp-ecppack"), package="yowasp-nextpnr-ecp5",
         extra="place"),
    Tool("gowin_pack", "Apycula gowin_pack (Gowin bitstream, chip database)", _first("gowin_pack"), package="apycula",
         extra="place"),
    Tool("pyserial", "pyserial (the host link to a board)", _module("serial"), package="pyserial", extra="boards"),
    Tool("openfpgaloader", "openFPGALoader (load a bitstream)", _openfpgaloader, package="openfpgaloader",
         extra="boards"),
    Tool("ise", "Xilinx ISE 14.7", _ise, kind="vendor", how=_VENDOR_HOW),
    Tool("vivado", "AMD Vivado", _vivado, kind="vendor", how=_VENDOR_HOW),
    Tool("quartus", "Intel Quartus Prime", _quartus, kind="vendor", how=_VENDOR_HOW),
    Tool("radiant", "Lattice Radiant", _first("radiantc"), kind="vendor", how=_VENDOR_HOW),
    Tool("diamond", "Lattice Diamond", _first("pnmainc"), kind="vendor", how=_VENDOR_HOW),
    Tool("gowin", "Gowin EDA", _first("gw_sh"), kind="vendor", how=_VENDOR_HOW),
    Tool("libero", "Microchip Libero", _first("libero"), kind="vendor", how=_VENDOR_HOW),
)


@dataclass(frozen=True)
class Feature:
    id: str
    title: str
    needs: tuple[str, ...]            # every entry is needed; "a|b" means either of them


FEATURES: tuple[Feature, ...] = (
    Feature("compile", "Compile, diagnostics, dataflow view", ()),
    Feature("simulate", "Simulate (RTL testbench)", ("verilator|iverilog",)),
    Feature("lint", "Lint the generated Verilog", ("verilator",)),
    Feature("schematic", "Schematic view, resource counts, fit estimate", ("yosys",)),
    Feature("netlistCheck", "Netlist simulation (Yosys cell models)", ("yosys", "verilator|iverilog")),
    Feature("deviceGrid.ice40", "Device grid: iCE40 placement", ("yosys", "nextpnr-ice40")),
    Feature("deviceGrid.ecp5", "Device grid: ECP5 placement", ("yosys", "nextpnr-ecp5")),
    Feature("deviceGrid.gowin", "Device grid: Gowin placement", ("yosys", "nextpnr-gowin", "gowin_pack")),
    Feature("bitstream.ice40", "Open-source bitstream: iCE40", ("yosys", "nextpnr-ice40", "icepack")),
    Feature("bitstream.ecp5", "Open-source bitstream: ECP5", ("yosys", "nextpnr-ecp5", "ecppack")),
    Feature("bitstream.gowin", "Open-source bitstream: Gowin", ("yosys", "nextpnr-gowin", "gowin_pack")),
    Feature("boardLink", "Run on a board (host link)", ("pyserial",)),
    Feature("boardLoad", "Load a bitstream into a board", ("pyserial", "openfpgaloader")),
    Feature("vendor.ise", "Vendor flow: Xilinx ISE", ("ise",)),
    Feature("vendor.vivado", "Vendor flow: Vivado", ("vivado",)),
    Feature("vendor.quartus", "Vendor flow: Quartus", ("quartus",)),
    Feature("vendor.radiant", "Vendor flow: Radiant", ("radiant",)),
    Feature("vendor.diamond", "Vendor flow: Diamond", ("diamond",)),
    Feature("vendor.gowin", "Vendor flow: Gowin EDA", ("gowin",)),
    Feature("vendor.libero", "Vendor flow: Libero", ("libero",)),
)

def board_needs(board, build: bool = True) -> list[str]:
    """The FEATURES (ids) a program needs to run on `board`: the host link, the board's loader and, with `build`, the
    board's tested build flow (open-source, or the vendor tool). A board without a loader or a build flow siliconize
    can run needs nothing more here; `siliconize run` then says what to do."""
    from . import boards
    from .vendors import flows

    b = boards.get(board)
    needs = ["boardLink"]
    if b.loader and b.loader.startswith("openfpgaloader:"):
        needs.append("boardLoad")
    tc = flows.tested_flow(b) if build else None
    if tc in flows.OPEN_FLOWS:
        needs.append(f"bitstream.{flows.OPEN_FLOWS[tc][0]}")
    elif tc:
        needs.append(f"vendor.{tc}")
    return needs


_VERSION = re.compile(r"\d+(?:\.\d+)+")


def _version(tool: Tool, path: str) -> str | None:
    if tool.package:                     # a pip package: its version is the tool's
        try:
            return importlib.metadata.version(tool.package)
        except importlib.metadata.PackageNotFoundError:
            pass
    if tool.kind == "vendor" or not Path(path).exists():
        if tool.name in ("quartus", "vivado"):
            from .vendors import quartus, vivado

            return {"quartus": quartus, "vivado": vivado}[tool.name].version()
        return "14.7" if tool.name == "ise" else None
    try:
        proc = subprocess.run([path, *tool.version_args], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = _VERSION.search((proc.stdout + proc.stderr).splitlines()[0] if (proc.stdout + proc.stderr).strip() else "")
    return m.group(0) if m else None


def _how(tool: Tool, path: str) -> str:
    """"vendor", "pip" (installed in this Python environment) or "system"."""
    if tool.kind == "vendor":
        return "vendor"
    return "pip" if path.startswith(sys.prefix) or Path(path).name.startswith("yowasp-") else "system"


def _tool_entry(tool: Tool) -> dict:
    path = tool.locate()
    entry = {"name": tool.name, "title": tool.title, "found": path is not None, "version": None, "path": None,
             "how": None, "extra": tool.extra, "install": _pip(tool.extra) if tool.extra else tool.how}
    if path is not None:
        entry.update(path=str(path), version=_version(tool, str(path)), how=_how(tool, str(path)))
    return entry


def report() -> dict:
    """The tools found (or not) and the features they enable, as plain data (the JSON of `doctor --json`)."""
    tools = [_tool_entry(t) for t in TOOLS]
    found = {t["name"]: t["found"] for t in tools}
    by_name = {t["name"]: t for t in tools}
    features = []
    for f in FEATURES:
        missing = []
        for need in f.needs:
            alternatives = need.split("|")
            if not any(found[a] for a in alternatives):
                missing.append(need)
        installs = []
        for need in missing:
            install = by_name[need.split("|")[0]]["install"]
            if install and install not in installs:
                installs.append(install)
        features.append({"id": f.id, "title": f.title, "ok": not missing, "needs": list(f.needs),
                         "missing": missing, "install": installs})
    return {"siliconize": __version__, "python": sys.version.split()[0], "tools": tools, "features": features}


def format_report(rep: dict) -> str:
    lines = [f"siliconize {rep['siliconize']} on Python {rep['python']}", "", "Tools:"]
    for t in rep["tools"]:
        if t["found"]:
            lines.append(f"  {t['name']:<16} found    {t['version'] or '?':<22} {t['how']:<7} {t['path']}")
        else:
            lines.append(f"  {t['name']:<16} MISSING  {'':<22} {t['install'] or ''}")
    lines += ["", "Features:"]
    for f in rep["features"]:
        status = "ready" if f["ok"] else "missing"
        what = "-" if f["ok"] else f"{', '.join(f['missing'])}   [{'; '.join(f['install'])}]"
        lines.append(f"  {f['title']:<48} {status:<8} {what}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="siliconize doctor",
                                description="Report which tools are installed and which features they enable.")
    p.add_argument("--json", action="store_true", help="print the report as JSON (the editor service's `doctor` result)")
    args = p.parse_args(argv)
    rep = report()
    print(json.dumps(rep, indent=2) if args.json else format_report(rep))
    return 0
