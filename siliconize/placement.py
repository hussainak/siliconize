# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Where the design sits on a device: the placed design from nextpnr (iCE40, ECP5, Gowin) with the device's
geometry, or, for families that only a vendor tool builds, a packed estimate that says it is one.

For a board the netlist is the board design (the design inside the board's wrapper, on the board's pins): what the
board's build flow makes the bitstream from, placed with the same options but not routed. Without a board it is
the design alone (Yosys ``synth_<family>``) without pin constraints (iCE40 and ECP5 accept unconstrained pins; for
Gowin the ports are given arbitrary I/O pins of the package); a design with more ports than the package has pins
cannot be placed that way. Geometry:

* Gowin: the device database of Apycula (rows, columns and the kind of every tile).
* iCE40 and ECP5: the grid size and, for iCE40, the block RAM columns, from the chip database as nextpnr draws it
  (measured with ``--placed-svg``, listed in ``GRIDS``); other tiles are not classified. The grid grows to cover
  every placed cell, so an entry that is too small cannot hide a cell.
* An estimate has no floor plan: a square of logic tiles sized for the device's LUTs stands for the device."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from . import fit
from .scheduling import DEVICES
from .tools import SYNTH_TARGETS, ToolResult, _find, _run, cell_counts, find_yosys, synthesize

# (columns, rows, block RAM columns): iCE40 and ECP5 tile grids, x 0..cols-1 and y 0..rows-1 as in nextpnr's bel names.
GRIDS = {
    "ice40": {"lp1k": (14, 18, (3, 10)), "hx1k": (14, 18, (3, 10)),
              "lp4k": (34, 34, (8, 25)), "hx4k": (34, 34, (8, 25)), "lp8k": (34, 34, (8, 25)),
              "hx8k": (34, 34, (8, 25)), "up3k": (26, 32, (6, 19)), "up5k": (26, 32, (6, 19))},
    "ecp5": {"12k": (73, 51, ()), "25k": (73, 51, ()), "um-25k": (73, 51, ()), "um5g-25k": (73, 51, ()),
             "45k": (91, 72, ()), "um-45k": (91, 72, ()), "um5g-45k": (91, 72, ()),
             "85k": (127, 96, ()), "um-85k": (127, 96, ()), "um5g-85k": (127, 96, ())},
}
_TOOLCHAIN = {"ice40": "icestorm", "ecp5": "trellis", "gowin": "apicula"}
_NEXTPNR = {"ice40": ("nextpnr-ice40", "yowasp-nextpnr-ice40"), "ecp5": ("nextpnr-ecp5", "yowasp-nextpnr-ecp5"),
            "gowin": ("nextpnr-himbaechel", "yowasp-nextpnr-himbaechel-gowin")}
ESTIMATE_COLUMNS = 16
LUTS_PER_TILE = 8          # the drawing of an estimate: LUTs shown per logic tile


@dataclass(frozen=True)
class Target:
    family: str                  # "ice40", "ecp5", "gowin"
    device: str                  # "up5k", "25k", "GW1NR-LV9QN88PC6/I5"
    args: tuple[str, ...]        # the nextpnr device options
    gowin_family: str | None = None   # Apycula chip database name


def resolve_target(board=None, device: str | None = None) -> Target | None:
    """The open-source placement target of a board or a device name; None where no open placer exists."""
    if board is not None:
        d = board.device
        if "nextpnr-ice40" in d:
            return Target("ice40", d["nextpnr-ice40"][0].lstrip("-"), tuple(d["nextpnr-ice40"]))
        if "nextpnr-ecp5" in d:
            return Target("ecp5", d["nextpnr-ecp5"][0].lstrip("-"), tuple(d["nextpnr-ecp5"]))
        if "gowin_part" in d:
            return Target("gowin", d["gowin_part"], ("--device", d["gowin_part"], "--vopt", f"family={d['gowin_family']}"),
                          d["gowin_family"])
        return None
    name = (device or "").lower()
    for family in ("ice40", "ecp5"):
        if name in GRIDS[family]:
            return Target(family, name, (f"--{name}",))
    return None


def _json_cmd(tool: str) -> str | None:
    return next((p for p in (_find(n) for n in _NEXTPNR[tool]) if p), None)


def _verilog_ref(src: str | None, files: set[str] | None = None) -> dict | None:
    """Yosys' ``src`` attribute ("t.v:2.28-2.33|..."): the Verilog lines the cell came from; with `files`, the
    first place in one of them (not in a techmap library of Yosys, such as cells_map.v)."""
    for part in (src or "").split("|"):
        m = re.match(r"([^|:]+):(\d+)\.\d+-(\d+)\.\d+", part)
        if m and (files is None or Path(m.group(1)).name in files):
            return {"file": Path(m.group(1)).name, "line": int(m.group(2)), "endLine": int(m.group(3))}
    return None


_BEL = re.compile(r"X(\d+)/?Y(\d+)/(\w+)")


def parse_placed(text: str, files: set[str] | None = None) -> list[dict]:
    """The cells of a design that nextpnr placed (``--write``): name, type, tile x/y, z (the slot within the tile),
    and the Verilog lines (in `files`, when given) each came from."""
    cells = []
    for module in json.loads(text)["modules"].values():
        for name, cell in module["cells"].items():
            attrs = cell.get("attributes", {})
            m = _BEL.match(attrs.get("NEXTPNR_BEL", ""))
            if not m:
                continue
            slot = m.group(3)
            digits = re.search(r"(\d+)$", slot)
            letter = re.match(r"SLICE([A-D])", slot)
            z = ord(letter.group(1)) - ord("A") if letter else int(digits.group(1)) if digits else 0
            cells.append({"name": name, "type": cell["type"], "kind": cell_kind(cell["type"], cell.get("parameters", {})),
                          "x": int(m.group(1)), "y": int(m.group(2)), "z": z,
                          "bel": attrs["NEXTPNR_BEL"], "src": attrs.get("src"), "verilog": _verilog_ref(attrs.get("src"), files)})
    return cells


# (part of the cell type, kind), first match. Distributed RAM (ECP5 TRELLIS_RAMW and TRELLIS_DPR16X4, Gowin RAM16S*)
# is LUTs of a logic tile, not block RAM.
_KINDS = (("IO", "io"), ("GB", "global"), ("GSR", "global"), ("DCC", "global"), ("BUFG", "global"), ("IBUF", "io"),
          ("OBUF", "io"), ("TBUF", "io"), ("DSP", "dsp"), ("MULT", "dsp"),
          ("MAC", "dsp"), ("RAMW", "lut"), ("DPR16X4", "lut"), ("RAM16S", "lut"), ("RAM", "ram"), ("DP16K", "ram"), ("CARRY", "carry"), ("CCU2", "carry"), ("ALU", "carry"),
          ("LUT", "lut"), ("COMB", "lut"), ("FF", "ff"))


_GOWIN_BSRAM = {"SP", "SPX9", "SDPB", "SDPX9B", "DPB", "DPX9B", "ROM", "ROMX9"}      # Gowin block RAM cells


def cell_kind(type_: str, params: dict) -> str:
    """What a placed cell is, for the drawing: lut, ff, lut+ff, carry, dsp, ram, io, global or other. An iCE40
    logic cell holds a LUT, a carry and a flip-flop; its parameters say which of them are in use."""
    def on(key):
        return str(params.get(key, "")).strip("0") != ""

    if type_ == "ICESTORM_LC":
        ff, lut = on("DFF_ENABLE"), on("LUT_INIT")
        return "carry" if on("CARRY_ENABLE") else "lut+ff" if ff and lut else "ff" if ff else "lut"
    if type_ in _GOWIN_BSRAM:
        return "ram"
    return next((kind for part, kind in _KINDS if part in type_.upper()), "other")


def generic_utilization(toolchain: str, raw: dict) -> dict:
    """luts / ffs / dsp / bram as [used, available] from nextpnr's own resource names."""
    from .vendors.flows import RESOURCE_NAMES

    out = {}
    for kind, key in (("luts", "luts"), ("ffs", "ffs"), ("dsp", "dsps"), ("bram", "brams")):
        names = [n for n in RESOURCE_NAMES.get(toolchain, {}).get(key, ()) if n in raw]
        if names:
            out[kind] = [sum(raw[n]["used"] for n in names), sum(raw[n]["available"] for n in names)]
    return out


def _gowin_db(family: str):
    import apycula
    from apycula import chipdb

    return chipdb.load_chipdb(str(Path(apycula.__file__).parent / f"{family}.msgpack.xz"))


_GOWIN_KINDS = (("BSRAM", "ram"), ("DSP", "dsp"), ("MULT", "dsp"), ("IOB", "io"), ("LUT", "logic"))


def gowin_geometry(family: str) -> dict:
    db = _gowin_db(family)
    kinds = {}
    for ttyp, tile in db.tiles.items():
        bels = {b.rstrip("0123456789") for b in tile.bels}
        kinds[ttyp] = next((c for prefix, c in _GOWIN_KINDS if any(b.startswith(prefix) for b in bels)), "empty")
    return {"cols": db.cols, "rows": db.rows,
            "tiles": [[c, r, kinds.get(db.grid[r][c], "empty")] for r in range(db.rows) for c in range(db.cols)],
            "source": f"Apycula chip database {family}"}


def device_geometry(target: Target, cells: list[dict]) -> dict:
    """cols, rows and what is known about the tile kinds (Gowin: ``tiles``, every tile as [x, y, kind], kind one of
    logic, ram, dsp, io, empty; from the chip database for Gowin, else see :func:`_grid_tiles`; iCE40 also
    ``columns``, the block RAM columns); grown to cover every placed cell."""
    if target.family == "gowin":
        geo = gowin_geometry(target.gowin_family)
    else:
        cols, rows, ram = GRIDS[target.family].get(target.device, (0, 0, ()))
        geo = {"cols": cols, "rows": rows, "columns": [{"x": x, "type": "ram"} for x in ram],
               "ioRing": True, "source": "tile grid of the chip database as nextpnr draws it; DSP and block RAM "
                                         "tiles outside the listed columns are those the placed design uses"}
    if cells:
        geo["cols"] = max(geo["cols"], max(c["x"] for c in cells) + 1)
        geo["rows"] = max(geo["rows"], max(c["y"] for c in cells) + 1)
    if "tiles" not in geo:
        geo["tiles"] = _grid_tiles(geo["cols"], geo["rows"], [c["x"] for c in geo["columns"]], cells)
    return {"family": target.family, **geo}


def _grid_tiles(cols: int, rows: int, ram_columns: list[int], cells: list[dict]) -> list[list]:
    """Every tile as [x, y, kind] where the chip database gives only the grid: I/O on the edge, block RAM in the
    listed columns, logic elsewhere, and a tile that holds a placed DSP or block RAM cell is of that kind (the DSP
    blocks of an iCE40 UP sit in the edge columns, an ECP5's DSP and RAM in rows of their own)."""
    kind = {(x, y): "io" if x in (0, cols - 1) or y in (0, rows - 1) else "ram" if x in ram_columns else "logic"
            for y in range(rows) for x in range(cols)}
    for c in cells:
        if c["kind"] in ("dsp", "ram"):
            kind[c["x"], c["y"]] = c["kind"]
    return [[x, y, k] for (x, y), k in kind.items()]


def _gowin_cst(netlist: dict, top: str, target: Target) -> str:
    """Any I/O pins of the package for the design's ports (the placement does not depend on them)."""
    db = _gowin_db(target.gowin_family)
    package, device, _ = db.packages[target.device]
    config = {"TMS", "TCK", "TDI", "TDO", "JTAGSEL_N", "RECONFIG_N", "READY", "DONE", "MODE0", "MODE1", "MODE2"}
    pins = [p for p, (loc, funcs) in sorted(db.pinout[device][package].items(),
                                            key=lambda kv: (len(kv[1][1]), int(kv[0])))
            if loc.startswith("IO") and not config & set(funcs)]
    ports = netlist["modules"][top]["ports"]
    bits = sum(len(info["bits"]) for info in ports.values())
    if bits > len(pins):
        raise ToolError("nextpnr-gowin", f"the design alone has {bits} port bits and the {target.device} package has "
                        f"{len(pins)} I/O pins: it can be placed only as a board design (ports behind the board's link)")
    lines = []
    for port, info in ports.items():
        width = len(info["bits"])
        for i in range(width):
            lines.append(f'IO_LOC "{port if width == 1 else f"{port}[{i}]"}" {pins[len(lines)]};')
    return "\n".join(lines) + "\n"


def place(build_dir: Path, design: str, top: str, target: Target, clock_mhz: float | None = None, board=None) -> dict:
    """Synthesize `design` (the Verilog files in build_dir, top module `top`) and place it with nextpnr. With
    `board`, the design is the board design (the design inside the board's wrapper) and is synthesized and
    constrained as the board's build flow does it (siliconize.vendors.flows: the same Yosys command, the board's
    pins, clock and seed), so the placement is the one of the bitstream. Raises ``ToolError`` with the tool and
    the reason when a tool is missing or fails."""
    from .vendors import flows

    yosys, pnr = find_yosys(), _json_cmd(target.family)
    if yosys is None:
        raise ToolError("yosys", "yosys not found", missing=True)
    if pnr is None:
        raise ToolError(f"nextpnr-{target.family}", f"nextpnr for {target.family} not found", missing=True)
    toolchain = _TOOLCHAIN[target.family]
    stem = f"{top}_{target.family}"
    netlist, placed, report = f"{stem}.json", f"{stem}_placed.json", f"{stem}_report.json"
    synth = flows.open_synth(board, toolchain) if board else f"synth_{target.family}"
    code, out = _run([*yosys, "-q", "-p", f"read_verilog {design}; {synth} -top {top} -json {netlist}"], build_dir)
    if code != 0:
        raise ToolError("yosys", _errors(out))
    cmd = [pnr, *target.args, "--json", netlist, "--write", placed, "--report", report, "--no-route", "--seed", "1"]
    if clock_mhz:
        cmd += ["--freq", f"{clock_mhz:g}"]
    if board:
        cmd += flows.open_constraints(board, toolchain)[1].split()
    elif target.family == "ice40":
        cmd.append("--pcf-allow-unconstrained")
    elif target.family == "ecp5":
        cmd.append("--lpf-allow-unconstrained")
    else:
        cst = f"{stem}.cst"
        (Path(build_dir) / cst).write_text(_gowin_cst(json.loads((Path(build_dir) / netlist).read_text()), top, target))
        cmd += ["--vopt", f"cst={cst}"]
    code, out = _run(cmd, build_dir)
    if code != 0 or not (Path(build_dir) / placed).exists():
        raise ToolError(f"nextpnr-{target.family}", _errors(out))
    cells = parse_placed((Path(build_dir) / placed).read_text(), {Path(f).name for f in design.split()})
    raw = json.loads((Path(build_dir) / report).read_text()).get("utilization", {}) if (Path(build_dir) / report).exists() else {}
    fmax, _, _ = flows.parse_nextpnr_log(out)     # nextpnr's own timing of the placed design (not routed: estimated nets)
    return {"kind": "placed", "family": target.family, "placer": Path(pnr).name, "device": {"name": target.device,
            **device_geometry(target, cells)}, "cells": cells, "fmaxMHz": fmax,
            "utilization": {**generic_utilization(toolchain, raw),
                            "raw": {k: [v["used"], v["available"]] for k, v in raw.items() if v["used"]}}}


def _errors(output: str) -> str:
    """What a tool said went wrong: its ERROR lines, else the end of its output."""
    lines = output.strip().splitlines()
    errors = [line for line in lines if line.startswith("ERROR")]
    return "\n".join(errors[:8] or lines[-8:])


class ToolError(Exception):
    """A tool the request needs is missing or failed; ``tool`` names it."""

    def __init__(self, tool: str, message: str, missing: bool = False):
        super().__init__(message)
        self.tool, self.missing = tool, missing


def estimate(build_dir: Path, design: str, top: str, synth_target: str, device: str | None) -> dict:
    """The design's Yosys cell counts spread over ESTIMATE_COLUMNS equal columns in proportion to the device's LUTs
    (when the device is known), filled from the left. No coordinates: it is not a placement."""
    r: ToolResult = synthesize(build_dir, design, top, synth_target)
    if r.tool == "none":
        raise ToolError("yosys", r.summary, missing=True)
    if not r.ok:
        raise ToolError("yosys", r.summary)
    cells = cell_counts(r.summary) if r.summary and r.summary[0].isdigit() else {}
    used = {"luts": sum(n for c, n in cells.items() if c.startswith("LUT") or c == "INV"),
            "ffs": sum(n for c, n in cells.items() if c.startswith("FD")),
            "dsp": sum(n for c, n in cells.items() if c.startswith("DSP"))}
    info = DEVICES.get(device or "")
    limit = {"luts": info["luts"], "dsp": info["dsp"]} if info else {}
    family = info["family"] if info else synth_target
    columns = []
    if limit.get("luts"):
        per = limit["luts"] / ESTIMATE_COLUMNS
        left = used["luts"]
        for i in range(ESTIMATE_COLUMNS):
            take = min(left, per)
            columns.append({"index": i, "luts": round(take), "capacity": round(per)})
            left -= take
    # A square of logic tiles that holds the device's LUTs (the design's own when the device is not known) inside a
    # ring of I/O: a drawing of how full the device is. The real floor plan is the vendor's.
    side = math.isqrt(max(1, -(-(limit.get("luts") or used["luts"]) // LUTS_PER_TILE)) - 1) + 3
    pair = lambda k: [used[k], limit[k]] if limit.get(k) else None      # noqa: E731
    return {"kind": "estimate", "label": "packed estimate from Yosys cell counts, not a placement",
            "placer": f"Yosys cell counts ({SYNTH_TARGETS[synth_target].split()[0]})",
            "family": family, "device": {"name": device, "family": family, "cols": side, "rows": side,
                                         "lutsPerTile": LUTS_PER_TILE, "ioRing": True},
            "calibrated": family in fit.CALIBRATED, "columns": columns, "counts": used,
            "utilization": {"luts": pair("luts"), "ffs": None, "dsp": pair("dsp")}}
