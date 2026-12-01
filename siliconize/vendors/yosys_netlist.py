# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Gate-level netlist checks with Yosys, one per FPGA family.

`netlist_check` is the Yosys counterpart of `siliconize.vendors.ise.netlist_check`. For one
device family it

1. synthesizes the generated design with that family's Yosys flow (``synth_xilinx``,
   ``synth_ice40``, ``synth_ecp5``, ``synth_gowin``, ``synth_intel``, ...), which maps it onto
   the family's real primitives: LUTs, carry chains, flip-flops, DSP multipliers, block RAMs;
2. writes the mapped netlist as structural Verilog (``write_verilog -noattr``) and refuses it
   if any generic (``$``-prefixed) Yosys cell is left unmapped, or if it uses a cell whose
   model is only a black-box stub;
3. simulates that netlist under Icarus Verilog with the family's **cell simulation models**
   (the ``cells_sim.v`` files shipped with Yosys) against the golden Python vectors, using the
   same generated self-checking testbench as RTL simulation.

What this proves: the circuit built from the family's primitives behaves exactly like the
Python, for every vector. It exercises the technology mapping (carry chains, DSP inference and
packing, LUT mapping, FSM extraction) the way that family's hardware sees it. What it does not
prove: that the *vendor's* synthesizer (Vivado, Quartus, Radiant, Gowin EDA, Libero) builds the
same circuit. Those tools are checked separately where available (`siliconize.vendors.ise`), see
docs/PORTABILITY.md.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..tools import VERILATOR_BUILD, ToolResult, _run, find_iverilog, find_verilator, find_yosys, find_yosys_datdir


@dataclass(frozen=True)
class Family:
    synth: str                    # Yosys synthesis command; {top} is replaced
    models: tuple[str, ...]       # cell simulation models, relative to the Yosys share dir
    vendor: str                   # who makes the devices
    devices: str                  # example devices / boards
    dsp: bool = True              # multipliers map to (and are simulated as) the family's DSP blocks
    defines: tuple[str, ...] = field(default=())   # -D defines for the models
    includes: tuple[str, ...] = field(default=())  # include dirs (relative to the share dir)
    fixes: tuple[str, ...] = field(default=())     # cell models replaced by MODEL_FIXES (Yosys model bugs)
    simulator: str = "iverilog"   # preferred netlist simulator (see _simulate)
    notes: str = ""


# Options used to keep every netlist simulatable with *behavioural* models:
# * -nodsp: Yosys ships only black-box stubs (no behaviour) for the DSP blocks of ECP5
#   (MULT18X18D), Gowin (MULT9X9/MULT18X18), PolarFire (MACC_PA) and UltraScale+ (DSP48E2).
# * -nobram for Cyclone IV E / 10 LP: the M9K model is a black box too, and synth_intel fails
#   on ROMs ("Can't find object for defparam INIT" in brams_map_m9k.v).
# * -nobram for Cyclone V and Efinix: their block-RAM models are not legal Verilog (M10K: a
#   non-constant part select; EFX_RAM_5K: overridden localparams); Icarus and Verilator reject them.
# `dsp=False` thus means multipliers are LUTs and carry chains in this check.
_SLE_NOTE = ("simulated with Verilator: the CFG/ARI1 LUT models are X-pessimistic (an X on an input the "
             "function ignores still gives X), so registers that are don't-care until loaded hang a 4-state "
             "simulation of FSMs")
FAMILIES: dict[str, Family] = {
    "xc7": Family("synth_xilinx -family xc7 -top {top} -flatten", ("xilinx/cells_sim.v",),
                  "AMD Xilinx", "7-series: Artix-7, Kintex-7, Zynq-7000 (DSP48E1)"),
    "xc6s": Family("synth_xilinx -family xc6s -top {top} -flatten", ("xilinx/cells_sim.v",),
                   "AMD Xilinx", "Spartan-6 (DSP48A1)"),
    "xcup": Family("synth_xilinx -family xcup -nodsp -top {top} -flatten", ("xilinx/cells_sim.v",),
                   "AMD Xilinx", "UltraScale+ fabric (CARRY8, LUT6)", dsp=False),
    "ice40": Family("synth_ice40 -top {top}", ("ice40/cells_sim.v",), "Lattice", "iCE40 HX/LP (iCEstick)",
                    dsp=False, defines=("ICE40_HX",)),
    "ice40up": Family("synth_ice40 -dsp -top {top}", ("ice40/cells_sim.v",), "Lattice",
                      "iCE40 UltraPlus (SB_MAC16), e.g. iCEBreaker", defines=("ICE40_U",)),
    "ecp5": Family("synth_ecp5 -nodsp -top {top}", ("ecp5/cells_sim.v",), "Lattice", "ECP5 (ULX3S, OrangeCrab)",
                   dsp=False, includes=("ecp5",)),
    "machxo2": Family("synth_lattice -family xo2 -top {top}", ("lattice/cells_sim_xo2.v",), "Lattice",
                      "MachXO2", dsp=False, includes=("lattice",)),
    "nexus": Family("synth_nexus -top {top}", ("nexus/cells_sim.v",), "Lattice", "Nexus: CrossLink-NX, Certus-NX",
                    includes=("nexus",)),
    "gowin": Family("synth_gowin -nodsp -top {top}", ("gowin/cells_sim.v",), "Gowin", "GW1N/GW2A (Tang Nano)",
                    dsp=False, simulator="verilator",
                    notes="simulated with Verilator: Icarus 12 crashes on, or mis-simulates, netlists of Gowin ALU cells"),
    "cycloneive": Family("synth_intel -family cycloneive -nobram -top {top}", ("intel/cycloneive/cells_sim.v",),
                         "Intel (Altera)", "Cyclone IV E (DE0-Nano)", dsp=False, fixes=("dffeas",)),
    "cyclone10lp": Family("synth_intel -family cyclone10lp -nobram -top {top}", ("intel/cyclone10lp/cells_sim.v",),
                          "Intel (Altera)", "Cyclone 10 LP", dsp=False, fixes=("dffeas",)),
    "cyclonev": Family("synth_intel_alm -family cyclonev -nobram -top {top}",
                       ("intel_alm/common/alm_sim.v", "intel_alm/common/dff_sim.v", "intel_alm/common/dsp_sim.v",
                        "intel_alm/common/mem_sim.v", "intel_alm/common/misc_sim.v"),
                       "Intel (Altera)", "Cyclone V (DE10-Nano, DE1-SoC)", defines=("cyclonev",)),
    "efinix": Family("synth_efinix -nobram -top {top}", ("efinix/cells_sim.v",), "Efinix", "Trion", dsp=False),
    "polarfire": Family("synth_microchip -nodsp -top {top}", ("microchip/cells_sim.v",), "Microchip", "PolarFire",
                        dsp=False, fixes=("SLE",), simulator="verilator", notes=_SLE_NOTE),
    "sf2": Family("synth_sf2 -top {top}", ("sf2/cells_sim.v",), "Microchip", "SmartFusion2 / IGLOO2", dsp=False,
                  fixes=("SLE",), simulator="verilator", notes=_SLE_NOTE),
    "gatemate": Family("synth_gatemate -top {top} -nomx8", ("gatemate/cells_sim.v",), "Cologne Chip", "GateMate",
                      fixes=("CC_MULT",)),
    "anlogic": Family("synth_anlogic -top {top}", ("anlogic/cells_sim.v",), "Anlogic", "Eagle (Sipeed Tang)",
                      dsp=False),
    "quicklogic": Family("synth_quicklogic -family qlf_k6n10f -top {top}",
                         ("quicklogic/common/cells_sim.v", "quicklogic/qlf_k6n10f/cells_sim.v",
                          "quicklogic/qlf_k6n10f/dsp_sim.v", "quicklogic/qlf_k6n10f/brams_sim.v"),
                         "QuickLogic", "K6N10F eFPGA"),
}

# Corrected behavioural models for cells whose Yosys simulation model is wrong (Yosys 0.71).
# Each replaces the module of the same name in the family's model files, for simulation only;
# the synthesized netlist is unchanged. docs/PORTABILITY.md describes each defect.
MODEL_FIXES = {
    # intel/cyclone*/cells_sim.v ignores `ena` (and the async controls): every flip-flop with a
    # clock enable loads on every clock, so any FSM or enabled register mis-simulates.
    "dffeas": """module dffeas (output reg q, input d, clk, clrn, prn, ena, asdata, aload, sclr, sload);
    parameter power_up = "dontcare";
    parameter is_wysiwyg = "false";
    initial q = (power_up == "high") ? 1'b1 : 1'b0;
    always @(posedge clk or negedge clrn or negedge prn or posedge aload)
        if (!clrn) q <= 1'b0;
        else if (!prn) q <= 1'b1;
        else if (aload) q <= asdata;
        else if (ena) q <= sclr ? 1'b0 : sload ? asdata : d;
endmodule""",
    # sf2/ and microchip/cells_sim.v: the latch branch assigns q_ff instead of q_latch, so the
    # flip-flop is transparent while CLK is high and EN is set.
    # gatemate/cells_sim.v: the product is computed in `always @(*)`, which has no event when the inputs are
    # already set at time 0 (a testbench driving its first vector at time 0 races with the process start), so
    # P stays x until some input changes. A continuous assignment evaluates at time 0.
    "CC_MULT": """module CC_MULT #(parameter A_WIDTH = 0, parameter B_WIDTH = 0, parameter P_WIDTH = 0)(
    input signed [A_WIDTH-1:0] A,
    input signed [B_WIDTH-1:0] B,
    output signed [P_WIDTH-1:0] P
);
    assign P = A * B;
endmodule""",
    "SLE": """module SLE (output Q, input ADn, input ALn, input CLK, input D, input LAT, input SD, input EN, input SLn);
    reg q_latch, q_ff;
    always @(posedge CLK, negedge ALn)
        if (!ALn) q_ff <= !ADn;
        else if (EN) q_ff <= !SLn ? SD : D;
    always @*
        if (!ALn) q_latch = !ADn;
        else if (CLK && EN) q_latch = !SLn ? SD : D;
    assign Q = LAT ? q_latch : q_ff;
endmodule""",
}

# Generic cells that must not survive technology mapping ($scopeinfo is bookkeeping only).
_GENERIC_CELL = re.compile(r"^\s*\\?\$(?!scopeinfo)[A-Za-z_]\w*\s", re.M)
_KEYWORDS = {"module", "input", "output", "inout", "wire", "reg", "assign", "endmodule"}


def available(family: str = "xc7") -> str | None:
    """None if the check can run, else the reason it cannot."""
    if family not in FAMILIES:
        return f"unknown family {family!r} (known: {', '.join(FAMILIES)})"
    if find_yosys() is None:
        return "yosys not found (install yosys, or `pip install yowasp-yosys`)"
    if find_iverilog() is None:
        return "Icarus Verilog not found (needed to simulate the mapped netlist with the cell models)"
    datdir = find_yosys_datdir()
    if datdir is None:
        return "Yosys share directory (cell simulation models) not found"
    missing = [m for m in FAMILIES[family].models if not (datdir / m).exists()]
    if missing:
        return f"cell models missing from {datdir}: {', '.join(missing)}"
    return None


def blackbox_models(family: str) -> set[str]:
    """Cells that the family's model files declare as (* blackbox *): no behaviour to simulate."""
    datdir = find_yosys_datdir()
    names: set[str] = set()
    for m in FAMILIES[family].models:
        names |= set(re.findall(r"\(\*\s*blackbox\s*\*\)\s*module\s+\\?([\w$]+)", (datdir / m).read_text()))
    return names


def cell_counts(netlist: str) -> dict[str, int]:
    """Instance counts per cell type in a structural netlist."""
    counts: dict[str, int] = {}
    for m in re.finditer(r"^\s*\\?([A-Za-z_][\w$]*)\s+(?:#\s*\(|\\?[\w$.\[\]]+\s*\()", netlist, re.M):
        if m.group(1) not in _KEYWORDS:
            counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    return counts


def cell_summary(netlist: str) -> str:
    """'12 LUT4, 3 DSP48E1, ...' counted from the instances in a structural netlist."""
    counts = cell_counts(netlist)
    return ", ".join(f"{n} {c}" for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))) or "no cells"


def synthesize_netlist(build_dir: Path, design: str, top: str, family: str, work: Path) -> ToolResult:
    """Synthesize `design` for `family` and write the mapped netlist to work/<top>_netlist.v.

    On success the summary is the cell count of the netlist."""
    fam = FAMILIES[family]
    tool = f"yosys-{family}"
    netlist = f"{top}_netlist.v"
    shutil.copy(Path(build_dir) / design, work / design)
    script = (f"read_verilog {design}; {fam.synth.format(top=top)}; "
              f"delete t:$scopeinfo; opt_clean -purge; stat; write_verilog -noattr {netlist}")
    code, out = _run([*find_yosys(), "-q", "-l", "synth.log", "-p", script], work)
    log_path = work / "synth.log"
    log = log_path.read_text() if log_path.exists() else out
    if code != 0 or not (work / netlist).exists():
        why = f"exit code {code}" + (" (killed by a signal: out of memory or a time limit?)" if code < 0 else "")
        tail = "\n".join(log.strip().splitlines()[-10:])
        said = "\n".join(out.strip().splitlines()[-5:]) if out.strip() and log is not out else ""
        return ToolResult(False, tool, log, f"synthesis failed ({why}):\n{tail}" + (f"\nyosys said:\n{said}" if said else ""))
    text = (work / netlist).read_text()
    generic = sorted({m.group(0).strip() for m in _GENERIC_CELL.finditer(text)})
    if generic:
        return ToolResult(False, tool, log, f"unmapped generic cells in the netlist: {', '.join(generic)}")
    stubs = sorted(blackbox_models(family) & set(cell_counts(text)))
    if stubs:
        return ToolResult(False, tool, log,
                          f"netlist uses cells whose Yosys models are black boxes (cannot be simulated): {', '.join(stubs)}")
    return ToolResult(True, tool, log, cell_summary(text))


def netlist_check(build_dir: Path, design: str, top: str, testbench: str, family: str,
                  simulator: str = "auto") -> ToolResult:
    """Synthesize `design` (file in build_dir) for `family` with Yosys, then run `testbench`
    (file in build_dir, reading the *_vectors.hex files next to it) on the mapped netlist with
    the family's cell models. ok is True only when every vector matched."""
    tool = f"yosys-{family}"
    reason = available(family)
    if reason:
        return ToolResult(False, tool, "", f"skipped: {reason}")
    fam = FAMILIES[family]
    build_dir = Path(build_dir).resolve()
    work = build_dir / f"netlist_yosys_{family}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    synth = synthesize_netlist(build_dir, design, top, family, work)
    if not synth.ok:
        return synth

    for f in build_dir.glob("*.hex"):
        shutil.copy(f, work / f.name)
    shutil.copy(build_dir / testbench, work / testbench)
    code, out, sim = _simulate(work, fam, top, testbench, simulator)
    if code is None:
        return ToolResult(False, tool, out, "netlist compile failed:\n" + "\n".join(out.strip().splitlines()[-10:]))
    lines = [ln for ln in out.splitlines() if ln.startswith(("PASS", "FAIL", "MISMATCH"))]
    passed = code == 0 and any(ln.startswith("PASS") for ln in lines) and not any(
        ln.startswith(("FAIL", "MISMATCH")) for ln in lines)
    summary = "\n".join(lines[:11]) or out.strip()[-500:]
    return ToolResult(passed, tool, synth.output + "\n" + out, f"{summary}\n  cells: {synth.summary}\n  simulator: {sim}")


def _model_files(work: Path, fam: Family) -> list[str]:
    """The family's model files, with MODEL_FIXES applied (patched copies live in `work`)."""
    datdir = find_yosys_datdir()
    files = []
    for m in fam.models:
        src = datdir / m
        if not fam.fixes:
            files.append(str(src))
            continue
        text = src.read_text()
        for name in fam.fixes:
            text, n = re.subn(rf"(\(\*[^)]*\*\)\s*)?\bmodule\s+{name}\b.*?\bendmodule\b", lambda _: MODEL_FIXES[name],
                              text, count=1, flags=re.S)
        dst = work / ("fixed_" + m.replace("/", "_"))
        dst.write_text(text)
        files.append(str(dst))
    return files


def _simulate(work: Path, fam: Family, top: str, testbench: str, simulator: str):
    """(exit code or None if the netlist did not compile, output, simulator used).

    Icarus is preferred: it is 4-state, so an X (an uninitialized or undriven value) reaching
    an output is a mismatch. Families whose models Icarus cannot run correctly prefer Verilator
    (2-state: X becomes 0). With simulator="auto", a netlist Icarus cannot compile (or crashes
    on) is retried with Verilator; the summary always names the simulator used."""
    datdir = find_yosys_datdir()
    models = _model_files(work, fam)
    flags = [f"-D{d}" for d in fam.defines] + [f"-I{datdir / i}" for i in fam.includes]
    choice = fam.simulator if simulator == "auto" else simulator
    out = ""
    if choice == "iverilog":
        iverilog, vvp = find_iverilog()
        code, out = _run([*iverilog, "-g2012", *flags, "-o", "netlist.vvp", "-s", f"tb_{top}",
                          testbench, f"{top}_netlist.v", *models], work)
        if code == 0:
            code, more = _run([*vvp, "-n", "netlist.vvp"], work)
            return code, more, "iverilog"
        if simulator == "iverilog" or not find_verilator():
            return None, out, "iverilog"
    verilator = find_verilator()
    if not verilator:
        return None, out + "\nverilator not found", "verilator"
    code, more = _run([verilator, "--binary", *VERILATOR_BUILD, "-Wno-fatal", "-Wno-lint", "-Wno-style", *flags,
                       "--top-module", f"tb_{top}", "-o", "simv",
                       testbench, f"{top}_netlist.v", *models], work)
    if code != 0:
        return None, out + "\n" + more, "verilator"
    code, run = _run([str(work / "obj_dir" / "simv")], work)
    if out:
        return code, run, "verilator (fallback: Icarus could not compile this netlist; Verilator is 2-state)"
    return code, run, "verilator (2-state)"
