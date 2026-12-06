# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Does the whole board design fit the device's LUTs?

``--board`` (which implies the board's device) already bounds the DSP blocks by sharing
multipliers (siliconize.scheduling).  This module checks the other limit, the 6-input LUTs, on the finished
design *including the board wrapper*, before the vendor tool is started (Yosys on the bare design had
missed the wrapper: fft64_loop's frame of 400 bytes costs about 1000 LUTs of it).

The estimate is a linear model of what Yosys' ``synth_xilinx`` counts in the board top level (design +
wrapper): LUTs and inverters, flip-flops and CARRY4 cells.  ISE's mapper uses more LUTs than Yosys where
registers sit behind wide multiplexers and in carry chains, so flip-flops and carry cells carry weight.  The
coefficients were fitted (linear programme: the estimate is never below the ISE map result of any design,
and its overestimate is smallest where it matters, weighted by the design's size) to ISE 14.7 *map* results
of 42 XC6SLX9 board builds, the reference designs of scripts/hw_regress.py (tests/data/ise_map_luts.json;
regenerate with scripts/calibrate_fit.py; tests/test_fit.py pins ``estimate >= ISE map`` on all of them).
Constant tables: Yosys leaves a ROM written as a ``case`` (the weights of a Dense layer in block RAM, the lookup
tables of a transformer) in LUTs, where XST puts it into block RAM, so each bit of such a table (`rom_bits`) takes
back a small credit; without it a model whose ROMs are most of its LUTs (the tiny transformer: 49 kbit) is refused
at about 5,900 LUTs where ISE maps it in 4,900.

Terms of earlier fits that no longer earned their place were dropped: the frame size (the wrapper's frame
registers are flip-flops, which are counted anyway) and the XST multiply-accumulate workaround (a guarded
sum at most costs a DSP block's multiplier in the fabric; since the accumulator exits read their registers,
no design pays it).

Slices: ISE packs the design more densely the fuller the device is (occupied slices / (LUT-FF pairs / 4) is
1.3 for small designs and 1.03 for fft64_loop, which occupies 98% of the slices at 87% of the LUTs), so the
LUT-FF pairs are not predictable from Yosys' counts (fits of them overestimate by 40% or refuse fft64_loop).
The estimate does not model slices; a design that packs badly shows up as an ISE failure.

Routing. A design that fills the device may map and still not route: `ml_conv_grouped` (a conv model whose feature
maps are registers) mapped at 97% of the XC6SLX9's LUTs and 100% of its slices and the router had not finished
after an hour, while `fft64_loop` (estimated at 99%, mapped at 87% of the LUTs, 98% of the slices) routes. The estimate
cannot tell the two apart, so a design whose estimate is above `CROWDED` (90%) of the LUTs is a *warning* ("may not
route"), never a refusal. Where the LUTs go is listed by hardware loop (`parts`: the flip-flop bits of its
loop-carried registers; each costs about a LUT again in its load multiplexer).

An estimate above the device's LUTs is an error: the design is not built (no per-design override, see
share more, shrink the design, or pick a bigger device).  Spartan-6 is calibrated against ISE, Artix-7 against Vivado's
synthesis (`XILINX7`: the Yosys LUTs, CARRY4 cells and DSP blocks of the board design, fitted to the 75 Arty A7 builds of
tests/data/vivado_map_luts.json, regenerate with ``scripts/calibrate_fit.py --board arty_a7_35``; the estimate is never below
Vivado's slice LUTs, and 1.06 times them on average for the designs above 5,000 LUTs) and ECP5 against nextpnr (see below); the other
Yosys family (iCE40) is reported but not enforced.

ECP5 (M16.14). The Spartan-6 terms do not apply: Yosys' `synth_ecp5` has no CARRY4 or FD cells, so the Xilinx estimate saw only
the LUT4 count and put an 11,000-LUT4 design at 7,000 (the lane count of a loop design was chosen from it: tiny_transformer got
two copies and needed 170% of the device). The ECP5 estimate predicts what nextpnr counts as `TRELLIS_COMB` (a LUT4 is one, a
CCU2C carry cell is two and a bit; the wide-mux cells PFUMX and L6MUX21 are inside the LUTs' count) from the Yosys count of LUT4
and CCU2C cells in the board design. Fitted like the Spartan-6 one (linear programme: never below nextpnr on any design, smallest
overestimate) to the 63 ULX3S-25F builds of tests/data/nextpnr_comb.json (every design of scripts/hw_regress.py built by
scripts/calibrate_open.py, and the M16.14 designs); tests/test_fit.py pins `estimate >= nextpnr` on all of them.

Families without a Yosys estimate of their own (MAX 10: YoWASP `synth_intel` fails on initialised block RAM) are judged
by the vendor's synthesis where it is installed (Quartus Analysis & Synthesis on the board design, `VENDOR`: the count of
logic elements it reports), and otherwise by a Yosys count of the same design as 4-input LUTs (`synth_ice40 -dsp`) calibrated
against Quartus over every design of scripts/hw_regress.py (`PROXY`, tests/data/quartus_les.json, regenerate with
scripts/calibrate_fit_quartus.py; docs/ML.md, "The fit judge"). Both are enforced."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

from .scheduling import DEVICES
from .tools import cell_counts, find_yosys, synthesize

CALIBRATED = ("spartan6", "ecp5", "xilinx7")
CROWDED = 0.90       # above this share of the LUTs the design may not route (a warning, see above)
CONSTANT, PER_YOSYS_LUT, PER_YOSYS_FF, PER_CARRY4, PER_ROM_BIT = 111.59, 0.642, 0.313, 1.971, -0.021
ECP5 = (185.0, 0.987, 0.0, 2.786, 0.0, 0.0)      # the same terms for nextpnr's TRELLIS_COMB (see above): constant, per LUT4, per CCU2C
# Families judged by the vendor's synthesis (the module that runs it) and, without the tool, by Yosys' count for another family
# (the Yosys synthesis command) with the coefficients (constant, per LUT, per flip-flop, per carry cell, per ROM bit) fitted
# to the vendor's count (scripts/calibrate_fit_quartus.py). `-dsp` keeps the multipliers out of the LUTs as the vendor does
# (the scheduler bounds them by the device's blocks).
# Artix-7 (Vivado's synthesis of the Arty A7 builds of tests/data/vivado_map_luts.json, scripts/calibrate_fit.py --board
# arty_a7_35): the same coefficients in the same order, plus one per DSP block Yosys maps a multiplier to. Vivado builds the
# multipliers of many designs from LUTs (matmul4_fit: 64 Yosys DSP blocks, none in Vivado, 5,123 LUTs against Yosys' 787), so
# without the DSP term the fit has to cover them with a constant of 4,700 LUTs; flip-flops and ROM bits earned no weight.
XILINX7 = (1484.187, 0.305, 0.0, 2.18, 0.0, 48.376)
COEFFICIENTS = {"ecp5": ECP5, "xilinx7": XILINX7}      # by family; the others use Spartan-6's (the five constants above, no DSP term)
VENDOR = {"max10": "quartus"}
UNIT = {"max10": "logic elements"}       # what the vendor of a family counts, where it is not LUTs
PROXY = {"max10": ("synth_ice40 -dsp", (0.0, 0.803, 0.836, 0.556, 0.080, 0.0))}
# Quartus' synthesis counts every register in a logic element of its own where the Fitter packs it with the LUT in front of it:
# over the designs of tests/data/quartus_les.json the Fitter places up to 19.8% fewer elements than the synthesis estimates (the
# 19 designs the Fitter was run on: ml_groupnorm, 9,637 to 7,726). A design the synthesis puts over the device by less than
# this share is placed by the Fitter, whose count decides.
SYNTHESIS_OVERESTIMATE = 0.20


@dataclass(frozen=True)
class Fit:
    device: str
    luts: int          # the estimate
    limit: int
    yosys_luts: int
    enforced: bool
    measure: "Measure | None" = None
    parts: tuple = ()          # ((label, flip-flop bits), ...) largest first, see :func:`parts`
    source: str = ""           # what counted: "" (the Yosys estimate of the family) or the vendor-judge's description
    chip: str = ""             # the selected board and its part, as the messages name it ("" : the device)
    unit: str = "LUTs"         # what the family's vendor counts (UNIT)

    @property
    def name(self) -> str:
        return self.chip or self.device

    @property
    def fits(self) -> bool:
        return self.luts <= self.limit

    @property
    def crowded(self) -> bool:
        """Fits, but above CROWDED of the LUTs: the router may not finish."""
        return self.fits and self.luts > CROWDED * self.limit

    def message(self) -> str:
        """Why the design does not fit, or may not route, in numbers; '' when it is comfortably within the device."""
        if self.fits and not self.crowded:
            return ""
        m = self.measure
        pct = round(100 * self.luts / self.limit)
        head = (f"does not fit {self.name}: needs about {self.luts:,} of {self.limit:,} {self.unit} ({pct}%)" if not self.fits else
                f"may not route on {self.name}: needs about {self.luts:,} of {self.limit:,} {self.unit} ({pct}%); designs above "
                f"{round(100 * CROWDED)}% of the {self.unit} often fail to route")
        if m:
            head += f", {m.ffs} flip-flops, {m.carry} carry cells"
        if self.parts:
            head += ". Largest parts (register bits): " + "; ".join(f"{name} {bits}" for name, bits in self.parts)
        return head

    def summary(self) -> str:
        pct = 100 * self.luts / self.limit
        if self.source:
            return f"{self.name}: about {self.luts:,} of {self.limit:,} {self.unit} ({pct:.0f}%; {self.source})"
        return (f"{self.name}: about {self.luts:,} of {self.limit:,} {self.unit} ({pct:.0f}%; Yosys counts {self.yosys_luts:,} "
                f"in the full board design)" + ("" if self.enforced else "; the model is not calibrated for this family"))


class Measure(NamedTuple):
    """Yosys' view of the board design."""
    luts: int          # LUTs and inverters
    ffs: int           # flip-flops
    carry: int         # CARRY4 cells
    rom_bits: int = 0  # bits of the design's constant `case` tables (see :func:`rom_bits`)
    dsps: int = 0      # DSP blocks Yosys maps multipliers to (Vivado builds many of them from LUTs, see XILINX7)


def rom_bits(verilog: str) -> int:
    """Bits of the constant tables of generated Verilog: every ``case`` of at least 16 arms that only assigns constants
    to one register (`entries` x the register's width)."""
    widths = {m[2]: int(m[1]) + 1 if m[1] else 1
              for m in re.finditer(r"^\s*reg (?:signed )?(?:\[(\d+):0\] )?(\w+);", verilog, re.M)}
    total = 0
    for body in re.findall(r"^\s*case \(.*?\n(.*?)^\s*endcase", verilog, re.M | re.S):
        arms = re.findall(r"^\s*[\w']+: (\w+) = [\w']+;", body, re.M)
        if len(arms) >= 16 and arms[0] in widths:
            total += len(arms) * widths[arms[0]]
    return total


def parts(verilog: str, top: int = 4) -> tuple:
    """The flip-flop bits of the generated design by hardware loop (the loop-carried and latched registers of one loop are one part),
    largest first, as ((label, bits), ...): the label is the loop and the source line of its statement."""
    bits: dict = {}
    for m in re.finditer(r"^\s*reg (?:signed )?(?:\[(\d+):0\] )?\w+;\s*// (loop \d+) (?:loop-carried|latched value).*?// (\S+?):([\d,]+)$",
                         verilog, re.M):
        key = f"{m[2]} ({m[3]}:{m[4].split(',')[-1]})"
        bits[key] = bits.get(key, 0) + (int(m[1]) + 1 if m[1] else 1)
    return tuple(sorted(bits.items(), key=lambda kv: -kv[1])[:top])


def estimate(m: Measure, coefficients: tuple | None = None) -> int:
    """LUTs the vendor map will use, from the Yosys count of the full board design (`coefficients`: those of a PROXY family,
    default Spartan-6's)."""
    const, per_lut, per_ff, per_carry, per_rom, per_dsp = coefficients or (CONSTANT, PER_YOSYS_LUT, PER_YOSYS_FF, PER_CARRY4,
                                                                          PER_ROM_BIT, 0.0)
    return round(const + per_lut * m.luts + per_ff * m.ffs + per_carry * m.carry + per_rom * m.rom_bits + per_dsp * m.dsps)


def measure(out: Path, design: str, wrapper: str, top: str, family: str, command: str | None = None) -> Measure | None:
    """Synthesize the board design with Yosys (the family's `synth_*`, or `command`); None when Yosys is missing or fails."""
    if find_yosys() is None:
        return None
    r = synthesize(out, f"{design} {wrapper}", top, family, command=command)
    if not r.ok:
        return None
    cells = cell_counts(r.summary)
    return Measure(sum(n for c, n in cells.items() if c.startswith(("LUT", "SB_LUT")) or c == "INV"),
                   sum(n for c, n in cells.items() if c.startswith(("FD", "SB_DFF"))),
                   cells.get("CARRY4", 0) + cells.get("SB_CARRY", 0) + cells.get("CCU2C", 0),
                   rom_bits((Path(out) / design).read_text()),
                   sum(n for c, n in cells.items() if c.startswith("DSP")))


def check(out: Path, design: str, wrapper: str, top: str, device: str, board=None):
    """Synthesize the board design with Yosys and estimate its LUTs on `device` (`board`: the selected board, named in the
    messages with its part; its constraints are what the vendor's synthesis of a MAX 10 design needs); None when Yosys is
    missing or fails (the estimate is then simply not available)."""
    family = DEVICES[device]["family"]
    if family in VENDOR:
        f = vendor_check(out, design, wrapper, top, device, family, board)
    else:
        m = measure(out, design, wrapper, top, family)
        f = m and Fit(device, estimate(m, COEFFICIENTS.get(family)), DEVICES[device]["luts"], m.luts, family in CALIBRATED, m,
                      parts((Path(out) / design).read_text()))
    return f and replace(f, chip=f"{board.name} ({board.part})" if board is not None else "", unit=UNIT.get(family, "LUTs"))


def vendor_check(out: Path, design: str, wrapper: str, top: str, device: str, family: str, board=None):
    """The fit of a family with no Yosys estimate: the vendor's own synthesis when it is installed, else the calibrated Yosys
    count (`PROXY`); None when neither is available."""
    from .vendors import quartus

    limit, text = DEVICES[device]["luts"], (Path(out) / design).read_text()
    if board is not None and quartus.timing_available() is None:
        used = quartus.synthesize(Path(out), [design, wrapper], top, board).get("Total logic elements")
        if used is not None:
            source = "Quartus synthesis"
            if limit < used <= limit / (1 - SYNTHESIS_OVERESTIMATE):       # the synthesis is not exact here: place it
                placed = quartus.synthesize(Path(out), [design, wrapper], top, board, fit=True).get("Total logic elements")
                if placed is not None:
                    used, source = placed, "Quartus synthesis and Fitter"
            return Fit(device, used, limit, 0, True, None, parts(text), source)
    command, coefficients = PROXY[family]
    m = measure(out, design, wrapper, top, family, command)
    if m is None:
        return None
    return Fit(device, estimate(m, coefficients), limit, m.luts, True, m, parts(text),
               "Yosys count calibrated against Quartus; Quartus is not installed")
