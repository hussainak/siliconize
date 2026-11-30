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
Terms of earlier fits that no longer earned their place were dropped: the frame size (the wrapper's frame
registers are flip-flops, which are counted anyway) and the XST multiply-accumulate workaround (a guarded
sum at most costs a DSP block's multiplier in the fabric; since the accumulator exits read their registers,
no design pays it).

Slices: ISE packs the design more densely the fuller the device is (occupied slices / (LUT-FF pairs / 4) is
1.3 for small designs and 1.03 for fft64_loop, which occupies 98% of the slices at 87% of the LUTs), so the
LUT-FF pairs are not predictable from Yosys' counts (fits of them overestimate by 40% or refuse fft64_loop).
The estimate does not model slices; a design that packs badly shows up as an ISE failure.

An estimate above the device's LUTs is an error: the design is not built (no per-design override, see
share more, shrink the design, or pick a bigger device).  Only Spartan-6 is calibrated; other
families are reported but not enforced."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from .scheduling import DEVICES
from .tools import cell_counts, find_yosys, synthesize

CALIBRATED = ("spartan6",)
CONSTANT, PER_YOSYS_LUT, PER_YOSYS_FF, PER_CARRY4 = 112, 0.64, 0.307, 2.06


@dataclass(frozen=True)
class Fit:
    device: str
    luts: int          # the estimate
    limit: int
    yosys_luts: int
    enforced: bool

    @property
    def fits(self) -> bool:
        return self.luts <= self.limit

    def summary(self) -> str:
        pct = 100 * self.luts / self.limit
        return (f"{self.device}: about {self.luts} of {self.limit} LUTs ({pct:.0f}%; Yosys counts {self.yosys_luts} "
                f"in the full board design)" + ("" if self.enforced else "; the model is not calibrated for this family"))


class Measure(NamedTuple):
    """Yosys' view of the board design."""
    luts: int          # LUTs and inverters
    ffs: int           # flip-flops
    carry: int         # CARRY4 cells


def estimate(m: Measure) -> int:
    """LUTs the vendor map will use, from the Yosys count of the full board design."""
    return round(CONSTANT + PER_YOSYS_LUT * m.luts + PER_YOSYS_FF * m.ffs + PER_CARRY4 * m.carry)


def measure(out: Path, design: str, wrapper: str, top: str, family: str) -> Measure | None:
    """Synthesize the board design with Yosys; None when Yosys is missing or fails."""
    if find_yosys() is None:
        return None
    r = synthesize(out, f"{design} {wrapper}", top, family)
    if not r.ok:
        return None
    cells = cell_counts(r.summary)
    return Measure(sum(n for c, n in cells.items() if c.startswith("LUT") or c == "INV"),
                   sum(n for c, n in cells.items() if c.startswith("FD")), cells.get("CARRY4", 0))


def check(out: Path, design: str, wrapper: str, top: str, device: str):
    """Synthesize the board design with Yosys and estimate its LUTs on `device`; None when Yosys is missing
    or fails (the estimate is then simply not available)."""
    family = DEVICES[device]["family"]
    m = measure(out, design, wrapper, top, family)
    if m is None:
        return None
    return Fit(device, estimate(m), DEVICES[device]["luts"], m.luts, family in CALIBRATED)
