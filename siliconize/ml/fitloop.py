# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The layout choice, checked by the real fit estimate.

``layout.choose_layout`` orders the candidate layouts with a formula (the cheapest in cycles first: everything unrolled
that the device's LUTs hold). The formula is only a first guess: it does not see the convolutions, the pooling loops or
the board wrapper. So the generated design is compiled for the board and measured with the fit estimate of
``siliconize.fit`` (Yosys on the whole board design); while it does not fit the device, the next layout is tried (one more
stage as a loop with its weights in block RAM) until one fits or no stage is left to move (the design is then written
as it is, and ``--board`` says in numbers that it does not fit, see ``Fit.message``).

Only a device whose estimate is enforced judges: Spartan-6, ECP5 and Artix-7 (``fit.CALIBRATED``, against ISE, nextpnr and Vivado) and MAX 10 (the logic
elements Quartus' own synthesis reports, or, without Quartus, Yosys' count calibrated against it: ``fit.VENDOR``,
``fit.PROXY``); for any other the formula's choice stands.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from .layout import choose_layout


def measure(path: Path, top: str, board: str):
    """The fit estimate (``fit.Fit``) of the module at `path` built for `board`; None where there is none (no Yosys and no
    vendor tool, a cycle-level design, a device without an enforced model)."""
    from .. import steps

    board = getattr(board, "name", board)               # a Board or its name
    c = steps.compile_design(path, top, board=board)
    if c.kind != "dataflow":
        return None
    built = steps.build_dataflow(c)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp)
        gen = steps.write_dataflow(c, built, out, 4, 1)
        spec, files = steps.write_board(board, out, c.graph, gen.design, gen.inputs, gen.expected, False)
        report = steps.check_fit(out, gen.design, files, spec)
    return report.fit if report.status == "checked" and report.fit.enforced else None


def write_fitted(q, path: Path, top: str, board: str, device: str, write_with) -> None:
    """Write the module with the first layout that fits `board` (`write_with(min_ram)` writes one)."""
    min_ram, last = 0, -1
    while True:
        write_with(min_ram)
        layout = choose_layout(q, device, min_ram)
        if len(layout.ram_layers) <= last:          # nothing more to move: this is the smallest layout
            return
        fit = measure(path, top, board)
        if fit is None or fit.fits:
            return
        last = len(layout.ram_layers)
        min_ram = last + 1
