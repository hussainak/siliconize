# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The design `siliconize SOURCE --board B` builds, as one function, so that everything that must agree with the
bitstream (the CLI, `siliconize.host --port sim`, the Device `fpga` target) builds the same Verilog: the same
compile options (the board's defaults, observed example calls), the same pipelining, hence the same design hash.
"""

from __future__ import annotations

from pathlib import Path

from . import boards, timing
from .frontend import compile_file
from .scheduling import DEVICES, is_multicycle


def board_defaults(board_name: str) -> dict:
    """What a design built for a board gets unless the user says otherwise (no hand tuning): the board's clock as
    the timing target, its family's delay model, and its device's DSP blocks as the multiplier budget."""
    b = boards.get(board_name)
    out = {"clock": b.clock_hz / 1e6, "family": delay_family(board_name)}
    part = b.part.split("-")[0].lower()          # (a part number goes on after the device: xc7a35t + icsg324)
    device = next((d for d in DEVICES if part.startswith(d)), None)
    if device:
        out["fit"] = device
    return out


# Board catalog family -> delay model (siliconize.timing.FAMILIES), where the names differ.
_DELAY_MODELS = {"artix7": "xilinx7"}
FALLBACK_FAMILY = "spartan6"      # the delays used for a family that has no model of its own


def delay_family(board_name: str | None) -> str:
    """The delay model everything that schedules or reports timing for a board uses (the scheduler, the
    pipeliner, the Verilog header, the estimates): the board family's own, else the fallback's delays, which
    :func:`delay_model_label` then says. Without a board: the fallback."""
    family = boards.get(board_name).family if board_name else None
    family = _DELAY_MODELS.get(family, family)
    return family if family in timing.FAMILIES else FALLBACK_FAMILY


def delay_model_label(board_name: str | None) -> str:
    """How an estimate made with :func:`delay_family` is described: the model, and whether it was calibrated
    against the vendor's timing report."""
    fam = delay_family(board_name)
    family = boards.get(board_name).family if board_name else fam
    if _DELAY_MODELS.get(family, family) not in timing.FAMILIES:
        return f"estimate (no calibrated model for {family}; {fam} delays)"
    return f"{fam} model" if timing.FAMILIES[fam].calibrated else f"{fam} model, not calibrated"


def design_verilog(graph, compiler, source_name: str, clock_mhz: float | None = None, board_name: str | None = None):
    """(Verilog text, pipeline plan or None, clock in MHz or None) of a compiled design, as the CLI writes it.

    `clock_mhz` is the explicit --clock; otherwise a function's own ``@schedule(clock=)``, else the board's.
    Multi-cycle designs were scheduled for the clock by the compiler; single-cycle datapaths are pipelined here.
    Stream designs come out of siliconize.stream, cycle-level designs are not handled (they have no dataflow graph)."""
    from .api import unproven_header
    from .pipeline import pipeline
    from .verilog import emit_verilog

    top = graph.name
    fam = delay_family(board_name)
    label = f"{source_name}:{top}"
    if getattr(graph, "is_stream", False):
        from .stream import emit_stream

        graph.family = fam
        verilog, plan = emit_stream(graph, label, clock_mhz or getattr(graph, "clock", None), fam)
        return verilog, plan, clock_mhz or getattr(graph, "clock", None)
    if clock_mhz is None:
        own = getattr(getattr(compiler.module, top, None), "__siliconize_options__", {}).get("clock")
        clock_mhz = own or (board_defaults(board_name).get("clock") if board_name else None)
    plan = None
    if clock_mhz is not None and not is_multicycle(graph):
        plan = pipeline(graph, clock_mhz, fam, label)
    return unproven_header(graph) + (plan.verilog() if plan else emit_verilog(graph, label)), plan, clock_mhz


def compile_board_design(source: str | Path, top: str | None, board_name: str):
    """(graph, compiler, Verilog text) of `source` exactly as `siliconize SOURCE --top TOP --board B` builds it."""
    source = Path(source)
    graph, compiler = compile_file(source, top, {}, observe=True, option_defaults=board_defaults(board_name))
    if getattr(graph, "is_cycle", False):
        return graph, compiler, None
    verilog, _, _ = design_verilog(graph, compiler, source.name, None, board_name)
    return graph, compiler, verilog
