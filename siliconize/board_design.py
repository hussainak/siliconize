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
    the timing target, its family's delay model and its device's DSP blocks as the multiplier budget.  (The link
    rate, which decides automatic lanes, is added only by :func:`compile_for_board`, the one flow that checks that
    the lanes fit the device.)"""
    b = boards.get(board_name)
    out = {"clock": b.clock_hz / 1e6, "family": delay_family(board_name)}
    part = b.part.lower()          # (a part number goes on after the device: xc7a35t + icsg324, lfe5u-25f + -6bg381c)
    device = max((d for d in DEVICES if part.startswith(d)), key=len, default=None)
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


def fit_pipelining(graph, compiler, source_name: str, board_name: str | None, recompile, clock_mhz=None):
    """(graph, compiler) with software pipelining (siliconize.scheduling._modulo_schedule) only where the board design
    fits the board's device. Overlapping iterations costs registers, so a design that fills the device unpipelined
    can overflow it pipelined; when the LUT estimate of the pipelined board design (siliconize.fit, the check every
    build makes) refuses it, or finds it crowded (above `fit.CROWDED` of the LUTs: ISE then packs 99% of the slices
    and misses the clock, ocr8_cnn4 pipelined 31.5 ns against 20 ns, unpipelined 73% of the LUTs), `recompile()` (the
    same compilation with pipelining off) is used instead. Without a
    board or device, a pipelined loop, Yosys or a calibrated estimate, nothing changes."""
    blocks = getattr(graph, "blocks", None) or []
    if (not board_name or getattr(graph, "is_stream", False) or getattr(graph, "is_cycle", False)
            or not any(getattr(b, "II", None) for b in blocks)):
        return graph, compiler
    f = _board_fit(graph, compiler, source_name, board_name, clock_mhz)
    return (recompile() if f is not None and f.enforced and (not f.fits or f.crowded) else (graph, compiler))


def compile_board_design(source: str | Path, top: str | None, board_name: str):
    """(graph, compiler, Verilog text) of `source` exactly as `siliconize SOURCE --top TOP --board B` builds it."""
    source = Path(source)
    graph, compiler = compile_for_board(source, top, board_name, observe=True)
    if getattr(graph, "is_cycle", False):
        return graph, compiler, None
    verilog, _, _ = design_verilog(graph, compiler, source.name, None, board_name)
    return graph, compiler, verilog


def compile_for_board(source: str | Path, top: str | None, board_name: str, options: dict | None = None,
                      clock_mhz: float | None = None, **kw):
    """(graph, compiler) of `source` with the board's defaults and `options` (the explicit ones), as every flow that
    must agree with the bitstream compiles it.  When the compiler chose a number of lanes itself
    (:func:`siliconize.scheduling.auto_lanes`), the copies must fit the device: Yosys estimates the LUTs of the whole
    board design (siliconize.fit), and the count goes down until it fits.  Without Yosys nothing proves that copies
    fit, so the design gets one lane.  Then a software-pipelined loop must fit too (:func:`fit_pipelining`)."""
    options = dict(options or {})
    source = Path(source)
    defaults = {**board_defaults(board_name), "link": boards.get(board_name).baud / 10}   # bytes/s, 10 bits a byte
    graph, compiler = compile_file(source, top, options, option_defaults=defaults, **kw)
    n = graph.lanes if getattr(graph, "lanes_auto", False) else 1
    while n > 1:
        luts = _board_fit(graph, compiler, source.name, board_name, clock_mhz)
        if luts is not None and luts.fits:
            break
        n = max(1, min(n - 1, int(n * luts.limit / luts.luts))) if luts is not None else 1
        options = {**options, "lanes": n}
        graph, compiler = compile_file(source, top, options, option_defaults=defaults, **kw)
        if n > 1:
            graph.notes.append(f"lanes: {n} chosen automatically (more would not fit {defaults['fit']})")
    graph, compiler = fit_pipelining(graph, compiler, source.name, board_name, lambda: compile_file(
        source, top, {**options, "modulo": False}, option_defaults=defaults, **kw), clock_mhz)
    return fit_crowding(graph, compiler, source.name, board_name, lambda factor: compile_file(
        source, top, {**options, "lanes": graph.lanes, "modulo": any(getattr(b, "II", None) for b in getattr(graph, "blocks", None) or [])},
        option_defaults={**defaults, "crowding": factor}, **kw), clock_mhz)


def fit_crowding(graph, compiler, source_name: str, board_name: str | None, recompile, clock_mhz=None):
    """(graph, compiler) with the phases of a multi-cycle design budgeted for the nets of a crowded device. The delay
    model is calibrated on small probes; a design that fills the device places its logic far apart and its nets are
    slower. `timing.fit_crowd` fits that from the measured designs (docs/TIMING.md 2c): where the family has a
    `crowd_slope`, Yosys' LUT4 count of the whole board design (siliconize.fit), as a share of the device above
    `timing.CROWD_FREE`, shrinks the phase budget by `1 + slope * (share - CROWD_FREE)`; `recompile(factor)` schedules
    again (with the lane count and pipelining already chosen). Without a board, device, Yosys or slope, or for a design
    with no phases, nothing changes (Spartan-6 and iCE40 output is unchanged)."""
    if (not board_name or getattr(graph, "is_stream", False) or getattr(graph, "is_cycle", False)
            or not is_multicycle(graph) or not timing.family(delay_family(board_name)).crowd_slope):
        return graph, compiler
    f = _board_fit(graph, compiler, source_name, board_name, clock_mhz)
    if f is None:
        why = "no device budget for this board" if board_defaults(board_name).get("fit") is None else "Yosys is missing or failed"
        graph.warnings.append(f"fit check failed ({why}): crowding not applied, timing estimate may be optimistic")
        return graph, compiler
    use = f.yosys_luts / f.limit
    factor = 1.0 + timing.family(delay_family(board_name)).crowd_slope * max(0.0, use - timing.CROWD_FREE)
    if factor <= 1.0:
        return graph, compiler
    graph, compiler = recompile(round(factor, 2))
    graph.notes.append(f"crowded device (Yosys counts {use:.0%} of the LUTs): phases budgeted for nets {factor:.2f} times slower")
    return graph, compiler


def _board_fit(graph, compiler, source_name: str, board_name: str, clock_mhz=None):
    """The :class:`siliconize.fit.Fit` of the whole board design of `graph` (None: no device known, Yosys missing or
    failed)."""
    import tempfile

    from . import fit
    from .boards import bridge

    device = board_defaults(board_name).get("fit")
    if device is None:
        return None
    board = boards.get(board_name)
    verilog, _, _ = design_verilog(graph, compiler, source_name, clock_mhz, board_name)
    with tempfile.TemporaryDirectory(prefix="siliconize_fit_") as tmp:
        out = Path(tmp)
        (out / "design.v").write_text(verilog)
        (out / "wrapper.v").write_text(bridge.emit_wrapper(graph, board, False, None, verilog))
        return fit.check(out, "design.v", "wrapper.v", board.top, device, board)
