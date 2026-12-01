# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Self-checking testbench generation.

The user's original Python function is the golden reference model: it is run
on corner cases and random inputs (or *every* possible input when the input
space is small enough), the expected outputs are written to a ``$readmemh``
vector file, and a Verilog testbench streams the vectors through the design
one per clock cycle, comparing every output.
"""

from __future__ import annotations

import itertools
import math
import random
import re
import sys
import warnings
from pathlib import Path

from .fixed import port_formats, to_python_args
from .floats import FloatType, corner_patterns, domain, domain_size, random_pattern
from .tools import RUN_TIMEOUT
from .ir import Graph
from .types import HWType
from .types import HWType, field_slices, pack_fields
from .verilog import decl, port_names

EXHAUSTIVE_LIMIT_BITS = 16


def _corners(t: HWType) -> list[int]:
    return _range_corners(t.min, t.max)


def _range_corners(lo: int, hi: int) -> list[int]:
    vals = {lo, hi, 0, 1, lo + 1, hi - 1, hi // 2}
    if lo < 0:
        vals |= {-1, lo // 2}
    return sorted(v for v in vals if lo <= v <= hi)


def generate_inputs(graph: Graph, count: int, seed: int) -> tuple[list[tuple[int, ...]], bool]:
    """Returns (input_vectors, exhaustive?).  Inputs stay inside the range the design is specified for:
    the port type, narrowed by the range asserts at the top of the function (the Python golden model
    raises on anything else)."""
    ranges = [n.attrs.get("range", (n.lo, n.hi)) for n in graph.inputs]
    in_formats, _ = port_formats(graph)
    floats = [f if isinstance(f, FloatType) else None for f in in_formats]   # float ports: bit patterns, no NaN payloads
    sizes = [domain_size(f) if f else hi - lo + 1 for f, (lo, hi) in zip(floats, ranges)]
    if math.prod(sizes) <= 1 << EXHAUSTIVE_LIMIT_BITS:
        values = [domain(f) if f else range(lo, hi + 1) for f, (lo, hi) in zip(floats, ranges)]
        return list(itertools.product(*values)), True
    rng = random.Random(seed)
    vectors: list[tuple[int, ...]] = []
    corner_sets = [corner_patterns(f) if f else _range_corners(lo, hi) for f, (lo, hi) in zip(floats, ranges)]
    n_combos = 1
    for c in corner_sets:
        n_combos *= len(c)
    if n_combos <= 1 << 16:
        combos = list(itertools.product(*corner_sets))
        if len(combos) > 512:
            combos = rng.sample(combos, 512)
    else:  # e.g. array arguments: sample corner combinations instead of listing them all
        combos = sorted({tuple(rng.choice(c) for c in corner_sets) for _ in range(512)})
    vectors += combos
    vectors += [tuple(random_pattern(f, rng) if f else rng.randint(lo, hi) for f, (lo, hi) in zip(floats, ranges))
                for _ in range(count)]
    return vectors, False


def call_python(fn, graph: Graph, args: tuple[int, ...]) -> tuple[int, ...]:
    """Call the original Python function on flat raw port values; returns flat raw port values.

    * Fixed-point inputs are passed as ``T.from_raw(raw)``; a result returned through a
      fixed-point port becomes ``T(result).raw`` (the documented default conversion), exactly
      what the hardware applies.
    * Array parameters are passed as Python lists; returned lists/tuples are flattened in
      element order, exactly like the hardware ports.
    * NumPy parameters (``np.int8``, ``NDArray[np.int8, (2, 2)]``) are passed as NumPy scalars /
      arrays of that dtype and shape, so the function computes exactly as NumPy does; returned
      NumPy arrays are flattened in C order.  The call runs with NumPy's overflow and
      divide-by-zero warnings silenced (the values are NumPy's defaults either way).
    """
    values = to_python_args(graph, args)
    arg_shapes = graph.arg_shapes or [None] * len(values)
    arg_np = getattr(graph, "arg_np", None) or [None] * len(arg_shapes)
    np = sys.modules.get("numpy")  # set if the program uses NumPy (never imported here otherwise)
    py_args, i = [], 0
    for shape, spec in zip(arg_shapes, arg_np):
        if shape is None:
            v = values[i] if spec is None else np.dtype(spec[0]).type(values[i])
            i += 1
        else:
            v = list(values[i:i + shape]) if spec is None else np.array(values[i:i + shape], spec[0]).reshape(spec[1])
            i += shape
        py_args.append(v)
    if np is None:
        r = fn(*py_args)
    else:  # NumPy's overflow / divide-by-zero RuntimeWarnings do not change its results
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            r = fn(*py_args)
    out_types = [t for _, _, t in graph.outputs]
    _, out_formats = port_formats(graph)
    shapes = graph.out_shapes
    if shapes and any(s is not None for s in shapes):
        parts = list(r) if graph.out_is_tuple else [r]
        if len(parts) != len(shapes):
            raise ValueError(f"{graph.name}{tuple(py_args)} returned {len(parts)} values, expected {len(shapes)}")
        flat = []
        for part, shape in zip(parts, shapes):
            if shape is None:
                flat.append(part)
            else:
                part = part.ravel().tolist() if hasattr(part, "ravel") else list(part)  # NumPy arrays: C order
                if len(part) != shape:
                    raise ValueError(f"{graph.name}{tuple(py_args)} returned an array of {len(part)} values, expected {shape}")
                flat += part
        r = tuple(flat)
    else:
        r = tuple(r) if isinstance(r, (tuple, list)) else (r,)
    if len(r) != len(out_types):
        raise ValueError(f"{graph.name}{args} returned {len(r)} values, expected {len(out_types)}")
    return raw_outputs(graph, r)


def raw_outputs(graph: Graph, values) -> tuple[int, ...]:
    """Python result values -> raw output port values (wrapped to the declared types, fixed point as raw)."""
    _, out_formats = port_formats(graph)
    out_types = [t for _, _, t in graph.outputs]
    return tuple(t.wrap(int(v)) if f is None else f.raw_of(v) for v, t, f in zip(values, out_types, out_formats))


def golden_outputs(fn, graph: Graph, inputs: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    return [call_python(fn, graph, args) for args in inputs]


def vector_file(graph: Graph, inputs, outputs) -> str:
    fields = [n.attrs["type"] for n in graph.inputs] + [t for _, _, t in graph.outputs]
    total = sum(t.width for t in fields)
    digits = (total + 3) // 4
    lines = []
    for ins, outs in zip(inputs, outputs):
        lines.append(f"{pack_fields(ins + outs, fields):0{digits}x}")
    return "\n".join(lines) + "\n"


# Default handshake stress of the generated testbench: out_ready is low on ~30% of the cycles and
# in_valid low on ~10% (pseudo-random, reproducible), so every design is checked under output
# back-pressure (results held stable until taken) and with input bubbles.
STALL = 0.30
GAP = 0.10


def xorshift_verilog(var: str) -> str:
    """One step of a 32-bit xorshift generator (plain Verilog: works in every simulator)."""
    return f"{var} = {var} ^ ({var} << 13); {var} = {var} ^ ({var} >> 17); {var} = {var} ^ ({var} << 5);"


def driver_lines(reads: list[str], n: str, assigns: list[str]) -> list[str]:
    """The testbench driver: after reset, offers transfer `sent` (the `assigns` set its ports) on
    every cycle except random gaps (GAP); it is taken on a clock edge where in_ready is high."""
    L = ["    initial begin"] + [f"        {r}" for r in reads]
    L += ["        repeat (20) @(negedge clk);  // > 100 ns: lets vendor netlists finish their global reset (GSR)",
          "        rst = 1'b0;",
          f"        while (sent < {n}) begin",
          "            @(negedge clk);",
          "            " + xorshift_verilog("rnd_in"),
          "            if ({1'b0, rnd_in[7:0]} < GAP) begin",
          "                in_valid = 1'b0;",
          "                @(posedge clk);",
          "            end else begin",
          "                in_valid = 1'b1;"]
    L += [f"                {x}" for x in assigns]
    L += ["                #1 taken = in_ready;  // sampled before the clock edge that accepts the input",
          "                @(posedge clk);",
          "                if (taken) sent = sent + 1;",
          "            end",
          "        end",
          "        @(negedge clk);",
          "        in_valid = 1'b0;",
          "    end"]
    return L


def consumer_lines(watched: list[str], count: str) -> list[str]:
    """Start of the consumer (an `always @(negedge clk)` block, left open after the line that
    begins handling a taken output): a result left waiting must stay offered and unchanged
    (`watched` signals), then out_ready is chosen at random (STALL) for the coming clock edge."""
    changed = " || ".join(f"({n} !== held_{n})" for n in watched)
    L = ["    always @(negedge clk) begin",
         f"        if (!rst && holding && (!out_valid || {changed})) begin",
         "            errors = errors + 1;",
         f"            if (errors <= 10) $display(\"FAIL: output #%0d changed or was withdrawn while out_ready was "
         f"low\", {count});",
         "        end",
         "        " + xorshift_verilog("rnd_out"),
         "        out_ready = !({1'b0, rnd_out[7:0]} < STALL);",
         "        if (!rst && out_valid && !out_ready) begin",
         "            holding = 1'b1;"]
    L += [f"            held_{n} = {n};" for n in watched]
    L += ["        end",
          "        if (!rst && out_valid && out_ready) begin"]
    return L


def _threshold(p: float) -> int:
    if not 0.0 <= p < 1.0:
        raise ValueError(f"stall/gap probability must be in [0, 1), got {p}")
    return round(p * 256)


NETLIST_SECONDS = 600                # what a gate-level simulation of one design may take
SECONDS_PER_LINE_CYCLE = 1.2e-7     # Icarus on an XST netlist: fft64_loop, 38000 lines, 2.8 s for a vector of ~650 cycles


def limit_vectors(tb: str, cycles_per_vector: float | None, netlist_lines: int, seconds: float = NETLIST_SECONDS,
                  at_least: int = 32) -> str:
    """The testbench `emit_testbench` wrote, with fewer vectors when the gate-level simulation of a netlist of
    `netlist_lines` lines would take more than `seconds` (event driven: time ~ lines x cycles, the cycles being the
    typical cycles per vector of a multi-cycle design times the vectors).  fft64_loop would take 70 minutes for
    the 1512 vectors the compiler writes.  The vectors kept are the first ones of the file (corners, then random);
    single-cycle designs (`cycles_per_vector` None) and short runs keep all of them.  `at_least` vectors are kept
    only while they fit in half the simulator's run time limit (a slow machine, the estimate's error), and never
    fewer than one: the 4-channel digits CNN, 43,000 cycles per vector, would need ~3 hours for 32."""
    n = re.search(r"localparam integer N  = (\d+);", tb)
    if not (n and cycles_per_vector):
        return tb
    per_vector = SECONDS_PER_LINE_CYCLE * netlist_lines * 1.25 * cycles_per_vector      # (1.25: gaps and stalls)
    fits = max(1, int(RUN_TIMEOUT / 2 / per_vector))
    keep = min(int(n.group(1)), max(min(at_least, fits), int(seconds / per_vector)))
    return tb.replace(n.group(0), f"localparam integer N  = {keep};", 1)


def write_cycles(tb_path: Path, graph, inputs) -> tuple[list, list[int]]:
    """For a multi-cycle design: the cycles each of a sample of the vectors takes (its cycle-accurate model).  Their
    mean goes beside the testbench (`tb_x.cycles`, read by `ise.netlist_check` for `limit_vectors`); it is not part
    of the testbench, so that the ISE cache of scripts/hw_regress.py (a hash of the Verilog) stays valid."""
    sample = inputs[:: max(1, len(inputs) // 64)]   # a report and an estimate: the cycle model is slow on big designs
    lat = [graph.run(*v)[1] for v in sample]
    tb_path.with_suffix(".cycles").write_text(f"{sum(lat) / len(lat):.1f}\n")
    return sample, lat


def emit_testbench(graph: Graph, n_vectors: int, vector_filename: str, max_latency: int | None = None,
                   stall: float = STALL, gap: float = GAP, seed: int = 1) -> str:
    """Self-checking testbench. Results are checked in order whenever a result is taken
    (``out_valid && out_ready``), so it works for any latency. ``max_latency`` (cycles from an
    accepted input to its result, e.g. a multi-cycle design's proven bound) sets the watchdog: it
    fails when no result arrives for longer than that. It defaults to the design's own proven
    bound (``graph.max_latency`` for multi-cycle designs); without one the watchdog allows a few
    cycles per vector (pipelined designs).

    Handshake stress: ``out_ready`` is low on a pseudo-random fraction ``stall`` of the cycles,
    ``in_valid`` on a fraction ``gap``. While a result waits (``out_valid`` high, ``out_ready``
    low) the testbench checks that it stays valid and unchanged (output back-pressure, see the
    contract in verilog.py). ``stall=0, gap=0`` drives the design flat out.
    """
    if max_latency is None:
        max_latency = getattr(graph, "max_latency", None)
    in_names, out_names = port_names(graph)
    in_types = [n.attrs["type"] for n in graph.inputs]
    out_types = [t for _, _, t in graph.outputs]
    widths = [t.width for t in in_types + out_types]
    total = sum(widths)
    stall_t, gap_t = _threshold(stall), _threshold(gap)

    # bit slices of each field inside a packed vector (MSB first)
    slices = [f"[{hi}:{lo}]" for hi, lo in field_slices(widths, total - 1)]
    in_slices, out_slices = slices[: len(in_types)], slices[len(in_types):]

    name = graph.module
    L = []
    L.append(f"// Self-checking testbench for `{name}`, generated by siliconize.")
    L.append(f"// Expected values come from running the original Python function ({n_vectors} vectors).")
    L.append(f"// out_ready is low on ~{100 * stall_t / 256:.0f}% of the cycles and in_valid on ~{100 * gap_t / 256:.0f}% "
             "(pseudo-random); a result")
    L.append("// waiting for out_ready must stay valid and unchanged.")
    L.append("`timescale 1ns/1ps")
    L.append("`default_nettype none")
    L.append(f"module tb_{name};")
    L.append(f"    localparam integer N  = {n_vectors};")
    L.append(f"    localparam integer VW = {total};")
    L.append(f"    localparam [8:0] STALL = 9'd{stall_t};  // out_ready low when a random byte < STALL")
    L.append(f"    localparam [8:0] GAP   = 9'd{gap_t};  // in_valid low when a random byte < GAP")
    L.append("    reg [VW-1:0] vectors [0:N-1];")
    L.append("")
    L.append("    reg clk = 1'b0;")
    L.append("    reg rst = 1'b1;")
    L.append("    reg in_valid = 1'b0;")
    L.append("    reg out_ready = 1'b0;")
    for n, t in zip(in_names, in_types):
        L.append(f"    reg  {decl(t)} {n} = 0;")
    L.append("    wire in_ready;")
    L.append("    wire out_valid;")
    for n, t in zip(out_names, out_types):
        L.append(f"    wire {decl(t)} {n};")
        L.append(f"    reg  {decl(t)} exp_{n};")
        L.append(f"    reg  {decl(t)} held_{n};")
    for n, t in zip(in_names, in_types):
        L.append(f"    reg  {decl(t)} chk_{n};")
    L.append("")
    conns = ", ".join([".clk(clk)", ".rst(rst)", ".in_valid(in_valid)", ".in_ready(in_ready)"]
                      + [f".{n}({n})" for n in in_names] + [".out_valid(out_valid)", ".out_ready(out_ready)"]
                      + [f".{n}({n})" for n in out_names])
    L.append(f"    {name} dut ({conns});")
    L.append("")
    L.append("    always #5 clk = ~clk;")
    L.append("")
    L.append("    integer sent = 0;")
    L.append("    integer checked = 0;")
    L.append("    integer errors = 0;")
    L.append("    reg taken;")
    L.append("    reg holding = 1'b0;  // a result was offered and not taken: it must not change")
    L.append(f"    reg [31:0] rnd_in = 32'd{(0x2545F491 * seed) & 0xFFFFFFFF or 1}, "
             f"rnd_out = 32'd{(0x9E3779B9 * seed) & 0xFFFFFFFF or 1};")
    L.append("")
    reads = [f"$readmemh(\"{vector_filename}\", vectors);"]
    L += driver_lines(reads, "N", [f"{n} = vectors[sent]{s_};" for n, s_ in zip(in_names, in_slices)])
    L.append("")
    L.append("    // Consumer + checker: picks out_ready for the coming clock edge, checks that a result left")
    L.append("    // waiting is still offered unchanged, and compares every taken result with the Python model.")
    fmt_in = " ".join(f"{n}=%0d" for n in in_names)
    fmt_out = " ".join(f"{n}=%0d (expected %0d)" for n in out_names)
    args = ", ".join([f"chk_{n}" for n in in_names] + [x for n in out_names for x in (n, f"exp_{n}")])
    mismatch = " || ".join(f"({n} !== exp_{n})" for n in out_names)
    L += consumer_lines(out_names, "checked")
    L.append("            holding = 1'b0;")
    for n, s_ in zip(in_names, in_slices):
        L.append(f"            chk_{n} = vectors[checked]{s_};")
    for n, s_ in zip(out_names, out_slices):
        L.append(f"            exp_{n} = vectors[checked]{s_};")
    L.append(f"            if ({mismatch}) begin")
    L.append("                errors = errors + 1;")
    L.append(f"                if (errors <= 10) $display(\"MISMATCH #%0d: {fmt_in} -> {fmt_out}\", checked, {args});")
    L.append("            end")
    L.append("            checked = checked + 1;")
    L.append("            if (checked == N) begin")
    L.append("                if (errors == 0) $display(\"PASS: all %0d vectors matched the Python model\", N);")
    L.append("                else $display(\"FAIL: %0d of %0d vectors mismatched\", errors, N);")
    L.append("                $finish;")
    L.append("            end")
    L.append("        end")
    L.append("    end")
    L.append("")
    if max_latency is None:
        L.append("    // Watchdog")
        L.append("    initial begin")
        L.append("        #(40 * (N + 100));")
        L.append("        $display(\"FAIL: timeout after %0d of %0d results\", checked, N);")
        L.append("        $finish;")
        L.append("    end")
    else:
        limit = min(max_latency, 1 << 30) + 64
        L.append(f"    // Watchdog: a result must arrive within the proven latency bound ({max_latency} cycles).")
        L.append(f"    localparam integer MAX_WAIT = {limit};")
        L.append("    integer wait_cycles = 0;")
        # On the falling edge like the rest of the testbench: with a rising-edge block here, Verilator 5.49
        # (--timing) evaluated sort4's combinational network wrongly (41568 of 65536 vectors; Icarus and the
        # board were correct). Nothing in a testbench should share the design's clock edge.
        L.append("    always @(negedge clk) begin")
        L.append("        if (rst || out_valid) wait_cycles <= 0;")
        L.append("        else wait_cycles <= wait_cycles + 1;")
        L.append("        if (wait_cycles > MAX_WAIT) begin")
        L.append("            $display(\"FAIL: timeout after %0d of %0d results (no result for %0d cycles)\", checked, N, wait_cycles);")
        L.append("            $finish;")
        L.append("        end")
        L.append("    end")
    L.append("endmodule")
    L.append("`default_nettype wire")
    return "\n".join(L) + "\n"
