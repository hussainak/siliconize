# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Formal proof that the generated Verilog computes what the IR says (``siliconize --prove``).

What is proved, and what is not (docs/HOW_IT_WORKS.md, "Formal proof"):

* The golden model is the Python function. The IR is checked against it by simulation (every input where the
  input space is small, else corner cases and random vectors). This module closes the next step, IR -> RTL,
  for *every* input, with the open-source Yosys SAT solver.
* :func:`reference_verilog` writes a plain combinational module straight from the IR: one wire per node,
  every operation at the width of its exact value range, no scheduling, no pipelining, no sharing, no
  reciprocal or restoring-divider tricks (`/` and `%` with the floor correction written out).
  It is a separate, small emitter, not the optimising backend.
* :func:`prove` builds a miter of the generated top level and that reference and asks the solver whether any
  input sequence makes them differ. The top level has the valid/ready handshake and a latency of L cycles
  (1 for a combinational datapath, more for a pipelined one). Proved: for every sequence of inputs (any
  pattern, ``in_valid`` free, ``out_ready`` high, reset in the first cycle), whenever ``out_valid`` is 1 the
  outputs equal the reference applied to the inputs accepted L cycles earlier.
* Not proved: the stall rule (results held while ``out_ready`` is low; simulation checks it), multi-cycle FSM
  designs and loops (reported as ``unsupported``: simulation, netlist and board checks apply), stream and
  cycle-level designs, and that the Python function equals the IR (simulation).
* A solver timeout is ``not proved``, never a pass.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .ir import Graph, Node
from .scheduling import is_multicycle
from .tools import _run, find_yosys
from .types import signed_width
from .verilog import Namer, decl, port_names, signed_literal

DEFAULT_TIMEOUT = 120               # seconds the solver may take
_BINARY = {"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^",
           "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}


def _w(n: Node) -> int:
    """Width of the signed wire that holds the exact value of `n`."""
    return signed_width(n.lo, n.hi)


def reference_verilog(graph: Graph, module: str | None = None) -> str:
    """The IR as one plain combinational module (`module`, default ``ref_<name>``), ports named as the design's.

    Every node is a signed wire wide enough for its value range, so the Verilog context rules widen each operand
    by sign extension and nothing overflows. Cases the IR leaves undefined (division by zero, a shift amount or
    an index outside its proven range) arise only on paths a mux discards, so they cannot reach an output."""
    ins, outs = port_names(graph)
    module = module or f"ref_{graph.module}"
    namer = Namer(set(ins) | set(outs))
    ref: dict[int, str] = {}
    lines = []

    def val(n: Node) -> str:
        return signed_literal(n.attrs["value"]) if n.is_const else ref[n.id]

    for node, name in zip(graph.inputs, ins):
        ref[node.id] = namer.fresh(f"v_{name}")
        src = name if node.attrs["type"].signed else f"$signed({{1'b0, {name}}})"
        lines.append(f"    wire signed [{_w(node) - 1}:0] {ref[node.id]} = {src};")
    for n in graph.live_nodes():
        if n.op in ("input", "const"):
            continue
        ref[n.id] = name = namer.fresh(f"v{n.id}")
        lines += _node(n, name, val, namer)
    for (_, node, _), name in zip(graph.outputs, outs):
        lines.append(f"    assign {name} = {val(node)};")
    ports = [f"    input  wire {decl(n.attrs['type'])} {name}" for n, name in zip(graph.inputs, ins)]
    ports += [f"    output wire {decl(t)} {name}" for (_, _, t), name in zip(graph.outputs, outs)]
    return "\n".join([f"module {module} (", ",\n".join(ports), ");", *lines, "endmodule"]) + "\n"


def _node(n: Node, name: str, val, namer: Namer) -> list[str]:
    """The lines of one node: `wire signed [w-1:0] name = expression;` (plus helper wires for division and cast)."""
    op, a = n.op, [val(x) for x in n.args]
    pre: list[str] = []
    if op in _BINARY:
        e = f"{a[0]} {_BINARY[op]} {a[1]}"
    elif op == "neg":
        e = f"-{a[0]}"
    elif op == "inv":
        e = f"~{a[0]}"
    elif op == "assume":
        e = a[0]
    elif op == "shl":
        e = f"{a[0]} <<< {n.attrs['k']}"
    elif op == "shr":
        e = f"{a[0]} >>> {n.attrs['k']}"
    elif op == "cast":
        t = n.attrs["type"]
        raw = namer.fresh(f"{name}_w")
        pre.append(f"    wire [{t.width - 1}:0] {raw} = {a[0]};")      # truncation = wrap-around
        e = f"$signed({raw})" if t.signed else f"$signed({{1'b0, {raw}}})"
    elif op == "mux":
        e = f"({a[0]} != 0) ? {a[1]} : {a[2]}"
    elif op in ("floordiv", "mod"):
        wd = max(_w(x) for x in n.args) + 1
        q, r, differ = (namer.fresh(f"{name}_{s}") for s in ("q", "r", "d"))
        x, y = a
        pre += [f"    wire signed [{wd - 1}:0] {q} = {x} / {y};",        # truncates toward zero
                f"    wire signed [{wd - 1}:0] {r} = {x} % {y};",
                f"    wire {differ} = ({r} != 0) && (({x} < 0) != ({y} < 0));"]
        e = f"{differ} ? {q} - 1 : {q}" if op == "floordiv" else f"{differ} ? {r} + {y} : {r}"
    elif op in ("shlv", "shrv"):
        e = f"{a[0]} {'<<<' if op == 'shlv' else '>>>'} {a[1]}"
    elif op == "pow":
        e = " * ".join([a[0]] * n.attrs["k"])
    elif op == "sel":
        e = "0"
        for k in reversed(range(len(a) - 1)):
            e = f"({a[0]} == {signed_literal(n.attrs['lo'] + k)}) ? {a[1 + k]} : {e}"
    else:
        raise ValueError(f"no reference for op {op!r}")
    return pre + [f"    wire signed [{_w(n) - 1}:0] {name} = {e};"]


def miter_verilog(graph: Graph, latency: int) -> str:
    """The module ``formal_miter``: the design's top level (not in reset, ``out_ready`` high), the reference, and
    ``bad`` = the design shows a result (``out_valid``) that differs from the reference applied to the inputs it
    accepted `latency` cycles earlier (a chain of `latency` registers holds them)."""
    ins, outs = port_names(graph)
    width = {name: n.attrs["type"].width for n, name in zip(graph.inputs, ins)}
    owidth = {name: t.width for (_, _, t), name in zip(graph.outputs, outs)}
    L = ["module formal_miter (input clk, input in_valid, output bad"]
    L += [f"    , input [{width[i] - 1}:0] {i}" for i in ins]
    L += [");", "    wire out_valid, in_ready;"]
    L += [f"    wire [{owidth[o] - 1}:0] {o}, {o}_ref;" for o in outs]
    dut = ", ".join([".clk(clk)", ".rst(1'b0)", ".in_valid(in_valid)", ".in_ready(in_ready)", ".out_valid(out_valid)",
                     ".out_ready(1'b1)"] + [f".{p}({p})" for p in ins + outs])
    L.append(f"    {graph.module} dut ({dut});")
    for i in ins:
        L.append(f"    reg [{width[i] - 1}:0] {', '.join(f'{i}_d{k}' for k in range(1, latency + 1))};")
        L.append(f"    always @(posedge clk) begin {i}_d1 <= {i};"
                 + "".join(f" {i}_d{k} <= {i}_d{k - 1};" for k in range(2, latency + 1)) + " end")
    refc = ", ".join([f".{i}({i}_d{latency})" for i in ins] + [f".{o}({o}_ref)" for o in outs])
    L.append(f"    ref_{graph.module} ref ({refc});")
    L.append("    assign bad = out_valid && (" + " || ".join(f"{o} != {o}_ref" for o in outs) + ");")
    L.append("endmodule")
    return "\n".join(L) + "\n"


@dataclass
class Proof:
    """The result of :func:`prove`. `status`: proved | counterexample | not proved | unsupported | unavailable."""
    status: str
    detail: str = ""
    counterexample: dict = field(default_factory=dict)     # {input: value as an unsigned bit pattern} that makes the design differ
    seconds: float = 0.0

    @property
    def proved(self) -> bool:
        return self.status == "proved"

    @property
    def summary(self) -> str:
        return f"{self.status}: {self.detail}" if self.detail else self.status


def unsupported_reason(graph) -> str | None:
    """Why `graph` cannot be proved, or None: only combinational and pipelined dataflow designs can."""
    if getattr(graph, "is_cycle", False) or getattr(graph, "is_stream", False):
        return "stream and cycle-level designs are checked by simulation only"
    if is_multicycle(graph):
        return "multi-cycle (loop, shared unit) designs are checked by simulation only"
    return None


_REGISTERS = ("$dff", "$sdff", "$adff", "$aldff", "$dlatch", "$mem", "$sr", "$ff")


def register_depths(netlist: dict, top: str = "formal_miter", output: str = "bad") -> set[int] | str:
    """The numbers of registers on the paths from the inputs of module `top` to its port `output`, from a Yosys JSON
    netlist: a set (one number when every path crosses the same count), or a string saying why they cannot be told
    (a register that is not a plain D flip-flop, or a feedback loop)."""
    mod = netlist["modules"][top]
    depth: dict = {}                                    # net bit -> set of register counts of the paths reaching it
    for port in mod["ports"].values():
        if port["direction"] == "input":
            depth.update((b, {0}) for b in port["bits"] if isinstance(b, int))
    cells = list(mod["cells"].values())
    for c in cells:
        if c["type"].startswith(_REGISTERS) and c["type"] != "$dff":
            return f"a register of type {c['type']} (not a plain flip-flop)"
    for _ in range(len(cells) + 2):                     # fixed point: a feed-forward design settles
        changed = False
        for c in cells:
            dirs, conns = c["port_directions"], c["connections"]
            if c["type"] == "$dff":                     # bit by bit: a shift register feeds itself word-wise
                pairs = [([d], q, 1) for d, q in zip(conns["D"], conns["Q"])]
            else:
                ins = [b for p, bits in conns.items() if dirs[p] == "input" for b in bits]
                pairs = [(ins, b, 0) for p, bits in conns.items() if dirs[p] == "output" for b in bits]
            for ins, b, extra in pairs:
                reach = {d + extra for x in ins if x in depth for d in depth[x]}
                if isinstance(b, int) and not reach <= depth.get(b, set()):
                    depth[b] = depth.get(b, set()) | reach
                    changed = True
        if not changed:
            break
    else:
        return "feedback through registers"
    return set().union(*(depth.get(b, set()) for b in mod["ports"][output]["bits"]))


_COLLAPSE = """(* techmap_celltype = "$dff" *)
module collapse_dff (CLK, D, Q);
    parameter WIDTH = 1;
    parameter CLK_POLARITY = 1;
    input CLK;
    input [WIDTH-1:0] D;
    output [WIDTH-1:0] Q;
    assign Q = D;
endmodule
"""


def _counterexample(log: str) -> dict:
    """{input: bit pattern in decimal} from the table `sat -show-inputs` prints for the failing input."""
    out = {}
    for line in log.splitlines():
        m = re.match(r"^\s+\\(\w+)\s+(-?\d+)\s", line)
        if m and m[1] not in ("clk", "bad"):
            out[m[1]] = m[2]
    return out


def prove(graph: Graph, verilog: str, latency: int | None = None, timeout: int = DEFAULT_TIMEOUT,
          workdir: Path | None = None) -> Proof:
    """Prove that the top level in `verilog` equals the IR of `graph` (see the module docstring for the statement).

    `latency`: clock cycles from an accepted input to its result (default 1, the combinational top level).

    Method. A pipeline is feed-forward: when every path from an input to ``bad`` crosses exactly L plain flip-flops
    (checked on the Yosys netlist by :func:`register_depths`; with ``rst`` 0 and ``out_ready`` 1 the enables and
    resets simplify away), then ``bad`` at cycle t depends only on the inputs of cycle t - L and equals the same
    logic with every flip-flop replaced by a wire. That combinational miter is solved with SAT after Yosys has
    merged the identical cells of the design and the reference (a multiplier on both sides costs nothing). The
    solver sees no unrolling in time."""
    import json
    import time

    if (why := unsupported_reason(graph)) is not None:
        return Proof("unsupported", why)
    yosys = find_yosys()
    if not yosys:
        return Proof("unavailable", "yosys not found (pip install yowasp-yosys)")
    latency = latency or 1
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        tmp = Path(tmp)
        (tmp / "dut.v").write_text(verilog)
        (tmp / "ref.v").write_text(reference_verilog(graph))
        (tmp / "miter.v").write_text(miter_verilog(graph, latency))
        (tmp / "collapse.v").write_text(_COLLAPSE)
        read = ("read_verilog -sv dut.v ref.v miter.v; hierarchy -top formal_miter; proc; flatten; memory; memory_map; "
                "opt -full -nodffe -nosdff; ")
        start = time.monotonic()
        try:
            code, log = _run([*yosys, "-p", read + "write_json miter.json"], tmp, timeout)
            if code != 0:
                return Proof("not proved", "the proof tool failed: " + "\n".join(log.strip().splitlines()[-5:]))
            depths = register_depths(json.loads((tmp / "miter.json").read_text()))
            if depths not in ({latency}, set()):       # (empty: the result does not depend on any input)
                why = depths if isinstance(depths, str) else f"paths cross {sorted(depths)} registers, not {latency}"
                return Proof("not proved", f"the pipeline is not the expected {latency}-stage feed-forward one: {why}")
            code, log = _run([*yosys, "-p", read + "techmap -map collapse.v; opt -full; opt_merge -share_all; opt_clean; "
                              "sat -show-inputs -prove bad 0"], tmp, max(1, timeout - int(time.monotonic() - start)))
        except subprocess.TimeoutExpired:
            return Proof("not proved", f"solver exceeded {timeout} s", seconds=time.monotonic() - start)
        seconds = time.monotonic() - start
    if "SUCCESS!" in log and "no model found" in log:
        return Proof("proved", f"no input makes the Verilog differ from the IR ({latency}-cycle latency, "
                     f"{seconds:.1f} s)", seconds=seconds)
    if "model found" in log and "FAIL!" in log:
        return Proof("counterexample", "the Verilog differs from the IR", _counterexample(log), seconds)
    return Proof("not proved", "the proof tool failed: " + "\n".join(log.strip().splitlines()[-5:]), seconds=seconds)
