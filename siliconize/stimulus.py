# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Meaningful input for pin designs in ``--sim``: protocol traffic instead of random pin values.

The rule is general, from the pin names the board wrapper already uses and no per-design setting:

* an input pin named ``uart_rx`` (or ``rx``) gets 8N1 frames carrying bytes at the program's ``BAUD`` (the constant is
  found in the program or in the modules it imports; the bit time comes from the design's clock), separated by idle
  time for the design's answer;
* open-drain pins named ``scl`` and ``sda`` get the behavioural I2C targets of ``siliconize/hdl/i2c_target_model.v``
  (24C02-style register files at 0x50 and 0x68) on the bus: the design's RTL runs against them once, and the levels the
  targets pull on the two lines are recorded as the input rows, so the Python model and every later simulation see
  real ACKs and data;
* with an I2C bus, 7-bit inputs and half of the UART bytes draw the targets' addresses; every other input stays random.

The Python model remains the golden reference: the rows only decide what the model and the RTL are compared on.
"""

from __future__ import annotations

import inspect
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .cycle import cycle_inputs, cycle_vectors, input_pins, output_pins, pname
from .tools import simulate
from .types import UInt, field_slices

MODEL = Path(__file__).parent / "hdl" / "i2c_target_model.v"
DEVICES = [(0x50, 0), (0x68, 0)]        # (7-bit address, clock stretch in ns) of the targets put on a bus
UART_RX_PINS = ("uart_rx", "rx")
UART_TX_PINS = ("uart_tx", "tx")
ANSWER_BITS = 12                        # idle bit times after a frame: room for a one-byte answer
BUS_SLOT_S = 1e-3                       # idle time after a frame when an I2C bus is present (a 100 kHz transaction)
FRAMES, BUS_SLOTS = 8, 4


def uart_line(byte: int, bit_clks: int, idle_before: int = 10, idle_after: int = 10) -> list[int]:
    """The line levels of one 8N1 frame."""
    bits = [0] + [(byte >> i) & 1 for i in range(8)] + [1]
    return [1] * idle_before + [b for b in bits for _ in range(bit_clks)] + [1] * idle_after


def decode_uart(levels: list[int], bit_clks: int) -> list[int]:
    """The bytes of the 8N1 frames on a line (sampled mid-bit after each start edge)."""
    out, k = [], 1
    while k < len(levels):
        if levels[k - 1] == 1 and levels[k] == 0 and k + 10 * bit_clks <= len(levels):
            out.append(sum(levels[k + bit_clks * (i + 1) + bit_clks // 2] << i for i in range(8)))
            k += 10 * bit_clks
        else:
            k += 1
    return out


def find_constant(fn, name: str):
    """The int global `name` of the module of `fn` or of the modules of the functions it uses (None if absent)."""
    seen, todo = set(), [fn]
    while todo:
        scope = getattr(todo.pop(), "__globals__", None)
        if scope is None or id(scope) in seen:
            continue
        seen.add(id(scope))
        if isinstance(scope.get(name), int):
            return scope[name]
        todo += [v for v in scope.values() if inspect.isfunction(v)]
    return None


def bus(devices, master_scl_low="m_scl_low", master_sda_low="m_sda_low") -> str:
    """Verilog declarations of the bus `scl` / `sda` (wired AND of the master's pull-down outputs and of every target's)
    and one `t<k>` model instance per device (address, stretch in ns).  `reject` / `wp` are shared by all devices."""
    lows = lambda n: " | ".join([master_scl_low if n == "scl" else master_sda_low] + [f"t{k}_{n}_low" for k in range(len(devices))])
    L = ["    reg reject = 0, wp = 0;", f"    wire scl = ~({lows('scl')});", f"    wire sda = ~({lows('sda')});"]
    for k, (addr, stretch) in enumerate(devices):
        L.append(f"    wire t{k}_scl_low, t{k}_sda_low;")
        L.append(f"    i2c_target_model #(.ADDR(7'h{addr:02x}), .STRETCH_NS({stretch})) t{k} (.scl(scl), .sda(sda), "
                 f".scl_low(t{k}_scl_low), .sda_low(t{k}_sda_low), .reject(reject), .wp(wp));")
    return "\n".join(L)


def emit_record_testbench(g, n: int, in_file: str, rec_file: str, devices) -> str:
    """A testbench that applies the input rows to the design's RTL with the I2C targets on `scl` / `sda`, and writes
    what the targets pull low (as the level the other devices give each line: 1 = released) per cycle to `rec_file`."""
    from .verilog import decl

    ins = input_pins(g.specs)
    it = [t.typ for _, t in ins] or [UInt[1]]
    iw = sum(t.width for t in it)
    islices = [f"[{hi}:{lo}]" for hi, lo in field_slices([t.width for t in it], iw - 1)]
    L = ["`timescale 1ns/1ps", "`default_nettype none", f"module tb_{g.top};",
         f"    localparam integer N = {n};", f"    reg [{iw - 1}:0] ivec [0:N-1];", "    reg clk = 1'b0, rst = 1'b1;",
         bus(devices)]
    conns, drives = [".clk(clk)", ".rst(rst)"], []
    for (n_, t), sl in zip(ins, islices):
        if t.kind == "in":
            L.append(f"    reg  {decl(t.typ)} {pname(n_)} = 0;")
            conns.append(f".{pname(n_)}({pname(n_)})")
            drives.append(f"{pname(n_)} = ivec[k]{sl};")
    for n_, t in g.specs:
        if t.kind == "od":
            line = n_ if n_ in ("scl", "sda") else "1'b1"
            L.append(f"    wire m_{n_}_low;")
            conns += [f".{n_}_i({line})", f".{n_}_low(m_{n_}_low)"]
        elif t.kind == "out":
            L.append(f"    wire {decl(t.typ)} {pname(n_)};")
            conns.append(f".{pname(n_)}({pname(n_)})")
    ext = lambda n_: "~(" + " | ".join(f"t{k}_{n_}_low" for k in range(len(devices))) + ")"
    counts = "\n".join(f"        $display(\"COUNT {k} %0d %0d %0d %0d %0d %0d\", t{k}.n_start, t{k}.n_stop, t{k}.n_ack, "
                       f"t{k}.n_nack, t{k}.n_wr, t{k}.n_rd);" for k in range(len(devices)))
    L += [f"    {g.top} dut ({', '.join(conns)});", "    always #5 clk = ~clk;",
          "    integer k, f;", "    initial begin",
          f"        $readmemh(\"{in_file}\", ivec);", f"        f = $fopen(\"{rec_file}\", \"w\");",
          "        repeat (20) @(negedge clk);", "        rst = 1'b0;",
          "        for (k = 0; k < N; k = k + 1) begin",
          "            " + "\n            ".join(drives) if drives else "            // (no inputs)",
          "            #4;",
          f"            $fwrite(f, \"%0d %0d\\n\", {ext('scl')}, {ext('sda')});",
          "            @(negedge clk);", "        end",
          "        $fclose(f);", counts, "        $display(\"PASS: recorded %0d cycles\", N);", "        $finish;",
          "    end", "endmodule", "`default_nettype wire"]
    return "\n".join(x for x in L if x) + "\n"


@dataclass
class Stimulus:
    rows: list[tuple[int, ...]]
    notes: list[str] = field(default_factory=list)        # what was driven, for the CLI output
    bit_clks: int | None = None                           # clocks per UART bit when a UART was driven

    def summary(self, g, outs) -> list[str]:
        """`notes` plus what the design answered (from the Python model's output rows)."""
        lines = list(self.notes)
        names = [n for n, _ in output_pins(g.specs)]
        tx = next((names.index(n) for n in UART_TX_PINS if n in names), None)
        if self.bit_clks and tx is not None:
            got = decode_uart([o[tx] for o in outs], self.bit_clks)
            lines.append(f"the Python model answered with {len(got)} UART byte(s): {' '.join(f'{b:02x}' for b in got)}")
        return lines


def stimulus(fn, g, count: int, seed: int, workdir: Path, design: str, simulator: str = "auto") -> Stimulus:
    """Input rows (at least `count`) for the pin design `fn` (compiled as graph `g`, Verilog text `design`): protocol
    traffic where the pin names call for it, slowly changing random values elsewhere.  `workdir` receives the
    recording simulation of a design on an I2C bus."""
    rng = random.Random(seed)
    specs = dict(g.specs)
    names = [n for n, _ in input_pins(g.specs)]
    hz = int(g.clock_hz)
    has_bus = specs.get("scl") is not None and specs.get("sda") is not None and {specs["scl"].kind, specs["sda"].kind} == {"od"}
    addrs = [a for a, _ in DEVICES]
    rx = next((n for n in UART_RX_PINS if n in specs and specs[n].kind == "in" and specs[n].typ.width == 1), None)
    baud = find_constant(fn, "BAUD") if rx else None
    clks = (hz + baud // 2) // baud if baud else None
    notes = []
    gap = int(BUS_SLOT_S * hz) if has_bus else ANSWER_BITS * (clks or 1)
    length = count
    if has_bus:
        length = max(length, BUS_SLOTS * int(BUS_SLOT_S * hz))
    rows = cycle_inputs(g, length, seed, {7: addrs} if has_bus else None)
    if clks:
        sent = [addrs[i // 2 % len(addrs)] if has_bus and i % 2 == 0 else rng.randrange(256)
                for i in range(BUS_SLOTS if has_bus else FRAMES)]
        line = [1] * (4 * clks)
        for b in sent:
            line += uart_line(b, clks, 0, 0) + [1] * gap
        if len(line) > length:
            rows = cycle_inputs(g, len(line), seed, {7: addrs} if has_bus else None)
        j = names.index(rx)
        rows = [r[:j] + ((line[k] if k < len(line) else 1),) + r[j + 1:] for k, r in enumerate(rows)]
        notes.append(f"UART: {len(sent)} frame(s) on `{rx}` at {baud} baud ({clks} clocks per bit), bytes "
                     f"{' '.join(f'{b:02x}' for b in sent)}, {gap} idle clocks between frames")
    elif rx:
        notes.append(f"no BAUD constant found: `{rx}` stays random")
    if has_bus:
        notes += _record_bus(g, rows, workdir, design, simulator)
        rows = _load_recording(g, rows, workdir)
    return Stimulus(rows, notes or ["random pin values (no UART or I2C pins)"], clks)


def _record_bus(g, rows, workdir: Path, design: str, simulator: str) -> list[str]:
    """Run the design's RTL against the I2C targets on rows' other inputs; returns the notes and leaves rec.txt."""
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(MODEL, workdir / MODEL.name)
    fin, _ = cycle_vectors(g, rows, [])
    (workdir / "design.v").write_text(design)
    (workdir / "in.hex").write_text(fin)
    (workdir / "tb.v").write_text(emit_record_testbench(g, len(rows), "in.hex", "rec.txt", DEVICES))
    r = simulate(workdir, f"design.v {MODEL.name}", "tb.v", g.top, simulator)
    if not r.ok:
        raise RuntimeError(f"recording the I2C targets failed:\n{r.output[-1500:]}")
    notes = []
    for line in r.output.splitlines():
        m = re.match(r"COUNT (\d+) (.*)", line)
        if m:
            s, p, a, na, w, rd = map(int, m.group(2).split())
            notes.append(f"I2C target 0x{DEVICES[int(m.group(1))][0]:02x} on scl/sda saw {s} START, {p} STOP, {a} ACK, "
                         f"{na} NACK, {w} byte(s) written, {rd} read")
    return notes


def _load_recording(g, rows, workdir: Path):
    """`rows` with the scl / sda columns replaced by the levels the targets gave the lines."""
    names = [n for n, _ in input_pins(g.specs)]
    j = {n: names.index(n) for n in ("scl", "sda")}
    rec = [tuple(map(int, ln.split())) for ln in (workdir / "rec.txt").read_text().splitlines()]
    out = []
    for r, (scl, sda) in zip(rows, rec):
        r = list(r)
        r[j["scl"]], r[j["sda"]] = scl, sda
        out.append(tuple(r))
    return out
