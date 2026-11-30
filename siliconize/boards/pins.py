# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Cycle-level designs on a board: pin mapping, the board top level, constraints, a board testbench.

The pins of a cycle-level design (siliconize/cycle.py) are bound to the board by their *names*, with no per-design
input:

``uart_rx``, ``uart_tx``   the board's USB-UART pins (roles ``uart_rx`` / ``uart_tx``; ``uart_rx`` is an input,
                           ``uart_tx`` an output, one bit each)
``led``, ``led<i>``        the board's LEDs: an output bus of up to as many bits as the board has, or LED i
``io<i>``                  header pin i of ``Board.header``
any other name             the next free header pins, in the order of the parameters (a bus takes consecutive ones)

The board top level (``Board.top``) is the same kind of wrapper as the UART bridge's: reset (button or power-on),
the ``ready`` input of the Mojo (the design is held in reset until the AVR is ready), lines shared with the AVR
high-Z until then, unused pins constrained.  Open-drain pins are tri-stated here (``drive 0 or 'z``) and get a
pull-up in the constraints; the compiled design never sees a tri-state.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass

from .. import cycle
from ..verilog import verilog_name
from .spec import Board, Port


@dataclass
class Binding:
    name: str                              # the design's pin
    kind: str                              # in / out / od
    width: int
    bits: list                             # per bit (low first): (board port name, bit index or None)
    pins: list                             # the package pin of every bit


def assign(board: Board, specs) -> list[Binding]:
    """Bind every pin of the design to a board pin (see the module docstring); ValueError says what does not fit."""
    taken: set[str] = set()                # board port names / header pins in use
    header = {f"io{i}": p for i, p in enumerate(board.header)}
    uart_rx, uart_tx, led = board.port("uart_rx"), board.port("uart_tx"), board.port("led")
    out = []

    def bind(n, t, bits, pins):
        for key in bits:
            if key in taken:
                raise ValueError(f"pin {n!r} needs {key[0]}, which another pin of the design already uses")
            taken.add(key)
        out.append(Binding(n, t.kind, t.typ.width, bits, pins))

    named = []
    for n, t in specs:
        w = t.typ.width
        m = re.fullmatch(r"(led|io)(\d+)", n)
        if n == "uart_rx" and uart_rx:
            if t.kind != "in" or w != 1:
                raise ValueError("pin uart_rx must be In[UInt[1]] (the board's USB-UART receive pin)")
            bind(n, t, [(uart_rx.name, None)], [uart_rx.pins[0]])
        elif n == "uart_tx" and uart_tx:
            if t.kind != "out" or w != 1:
                raise ValueError("pin uart_tx must be Out[UInt[1]] (the board's USB-UART transmit pin)")
            bind(n, t, [(uart_tx.name, None)], [uart_tx.pins[0]])
        elif n == "led" and led:
            if t.kind != "out" or w > led.width:
                raise ValueError(f"pin led must be an Out of at most {led.width} bits (the board's LEDs)")
            bind(n, t, [(led.name, i) for i in range(w)], list(led.pins[:w]))
        elif m and m.group(1) == "led" and led and int(m.group(2)) < led.width:
            if t.kind != "out" or w != 1:
                raise ValueError(f"pin {n} must be Out[UInt[1]] (one LED)")
            i = int(m.group(2))
            bind(n, t, [(led.name, i)], [led.pins[i]])
        elif m and m.group(1) == "io":
            if n not in header:
                raise ValueError(f"pin {n}: {board.name} has only {len(board.header)} header pins (io0..io{len(board.header) - 1})")
            if w != 1:
                raise ValueError(f"pin {n} names one header pin: use a one-bit pin")
            bind(n, t, [(n, None)], [header[n]])
        else:
            named.append((n, t))
    free = [k for k in header if (k, None) not in taken]
    for n, t in named:                     # the rest: the next free header pins
        # (pins named io<i> are bound above, but a free pin is only claimed after all of them)
        w = t.typ.width
        if len(free) < w:
            raise ValueError(f"pin {n!r} ({w} bit(s)) does not fit: {board.name} has no more free header pins")
        mine, free = free[:w], free[w:]
        bind(n, t, [(k, None) for k in mine], [header[k] for k in mine])
    order = {n: i for i, (n, _) in enumerate(specs)}
    return sorted(out, key=lambda b: order[b.name])


def design_board(board: Board, binds: list[Binding]) -> Board:
    """The board with the header pins the design uses added as ports (``gpio``, a pull-up on open-drain ones):
    what the constraint files and build scripts are generated from."""
    ports = list(board.ports)
    used = {pn: bd for bd in binds for pn, _ in bd.bits}
    for i, pin in enumerate(board.header):
        name = f"io{i}"
        if name in used:
            od = used[name].kind == "od"
            ports.append(Port(name, "gpio", (pin,), pull="up" if od else None,
                              comment=f"{used[name].name}" + (" (open drain, pull-up)" if od else "")))
    return dataclasses.replace(board, ports=tuple(ports))


def _decl(p: Port, kind: str | None, last: bool) -> str:
    d = {"clock": "input", "reset": "input", "ready": "input", "uart_rx": "input", "uart_busy": "input",
         "unused": "input", "uart_tx": "output", "led": "output", "hiz": "output"}.get(p.role)
    if p.role == "gpio":
        d = {"in": "input", "out": "output", "od": "inout"}[kind]
    width = f"[{p.width - 1}:0] " if p.is_bus else ""
    text = f"    {d:<6} wire {width}{p.name}{'' if last else ','}"
    return f"{text:<46}// {p.comment}" if p.comment else text


def emit_pin_wrapper(g, board: Board, binds: list[Binding]) -> str:
    """The board top level around a cycle-level design."""
    from . import bridge

    b = design_board(board, binds)
    rdy = b.port("ready")
    kinds = {pn: bd.kind for bd in binds for pn, _ in bd.bits}
    taken = bridge._INTERNAL & {p.name for p in b.ports} - {"clk", "led"}
    if taken:
        raise ValueError(f"board {b.name}: port name(s) {', '.join(sorted(taken))} clash with the wrapper's signals")
    unused_on = any(p.role == "unused" for p in b.ports)
    decls = "\n".join(_decl(p, kinds.get(p.name), i == len(b.ports) - 1) for i, p in enumerate(b.ports))
    L = [f"// Board top level of the cycle-level design `{g.top}` on the {b.title} (siliconize/boards/pins.py).",
         "// Do not edit by hand: change the Python source and recompile.",
         "`default_nettype none",
         "// The wrapper's registers power up from their declared initial values (FPGA configuration sets them).",
         "/* verilator lint_off PROCASSINIT */"]
    if unused_on:
        L.append("/* verilator lint_off UNUSEDSIGNAL */")
    L += [f"module {b.top} (", decls, ");"]
    if unused_on:
        L.append("/* verilator lint_on UNUSEDSIGNAL */")
    L.append(bridge.reset_text(b))
    if rdy:
        L += ["    reg [1:0] cclk_s = 2'b00;                 // synchroniser of the bridge's ready input",
              f"    always @(posedge clk) cclk_s <= {{cclk_s[0], {rdy.name}}};"]
    L.append(bridge.ready_text(b).rstrip("\n"))
    L.append("    wire rst_design = rst || !ready;           // the design starts when the board is ready")
    L.append("")
    conns = [".clk(clk)", ".rst(rst_design)"]
    outs_of = {}                                        # board port -> {bit: signal}
    for bd in binds:
        w = bd.width
        sig = f"pin_{bd.name}"
        port_bits = [(pn, bit) for pn, bit in bd.bits]
        ref = [pn if bit is None else f"{pn}[{bit}]" for pn, bit in port_bits]
        concat = "{" + ", ".join(reversed(ref)) + "}" if w > 1 else ref[0]
        if bd.kind == "in":
            L.append(f"    wire [{w - 1}:0] {sig} = {concat};")
            conns.append(f".{cycle.pname(bd.name)}({sig})")
        elif bd.kind == "out":
            L.append(f"    wire [{w - 1}:0] {sig};")
            conns.append(f".{cycle.pname(bd.name)}({sig})")
            for i, (pn, bit) in enumerate(port_bits):
                outs_of.setdefault(pn, {})[bit] = f"{sig}[{i}]"
        else:
            L.append(f"    wire [{w - 1}:0] {sig}_i = {concat};      // the line (open drain)")
            L.append(f"    wire [{w - 1}:0] {sig}_low;")
            conns += [f".{bd.name}_i({sig}_i)", f".{bd.name}_low({sig}_low)"]
            for i, (pn, bit) in enumerate(port_bits):
                L.append(f"    assign {ref[i]} = {sig}_low[{i}] ? 1'b0 : 1'bz;   // pulled up by the board")
    L.append("")
    L.append(f"    {verilog_name(g.top)} u_design ({', '.join(conns)});")
    L.append("")
    for p in b.ports:                                  # everything the design does not drive
        if p.role == "uart_tx":
            line = outs_of.get(p.name, {}).get(None, "1'b1")
            value = f"ready ? {line} : 1'bz" if b.tx_hiz_until_ready else line
            L.append(f"    assign {p.name} = {value};")
        elif p.role == "led":                          # bits the design does not drive: off
            bits = outs_of.get(p.name, {})
            parts = ", ".join(reversed([bits.get(i, "1'b0") for i in range(p.width)]))
            L.append(f"    assign {p.name} = {'~' if p.active_low else ''}{{{parts}}};")
        elif p.role == "hiz":
            L.append(f"    assign {p.name} = {p.width}'b{'z' * p.width};")
        elif p.role == "gpio" and kinds[p.name] == "out":
            L.append(f"    assign {p.name} = {outs_of[p.name][None]};")
    L += ["endmodule", "/* verilator lint_on PROCASSINIT */", "`default_nettype wire", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
# Serial exchanges: what a host sees on the USB-UART pins, from the Python model
# ---------------------------------------------------------------------------------------------
DEFAULT_SENDS = [0x55, 0xAA, 0x00, 0xFF, 0x41, 0x0D, 0x7F, 0x80, 0x01, 0xC3]    # bytes of the board's serial check


FIRST_BITS = 1000      # bit times a design may take to start its answer (an I2C transaction takes ~100)
QUIET_BITS = 24        # bit times of silence that end an answer


def uart_exchanges(fn, specs, sends, baud: int, hz: int) -> list[list]:
    """Run the Python model with a host on the `uart_rx` / `uart_tx` pins: every byte of `sends` is sent as an 8N1
    frame at `baud`, and the bytes the design answers with are decoded (the answer may start within FIRST_BITS bit
    times and ends after QUIET_BITS bit times of silence).  Returns [[byte, [answers]], ...]: the golden exchanges the board is checked against."""
    names = [n for n, _ in cycle.input_pins(specs)]
    outs = [n for n, _ in cycle.output_pins(specs)]
    sim = cycle.CycleSim(fn, hz)
    clks = round(hz / baud)
    idx_rx, idx_tx = names.index("uart_rx"), outs.index("uart_tx")
    base = [t.init if t.kind == "in" else 1 for _, t in cycle.input_pins(specs)]
    exchanges = []

    def step(level):
        row = list(base)
        row[idx_rx] = level
        return sim.step(row)[idx_tx]

    state = {"last": 1, "start": None, "bits": [], "quiet": 0}
    got: list[int] = []

    def feed(level):
        tx = step(level)
        s = state
        if s["start"] is None:
            if s["last"] == 1 and tx == 0:
                s["start"], s["t"], s["bits"] = True, 0, []
            else:
                s["quiet"] += 1
        else:
            s["t"] += 1
            n = s["t"] - clks // 2
            if n >= 0 and n % clks == 0:
                s["bits"].append(tx)
                if len(s["bits"]) == 10:
                    got.append(sum(b << i for i, b in enumerate(s["bits"][1:9])))
                    s["start"], s["quiet"] = None, 0
        s["last"] = tx

    for _ in range(4 * clks):
        feed(1)
    for byte in sends:
        got.clear()
        frame = [0] + [(byte >> i) & 1 for i in range(8)] + [1]
        for bit in frame:
            for _ in range(clks):
                feed(bit)
        state["quiet"] = 0
        while state["quiet"] < (QUIET_BITS if got else FIRST_BITS) * clks:
            feed(1)
        exchanges.append([byte, list(got)])
    return exchanges


def _tasks(clks_expr: str) -> str:
    return """\
    task send_byte(input [7:0] b);
        integer k;
        begin
            avr_tx = 1'b0; #(BIT);
            for (k = 0; k < 8; k = k + 1) begin avr_tx = b[k]; #(BIT); end
            avr_tx = 1'b1; #(BIT);
        end
    endtask

    // the next byte the FPGA sends, or `ok` = 0 after `limit` bit times of silence
    task recv_byte(output [7:0] b, output ok, input integer limit);
        integer k, t;
        begin
            t = 0; ok = 1'b1;
            while (avr_rx === 1'b1 && t < limit * 4) begin #(BIT / 4); t = t + 1; end
            if (avr_rx === 1'b1) ok = 1'b0;
            else begin
                #(BIT + BIT / 2);
                for (k = 0; k < 8; k = k + 1) begin b[k] = avr_rx; #(BIT); end
                if (avr_rx !== 1'b1) begin errors = errors + 1; $display("FAIL: bad stop bit"); end
            end
        end
    endtask
"""


def emit_pin_board_testbench(g, board: Board, exchanges, binds: list[Binding]) -> str:
    """Board-level testbench: the design on the board top level, driven like the board's USB-UART bridge: every
    exchange sends a byte at the board's baud rate and expects the golden answers (and nothing else)."""
    from . import bridge

    b = design_board(board, binds)
    rdy, led = b.port("ready"), b.port("led")
    clks = b.clks_per_bit
    period = 1e9 / b.clock_hz
    hiz_decl = "".join(f"    wire [{p.width - 1}:0] hiz_{p.name};\n" for p in b.ports_with("hiz"))
    conns = bridge.harness_connections(board)
    gpio = []
    for p in b.ports_with("gpio"):
        conns.append(f".{p.name}(gp_{p.name})")
        gpio.append(f"    wire gp_{p.name};  // header pin {p.pins[0]} (nothing attached)\n    pullup (gp_{p.name});\n")
    startup = (f"#100 cclk = 1'b1;\n        #({int((b.ready_cycles + 200) * period) + 1000});") if rdy else "#(1000);"
    steps = []
    for byte, answers in exchanges:
        steps.append(f"        send_byte(8'h{byte:02x});")
        for i, a in enumerate(answers):
            steps.append(f"        recv_byte(got, ok, {FIRST_BITS if i == 0 else QUIET_BITS});\n        if (!ok || got !== 8'h{a:02x}) begin errors = errors + 1; "
                         f"$display(\"MISMATCH after sending {byte:02x}: expected {a:02x}, got %h (ok=%0d)\", got, ok); end")
        steps.append(f"        recv_byte(got, ok, {QUIET_BITS if answers else FIRST_BITS});\n        if (ok) begin errors = errors + 1; "
                     f"$display(\"MISMATCH after sending {byte:02x}: an unexpected extra byte %h\", got); end")
        steps.append("        #(BIT * 4);")
    return f"""\
// Board-level testbench of the cycle-level design `{g.top}` on the {b.title} top level, generated by siliconize: the
// USB-UART bridge side sends bytes at {b.baud} baud and checks the answers against the Python model.
`timescale 1ns/1ps
`default_nettype none
module tb_{b.top};
    localparam integer HALF = {period / 2:.3f}, BIT = {clks} * {period:.3f};
    reg clk = 1'b0, rst_n = 1'b0, cclk = 1'b0, avr_tx = 1'b1, avr_rx_busy = 1'b0;
    wire [{(led.width if led else 1) - 1}:0] led;
    wire avr_rx;
{hiz_decl}{''.join(gpio)}    pullup (avr_rx);

    {b.top} dut ({", ".join(conns)});

    always #(HALF) clk = ~clk;
    integer errors = 0;
    reg [7:0] got;
    reg ok;
{_tasks("")}
    initial begin
        #200 rst_n = 1'b1;
        {startup}
{chr(10).join(steps)}
        if (errors == 0) $display("PASS: {len(exchanges)} exchanges on the board pins matched the Python model");
        else $display("FAIL: %0d mismatches", errors);
        $finish;
    end
endmodule
`default_nettype wire
"""


def write_files(out, g, board: Board, design_file: str, exchanges, toolchains=None) -> dict:
    """Wrapper, constraints, build scripts, board testbench and host layout; returns {kind: file name}."""
    from ..vendors import flows

    binds = assign(board, g.specs)
    db = design_board(board, binds)
    files = {"wrapper": f"{g.top}_{board.name}.v", "tb": f"tb_{g.top}_{board.name}.v", "layout": f"{g.top}_board.json"}
    (out / files["wrapper"]).write_text(emit_pin_wrapper(g, board, binds))
    (out / files["tb"]).write_text(emit_pin_board_testbench(g, board, exchanges, binds))
    lay = {"kind": "pins", "name": g.top, "board": board.name, "baud": board.baud, "clock_hz": board.clock_hz,
           "pins": [{"name": b.name, "kind": b.kind, "width": b.width, "board_pins": b.pins,
                     "board_ports": [pn if bit is None else f"{pn}[{bit}]" for pn, bit in b.bits]} for b in binds],
           "exchanges": exchanges}
    (out / files["layout"]).write_text(json.dumps(lay, indent=2) + "\n")
    files["pins"] = binds
    files["flows"] = flows.write_flows(out, db, [design_file, files["wrapper"]], toolchains)
    return files
