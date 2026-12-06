# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The generic UART-bridge board wrapper, its board-level testbench and the host frame layout.

The compiled function is wrapped so that a PC can call it over a serial link:

    PC --USB--> <bridge chip> --UART--> FPGA: <board top> -> <function> -> <board top> --UART--> PC

Everything board specific comes from a :class:`siliconize.boards.spec.Board`; the link protocol
(tagged, CRC-16 checked call frames, IDENTIFY) is :mod:`siliconize.boards.protocol`.

Pipelining and flow control: frames may be sent back to back.  Both directions are byte FIFOs in
inferred block RAM (one array per FIFO: synchronous write, synchronous registered read), so a frame
is held in registers exactly once, in the input register ``hold_frame`` in front of the design.
Received bytes (the header byte, then the payload) go straight into the input byte FIFO at a
tentative write pointer; they are committed (the frame counted) only when the CRC byte checks.  The
input register is filled byte by byte from the FIFO and offers the call to the design (``in_valid``)
once a whole frame is in it.  When the design has a result (``out_valid``), its bytes are copied one
per cycle into the output byte FIFO (header byte first), then ``out_ready`` is pulsed; the UART
transmitter reads the bytes from that FIFO (it pauses while a ``uart_busy`` input, if the board
has one, is high; the CRC is computed on the fly).

Depth: ``fifo_depth`` frames can be in flight (a power of two, see :func:`default_depth`): the host
uses *credit* flow control, it never has more than ``fifo_depth`` frames outstanding, so the input
FIFO cannot overflow and the PC->FPGA direction needs no handshake.  Each byte FIFO holds
``fifo_depth`` frames of ``bytes + 1`` bytes.  The output FIFO cannot overflow by construction: the
copy only starts while fewer than ``fifo_depth`` frames are in it, so a design whose results pile up
simply stalls (output back-pressure, see verilog.py).  The tags of the calls between the design's
input and the UART are kept in a FIFO_DEPTH-entry ring; the wrapper hands a frame to the design only
while fewer than FIFO_DEPTH calls are in that window (always true for a host that keeps the credit
rule).  A frame arriving while the input FIFO holds FIFO_DEPTH frames (a host breaking the credit
rule) is dropped and reported in the identity record's status byte.  A frame whose CRC-16 is wrong (a
byte lost, inserted or changed on the link) is dropped too and counted (``crc_errors`` in the
identity record); the design never sees it.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..fixed import port_formats
from ..floats import FloatType
from .. import memory
from ..ir import Graph
from ..testbench import _corners
from ..types import ceil_div, field_slices
from ..verilog import emit_verilog, port_names
from . import protocol, sdram
from .spec import Board, Port

FIFO_DEPTH = 64  # most frames in flight = host credit (the tag limit; Board.fifo_depth)
RAM_BYTES = 2048  # one RAMB16 (18 Kbit, 2048 x 8): the byte budget of each FIFO when choosing the default depth

# The USB-UART bridge's flow control (the Mojo's AVR, ``busy_mode="toggle_ack"``) is modelled twice, in two
# languages, and each model checks the FPGA independently: the Verilog board testbench below (_flow_monitor) and
# the C++ harness of the simulated board (board_sim.HARNESS).  What they must agree on is this one spec:
# the bridge samples a byte in the middle of its stop bit (9.5 bit times after the start edge), acknowledges it
# by toggling ``avr_rx_busy`` ACK_LATENCY_DIV-th of a bit time later, never acknowledges while stalled (buffer
# nearly full), and the FPGA must not start the next byte before that acknowledge.
ACK_LATENCY_DIV = 4


def check_depth(depth: int) -> int:
    if not isinstance(depth, int) or depth < 2 or depth & (depth - 1):
        raise ValueError(f"fifo_depth must be a power of two >= 2, got {depth!r}")
    return depth


def default_depth(in_bytes: int, out_bytes: int, cap: int = FIFO_DEPTH) -> int:
    """Frames in flight (the host's credit) for frames of this size: as many as fit RAM_BYTES in the
    larger direction (each frame is stored with its header byte), rounded down to a power of two, at
    most `cap` (the board's limit, at most the protocol's tag limit) and at least 2."""
    fit = RAM_BYTES // (max(in_bytes, out_bytes) + 1)
    return max(2, min(cap, 1 << max(0, fit.bit_length() - 1)))


def fifo_bytes(frame_bytes: int, depth: int) -> int:
    """Size of a byte FIFO that holds `depth` frames (header byte + payload), a power of two."""
    return 1 << (depth * (frame_bytes + 1) - 1).bit_length()


def format_field(f) -> dict:
    """The layout entry that tells the host how to read a field: ``frac`` (fixed point) or ``float`` ([E, M])."""
    return {"float": [f.e, f.m], **({"fn": True} if f.fn else {})} if isinstance(f, FloatType) else {"frac": f.frac_bits}


def port_fields(graph: Graph) -> tuple[list, list, int, int]:
    """(input fields, output fields, input bits, output bits): the board-independent part of the frame layout."""
    in_names, out_names = port_names(graph)
    in_formats, out_formats = port_formats(graph)
    ins, off = [], 0
    for node, name, f in zip(graph.inputs, in_names, in_formats):
        t = node.attrs["type"]
        ins.append({"name": name, "width": t.width, "signed": t.signed, "offset": off})
        if f is not None:  # fixed point: the field is the raw value * 2**frac; floating point: the bit pattern
            ins[-1].update(format_field(f))
        off += t.width
    in_bits = off
    outs, off = [], 0
    for (_, _, t), name, f in zip(graph.outputs, out_names, out_formats):
        outs.append({"name": name, "width": t.width, "signed": t.signed, "offset": off})
        if f is not None:
            outs[-1].update(format_field(f))
        off += t.width
    return ins, outs, in_bits, off


def frame_layout(graph: Graph, board: Board, fifo_depth: int | None = None) -> dict:
    """Bit layout of the UART frames (shared by the Verilog wrapper, testbench and host tool)."""
    ins, outs, in_bits, off = port_fields(graph)
    stream = bool(getattr(graph, "is_stream", False))
    mem = getattr(graph, "weight_memory", None) if stream else None   # weights in the board's external memory
    tp = memory.table_port(graph)        # tables loaded at run time (siliconize.memory.runtime_tables)
    if tp and stream:
        raise ValueError("run-time tables are not supported in stream designs")
    ld_bit = max(in_bits, tp["mem_bits"] + tp["addr_bits"] + tp["data_bits"]) if tp else 0   # a table-write frame's flag
    lay = {
        "board": board.name, "top": graph.name, "baud": board.baud, "clock_hz": board.clock_hz,
        "inputs": ins, "outputs": outs,
        "in_bytes": max(1, ((ld_bit + 1 if tp else in_bits) + stream + 2 * bool(mem) + 7) // 8), "out_bytes": max(1, (off + stream + 7) // 8),
        "protocol": protocol.PROTOCOL,
    }
    lay["fifo_depth"] = check_depth(fifo_depth or default_depth(lay["in_bytes"], lay["out_bytes"], board.fifo_depth))
    if stream:  # stream design: every frame is one transfer; the end flag follows the fields
        lay["stream"] = True
        lay["in_end"] = in_bits
        lay["out_end"] = off
    if mem:
        if board.memory is None or not board.memory.controller:
            raise ValueError(f"board {board.name} has no SDR SDRAM with a controller, but {graph.name}'s weights live in "
                             "external memory (it was generated for a board that has one)")
        if len(ins) != 1 or ins[0]["width"] != 8:
            raise ValueError("a design with its weights in external memory takes one 8-bit element")
        # Two flag bits follow the stream's end flag in every frame: a LOAD frame carries one byte of the weight image for
        # the memory (not an element of the stream), a LOAD frame with COMMIT ends the load and starts the read-back check.
        lay["memory"] = {"inputs": mem["inputs"], "bytes": mem["bytes"], "crc16": mem["crc16"],
                         "image": Path(mem["image"]).name, "load_bit": in_bits + 1, "commit_bit": in_bits + 2,
                         "sdram": sdram.parameters(board)}
    if tp:
        # One more flag bit after the arguments: a frame with it set is not a call but the write of one word of one table
        # (``mem``, ``addr``, ``data``, little-endian from bit 0), consumed by the wrapper without an answer.
        lay["tables"] = {"ld_bit": ld_bit, "mem_bits": tp["mem_bits"], "addr_bits": tp["addr_bits"], "data_bits": tp["data_bits"],
                         "list": [{k: v for k, v in t.items() if k != "init"} for t in tp["tables"]]}
    # Array parameters/results are one field per element (element 0 in the lowest bits); these
    # lengths (None = scalar) let a host regroup the flat fields into Python lists.
    if graph.arg_shapes and any(n is not None for n in graph.arg_shapes):
        lay["arg_shapes"] = graph.arg_shapes
    if graph.out_shapes and any(n is not None for n in graph.out_shapes):
        lay["out_shapes"] = graph.out_shapes
        lay["out_is_tuple"] = graph.out_is_tuple
    if getattr(graph, "functions", None):    # a bundle (siliconize.bundle): the functions behind the `fn` field
        lay["functions"] = graph.functions
    return lay


def layout(graph: Graph, board: Board, fifo_depth: int | None = None, design_verilog: str | None = None) -> dict:
    """:func:`frame_layout` plus the design identity (``design_hash``, see siliconize.boards.protocol).

    `design_verilog` is the design the bitstream is built from (default: ``emit_verilog(graph)``).
    """
    lay = frame_layout(graph, board, fifo_depth)
    if design_verilog is None:
        design_verilog = emit_verilog(graph)
    lay["design_hash"] = protocol.design_hash(design_verilog, lay)
    return lay


_INTERNAL = set("""tw_frame tw_take ld_frame ld_commit ld_valid ld_take cm_take hold_take ld_mode wm_load_en wm_load_ready wm_load_idle wm_valid
wm_ready wm_data wm_end mem_busy mem_ok mem_bad mem_ready u_mem
clk rst ready tx_line rx_clk rx_bit rx_active rx_shift rx_done in_count idle
frame_valid id_req bad_cmd rx_drop ib_mem ib_wt ib_rd ib_rdata ib_we in_wr in_rd in_count_q in_empty in_full overflow
filling fill_n fill_v fill_hdr fill_end in_start hold_valid hold_frame hold_tag
ob_mem ob_wt ob_rd ob_rdata cp_on cp_n cp_cat cp_byte cp_last cp_start out_wr out_count_q out_empty out_full
dut_ready dut_valid dut_take dut_frame res_valid res_frame res_end res_ready u_dut tag_mem led_q live quiet out_seq
acc reserved inflight
status id_idx id_byte out_left id_pending id_active ping_active tx_shift tx_bits tx_clk id_start cclk_s rx_s busy_s
ping_req ping_pending ping_start idle_all tx_fifo
rx_crc crc_lo crc_bad crc_errors tx_crc crc_on tx_byte crc16 CRC_POLY CRC_INIT
cclk_ctr por_ctr unused_bits CLKS_HALF CLKS_LAST ID_LEN OUT_LEN FIFO_FULL""".split())


def _decl(p: Port, last: bool) -> str:
    width = f"[{p.width - 1}:0]" if p.is_bus else ""
    text = f"    {p.direction:<6} wire {width:<5} {p.name}{'' if last else ','}"
    if p.comment:
        text = f"{text[:22]}{(p.name + ('' if last else ',')):<14}// {p.comment}"
    return text


def _z(p: Port) -> str:
    return f"{p.width}'b{'z' * p.width}"


def reset_text(b: Board) -> str:
    """Verilog that defines `rst` (active high): the board's button, or a power-on reset (and `clk` if the
    board's clock port has another name)."""
    rst, clk = b.port("reset"), b.port("clock")
    if rst is not None:
        reset = f"    wire rst = {'~' if rst.active_low else ''}{rst.name};"
    else:
        reset = """\
    // Power-on reset: held for 16 cycles after configuration (the board has no reset button).
    reg [3:0] por_ctr = 4'd0;
    wire      rst = ~&por_ctr;
    always @(posedge clk) if (rst) por_ctr <= por_ctr + 4'd1;"""
    if clk.name != "clk":
        reset = f"    wire clk = {clk.name};\n" + reset
    return reset


def ready_text(b: Board) -> str:
    """Verilog that defines `ready`: high once the bridge is ready (the board's `ready` input must be seen high for
    `ready_cycles` cycles, through the synchroniser `cclk_s`), else `~rst`."""
    rdy = b.port("ready")
    if rdy:
        ready = f"""\
    // --- bridge ready detection: {rdy.name} high for {b.ready_cycles} cycles --------------------
    reg [{(b.ready_cycles - 1).bit_length() - 1}:0] cclk_ctr = {(b.ready_cycles - 1).bit_length()}'d0;
    reg       ready = 1'b0;
    always @(posedge clk) begin
        if (rst || !cclk_s[1]) begin
            cclk_ctr <= {(b.ready_cycles - 1).bit_length()}'d0;
            ready    <= 1'b0;
        end else if (&cclk_ctr) begin
            ready    <= 1'b1;
        end else begin
            cclk_ctr <= cclk_ctr + {(b.ready_cycles - 1).bit_length()}'d1;
        end
    end

"""
        if b.name == "mojo_v3":   # keep the Mojo's original wording
            ready = ready.replace(f"// --- bridge ready detection: {rdy.name} high for {b.ready_cycles} cycles "
                                  "--------------------", "// --- AVR ready detection: cclk high for 1024 cycles "
                                  "--------------------")
    else:
        ready = "    wire ready = ~rst;\n\n"

    return ready


def emit_wrapper(graph: Graph, board: Board, leds: bool = False, fifo_depth: int | None = None,
                 design_verilog: str | None = None) -> str:
    """The board top level (link protocol 3) around the compiled design.

    `design_verilog` is the design Verilog it will be built with; its hash is baked in as the
    board's identity (default: ``emit_verilog(graph)``).
    """
    lay = layout(graph, board, fifo_depth, design_verilog)
    mem = lay.get("memory")
    b = sdram.with_memory(board) if mem else board      # the memory chip's pins are ports of the board top
    nin, nout = lay["in_bytes"], lay["out_bytes"]
    depth = lay["fifo_depth"]
    aw = depth.bit_length() - 1          # address bits of the tag ring
    cw = aw + 1                          # frame counter bits (0..DEPTH)
    ibytes, obytes = fifo_bytes(nin, depth), fifo_bytes(nout, depth)     # byte FIFO sizes
    iaw, oaw = ibytes.bit_length() - 1, obytes.bit_length() - 1          # their address bits
    conns = [".clk(clk)", ".rst(rst)", ".in_valid(wm_valid)" if mem else ".in_valid(dut_valid)",
             ".in_ready(wm_ready)" if mem else ".in_ready(dut_ready)"]
    conns += [f".{p['name']}(wm_data)" if mem else f".{p['name']}(dut_frame[{p['offset'] + p['width'] - 1}:{p['offset']}])"
              for p in lay["inputs"]]
    conns += [".out_valid(res_valid)", ".out_ready(res_ready)"]
    conns += [f".{p['name']}(res_frame[{p['offset'] + p['width'] - 1}:{p['offset']}])" for p in lay["outputs"]]
    stream = bool(lay.get("stream"))
    tab = lay.get("tables")
    if tab:     # a table-write frame (flag `ld_bit`): its word goes to the design's write port, nothing is answered
        ma, mw = tab["data_bits"], tab["data_bits"] + tab["addr_bits"]
        conns += [".tw_valid(tw_take)", f".tw_mem(dut_frame[{mw + tab['mem_bits'] - 1}:{mw}])",
                  f".tw_addr(dut_frame[{mw - 1}:{ma}])", f".tw_data(dut_frame[{ma - 1}:0])"]
    has_busy = bool(getattr(graph, "has_busy", False))     # a bundle with streams says when a function of numbers is at work
    if stream:  # stream design: the end flags travel with the fields (siliconize.stream)
        conns += [".in_end(wm_end)" if mem else f".in_end(dut_frame[{lay['in_end']}])", ".out_end(res_end)"]
        conns += [".busy(dut_busy)"] * has_busy
    out_bits = sum(p["width"] for p in lay["outputs"])
    pad = nout * 8 - out_bits - stream
    ctr_w = max(1, (nin + 1).bit_length())           # 0 = header expected, 1..IN_BYTES = payload, IN_BYTES+1 = the CRC bytes (crc_lo tells which)
    cpw = max(1, nout.bit_length())                  # output copy: byte 0 = header, 1..OUT_BYTES = payload
    ident = protocol.id_record(lay)
    nid = len(ident)
    tx_len = max(nout + 1 + protocol.CRC_BYTES, nid)
    octr_w = max(1, tx_len.bit_length())
    idw = max(1, nid.bit_length())
    clks = b.clks_per_bit
    if b.baud_error > 0.01:
        raise ValueError(f"board {b.name}: {b.clock_hz} Hz cannot make {b.baud} baud (error {b.baud_error:.1%})")
    bw = max(8, (clks - 1).bit_length())             # UART bit-timer width
    idle_cycles = b.clock_hz // 1000
    iw = max(17, idle_cycles.bit_length())           # idle (resync) counter width
    in_count_ext = f"{iaw}'d0 + in_count" if iaw == ctr_w else f"{{{iaw - ctr_w}'d0, in_count}}"
    hold_shift = "ib_rdata" if nin == 1 else "{ib_rdata, hold_frame[IN_BYTES*8-1:8]}"
    res_padded = ("{" + (f"{pad}'d0, " if pad else "") + "res_end, res_frame}") if stream else \
        (f"{{{pad}'d0, res_frame}}" if pad else "res_frame")
    dynamic = {protocol.STATUS_INDEX: "status", protocol.CRC_ERRORS_INDEX: "crc_errors"}
    rom = "\n".join(                                  # the last bytes (the CRC) come from tx_crc
        f"            {idw}'d{i}: id_byte = " + (f"{dynamic[i]};" if i in dynamic else f"8'h{v:02x};")
        for i, v in enumerate(ident[:-protocol.CRC_BYTES]))

    clk, rx, tx = b.port("clock"), b.port("uart_rx"), b.port("uart_tx")
    rst, rdy, busy, led = b.port("reset"), b.port("ready"), b.port("uart_busy"), b.port("led")
    # Pins the board constrains but the wrapper never reads (role "unused"): waived around the port list only. A
    # consuming `wire = &{...}` would be logic-free, but it changed ISE's packing of matmul8_loop (99% of the
    # slices) enough that it stopped fitting.
    unused_on = "/* verilator lint_off UNUSEDSIGNAL */\n" if any(p.role == "unused" for p in b.ports) else ""
    unused_off = "/* verilator lint_on UNUSEDSIGNAL */\n" if unused_on else ""
    decls = "\n".join(_decl(p, i == len(b.ports) - 1) for i, p in enumerate(b.ports))

    reset = reset_text(b)
    taken = _INTERNAL & {p.name for p in b.ports} - {"clk", "led"}
    if taken:
        raise ValueError(f"board {b.name}: port name(s) {', '.join(sorted(taken))} clash with the wrapper's signals")

    # Input synchronisers.
    syncs = ([("cclk_s", rdy.name, "2'b00")] if rdy else []) + [("rx_s", rx.name, "2'b11")]
    if busy:
        syncs.append(("busy_s", busy.name, "2'b11"))
    sync_decl = ", ".join(f"{s} = {init}" for s, _, init in syncs)
    sync_body = "\n".join(f"        {s:<6} <= {{{s}[0], {src}}};" for s, src, _ in syncs)

    ready = ready_text(b)
    drives = [(tx.name, "ready ? tx_line : 1'bz" if b.tx_hiz_until_ready else "tx_line")]
    drives += [(p.name, _z(p)) for p in b.ports_with("hiz")]
    w = max(len(n) for n, _ in drives)
    drive_text = "    wire tx_line;\n" + "\n".join(f"    assign {n:<{w}} = {v};" for n, v in drives)
    if b.tx_hiz_until_ready:
        who = "the AVR" if b.name == "mojo_v3" else "the bridge"
        drive_text = f"    // Lines shared with {who} stay high-Z until it is ready.\n" + drive_text

    if led is not None:
        n = led.width
        lb = min(n, lay["outputs"][0]["width"])
        val = f"res_frame[{lb - 1}:0]" if lb == n else f"{{{n - lb}'d0, res_frame[{lb - 1}:0]}}"
        inv = "~" if led.active_low else ""
        if leds:
            led_text = f"""\
    // LEDs show the low {n} bits of the latest result (--leds).
    reg [{n - 1}:0] led_q = {n}'d0;
    always @(posedge clk) if (res_valid && res_ready) led_q <= {val};
    assign {led.name} = {inv}led_q;"""
        else:
            off = f"{n}'d0" if not led.active_low else f"{{{n}{{1'b1}}}}"
            led_text = f"    assign {led.name} = {off};  // LEDs off (compile with --leds to show results)"
        led_text += "\n\n"
    else:
        led_text = ""

    # Wrapper bits that nothing reads (the frame's padding up to a whole byte; the tag and FIFO depth of
    # a stream design, whose output tags count elements): consumed here so that -Wall stays clean.
    in_used = (tab["ld_bit"] + 1 if tab else max((p["offset"] + p["width"] for p in lay["inputs"]), default=0)) + stream + 2 * bool(mem)
    unused_bits = ([f"dut_frame[IN_BYTES*8-1:{in_used}]"] if in_used < nin * 8 else []) + \
        (["hold_tag", "FIFO_DEPTH"] if stream else []) + (["mem_ready"] if mem else [])
    unused_bits_text = (f"    wire unused_bits = &{{1'b1, {', '.join(unused_bits)}}};\n" if unused_bits else "")

    mem_decl, mem_text = _memory_text(lay, b) if mem else ("", "")
    stream_head = (f"""\
    wire [IN_BYTES*8-1:0] dut_frame = hold_frame;
{mem_decl}    wire          dut_valid = hold_valid && !ld_frame;
    wire          dut_take  = dut_valid && dut_ready;
    wire          res_ready;                        // pulsed with the last byte of the result's copy
""" if mem else """\
    wire          dut_valid = hold_valid;
    wire          dut_take  = dut_valid && dut_ready;
    wire          res_ready;                        // pulsed with the last byte of the result's copy
    wire [IN_BYTES*8-1:0] dut_frame = hold_frame;
""")
    hold_take = "dut_take || ld_take || cm_take" if mem else "dut_take || tw_take" if tab else "dut_take"
    if stream:
        drain = stream_drain_cycles(graph)
        qw = max(1, drain.bit_length())
        dut_text = f"""\
    // --- the compiled stream function ------------------------------------------
    // Every frame is one transfer of the stream (its end flag after the fields), offered (in_valid)
    // in order. The design's outputs (elements and end markers) are copied into the output FIFO
    // while it has room (then taken, out_ready): a full FIFO stalls the design. The tags of output
    // frames count them.
    reg  [{cw - 1}:0] out_wr = {cw}'d0, out_rd = {cw}'d0;
    wire [{cw - 1}:0] out_count_q = out_wr - out_rd;
    // A frame leaves out_count_q when its header byte starts to be sent, but its bytes stay in the
    // FIFO until sent: one frame is always possibly in transmission, so at most FIFO_DEPTH - 1 wait.
    // (A stream's outputs are not bounded by the host's credit, so this is not implied as for calls.)
    wire          out_full  = out_count_q >= FIFO_FULL - {cw}'d1;
    wire          dut_ready;
{"    wire          dut_busy;" + chr(10) if has_busy else ""}{stream_head}    wire                   res_valid, res_end;
    wire [{out_bits - 1}:0] res_frame;
{mem_text}    {graph.module} u_dut ({", ".join(conns)});
{unused_bits_text}
    // Drained: nothing taken and nothing offered for {drain} cycles, more than the design's
    // latency, so every output of the frames it took has come out (IDENTIFY / PING barriers).
    reg  [{qw - 1}:0] quiet = {qw}'d0;
    always @(posedge clk) begin
        if (rst || dut_take || res_valid) quiet <= {qw}'d0;
        else if (quiet != {qw}'d{drain})  quiet <= quiet + {qw}'d1;
    end
    reg  [6:0] out_seq = 7'd0;                       // tag of the next output frame (0 after an end marker)
"""
        idle_expr = f"in_empty && !hold_valid && quiet == {qw}'d{drain} && out_empty" + " && !dut_busy" * has_busy
        out_tag = "out_seq"
        seq_reset = "\n            out_seq   <= 7'd0;"
        seq_step = "\n                    out_seq <= res_end ? 7'd0 : out_seq + 7'd1;   // counts from 0 in every stream"
    else:
        table_write_text = (f"""    // Tables loaded at run time: a frame with bit {tab['ld_bit']} set writes one word (mem, addr, data) of a table of the
    // design the cycle it is whole (host: only between calls, after a PING), and is neither a call nor answered.
    wire          tw_frame  = dut_frame[{tab['ld_bit']}];
    wire          tw_take   = hold_valid && tw_frame;
""" if tab else "")
        dut_text = f"""\
    // --- the compiled Python function ---------------------------------------
    // The oldest frame is offered (in_valid) until the design accepts it (in_ready), while fewer
    // than FIFO_DEPTH calls are between the design's input and the UART (their tags are live).
    // Results are copied into the output FIFO (then taken, out_ready) while it has room: a full FIFO
    // stalls the design.
    reg  [{cw - 1}:0] out_wr = {cw}'d0, out_rd = {cw}'d0;
    wire [{cw - 1}:0] out_count_q = out_wr - out_rd;
    wire          out_full  = out_count_q == FIFO_FULL;
    reg  [{cw - 1}:0] acc = {cw}'d0;                        // calls the design has accepted
    wire [{cw - 1}:0] live    = acc - out_rd;                 // calls accepted, result not yet sent
    wire          dut_ready;
{table_write_text}    wire          dut_valid = hold_valid{" && !tw_frame" if tab else ""} && live != FIFO_FULL;
    wire          dut_take  = dut_valid && dut_ready;
    wire          res_ready;                        // pulsed with the last byte of the result's copy
    wire [IN_BYTES*8-1:0] dut_frame = hold_frame;
    wire                   res_valid;
    wire [{out_bits - 1}:0] res_frame;
    {graph.module} u_dut ({", ".join(conns)});
{unused_bits_text}
    always @(posedge clk) begin
        if (rst) acc <= {cw}'d0;
        else if (dut_take) acc <= acc + {cw}'d1;
    end

    // Tags of the calls inside the design or in the output FIFO, in call order.  The k-th
    // accepted call's tag is written at acc and read back at out_wr (when its result is copied);
    // `live` keeps at most FIFO_DEPTH entries in use.
    reg  [6:0] tag_mem [0:FIFO_DEPTH-1];
    always @(posedge clk) if (dut_take) tag_mem[acc[{aw - 1}:0]] <= hold_tag;
"""
        idle_expr = "in_empty && !hold_valid && acc == out_wr && out_empty"   # nothing in the FIFOs or the design
        out_tag = f"tag_mem[out_wr[{aw - 1}:0]]"
        seq_reset = seq_step = ""

    toggle_ack = busy is not None and b.busy_mode == "toggle_ack"
    tx_go = "ready && !tx_wait" if toggle_ack else ("ready && !busy_s[1]" if busy else "ready")
    tx_comment = " with flow control" if busy else ""
    ack_logic = ""
    if toggle_ack:
        ack_logic = f"""\
    // Flow control ({b.bridge}): the bridge toggles {busy.name} once per byte it accepts and
    // stops toggling while its buffer is nearly full. A byte may only start once the previous
    // one has been acknowledged by an edge (as in the official Mojo avr_interface.v).
    reg  ack_prev = 1'b0;
    reg  tx_wait  = 1'b0;
    wire ack_edge = busy_s[1] ^ ack_prev;
    wire byte_start = tx_bits == 4'd0 && out_left != {octr_w}'d0 && ready && !tx_wait;
    always @(posedge clk) begin
        ack_prev <= busy_s[1];
        if (rst)             tx_wait <= 1'b0;
        else if (byte_start) tx_wait <= 1'b1;
        else if (ack_edge)   tx_wait <= 1'b0;
    end

"""
    if b.name == "mojo_v3":
        tx_comment = " with AVR flow control"
    bridge = "ATmega32U4" if b.name == "mojo_v3" else b.bridge
    port_note = f"{rx.name} = FPGA Rx, {tx.name} = FPGA Tx"

    return f"""\
// {b.title} top level for `{graph.name}`, generated by siliconize.
// PC <-USB-> {bridge} <-UART {b.baud} baud-> FPGA. Link protocol {protocol.PROTOCOL} (siliconize/boards/protocol.py):
//   call:     host sends 1ttttttt + {nin} byte(s) of arguments + CRC-16, FPGA answers 1ttttttt + {nout} byte(s) of results + CRC-16
//   identify: host sends 0x49, FPGA answers 'I' "siliconize" ... design hash {lay['design_hash']}
// Arguments/results little-endian, first parameter in the least significant bits.
// Frames may be pipelined: up to FIFO_DEPTH = {depth} frames in flight (host-side credit).
`default_nettype none
// The wrapper's registers power up from their declared initial values (FPGA configuration sets them; the
// board has no reset line), which Verilator reports as PROCASSINIT; that is intended here.
/* verilator lint_off PROCASSINIT */
{unused_on}module {b.top} (
{decls}
);
{unused_off}    localparam integer IN_BYTES     = {nin};
    localparam [{ctr_w - 1}:0]  IN_LAST      = {ctr_w}'d{nin};   // IN_BYTES, as wide as the byte counters
    localparam integer OUT_BYTES    = {nout};
    localparam [{bw - 1}:0] CLKS_HALF = {bw}'d{clks // 2 - 1};   // timer counts: as wide as rx_clk / tx_clk
    localparam [{bw - 1}:0] CLKS_LAST = {bw}'d{clks - 1};
    localparam [{octr_w - 1}:0] ID_LEN  = {octr_w}'d{nid};     // bytes to send: as wide as out_left
    localparam [{octr_w - 1}:0] OUT_LEN = {octr_w}'d{nout + 1 + protocol.CRC_BYTES};  // header, results, CRC
    localparam [{iw - 1}:0] IDLE_RESYNC = {iw}'d{idle_cycles};  // ~1 ms gap resets a partial frame (as wide as `idle`)
    localparam integer FIFO_DEPTH   = {depth};    // frames in each FIFO (power of two)
    localparam [{cw - 1}:0] FIFO_FULL = {cw}'d{depth};  // FIFO_DEPTH, as wide as the frame counters
    localparam [7:0]   CMD_ID     = 8'h{protocol.CMD_ID:02x};  // 'I': identify
    localparam [7:0]   CMD_PING     = 8'h{protocol.CMD_PING:02x};  // 'P': ping, answered with one 'P' byte
    localparam [15:0]  CRC_POLY     = 16'h{protocol.CRC_POLY:04x};  // CRC-16/CCITT-FALSE of every frame: poly 0x1021, init 0xFFFF
    localparam [15:0]  CRC_INIT     = 16'h{protocol.CRC_INIT:04x};
{"" if b.name == "mojo_v3" else f"    // {port_note}; clock {clk.name} = {b.clock_hz} Hz" + chr(10)}
{reset}

    // CRC-16 of one more byte (polynomial CRC_POLY, MSB first, no reflection).  A frame's two CRC bytes
    // (high first) make the CRC of the whole frame 0.
    function [15:0] crc16;
        input [15:0] crc;
        input [7:0] data;
        integer k;
        reg [15:0] c;
        begin
            c = crc ^ {{data, 8'd0}};
            for (k = 0; k < 8; k = k + 1) c = c[15] ? ({{c[14:0], 1'b0}} ^ CRC_POLY) : {{c[14:0], 1'b0}};
            crc16 = c;
        end
    endfunction

    // --- synchronisers ---------------------------------------------------
    reg [1:0] {sync_decl};
    always @(posedge clk) begin
{sync_body}
    end

{ready}{drive_text}

    // --- UART receiver (8N1) --------------------------------------------
    reg [{bw - 1}:0] rx_clk = {bw}'d0;
    reg [3:0] rx_bit = 4'd0;
    reg       rx_active = 1'b0;
    reg [7:0] rx_shift = 8'd0;
    reg       rx_done = 1'b0;
    always @(posedge clk) begin
        rx_done <= 1'b0;
        if (rst) begin
            rx_active <= 1'b0;
        end else if (!rx_active) begin
            if (!rx_s[1]) begin                       // start bit edge
                rx_active <= 1'b1;
                rx_clk    <= CLKS_HALF;                  // sample in the middle of each bit
                rx_bit    <= 4'd0;
            end
        end else if (rx_clk != {bw}'d0) begin
            rx_clk <= rx_clk - {bw}'d1;
        end else begin
            rx_clk <= CLKS_LAST;
            rx_bit <= rx_bit + 4'd1;
            if (rx_bit == 4'd0) begin
                if (rx_s[1]) rx_active <= 1'b0;       // glitch, not a start bit
            end else if (rx_bit <= 4'd8) begin
                rx_shift <= {{rx_s[1], rx_shift[7:1]}};
            end else begin
                rx_active <= 1'b0;
                rx_done   <= rx_s[1];                 // valid stop bit
            end
        end
    end

    // --- input FIFO: the bytes of received call frames (header byte, payload), in block RAM ---
    // A frame is counted (in_wr) only when its CRC byte checks; its bytes are written at a tentative
    // pointer (ib_wt) and a frame that fails is simply forgotten by moving the pointer back.  in_wr and
    // in_rd count whole frames (one extra bit so that full, FIFO_DEPTH frames, and empty differ); the
    // memory holds FIFO_DEPTH frames of IN_BYTES + 1 bytes.
    reg  [7:0]             ib_mem [0:{ibytes - 1}];
    reg  [{iaw - 1}:0]            ib_wt, ib_rd;
    reg  [7:0]             ib_rdata;
    wire                   ib_we;
    always @(posedge clk) begin
        if (ib_we) ib_mem[ib_wt] <= rx_shift;
        ib_rdata <= ib_mem[ib_rd];                        // registered read
    end
    reg  [{cw - 1}:0]         in_wr = {cw}'d0, in_rd = {cw}'d0;
    wire [{cw - 1}:0]         in_count_q = in_wr - in_rd;
    wire                   in_empty = in_wr == in_rd;
    wire                   in_full  = in_count_q == FIFO_FULL;
    reg                    overflow = 1'b0;             // sticky: a frame arrived while full

    // --- frame parser: a header byte, IN_BYTES payload bytes and a CRC byte for a call ---
    reg [{ctr_w - 1}:0]  in_count = {ctr_w}'d0;          // 0: expecting a header byte
    reg [{iw - 1}:0]           idle = {iw}'d0;
    reg                  frame_valid = 1'b0;          // a good frame was committed (one-cycle pulse)
    reg                  id_req = 1'b0;               // IDENTIFY received (one-cycle pulse)
    reg                  ping_req = 1'b0;             // PING received (one-cycle pulse)
    reg                  bad_cmd = 1'b0;              // sticky: a reserved header byte arrived
    reg                  rx_drop;                     // this frame found the input FIFO full: not stored
    reg [15:0]           rx_crc = 16'd0;              // CRC of the frame's bytes so far
    reg [7:0]            crc_errors = 8'd0;           // frames dropped for a bad CRC (saturating)
    reg                  crc_lo = 1'b0;               // the frame's second CRC byte is next
    reg                  crc_bad = 1'b0;              // sticky: ... at least one
    assign ib_we = rx_done && ((in_count == {ctr_w}'d0 && rx_shift[7] && !in_full) ||
                               (in_count != {ctr_w}'d0 && in_count <= IN_LAST && !rx_drop));
    always @(posedge clk) begin
        frame_valid <= 1'b0;
        id_req      <= 1'b0;
        ping_req    <= 1'b0;
        if (rst) begin
            in_count <= {ctr_w}'d0;
            idle     <= {iw}'d0;
            bad_cmd  <= 1'b0;
            crc_bad  <= 1'b0;
            crc_lo   <= 1'b0;
            crc_errors <= 8'd0;
            overflow <= 1'b0;
            ib_wt    <= {iaw}'d0;
        end else if (rx_done) begin
            idle <= {iw}'d0;
            if (ib_we) ib_wt <= ib_wt + {iaw}'d1;
            if (in_count == {ctr_w}'d0) begin
                if (rx_shift[7]) begin                // call: 1ttttttt
                    rx_crc    <= crc16(CRC_INIT, rx_shift);
                    rx_drop   <= in_full;
                    in_count  <= {ctr_w}'d1;
                end else if (rx_shift == CMD_ID) begin
                    id_req <= 1'b1;
                end else if (rx_shift == CMD_PING) begin
                    ping_req <= 1'b1;
                end else begin
                    bad_cmd <= 1'b1;
                end
            end else if (in_count <= IN_LAST) begin     // payload
                rx_crc   <= crc16(rx_crc, rx_shift);
                in_count <= in_count + {ctr_w}'d1;
            end else if (!crc_lo) begin                  // the first CRC byte
                rx_crc   <= crc16(rx_crc, rx_shift);
                crc_lo   <= 1'b1;
            end else begin                               // the second CRC byte: a good frame has CRC 0
                in_count <= {ctr_w}'d0;
                crc_lo   <= 1'b0;
                if (crc16(rx_crc, rx_shift) != 16'd0) begin    // bad frame: dropped and counted
                    crc_bad <= 1'b1;
                    if (crc_errors != 8'hff) crc_errors <= crc_errors + 8'd1;
                    if (!rx_drop) ib_wt <= ib_wt - {iaw}'d{nin + 1};
                end else if (rx_drop) begin
                    overflow <= 1'b1;
                end else begin
                    frame_valid <= 1'b1;
                end
            end
        end else if (in_count != {ctr_w}'d0) begin
            if (idle == IDLE_RESYNC) begin               // partial frame: forgotten
                in_count <= {ctr_w}'d0;
                crc_lo   <= 1'b0;
                if (!rx_drop) ib_wt <= ib_wt - {in_count_ext};
            end else begin
                idle <= idle + {iw}'d1;
            end
        end
    end

    // The input register: the design's inputs come straight from flip-flops, so its first stage has
    // the whole clock period.  It is the only full-width copy of a call: filled byte by byte from the
    // input FIFO (header byte = tag first, then the payload, the first byte ending up lowest), and
    // offered to the design only when whole.
    reg                    hold_valid = 1'b0;
    reg  [IN_BYTES*8-1:0]  hold_frame;
    reg  [6:0]             hold_tag;
    reg                    filling;                      // addresses are being presented to the FIFO
    reg                    fill_v, fill_hdr, fill_end;   // ib_rdata is a byte / the header / the last
    reg  [{ctr_w - 1}:0]          fill_n;
    wire                   in_start = !in_empty && !hold_valid && !filling && !fill_v;

{dut_text}
    always @(posedge clk) begin
        if (rst) begin
            in_wr      <= {cw}'d0;
            in_rd      <= {cw}'d0;
            ib_rd      <= {iaw}'d0;
            hold_valid <= 1'b0;
            filling    <= 1'b0;
            fill_v     <= 1'b0;
            fill_hdr   <= 1'b0;
            fill_end   <= 1'b0;
        end else begin
            if (frame_valid) in_wr <= in_wr + {cw}'d1;
            fill_v   <= filling;
            fill_hdr <= filling && fill_n == {ctr_w}'d0;
            fill_end <= filling && fill_n == IN_LAST;
            if ({hold_take}) hold_valid <= 1'b0;
            if (in_start) begin
                filling <= 1'b1;
                fill_n  <= {ctr_w}'d0;
            end else if (filling) begin
                ib_rd  <= ib_rd + {iaw}'d1;
                fill_n <= fill_n + {ctr_w}'d1;
                if (fill_n == IN_LAST) filling <= 1'b0;
            end
            if (fill_v && fill_end) begin
                hold_valid <= 1'b1;
                in_rd      <= in_rd + {cw}'d1;
            end
        end
        if (fill_v && fill_hdr) hold_tag <= ib_rdata[6:0];
        if (fill_v && !fill_hdr) hold_frame <= {hold_shift};
    end

{led_text}    // --- output FIFO: the bytes of result frames (header byte, payload) in block RAM, for the UART ---
    // When the design has a result, its bytes are copied one per cycle (cp_n = 0: the header byte
    // 1ttttttt, then the payload) while fewer than FIFO_DEPTH frames wait, and out_ready is pulsed
    // with the last one: the design's outputs are held until then.  The frame is counted (out_wr)
    // after its last byte.  The memory holds FIFO_DEPTH frames of OUT_BYTES + 1 bytes.
    reg  [7:0]             ob_mem [0:{obytes - 1}];
    reg  [{oaw - 1}:0]            ob_wt, ob_rd;
    reg  [7:0]             ob_rdata;
    reg                    cp_on;
    reg  [{cpw - 1}:0]            cp_n;
    wire                   out_empty = out_wr == out_rd;
    wire [OUT_BYTES*8+7:0] cp_cat   = {{{res_padded}, 1'b1, {out_tag}}};
    wire [7:0]             cp_byte  = cp_cat[cp_n*8 +: 8];
    wire                   cp_last  = cp_on && cp_n == {cpw}'d{nout};
    wire                   cp_start = res_valid && !cp_on && !out_full;
    assign res_ready = cp_last;
    always @(posedge clk) begin
        if (cp_on) ob_mem[ob_wt] <= cp_byte;
        ob_rdata <= ob_mem[ob_rd];                        // registered read
    end
    always @(posedge clk) begin
        if (rst) begin
            out_wr <= {cw}'d0;
            ob_wt  <= {oaw}'d0;
            cp_on  <= 1'b0;{seq_reset}
        end else begin
            if (cp_start) begin
                cp_on <= 1'b1;
                cp_n  <= {cpw}'d0;
            end else if (cp_on) begin
                ob_wt <= ob_wt + {oaw}'d1;
                cp_n  <= cp_n + {cpw}'d1;
                if (cp_last) begin
                    cp_on  <= 1'b0;
                    out_wr <= out_wr + {cw}'d1;{seq_step}
                end
            end
        end
    end

    // --- identity record: the answer to IDENTIFY ------------------------------
    wire [7:0] status = {{{"3'd0, mem_bad, mem_ok" if mem else "5'd0"}, crc_bad, bad_cmd, overflow}};
    reg  [{idw - 1}:0] id_idx = {idw}'d0;
    reg  [7:0] id_byte;
    always @* begin
        case (id_idx)
{rom}
            default: id_byte = 8'h00;
        endcase
    end

    // --- UART transmitter (8N1){tx_comment} --------------------------
    // IDENTIFY and PING are barriers: answered once every earlier call has been answered.
    // A result frame is sent as: its bytes from the output FIFO (header, payload), then the CRC.
    reg [15:0]            tx_crc = 16'd0;                 // CRC of the frame's bytes sent so far
    reg                   crc_on = 1'b0;                  // the frame being sent ends in a CRC byte (not a PING answer)
    reg [{octr_w - 1}:0]  out_left = {octr_w}'d0;
    reg                   id_pending = 1'b0, id_active = 1'b0, ping_pending = 1'b0, ping_active;
    reg [9:0]             tx_shift = 10'h3ff;
    reg [3:0]             tx_bits = 4'd0;
    reg [{bw - 1}:0]             tx_clk = {bw}'d0;
    wire                  idle_all = {idle_expr};
    wire                  id_start = id_pending && idle_all{' && !mem_busy;   // IDENTIFY also waits for the memory read-back check' if mem else ';'}
    wire                  ping_start = ping_pending && idle_all;
    wire                  tx_fifo = !id_active && !ping_active && out_left > {octr_w}'d2;   // the byte comes from the FIFO
    wire [7:0]            tx_byte = (crc_on && out_left == {octr_w}'d2) ? tx_crc[15:8] :
                                    (crc_on && out_left == {octr_w}'d1) ? tx_crc[7:0] :
                                    (id_active ? id_byte : (ping_active ? CMD_PING : ob_rdata));
    assign tx_line = tx_shift[0];
{ack_logic}    always @(posedge clk) begin
        if (rst) begin
            out_rd     <= {cw}'d0;
            ob_rd      <= {oaw}'d0;
            out_left   <= {octr_w}'d0;
            tx_bits    <= 4'd0;
            tx_shift   <= 10'h3ff;
            id_pending <= 1'b0;
            id_active  <= 1'b0;
            ping_active <= 1'b0;
            crc_on     <= 1'b0;
            ping_pending <= 1'b0;
        end else begin
            if (tx_bits != 4'd0) begin                     // shifting a byte out
                if (tx_clk != {bw}'d0) begin
                    tx_clk <= tx_clk - {bw}'d1;
                end else begin
                    tx_clk   <= CLKS_LAST;
                    tx_shift <= {{1'b1, tx_shift[9:1]}};
                    tx_bits  <= tx_bits - 4'd1;
                end
            end else if (out_left != {octr_w}'d0) begin
                if ({tx_go}) begin             // stop, data (LSB first), start
                    tx_shift <= {{1'b1, tx_byte, 1'b0}};
                    if (out_left > {octr_w}'d2) tx_crc <= crc16(tx_crc, tx_byte);   // not over its own CRC bytes
                    tx_clk   <= CLKS_LAST;
                    tx_bits  <= 4'd10;
                    if (tx_fifo) ob_rd <= ob_rd + {oaw}'d1;
                    id_idx   <= id_idx + {idw}'d1;
                    out_left <= out_left - {octr_w}'d1;
                end
            end else if (id_start) begin                   // the identity record
                id_pending <= 1'b0;
                id_active  <= 1'b1;
                crc_on     <= 1'b1;
                tx_crc     <= CRC_INIT;
                id_idx     <= {idw}'d0;
                out_left   <= ID_LEN;
            end else if (ping_start) begin                 // the answer to PING: one 'P' byte
                ping_pending <= 1'b0;
                ping_active  <= 1'b1;
                id_active    <= 1'b0;
                crc_on       <= 1'b0;
                out_left     <= {octr_w}'d1;
            end else if (!out_empty) begin                 // next result: header byte, payload, CRC
                id_active   <= 1'b0;
                ping_active <= 1'b0;
                crc_on      <= 1'b1;
                tx_crc      <= CRC_INIT;
                out_rd      <= out_rd + {cw}'d1;
                out_left    <= OUT_LEN;
            end
            if (id_req) id_pending <= 1'b1;
            if (ping_req) ping_pending <= 1'b1;
        end
    end
endmodule
/* verilator lint_on PROCASSINIT */
`default_nettype wire
""" + (_memory_modules() if mem else "")


def _memory_modules() -> str:
    """The SDRAM controller and the weight memory, appended to the wrapper (one file: every flow takes design + wrapper)."""
    return "\n" + "\n".join((sdram.HDL / name).read_text() for name in ("weight_mem.v", "sdram_ctrl.v"))


def _memory_text(lay: dict, b: Board) -> tuple[str, str]:
    """Wrapper Verilog for a design whose weights are in external memory: frame demultiplexer, the weight memory, the
    status bits (see the module docstring of siliconize/hdl/weight_mem.v and docs/BOARDS.md)."""
    m = lay["memory"]
    params = ", ".join(f".{k}({v})" for k, v in m["sdram"].items())
    field = next(p for p in lay["inputs"])
    byte = f"dut_frame[{field['offset'] + 7}:{field['offset']}]"
    pins = ", ".join(f".sdram_{sig}(sdram_{sig})" for sig in b.memory.pins if sig != "clk")
    decl = f"""\
    // --- the weights are in the board's external memory (SDRAM {b.memory.part}) -----------------------
    // Frame bits {m['load_bit']} (LOAD) and {m['commit_bit']} (COMMIT) follow the stream's end flag: a LOAD frame carries one byte of
    // the weight image for the memory instead of an element of the stream, a LOAD+COMMIT frame ends the load once the last
    // burst is written; the memory then reads the whole image back and compares its CRC-16 ({m['crc16']:#06x}) with the one
    // compiled in (status bit 3: verified, bit 4: mismatch; IDENTIFY waits for it).  Elements and weights reach the design
    // through the memory, which interleaves them (N0 = {m['inputs']} elements, then {m['bytes']} weights, per inference).
    wire          ld_frame  = dut_frame[{m['load_bit']}];
    wire          ld_commit = dut_frame[{m['commit_bit']}];
"""
    return decl, f"""\
    wire          ld_valid  = hold_valid && ld_frame && !ld_commit;
    wire          wm_load_ready, wm_load_idle, mem_busy, mem_ok, mem_bad, mem_ready;
    wire          ld_take   = ld_valid && wm_load_ready;
    wire          cm_take   = hold_valid && ld_frame && ld_commit && wm_load_idle;
    reg           ld_mode   = 1'b0;
    wire          wm_load_en = ld_mode || (hold_valid && ld_frame);
    always @(posedge clk) begin
        if (rst || cm_take) ld_mode <= 1'b0;
        else if (hold_valid && ld_frame) ld_mode <= 1'b1;
    end
    wire          wm_valid, wm_ready, wm_end;
    wire [7:0]    wm_data;
    siliconize_weight_mem #({params}, .N0({m['inputs']}), .WBYTES({m['bytes']}), .EXPECT_CRC(16'h{m['crc16']:04x})) u_mem (
        .clk(clk), .rst(rst), .load_en(wm_load_en), .load_valid(ld_valid), .load_ready(wm_load_ready), .load_data({byte}),
        .load_idle(wm_load_idle), .mem_busy(mem_busy), .mem_ok(mem_ok), .mem_bad(mem_bad), .ready(mem_ready),
        .x_valid(dut_valid), .x_ready(dut_ready), .x_data({byte}), .x_end(dut_frame[{lay['in_end']}]),
        .in_valid(wm_valid), .in_ready(wm_ready), .in_data(wm_data), .in_end(wm_end),
        .sdram_clk(sdram_clk), {pins});
"""


def stream_drain_cycles(graph) -> int:
    """Cycles without input or output after which a stream design is certainly empty: its yield
    datapath's latency plus margin (the serializer never holds an element while res_ready is 1)."""
    from ..stream import yield_latency

    return getattr(graph, "drain_cycles", None) or yield_latency(graph) + 3        # (a bundle with streams: its streams')


def board_vectors(graph: Graph, inputs, outputs, count: int = 256, seed: int = 5):
    """A spread-out subset of the golden vectors (corners first) for UART-level tests."""
    types = [n.attrs["type"] for n in graph.inputs]
    corner_sets = [set(_corners(t)) for t in types]
    corners = [i for i, v in enumerate(inputs) if all(x in c for x, c in zip(v, corner_sets))]
    rng = random.Random(seed)
    rest = [i for i in range(len(inputs)) if i not in set(corners)]
    picked = corners[: count // 2]
    picked += rng.sample(rest, min(len(rest), count - len(picked)))
    return [inputs[i] for i in picked], [outputs[i] for i in picked]


def harness_connections(b: Board, ready: str = "cclk") -> list[str]:
    """Port connections of the board top inside a test harness, whose signals are named after
    the Mojo's: clk, rst_n (active low), cclk (ready), avr_tx (into the FPGA), avr_rx (out of
    it, needs a pull-up), avr_rx_busy, led; hiz outputs go to wires hiz_<port>."""
    sig = {"clock": "clk", "ready": ready, "uart_rx": "avr_tx", "uart_tx": "avr_rx", "uart_busy": "avr_rx_busy",
           "led": "led"}
    conns = []
    for p in b.ports:
        if p.role == "reset":
            s = "rst_n" if p.active_low else "~rst_n"
        elif p.role == "hiz":
            s = f"hiz_{p.name}"
        elif p.role == "unused":
            s = f"{p.width}'d{p.tie}"
        elif p.role in ("mem_out", "mem_io"):
            s = p.name
        else:
            s = sig[p.role]
        conns.append(f".{p.name}({s})")
    return conns


def _flow_monitor(b: Board, period: float) -> str:
    """Board testbench model of the bridge's flow control: a toggle-ack bridge that acknowledges
    every byte (and checks the FPGA waits for it), or a monitor of a level busy line."""
    toggle_ack = b.port("uart_busy") is not None and b.busy_mode == "toggle_ack"
    if toggle_ack:
        return f"""\
    // Bridge model ({b.bridge}): acknowledges every byte it receives by toggling avr_rx_busy,
    // except while stalled (its buffer nearly full). The FPGA must not start a byte before the
    // previous one was acknowledged: that would overflow the real bridge.
    reg avr_stall = 1'b0;
    integer bytes_seen = 0, bytes_acked = 0;
    initial forever begin
        @(negedge avr_rx);                          // a start bit
        if (bytes_seen != bytes_acked) begin
            errors = errors + 1;
            $display("FAIL: FPGA started a byte before the previous one was acknowledged");
        end
        #(BIT * 9 + BIT / 2);                       // skip to the middle of the stop bit
        bytes_seen = bytes_seen + 1;
    end
    initial forever begin
        wait (bytes_seen > bytes_acked && !avr_stall);
        #(BIT / {ACK_LATENCY_DIV});                                 // the bridge's receive-interrupt latency
        avr_rx_busy = ~avr_rx_busy;
        bytes_acked = bytes_acked + 1;
    end
"""
    else:
        return f"""\
    // Flow-control monitor: no new byte may start once avr_rx_busy has been high for a while.
    time busy_since = 0;
    always @(posedge avr_rx_busy) busy_since = $time;
    initial forever begin
        @(negedge avr_rx);                          // a start bit
        if (avr_rx_busy && $time - busy_since > {int(10 * period)}) begin
            errors = errors + 1;
            $display("FAIL: FPGA started a byte while avr_rx_busy was high");
        end
        #(BIT * 9 + BIT / 2);                       // skip to the middle of the stop bit
    end
"""



def _ident_constants(lay: dict, cases: dict) -> str:
    """Testbench localparams IDENT_<name>: the identity record for each (status, crc_errors) case."""
    nid = len(protocol.id_record(lay))
    return "".join(
        f"    localparam [{nid * 8 - 1}:0] IDENT_{name} = {nid * 8}'h{protocol.id_record(lay, st, er)[::-1].hex()};"
        f"  // identity record, status {st}, {er} CRC error(s)\n" for name, (st, er) in cases.items())


def _uart_tasks(nid: int, nin: int, nout: int) -> str:
    """UART tasks of the board testbenches (crc16, send_byte, send_call, recv_byte, recv_rest,
    check_identity); they expect `avr_tx`, `avr_rx`, `BIT`, `errors` and `ident`.  A call frame is
    header, `nin` payload bytes, CRC-16; a result frame is header (read with recv_byte, as a PING
    answer has none), `nout` payload bytes, CRC-16 (recv_rest)."""
    return f"""\
    function [15:0] crc16(input [15:0] crc, input [7:0] data);
        integer k;
        reg [15:0] c;
        begin
            c = crc ^ {{data, 8'd0}};
            for (k = 0; k < 8; k = k + 1) c = c[15] ? ({{c[14:0], 1'b0}} ^ 16'h{protocol.CRC_POLY:04x}) : {{c[14:0], 1'b0}};
            crc16 = c;
        end
    endfunction

    task send_byte(input [7:0] b);
        integer k;
        begin
            avr_tx = 1'b0; #(BIT);
            for (k = 0; k < 8; k = k + 1) begin avr_tx = b[k]; #(BIT); end
            avr_tx = 1'b1; #(BIT);
        end
    endtask

    task recv_byte(output [7:0] b);
        integer k;
        begin
            @(negedge avr_rx);
            #(BIT + BIT / 2);
            for (k = 0; k < 8; k = k + 1) begin b[k] = avr_rx; #(BIT); end
            if (avr_rx !== 1'b1) begin errors = errors + 1; $display("FAIL: bad stop bit"); end
        end
    endtask

    // A call frame: header 1ttttttt for call number n, the payload, the CRC byte.
    task send_call(input integer n, input [{nin * 8 - 1}:0] f);
        integer r;
        reg [15:0] c;
        begin
            send_byte(8'h80 | (n % 128));
            c = crc16(16'h{protocol.CRC_INIT:04x}, 8'h80 | (n % 128));
            for (r = 0; r < {nin}; r = r + 1) begin send_byte(f[r*8 +: 8]); c = crc16(c, f[r*8 +: 8]); end
            send_byte(c[15:8]);
            send_byte(c[7:0]);
        end
    endtask

    // The rest of a result frame whose header byte `hdr` was just received: payload, the two CRC bytes (checked).
    task recv_rest(input [7:0] hdr, output [{nout * 8 - 1}:0] f);
        integer r;
        reg [7:0] rb;
        reg [15:0] c;
        begin
            c = crc16(16'h{protocol.CRC_INIT:04x}, hdr);
            for (r = 0; r < {nout}; r = r + 1) begin recv_byte(rb); f[r*8 +: 8] = rb; c = crc16(c, rb); end
            recv_byte(rb);
            c = crc16(c, rb);
            recv_byte(rb);
            if (crc16(c, rb) !== 16'd0) begin errors = errors + 1; $display("MISMATCH: bad CRC in a result frame"); end
        end
    endtask

    // IDENTIFY: the board must answer with the identity record `want` (status, error count and CRC as given).
    task check_identity(input [{nid * 8 - 1}:0] want);
        integer r;
        reg [7:0] rb;
        begin
            fork
                send_byte(8'h{protocol.CMD_ID:02x});
                for (r = 0; r < {nid}; r = r + 1) begin recv_byte(rb); ident[r*8 +: 8] = rb; end
            join
            if (ident !== want) begin
                errors = errors + 1;
                $display("MISMATCH: identity record %h, expected %h", ident, want);
            end
        end
    endtask
"""


def emit_board_testbench(graph: Graph, board: Board, n_vectors: int, vector_filename: str, leds: bool = False,
                         fifo_depth: int | None = None, design_verilog: str | None = None) -> str:
    """Drives the board top through its pins exactly as the board's USB-UART bridge would.

    Phase 1 sends one frame at a time (stop-and-wait) and, on boards with a ``uart_busy`` line,
    holds it during transaction 3.  Phase 2 pipelines the remaining frames back to back with
    host-style credit (at most ``fifo_depth`` outstanding) and holds ``uart_busy`` until the
    credit is exhausted, so the output FIFO fills up.  A monitor flags any byte the FPGA starts
    while ``uart_busy`` has been high for more than a few clock cycles.  Every result's tag
    must echo its call's tag and carry a good CRC.  Then corrupted call frames (a flipped bit, an
    inserted byte, a lost byte) must be dropped without a result, the next good call must be answered,
    and the identity record must count exactly the frames that failed their CRC.  IDENTIFY is checked
    first (status 0) and last, after a reserved header byte (status bit 1 set), which also checks that
    the reserved byte is ignored.
    """
    b = board
    lay = layout(graph, b, fifo_depth, design_verilog)
    nid = len(protocol.id_record(lay))
    ident_hex = _ident_constants(lay, {"0": (0, 0), "DAMAGED": (4, 5), "END": (6, 5)})
    depth = lay["fifo_depth"]
    in_types = [n.attrs["type"] for n in graph.inputs]
    out_types = [t for _, _, t in graph.outputs]
    widths = [t.width for t in in_types + out_types]
    total = sum(widths)
    slices = field_slices(widths, total - 1)
    in_sl, out_sl = slices[: len(in_types)], slices[len(in_types):]
    nin, nout = lay["in_bytes"], lay["out_bytes"]
    clks = b.clks_per_bit
    period = 1e9 / b.clock_hz
    serial_phase = min(8, n_vectors)

    tx = b.port("uart_tx")
    rdy, busy, led = b.port("ready"), b.port("uart_busy"), b.port("led")
    led_w = led.width if led else 1
    if led is not None:
        lb = min(led_w, out_types[0].width)
        led_expected = f"got[{lb - 1}:0]" if lb == led_w else f"{{{led_w - lb}'d0, got[{lb - 1}:0]}}"
        if not leds:
            led_expected = f"{led_w}'d0"
        if led.active_low:
            led_expected = f"~({led_expected})"
        led_check = f"""\
        if (led !== {led_expected}) begin
            errors = errors + 1; $display("MISMATCH: LEDs show %h, expected %h", led, {led_expected});
        end
"""
    else:
        led_check = ""
    in_bits = sum(t.width for t in in_types)

    conns = harness_connections(b)
    hiz_decl = "".join(f"    wire [{p.width - 1}:0] hiz_{p.name};\n" for p in b.ports_with("hiz"))
    startup = (f"#100 cclk = 1'b1;\n        #({int((b.ready_cycles + 200) * period) + 1000});"
               "                       // wait for the ready detector") if rdy else "#(1000);"

    def frame_expr(v):
        parts = [f"{v}[{h}:{lo}]" for h, lo in reversed(in_sl)]
        if not parts:       # a function without parameters: the frame is padding only
            return f"{nin * 8}'d0"
        return "{" + (f"{nin * 8 - in_bits}'d0, " if nin * 8 > in_bits else "") + ", ".join(parts) + "}"

    def checks(indent):
        sp = " " * indent
        out = []
        for p, (h, lo) in zip(lay["outputs"], out_sl):
            g = f"got[{p['offset'] + p['width'] - 1}:{p['offset']}]"
            out.append(
                f"{sp}if ({g} !== vec[{h}:{lo}]) begin\n"
                f"{sp}    errors = errors + 1;\n"
                f"{sp}    if (errors <= 10) $display(\"MISMATCH #%0d {p['name']}: got %0d expected %0d\", idx, "
                f"{g}, vec[{h}:{lo}]);\n"
                f"{sp}end"
            )
        return "\n".join(out)

    toggle_ack = busy is not None and b.busy_mode == "toggle_ack"
    # "Stalling" the bridge: a level line goes high; a toggle-ack bridge stops acknowledging.
    stall_sig = "avr_stall" if toggle_ack else "avr_rx_busy"
    busy_phase1_on = f"            if (i == 3) {stall_sig} = 1'b1;          // exercise flow control once\n" if busy else ""
    busy_phase1_off = f"                    if (i == 3) begin #(BIT * 30); {stall_sig} = 1'b0; end\n" if busy else ""
    busy_phase2 = f"""\
            begin
                if (N > N1) begin
                    wait (sent >= N1 + 2 || sent >= N);
                    {stall_sig} = 1'b1;                // bridge buffer full: results pile up
                    wait (sent - rcvd >= DEPTH || sent >= N);
                    #(BIT * 10 * {nin + 1} * 4);              // let the last frames reach the FIFOs
                    {stall_sig} = 1'b0;
                end
            end
""" if busy else ""
    flow_monitor = _flow_monitor(b, period)
    uart_tasks = _uart_tasks(nid, nin, nout)
    timeout_ns = int(5_000_000 * period / 20 + 0.5)
    call_cycles = 2 * min(getattr(graph, "max_latency", 0) or 0, 1_000_000)   # a call's proven worst-case latency, twice (capped: a hang still ends)
    idle_gap = int(b.clock_hz // 1000 * 2 * period) + 1000      # > the wrapper's partial-frame timeout (ns)

    return f"""\
// Board-level testbench: talks to {b.top} over UART like the {b.title}'s USB-UART bridge does
// (link protocol {protocol.PROTOCOL}).
`timescale 1ns/1ps
`default_nettype none
module tb_{b.top};
    localparam integer N     = {n_vectors};
    localparam integer N1    = {serial_phase};          // stop-and-wait transactions, then pipelined
    localparam integer DEPTH = {depth};         // host credit = wrapper FIFO depth
    localparam integer VW    = {total};
    localparam real    HALF  = {period / 2!r};   // ns, half clock period ({b.clock_hz} Hz)
    localparam real    BIT   = {clks} * 2 * HALF;  // ns per UART bit
    reg [VW-1:0] vectors [0:N-1];

    reg clk = 1'b0, rst_n = 1'b0, cclk = 1'b0, avr_tx = 1'b1, avr_rx_busy = 1'b0;
    wire [{led_w - 1}:0] led;
    wire avr_rx;
{hiz_decl}    pullup (avr_rx);

    {b.top} dut ({", ".join(conns)});

    always #(HALF) clk = ~clk;

    reg [VW-1:0] vec, svec;
    reg [{nin * 8 - 1}:0] frame, sframe;
    reg [{nout * 8 - 1}:0] got;
    reg [{nid * 8 - 1}:0] ident;
    reg [7:0] got_ping;
{ident_hex}    integer i, idx, sent = 0, rcvd = 0, errors = 0, max_out = 0;

{uart_tasks}
    // A result frame: the tag byte (must be 1ttttttt for call number n), the payload, the two CRC bytes.
    task recv_frame(input integer n, output [{nout * 8 - 1}:0] f);
        reg [7:0] rb;
        begin
            recv_byte(rb);
            if (rb !== (8'h80 | (n % 128))) begin
                errors = errors + 1;
                if (errors <= 10) $display("MISMATCH #%0d: result tag %h, expected %h", n, rb, 8'h80 | (n % 128));
            end
            recv_rest(rb, f);
        end
    endtask

    reg [7:0] fb [0:{nin + 2}];
    reg [15:0] cx;
    integer tagx;
    function [15:0] frame_crc(input integer n, input [{nin * 8 - 1}:0] f);
        integer r;
        reg [15:0] c;
        begin
            c = crc16(16'h{protocol.CRC_INIT:04x}, 8'h80 | (n % 128));
            for (r = 0; r < {nin}; r = r + 1) c = crc16(c, f[r*8 +: 8]);
            frame_crc = c;
        end
    endfunction

    // A call frame damaged on the link: mode 1 flips a bit of byte `pos` (0 = header, 1.. = payload,
    // {nin + 1}, {nin + 2} = CRC), mode 2 inserts a byte after byte `pos`, mode 3 loses byte `pos`.
    task send_damaged(input integer n, input [{nin * 8 - 1}:0] f, input integer mode, input integer pos);
        integer m;
        reg [15:0] c;
        begin
            fb[0] = 8'h80 | (n % 128);
            c = crc16(16'h{protocol.CRC_INIT:04x}, fb[0]);
            for (m = 0; m < {nin}; m = m + 1) begin fb[m + 1] = f[m*8 +: 8]; c = crc16(c, fb[m + 1]); end
            fb[{nin + 1}] = c[15:8];
            fb[{nin + 2}] = c[7:0];
            for (m = 0; m < {nin + 3}; m = m + 1) begin
                if (!(mode == 3 && m == pos)) send_byte((mode == 1 && m == pos) ? (fb[m] ^ 8'h01) : fb[m]);
                if (mode == 2 && m == pos) send_byte(8'h5a);
            end
        end
    endtask

    // The board must stay silent for a while: a dropped frame has no result.
    reg silent = 1'b0;
    always @(negedge avr_rx) if (silent) begin
        errors = errors + 1; $display("MISMATCH: the board answered a damaged frame");
    end

{flow_monitor}
    initial begin
        $readmemh("{vector_filename}", vectors);
        #200 rst_n = 1'b1;
        {startup}
        if (avr_rx !== 1'b1) $display("FAIL: {tx.name} not idle-high after ready");
        check_identity(IDENT_0);
        // Phase 1: one transaction at a time.
        for (i = 0; i < N1; i = i + 1) begin
            vec = vectors[i];
            frame = {frame_expr("vec")};
{busy_phase1_on}            fork
                begin
                    send_call(i, frame);
{busy_phase1_off}                end
                recv_frame(i, got);
            join
            idx = i;
{checks(12)}
        end
        // Phase 2: frames back to back, never more than DEPTH outstanding (host credit).
        sent = N1;
        rcvd = N1;
        fork
            begin
                while (sent < N) begin
                    wait (sent - rcvd < DEPTH);
                    svec = vectors[sent];
                    sframe = {frame_expr("svec")};
                    send_call(sent, sframe);
                    sent = sent + 1;
                    if (sent - rcvd > max_out) max_out = sent - rcvd;
                end
            end
            begin
                while (rcvd < N) begin
                    recv_frame(rcvd, got);
                    vec = vectors[rcvd];
                    idx = rcvd;
{checks(20)}
                    rcvd = rcvd + 1;
                end
            end
{busy_phase2}        join
        fork                                           // PING: answered with one 'P'
            send_byte(8'h{protocol.CMD_PING:02x});
            begin
                recv_byte(got_ping);
                if (got_ping !== 8'h{protocol.CMD_PING:02x}) begin
                    errors = errors + 1; $display("MISMATCH: PING answered with %h", got_ping);
                end
            end
        join
        // Damaged call frames.  A flipped bit (in the header, a payload byte, the CRC byte) and an inserted
        // byte fail the CRC: dropped and counted.  A lost byte leaves a partial frame that the ~1 ms
        // timeout discards (not a CRC error).  None gets a result, and the board still answers the next
        // good call.  The inserted byte shifts the frame's own last CRC byte into a header position: the tag
        // is chosen so that byte has its top bit set (a partial frame, discarded like the lost-byte one).
        vec = vectors[0];
        frame = {frame_expr("vec")};
        tagx = 0;
        cx = frame_crc(tagx, frame);
        while (!cx[7]) begin tagx = tagx + 1; cx = frame_crc(tagx, frame); end
        silent = 1'b1;
        send_damaged(0, frame, 1, 1);                // a flipped payload bit
        #({idle_gap});
        send_damaged(0, frame, 1, {nin + 1});          // a flipped bit in the first CRC byte
        #({idle_gap});
        send_damaged(0, frame, 1, {nin + 2});          // ... and in the second
        #({idle_gap});
        send_damaged(0, frame, 1, 0);                // a flipped bit in the header (the tag)
        #({idle_gap});
        send_damaged(tagx, frame, 2, 0);             // an inserted byte
        #({idle_gap});
        send_damaged(0, frame, 3, 1);                // a lost payload byte
        #({idle_gap});
        silent = 1'b0;
        check_identity(IDENT_DAMAGED);               // 5 bad frames counted, status bit 2
        fork                                         // and the board still works
            send_call(0, frame);
            recv_frame(0, got);
        join
        idx = 0;
{checks(8)}
        send_byte(8'h00);                              // reserved header byte: ignored, but noted
        check_identity(IDENT_END);
{led_check}        if (errors == 0) $display("PASS: all %0d UART transactions matched the Python model (%0d pipelined, up to %0d in flight)", N, N - N1, max_out);
        else $display("FAIL: %0d mismatches", errors);
        $finish;
    end

    initial begin
        // budget: the calls (their frames and the design's proven latency), the 6 damaged frames and the idle gaps after
        // them, plus slack
        #({timeout_ns + 6 * idle_gap} + (N + 7) * {(nin + nout + 4) * 10 * clks * 4 + call_cycles} * 2 * HALF);
        $display("FAIL: timeout after %0d sent, %0d received", sent, rcvd);
        $finish;
    end
endmodule
`default_nettype wire
"""


def emit_stream_board_testbench(graph: Graph, board: Board, n_in: int, n_out: int, in_file: str, out_file: str,
                                fifo_depth: int | None = None, design_verilog: str | None = None) -> str:
    """Board-level testbench of a stream design: sends the input transfers as UART frames in chunks
    of FIFO_DEPTH, each followed by a PING (the host's credit: the 'P' answer means the chunk was
    consumed and every output before it sent), checks every output frame (running tag, end flag,
    fields) against the Python generator, and stalls the bridge for a while so the output FIFO
    fills up and output back-pressure reaches the design."""
    lay = layout(graph, board, fifo_depth, design_verilog)
    mem = lay.get("memory")
    b = sdram.with_memory(board) if mem else board
    nid = len(protocol.id_record(lay))
    ident_hex = _ident_constants(lay, {"0": (0, 0), **({"OK": (8, 0)} if mem else {})})
    depth = lay["fifo_depth"]
    in_types = [n.attrs["type"] for n in graph.inputs]
    out_types = [t for _, _, t in graph.outputs]
    iw = 1 + sum(t.width for t in in_types)
    ow = 1 + sum(t.width for t in out_types)
    nin, nout = lay["in_bytes"], lay["out_bytes"]
    clks = b.clks_per_bit
    period = 1e9 / b.clock_hz
    nchunks = max(1, ceil_div(n_in, depth))

    isl, osl = field_slices([t.width for t in in_types], iw - 2), field_slices([t.width for t in out_types], ow - 2)
    pad_in = nin * 8 - iw

    def frame_expr(v):
        parts = [f"{v}[{iw - 1}]"] + [f"{v}[{h}:{lo}]" for h, lo in reversed(isl)]
        return "{" + (f"{pad_in}'d0, " if pad_in else "") + ", ".join(parts) + "}"

    checks = []
    for p, (h, lo) in zip(lay["outputs"], osl):
        g = f"got[{p['offset'] + p['width'] - 1}:{p['offset']}]"
        checks.append(f"if (!got[{lay['out_end']}] && {g} !== want[{h}:{lo}]) begin errors = errors + 1; "
                      f"if (errors <= 10) $display(\"MISMATCH output #%0d {p['name']}: got %0d expected %0d\", rcvd, "
                      f"{g}, want[{h}:{lo}]); end")
    check_text = "\n".join(" " * 24 + c for c in checks)

    rdy, busy, led = b.port("ready"), b.port("uart_busy"), b.port("led")
    led_w = led.width if led else 1
    conns = harness_connections(b)
    hiz_decl = "".join(f"    wire [{p.width - 1}:0] hiz_{p.name};\n" for p in b.ports_with("hiz"))
    startup = (f"#100 cclk = 1'b1;\n        #({int((b.ready_cycles + 200) * period) + 1000});"
               "                       // wait for the ready detector") if rdy else "#(1000);"
    toggle_ack = busy is not None and b.busy_mode == "toggle_ack"
    stall_sig = "avr_stall" if toggle_ack else "avr_rx_busy"
    flow = _flow_monitor(b, period)
    uart_tasks = _uart_tasks(nid, nin, nout)
    stall = f"""\
            begin                                      // stall the bridge: outputs pile up, the FIFO fills
                wait (sent >= 2 || sent >= NI);
                {stall_sig} = 1'b1;
                wait (sent >= (NI < DEPTH ? NI : DEPTH));
                #(BIT * 10 * {nin + 1} * 8);
                {stall_sig} = 1'b0;
            end
""" if busy else ""
    timeout_ns = int(5_000_000 * period / 20 + 0.5)
    mem_decl = mem_chip = mem_model = load_text = img_read = nimg_decl = img_decl = ""
    ident_end = "IDENT_0"
    n_image = 0
    if mem:      # the chip, and the load of the weight image over the link before the stream
        mem_decl, mem_chip = sdram.testbench_chip(board)
        mem_model = "\n" + sdram.MODEL.read_text()
        n_image = ceil_div(lay["memory"]["bytes"], 16) * 16
        ident_end = "IDENT_OK"
        nimg_decl = f"    localparam integer NIMG = {n_image};\n"
        img_decl = f"    reg [7:0] img [0:NIMG - 1];\n    reg [{nin * 8 - 1}:0] lframe;\n    integer ld;\n"
        img_read = f'\n        $readmemh("{graph.name}_image.hex", img);'
        load_text = f"""\
        // Load the weight image: one LOAD frame per byte (chunks of DEPTH frames, each ended by a PING), a COMMIT frame,
        // then IDENTIFY, which is answered once the memory has read the image back and checked its CRC (status bit 3).
        for (ld = 0; ld < NIMG; ld = ld + 1) begin
            lframe = {nin * 8}'d0;
            lframe[7:0] = img[ld];
            lframe[{lay['memory']['load_bit']}] = 1'b1;
            send_call(ld % 128, lframe);
            if (ld % DEPTH == DEPTH - 1 || ld == NIMG - 1) begin
                fork                                   // (the answer may start before the PING byte's stop bit ends)
                    send_byte(8'h{protocol.CMD_PING:02x});
                    recv_byte(rb);
                join
                if (rb !== 8'h{protocol.CMD_PING:02x}) begin errors = errors + 1; $display("FAIL: no PING answer while loading"); end
            end
        end
        lframe = {nin * 8}'d0;
        lframe[{lay['memory']['load_bit']}] = 1'b1;
        lframe[{lay['memory']['commit_bit']}] = 1'b1;
        send_call(0, lframe);
        check_identity(IDENT_OK);
"""

    return f"""\
// Board-level testbench of the stream design `{graph.name}`: talks to {b.top} over UART like the
// {b.title}'s USB-UART bridge (link protocol {protocol.PROTOCOL}, stream frames), generated by siliconize.
`timescale 1ns/1ps
`default_nettype none
module tb_{b.top};
    localparam integer NI = {n_in}, NO = {n_out}, NCHUNKS = {nchunks};
    localparam integer DEPTH = {depth};
{nimg_decl}    localparam real    HALF  = {period / 2!r};
    localparam real    BIT   = {clks} * 2 * HALF;
    reg [{iw - 1}:0] ivec [0:NI-1];
    reg [{ow - 1}:0] ovec [0:NO-1];
{img_decl}
    reg clk = 1'b0, rst_n = 1'b0, cclk = 1'b0, avr_tx = 1'b1, avr_rx_busy = 1'b0;
    wire [{led_w - 1}:0] led;
    wire avr_rx;
{hiz_decl}{mem_decl}    pullup (avr_rx);

    {b.top} dut ({", ".join(conns)});
{mem_chip}
    always #(HALF) clk = ~clk;

    reg [{iw - 1}:0] svec;
    reg [{ow - 1}:0] want;
    reg [{nin * 8 - 1}:0] sframe;
    reg [{nout * 8 - 1}:0] got;
    reg [{nid * 8 - 1}:0] ident;
    reg [7:0] rb;
{ident_hex}    integer k, rs, rr, sent = 0, rcvd = 0, pongs = 0, chunk = 0, errors = 0, oseq = 0;

{uart_tasks}
{flow}
    initial begin
        $readmemh("{in_file}", ivec);
        $readmemh("{out_file}", ovec);{img_read}
        #200 rst_n = 1'b1;
        {startup}
        check_identity(IDENT_0);
{load_text}        fork
            begin                                      // sender: chunks of DEPTH frames, each with a PING
                while (sent < NI) begin
                    k = 0;
                    while (k < DEPTH && sent < NI) begin
                        svec = ivec[sent];
                        sframe = {frame_expr("svec")};
                        send_call(sent, sframe);
                        sent = sent + 1;
                        k = k + 1;
                    end
                    send_byte(8'h{protocol.CMD_PING:02x});
                    chunk = chunk + 1;
                    wait (pongs == chunk);             // credit: the chunk is consumed
                end
            end
            begin                                      // receiver: output frames and PING answers
                while (rcvd < NO || pongs < NCHUNKS) begin
                    recv_byte(rb);
                    if (rb == 8'h{protocol.CMD_PING:02x}) begin
                        pongs = pongs + 1;
                    end else begin
                        if (rb !== (8'h80 | oseq)) begin       // tags count from 0 in every stream
                            errors = errors + 1;
                            if (errors <= 10) $display("MISMATCH: output frame tag %h, expected %h", rb, 8'h80 | oseq);
                        end
                        recv_rest(rb, got);
                        if (rcvd >= NO) begin
                            errors = errors + 1;
                            $display("FAIL: more output frames than expected");
                        end else begin
                            want = ovec[rcvd];
                            if (got[{lay['out_end']}] !== want[{ow - 1}]) begin
                                errors = errors + 1;
                                if (errors <= 10) $display("MISMATCH output #%0d: end flag %0d, expected %0d", rcvd, got[{lay['out_end']}], want[{ow - 1}]);
                            end
{check_text}
                        end
                        oseq = got[{lay['out_end']}] ? 0 : (oseq + 1) % 128;
                        rcvd = rcvd + 1;
                    end
                end
            end
{stall}        join
        check_identity({ident_end});
        if (errors == 0) $display("PASS: all %0d output frames of %0d streamed input frames matched the Python generator (%0d chunks of up to %0d)", NO, NI, NCHUNKS, DEPTH);
        else $display("FAIL: %0d mismatches", errors);
        $finish;
    end

    initial begin
        #({timeout_ns} + (NI + NO {'+ NIMG ' if mem else ''}+ 16) * {(max(nin, nout) + 3) * 10 * clks * 4} * 2 * HALF);
        $display("FAIL: timeout after %0d sent, %0d received, %0d PING answers", sent, rcvd, pongs);
        $finish;
    end
endmodule
`default_nettype wire
""" + mem_model


def write_files(out, graph: Graph, board: Board, design_file: str, inputs, outputs, leds: bool = False,
                fifo_depth: int | None = None, toolchains=None, tb_streams=None) -> dict:
    """Writes the wrapper, constraints and build scripts for the board's toolchains (default:
    all of them), the board testbench and the host layout.  Returns {kind: file name}; "flows"
    maps each toolchain to its files, "design_hash" is the identity baked into the wrapper.

    For a stream design `inputs` / `outputs` are whole streams and their expected outputs (written
    for the host as <name>_streams.json); the board testbench uses `tb_streams` (streams, outputs)
    if given (UART simulation is slow), else the same streams."""
    from ..testbench import vector_file
    from ..vendors import flows

    files = {
        "wrapper": f"{graph.name}_{board.name}.v",
        "tb": f"tb_{graph.name}_{board.name}.v",
        "vectors": f"{graph.name}_board_vectors.hex",
        "layout": f"{graph.name}_board.json",
    }
    design_verilog = (out / design_file).read_text()
    (out / files["wrapper"]).write_text(emit_wrapper(graph, board, leds, fifo_depth, design_verilog))
    lay = layout(graph, board, fifo_depth, design_verilog)
    if lay.get("memory"):       # the weight image: raw for the host, one hex byte per line for the testbench
        image = Path(graph.weight_memory["image"]).read_bytes()
        files["image"] = lay["memory"]["image"]
        (out / files["image"]).write_bytes(image)
        (out / f"{graph.name}_image.hex").write_text("".join(f"{byte:02x}\n" for byte in image))
    if getattr(graph, "is_stream", False):   # inputs / outputs: whole streams (siliconize.stream)
        from ..stream import stream_vectors

        sin, sout = tb_streams if tb_streams is not None else (inputs, outputs)
        if lay.get("memory"):    # the host's golden streams: the elements alone, and what the weights make of them
            inputs, outputs = sin, sout
        fi, fo, ni, no = stream_vectors(graph, sin, sout)
        files["vectors"] = f"{graph.name}_board_in.hex"
        files["expected"] = f"{graph.name}_board_out.hex"
        (out / files["vectors"]).write_text(fi)
        (out / files["expected"]).write_text(fo)
        (out / files["tb"]).write_text(emit_stream_board_testbench(graph, board, ni, no, files["vectors"],
                                                                   files["expected"], fifo_depth, design_verilog))
        files["streams"] = f"{graph.name}_streams.json"
        (out / files["streams"]).write_text(json.dumps({"streams": inputs, "outputs": outputs}) + "\n")
        lay["golden_streams"] = files["streams"]
    else:
        bin_, bout = board_vectors(graph, inputs, outputs)
        (out / files["vectors"]).write_text(vector_file(graph, bin_, bout))
        (out / files["tb"]).write_text(emit_board_testbench(graph, board, len(bin_), files["vectors"], leds,
                                                            fifo_depth, design_verilog))
        lay["golden_vectors"] = f"{graph.name}_vectors.hex"
    if lay.get("tables"):       # the words the design holds at power-up (the network its module describes), for `host --tables`
        tp = memory.table_port(graph)
        files["tables"] = lay["tables"]["words"] = f"{graph.name}_tables.json"
        (out / files["tables"]).write_text(json.dumps({t["name"]: t["init"] for t in tp["tables"]}) + "\n")
    (out / files["layout"]).write_text(json.dumps(lay, indent=2) + "\n")
    files["design_hash"] = lay["design_hash"]
    files["flows"] = flows.write_flows(out, sdram.with_memory(board) if lay.get("memory") else board,
                                       [design_file, files["wrapper"]], toolchains)
    if "ise" in files["flows"]:                     # names the Mojo-era callers use
        files["ucf"], files["script"] = files["flows"]["ise"]
    return files
