# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A simulated board on the end of a pipe: the real board wrapper and design in Verilator.

:class:`SimulatedBoard` behaves like the pyserial port of a real board (``write``, ``read``,
``in_waiting``, ``reset_input_buffer``, ``close``), so :class:`siliconize.host.Board` and the
``fpga`` device target run unchanged against it (``--port sim``).  Any registered board works
(default: the Mojo V3).  A C++ harness plays the board's USB-UART bridge (the Mojo's AVR): it
serialises host bytes onto the FPGA's UART input at the board's bit time, decodes its UART
output, and optionally (``busy=True``, boards with a ``uart_busy`` line) raises the busy line
at random.  It aborts if the FPGA starts a byte while busy is high, so flow-control bugs cannot
go unnoticed.
"""

from __future__ import annotations

import subprocess
import threading
import time

from ..ir import Graph
from ..sim import build_verilator
from ..verilog import emit_verilog
from . import bridge, get, sdram
from .spec import Board


def shell(b: Board, memory: bool = False) -> str:
    """Test shell around the board top: `ready` tied high, the UART output through a pull-up; with `memory`
    the behavioural SDRAM chip on the memory pins."""
    mem_decl, mem_chip = sdram.testbench_chip(b) if memory else ("", "")
    if memory:
        b = sdram.with_memory(b)
    led = b.port("led")
    hiz = "".join(f"    wire [{p.width - 1}:0] hiz_{p.name};\n" for p in b.ports_with("hiz"))
    if led is None:
        led_decl, led_assign = "", "    assign led = 8'd0;\n"
    else:
        led_decl = f"    wire [{led.width - 1}:0] led_w;\n"
        led_assign = (f"    assign led = led_w[7:0];\n" if led.width >= 8
                      else f"    assign led = {{{8 - led.width}'d0, led_w}};\n")
    conns = [c.replace(".{0}(led)".format(led.name), f".{led.name}(led_w)") if led else c
             for c in bridge.harness_connections(b, ready="1'b1")]
    return f"""\
// Test shell around {b.top}: ready tied high, the UART output resolved through a pull-up.
`default_nettype none
/* verilator lint_off UNUSEDSIGNAL */
module siliconize_board_shell (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       avr_tx,
    input  wire       avr_rx_busy,
    output wire       avr_rx_line,
    output wire [7:0] led
);
    wire avr_rx;
{hiz}{led_decl}{mem_decl}    pullup (avr_rx);
    {b.top} u_top ({", ".join(conns)});
{mem_chip}
    assign avr_rx_line = avr_rx;
{led_assign}endmodule
/* verilator lint_on UNUSEDSIGNAL */
`default_nettype wire
"""


HARNESS = r"""
// siliconize simulated board: plays the USB-UART bridge between a byte pipe (stdin/stdout) and the board top.
#include "Vsiliconize_board_shell.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <sys/select.h>
#include <unistd.h>

static const int CPB = %(cpb)d;            // clocks per UART bit
static const int TOGGLE_ACK = %(toggle_ack)d;  // 1: the bridge acknowledges each byte by toggling busy
static const int ACK_DIV = %(ack_div)d;    // ... a bit time / ACK_DIV after the middle of its stop bit (bridge.py)
static const uint64_t IDLE = 20000;       // quiet cycles before waiting for the host

int main(int argc, char** argv) {
    bool busy_mode = argc > 1 && std::strcmp(argv[1], "--busy") == 0;
    VerilatedContext* ctx = new VerilatedContext;
    Vsiliconize_board_shell* top = new Vsiliconize_board_shell{ctx};
    fcntl(0, F_SETFL, fcntl(0, F_GETFL) | O_NONBLOCK);

    std::deque<uint8_t> inq;
    int tx_bit = -1, tx_cnt = 0;      // host -> FPGA serialiser
    uint16_t tx_word = 0;
    int rx_bit = -1, rx_cnt = 0;      // FPGA -> host deserialiser
    uint8_t rx_byte = 0;
    int prev_line = 1;
    bool busy = false;                 // level mode: bridge busy; toggle-ack mode: bridge stalled
    bool ack_line = false;             // toggle-ack mode: the acknowledge line
    int unacked = 0;                   // bytes received but not yet acknowledged
    uint64_t ack_at = 0;
    uint64_t busy_since = 0, busy_until = 0, rng = 0x9e3779b97f4a7c15ULL;
    uint64_t cycle = 0, last_activity = 0;
    bool eof = false;
    unsigned char buf[4096];

    top->clk = 0; top->rst_n = 0; top->avr_tx = 1; top->avr_rx_busy = 0;
    top->eval();

    for (;;) {
        bool lines_idle = tx_bit < 0 && rx_bit < 0 && inq.empty();
        if ((cycle & 255) == 0 || lines_idle) {
            bool wait = lines_idle && !busy && unacked == 0 && cycle - last_activity > IDLE;
            if (wait) {
                fflush(stdout);
                if (eof) break;
                fd_set fds; FD_ZERO(&fds); FD_SET(0, &fds);
                struct timeval tv = {0, 2000};
                if (select(1, &fds, nullptr, nullptr, &tv) == 0) last_activity = cycle - IDLE + 20000;
            }
            if (!eof && (wait || (cycle & 255) == 0)) {
                ssize_t n = read(0, buf, sizeof buf);
                if (n == 0) eof = true;
                for (ssize_t i = 0; i < n; ++i) inq.push_back(buf[i]);
                if (n > 0) last_activity = cycle;
            }
        }
        if (cycle == 10) top->rst_n = 1;

        // AVR receive-buffer model
        if (busy_mode) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            if (!busy && rng %% 15000 == 0) { busy = true; busy_since = cycle; busy_until = cycle + rng %% 40000; }
            else if (busy && cycle >= busy_until) busy = false;
        }
        if (TOGGLE_ACK) {   // acknowledge received bytes, unless stalled (buffer nearly full)
            if (unacked > 0 && !busy && cycle >= ack_at) { ack_line = !ack_line; --unacked; ack_at = cycle + CPB / ACK_DIV; }
            top->avr_rx_busy = ack_line;
        } else {
            top->avr_rx_busy = busy;
        }

        // host -> FPGA: start the next byte once the FPGA is out of reset and ready
        if (tx_bit < 0 && !inq.empty() && cycle > 2000) {
            tx_word = (uint16_t)(0x200 | (inq.front() << 1));
            inq.pop_front();
            tx_bit = 0; tx_cnt = CPB;
        }
        top->avr_tx = tx_bit < 0 ? 1 : (tx_word >> tx_bit) & 1;
        if (tx_bit >= 0 && --tx_cnt == 0) {
            tx_cnt = CPB;
            if (++tx_bit == 10) tx_bit = -1;
            last_activity = cycle;
        }

        top->clk = 0; top->eval();
        top->clk = 1; top->eval();
        ++cycle;

        // FPGA -> host
        int line = top->avr_rx_line;
        if (rx_bit < 0) {
            if (prev_line == 1 && line == 0) {
                if (TOGGLE_ACK && unacked > 0) {
                    fprintf(stderr, "simulated board: FPGA started a byte before the previous one was acknowledged\n");
                    return 3;
                }
                if (!TOGGLE_ACK && busy && cycle - busy_since > 4) {
                    fprintf(stderr, "simulated board: FPGA started a byte while avr_rx_busy was high\n");
                    return 3;
                }
                rx_bit = 0; rx_cnt = CPB + CPB / 2; rx_byte = 0;
            }
        } else if (--rx_cnt == 0) {
            if (rx_bit < 8) {
                rx_byte |= (uint8_t)(line << rx_bit);
                ++rx_bit; rx_cnt = CPB;
            } else {
                if (!line) { fprintf(stderr, "simulated board: bad stop bit\n"); return 4; }
                fputc(rx_byte, stdout);
                if (TOGGLE_ACK) { ++unacked; if (ack_at < cycle + CPB / ACK_DIV) ack_at = cycle + CPB / ACK_DIV; }
                rx_bit = -1;
                last_activity = cycle;
            }
        }
        prev_line = line;
    }
    top->final();
    delete top;
    delete ctx;
    return 0;
}
"""


class SimulatedBoard:
    """pyserial-like transport to a Verilator simulation of a complete board design."""

    def __init__(self, graph: Graph, verilog: str | None = None, fifo_depth: int | None = None,
                 leds: bool = False, busy: bool = False, timeout: float = 10.0, *, board: str | Board):
        b = get(board)
        if busy and b.port("uart_busy") is None:
            raise ValueError(f"board {b.name} has no uart_busy line to exercise")
        design = verilog if verilog is not None else emit_verilog(graph)
        sources = {
            "design.v": design,
            "wrapper.v": bridge.emit_wrapper(graph, b, leds=leds, fifo_depth=fifo_depth, design_verilog=design),
            "shell.v": shell(b, bool(getattr(graph, "weight_memory", None))),
            **({"sdram_model.v": sdram.MODEL.read_text()} if getattr(graph, "weight_memory", None) else {}),
        }
        exe = build_verilator(f"{b.name}_{graph.name}", "siliconize_board_shell", sources,
                              HARNESS % {"cpb": b.clks_per_bit,
                                         "toggle_ack": int(b.busy_mode == "toggle_ack"),
                                         "ack_div": bridge.ACK_LATENCY_DIV})
        self.timeout = timeout
        self.proc = subprocess.Popen([str(exe)] + (["--busy"] if busy else []), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._buf = bytearray()
        self._cv = threading.Condition()
        self._closed = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self):
        while True:
            data = self.proc.stdout.read1(4096) if hasattr(self.proc.stdout, "read1") else self.proc.stdout.read(1)
            with self._cv:
                if not data:
                    self._closed = True
                    self._cv.notify_all()
                    return
                self._buf += data
                self._cv.notify_all()

    # -- pyserial interface ------------------------------------------------
    def write(self, data: bytes) -> int:
        if self.proc.poll() is not None:
            raise OSError(f"simulated board exited: {self.error()}")
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        return len(data)

    def read(self, n: int) -> bytes:
        deadline = time.monotonic() + self.timeout
        with self._cv:
            while len(self._buf) < n and not self._closed:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cv.wait(left)
            if self._closed and len(self._buf) < n and self.proc.poll():
                raise OSError(f"simulated board exited: {self.error()}")
            data = bytes(self._buf[:n])
            del self._buf[:n]
            return data

    @property
    def in_waiting(self) -> int:
        with self._cv:
            return len(self._buf)

    def reset_input_buffer(self):
        with self._cv:
            self._buf.clear()

    def error(self) -> str:
        try:
            return self.proc.stderr.read().decode(errors="replace").strip() or f"exit code {self.proc.returncode}"
        except (OSError, ValueError):
            return f"exit code {self.proc.returncode}"

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self._reader.join(timeout=1)
        for f in (self.proc.stdout, self.proc.stderr):
            if f:
                f.close()


class FaultyLink:
    """A transport that damages the bytes passing through it, to test the link's integrity checks.

    Wraps a pyserial-like transport (a :class:`SimulatedBoard`, or any fake).  `to_board` and
    `from_board` are functions ``(index, byte) -> bytes`` giving what replaces each byte of that
    direction (``index`` counts bytes since :meth:`rearm`, which the tests call after opening the
    :class:`siliconize.host.Board`, whose IDENTIFY traffic is not meant to be damaged).  Use
    :func:`flip`, :func:`drop` and :func:`insert` for single faults.
    """

    def __init__(self, inner, to_board=None, from_board=None):
        self.inner = inner
        self.rearm(to_board, from_board)

    def rearm(self, to_board=None, from_board=None):
        self.to_board, self.from_board = to_board, from_board
        self.n_to = self.n_from = 0         # bytes seen in each direction
        self._rx = bytearray()              # damaged bytes from the board not yet read

    def write(self, data: bytes) -> int:
        out = bytearray()
        for b in data:
            out += self.to_board(self.n_to, b) if self.to_board else bytes([b])
            self.n_to += 1
        self.inner.write(bytes(out))
        return len(data)

    def _pull(self, n: int):
        for b in self.inner.read(n):
            self._rx += self.from_board(self.n_from, b) if self.from_board else bytes([b])
            self.n_from += 1

    def read(self, n: int) -> bytes:
        if len(self._rx) < n:
            self._pull(n - len(self._rx))
        data = bytes(self._rx[:n])
        del self._rx[:n]
        return data

    @property
    def in_waiting(self) -> int:
        if self.inner.in_waiting:
            self._pull(self.inner.in_waiting)
        return len(self._rx)

    def reset_input_buffer(self):
        self._rx.clear()
        self.inner.reset_input_buffer()

    def close(self):
        self.inner.close()


def flip(*at: int, mask: int = 0x01):
    """Fault: XOR `mask` into the bytes at these indices."""
    return lambda i, b: bytes([b ^ mask]) if i in at else bytes([b])


def drop(*at: int):
    """Fault: lose the bytes at these indices."""
    return lambda i, b: b"" if i in at else bytes([b])


def insert(*at: int, value: int = 0x5A):
    """Fault: insert a byte `value` in front of the bytes at these indices."""
    return lambda i, b: bytes([value, b]) if i in at else bytes([b])
