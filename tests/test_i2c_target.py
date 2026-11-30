# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""I2C against a behavioural target (siliconize/hdl/i2c_target_model.v, a 24C02-style register file) in RTL simulation.

The masters of examples/i2c_pins.py run against the model on open-drain lines, in Icarus Verilog and Verilator:
address ACK / NACK, write then read back, the register pointer and a repeated START, multi-byte reads (the master
ACKs every byte but the last, which it NACKs), a write-protected part, a busy part, clock stretching, and the scan of
examples/i2c_probe.py finding the devices at their addresses.  The register master's transactions are also recorded
cycle by cycle and replayed through the Python cycle model, the RTL and the XST netlist (Python = RTL = netlist).
"""

import random

import pytest

from siliconize import cycle
from siliconize.frontend import compile_file

from . import i2c_bench as bench
from .helpers import EXAMPLES, check_rtl, ise_unavailable, needs_sim, sim_cache  # noqa: F401  (autouse fixture)
from .test_cycle import write_files

I2C = EXAMPLES / "i2c_pins.py"
PROBE = EXAMPLES / "i2c_probe.py"
DEV = 0x50
STRETCH = 12345                       # ns: about 2.5 bit-quarters of a 100 kHz bus, not a multiple of the clock period
SIMS = pytest.mark.parametrize("simulator", bench.SIMULATORS)


def _compile(src, top):
    g, c = compile_file(src, top)
    return g, getattr(c.module, top)


# a transaction: (rw, addr, ptr, data, count, reject, wp)
def write(addr, ptr, data, reject=0, wp=0):
    return (0, addr, ptr, data, 0, reject, wp)


def read(addr, ptr, count):
    return (1, addr, ptr, 0, count, 0, 0)


def reference(txs, devices):
    """What the master must get (the 24C02 semantics, written again in Python): [(nack, bytes read)] per
    transaction and the final registers of each device."""
    mems = {a: [bench.initial_memory(i) for i in range(256)] for a, _ in devices}
    out = []
    for rw, addr, ptr, data, count, reject, wp in txs:
        mem = mems.get(addr)
        if mem is None or reject:
            out.append((1, []))                                  # the address byte is not acknowledged
        elif rw == 0:
            if wp:
                out.append((4, []))                              # the data byte is not acknowledged
            else:
                mem[ptr] = data
                out.append((0, []))
        else:
            out.append((0, [mem[(ptr + i) % 256] for i in range(max(count, 1))]))
    return out, mems


def regs_testbench(txs, devices, record=False):
    """A testbench: the i2c_regs master and the target models on one bus; runs the transactions and prints
    `DONE nack`, `RD byte`, `MEM device index value`, `COUNT device start stop ack nack wr rd`, `CYCLES n`.  With
    `record` it writes the master's input rows (with the targets' pull-downs) to rec.txt, one line per clock cycle."""
    calls = "\n".join(f"        xfer({rw}, 7'h{a:02x}, 8'h{p:02x}, 8'h{d:02x}, {c}, {rj}, {w});" for rw, a, p, d, c, rj, w in txs)
    mems = "\n".join(f"        for (i = 0; i < 256; i = i + 1) $display(\"MEM {k} %0d %0d\", i, t{k}.mem[i]);"
                     for k in range(len(devices)))
    counts = "\n".join(f"        $display(\"COUNT {k} %0d %0d %0d %0d %0d %0d\", t{k}.n_start, t{k}.n_stop, t{k}.n_ack, "
                       f"t{k}.n_nack, t{k}.n_wr, t{k}.n_rd);" for k in range(len(devices)))
    t_scl = " & ".join(f"~t{k}_scl_low" for k in range(len(devices)))
    t_sda = " & ".join(f"~t{k}_sda_low" for k in range(len(devices)))
    rec = f"""
    integer f;
    initial f = $fopen("rec.txt", "w");
    always @(negedge clk) begin
        #4;
        if (!rst) $fwrite(f, "%0d %0d %0d %0d %0d %0d %0d %0d\\n", start, rw, addr, ptr, data, count, {t_scl}, {t_sda});
    end""" if record else ""
    return f"""`timescale 1ns/1ps
module tb_i2c_regs_bus;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    reg start = 0, rw = 0; reg [6:0] addr = 0; reg [7:0] ptr = 0, data = 0; reg [3:0] count = 0;
    wire m_scl_low, m_sda_low, busy, rvalid; wire [2:0] nack; wire [7:0] rdata;
{bench.bus(devices)}
    i2c_regs m (.clk(clk), .rst(rst), .start(start), .rw(rw), .addr(addr), .ptr(ptr), .data(data), .count(count),
                .scl_i(scl), .scl_low(m_scl_low), .sda_i(sda), .sda_low(m_sda_low), .busy(busy), .nack(nack),
                .rdata(rdata), .rvalid(rvalid));
    integer i, cycles = 0;
    always @(posedge clk) if (!rst) cycles = cycles + 1;
    always @(posedge clk) if (rvalid) $display("RD %0d", rdata);
    task xfer(input r, input [6:0] a, input [7:0] p, input [7:0] d, input [3:0] c, input rj, input w);
        begin
            reject = rj; wp = w;
            @(negedge clk); rw = r; addr = a; ptr = p; data = d; count = c; start = 1;
            @(negedge clk); start = 0;
            repeat (8) @(negedge clk);
            while (busy) @(negedge clk);
            $display("DONE %0d", nack);
            repeat (300) @(negedge clk);
        end
    endtask{rec}
    initial begin
        repeat (30) @(negedge clk);
        rst = 0;
        repeat (50) @(negedge clk);
{calls}
        $display("CYCLES %0d", cycles);
{counts}
{mems}
        $display("PASS: done");
        $finish;
    end
endmodule
"""


def run_regs(d, txs, devices, simulator, record=False):
    d.mkdir(parents=True, exist_ok=True)
    g, _ = _compile(I2C, "i2c_regs")
    result = bench.run(d, cycle.emit_cycle(g, g.top), regs_testbench(txs, devices, record), "i2c_regs_bus", simulator)
    assert result.ok, result.output[-2000:]
    return result.output


def check_transactions(out, txs, devices):
    """The testbench's log against the Python reference; returns the counters of each device."""
    want, mems = reference(txs, devices)
    assert [x[0] for x in bench.lines(out, "DONE")] == [n for n, _ in want]
    assert [x[0] for x in bench.lines(out, "RD")] == [b for _, bs in want for b in bs]
    for k, (a, _) in enumerate(devices):
        assert [v for dev, _, v in bench.lines(out, "MEM") if dev == k] == mems[a], f"registers of device {a:#x}"
    return {x[0]: dict(zip(("start", "stop", "ack", "nack", "wr", "rd"), x[1:])) for x in bench.lines(out, "COUNT")}


TRANSACTIONS = [
    write(DEV, 0x10, 0xA5),                        # write a register
    read(DEV, 0x10, 1),                            # ... and read it back (pointer write, repeated START, one byte, NACK)
    read(DEV, 0x20, 4),                            # multi-byte read: ACK, ACK, ACK, NACK (the pointer auto-increments)
    write(DEV + 1, 0x10, 0x5A),                    # an address nobody has: NACK, STOP
    read(DEV + 1, 0x10, 2),
    write(DEV, 0xFF, 0x3C),
    read(DEV, 0xFE, 3),                            # the pointer wraps from 0xFF to 0x00
    write(DEV, 0x11, 0x99, wp=1),                  # write protected: the data byte is NACKed, nothing is written
    read(DEV, 0x11, 1),
    write(DEV, 0x12, 0x77, reject=1),              # busy part (24C02 in its write cycle): even the address is NACKed
    read(DEV, 0x00, 0),                            # count 0 still reads (and NACKs) one byte
    read(0x00, 0x00, 1),                           # the general-call address: nobody answers
]


@needs_sim
@SIMS
def test_ack_nack_write_read_back_repeated_start_multibyte(tmp_path, simulator):
    c = check_transactions(run_regs(tmp_path, TRANSACTIONS, [(DEV, 0)], simulator), TRANSACTIONS, [(DEV, 0)])[0]
    mine = [t for t in TRANSACTIONS if t[1] == DEV and not t[5]]
    reads = [t for t in mine if t[0] == 1]
    assert c["stop"] == len(TRANSACTIONS)                          # every transaction ended with a STOP the target saw
    assert c["start"] == len(TRANSACTIONS) + len(reads)            # ... and each read had one repeated START
    assert c["rd"] == sum(max(t[4], 1) for t in reads)             # the NACK of the last byte ended each read
    assert c["wr"] == 2                                            # the two unprotected writes
    assert c["nack"] == 5                                          # 3 unanswered addresses, 1 busy, 1 protected byte


@needs_sim
@SIMS
def test_two_devices_and_random_traffic(tmp_path, simulator):
    rng = random.Random(7)
    devices = [(0x50, 0), (0x68, 0)]
    txs = []
    for _ in range(14):
        a = rng.choice([0x50, 0x68, 0x51])
        txs.append(write(a, rng.randrange(256), rng.randrange(256)) if rng.random() < 0.5
                   else read(a, rng.randrange(256), rng.randrange(1, 9)))
    check_transactions(run_regs(tmp_path, txs, devices, simulator), txs, devices)


@needs_sim
@SIMS
def test_clock_stretching(tmp_path, simulator):
    """A target that holds SCL low for 12 us after every falling edge: same results, a longer run, and every STOP
    is still seen (the master waits for SCL to rise before it)."""
    txs = TRANSACTIONS[:9]
    plain = run_regs(tmp_path / "plain", txs, [(DEV, 0)], simulator)
    slow = run_regs(tmp_path / "slow", txs, [(DEV, STRETCH)], simulator)
    check_transactions(plain, txs, [(DEV, 0)])
    c = check_transactions(slow, txs, [(DEV, STRETCH)])[0]
    assert c["stop"] == len(txs)
    cycles = lambda o: bench.lines(o, "CYCLES")[0][0]
    assert cycles(slow) > cycles(plain) * 1.3, (cycles(slow), cycles(plain))


@needs_sim
@SIMS
def test_write_master_with_clock_stretching(tmp_path, simulator):
    """The write-only i2c_master against the model, without and with stretching: ACK, NACK of the address, and a
    STOP that the target sees (regression: the master drove STOP without waiting for SCL to be high)."""
    g, _ = _compile(I2C, "i2c_master")
    for stretch in (0, STRETCH):
        d = tmp_path / f"s{stretch}"
        d.mkdir()
        tb = f"""`timescale 1ns/1ps
module tb_i2c_write_bus;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    reg start = 0; reg [6:0] addr = 0; reg [7:0] data = 0;
    wire m_scl_low, m_sda_low, busy; wire [1:0] nack;
{bench.bus([(DEV, stretch)])}
    i2c_master m (.clk(clk), .rst(rst), .start(start), .addr(addr), .data(data), .scl_i(scl), .scl_low(m_scl_low),
                  .sda_i(sda), .sda_low(m_sda_low), .busy(busy), .nack(nack));
    task xfer(input [6:0] a, input [7:0] dd);
        begin
            @(negedge clk); addr = a; data = dd; start = 1;
            @(negedge clk); start = 0;
            repeat (8) @(negedge clk);
            while (busy) @(negedge clk);
            $display("DONE %0d", nack);
            repeat (300) @(negedge clk);
        end
    endtask
    initial begin
        repeat (30) @(negedge clk);
        rst = 0;
        repeat (50) @(negedge clk);
        xfer(7'h{DEV:02x}, 8'h21);
        xfer(7'h{DEV + 1:02x}, 8'h22);
        xfer(7'h{DEV:02x}, 8'h23);
        $display("COUNT %0d %0d %0d %0d", t0.n_start, t0.n_stop, t0.n_ack, t0.n_nack);
        $display("PASS: done");
        $finish;
    end
endmodule
"""
        r = bench.run(d, cycle.emit_cycle(g, g.top), tb, "i2c_write_bus", simulator)
        assert r.ok, r.output[-1500:]
        assert [x[0] for x in bench.lines(r.output, "DONE")] == [0, 3, 0]
        assert bench.lines(r.output, "COUNT") == [[3, 3, 2, 1]], (stretch, r.output[-600:])   # starts, stops, acks, nacks


# ---------------------------------------------------------------------------------------------
# The scan of examples/i2c_probe.py
# ---------------------------------------------------------------------------------------------
def probe_testbench(devices, addresses):
    from examples import uart_pins

    bit_ns = 10 * ((cycle.clock_hz() + uart_pins.BAUD // 2) // uart_pins.BAUD)     # clock cycles per bit x the 10 ns testbench clock
    scan = "\n".join(f"        probe(8'h{a:02x});" for a in addresses)
    return f"""`timescale 1ns/1ps
module tb_i2c_probe_bus;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    reg uart_rx = 1; wire uart_tx, m_scl_low, m_sda_low;
{bench.bus(devices)}
    i2c_probe dut (.clk(clk), .rst(rst), .uart_rx(uart_rx), .uart_tx(uart_tx), .scl_i(scl), .scl_low(m_scl_low),
                   .sda_i(sda), .sda_low(m_sda_low));
    integer b;
    reg [7:0] got;
    task probe(input [7:0] a);
        begin
            uart_rx = 0; #{bit_ns};
            for (b = 0; b < 8; b = b + 1) begin uart_rx = a[b]; #{bit_ns}; end
            uart_rx = 1; #{bit_ns};
            @(negedge uart_tx); #{bit_ns * 3 // 2};
            for (b = 0; b < 8; b = b + 1) begin got[b] = uart_tx; #{bit_ns}; end
            $display("SCAN %0d %0d", a, got);
            #{bit_ns * 4};
        end
    endtask
    initial begin
        repeat (30) @(negedge clk);
        rst = 0;
        #{bit_ns * 10};
{scan}
        $display("PASS: scanned");
        $finish;
    end
endmodule
"""


@needs_sim
@pytest.mark.parametrize("simulator, addresses",
                         [(s, [0x00, 0x08, 0x4F, 0x50, 0x51, 0x68, 0x77, 0x7F]) for s in bench.SIMULATORS]
                         + [("verilator", list(range(128)))] * ("verilator" in bench.SIMULATORS),
                         ids=lambda x: x if isinstance(x, str) else f"{len(x)}addr")
def test_probe_scan_finds_the_devices(tmp_path, simulator, addresses):
    """The bus scanner (UART in, I2C on the pins, UART out) on a bus with devices at 0x50 and 0x68 (the second one
    stretching the clock): 0 = acknowledged address and data, 3 = nobody answers."""
    g, _ = _compile(PROBE, "i2c_probe")
    r = bench.run(tmp_path, cycle.emit_cycle(g, g.top), probe_testbench([(0x50, 0), (0x68, STRETCH)], addresses),
                  "i2c_probe_bus", simulator)
    assert r.ok, r.output[-1500:]
    found = dict(bench.lines(r.output, "SCAN"))
    assert sorted(found) == sorted(addresses)
    assert {a for a, ans in found.items() if ans == 0} == {0x50, 0x68} & set(addresses)
    assert {ans for a, ans in found.items() if a not in (0x50, 0x68)} == {3}


# ---------------------------------------------------------------------------------------------
# Python cycle model = RTL = XST netlist, on the traffic recorded from the bus
# ---------------------------------------------------------------------------------------------
def recorded_rows(d, txs, devices):
    run_regs(d, txs, devices, "verilator", record=True)
    return [tuple(int(x) for x in ln.split()) for ln in (d / "rec.txt").read_text().splitlines()]


@needs_sim
def test_python_model_equals_rtl_on_recorded_bus(tmp_path):
    """The master RTL talked to the Verilog target; the target's pull-downs of every cycle are the input rows of the
    Python model of the master, and the RTL replayed against the rows must match the model in every cycle."""
    txs = [write(DEV, 0x10, 0xA5), read(DEV, 0x10, 2), write(DEV + 1, 0x10, 1), read(DEV, 0x20, 3)]
    rows = recorded_rows(tmp_path, txs, [(DEV, STRETCH)])
    g, fn = _compile(I2C, "i2c_regs")
    outs = cycle.run_cycles(fn, rows)
    assert [o[-2] for o in outs if o[-1]] == [0xA5, bench.initial_memory(0x11)] + [bench.initial_memory(i) for i in (0x20, 0x21, 0x22)]
    d = tmp_path / "replay"
    d.mkdir()
    write_files(d, g, rows, outs)
    check_rtl(d, g.top)


@pytest.mark.skipif(ise_unavailable() is not None, reason=str(ise_unavailable()))
def test_ise_netlist_matches_python_on_recorded_bus(ise_dir):
    """XST's netlist of the register master (UNISIM simulation) against the Python model, on the bus traffic of a
    write, a repeated-START read of two bytes and an unanswered address, with a stretching target."""
    from siliconize.vendors import ise

    txs = [write(DEV, 0x10, 0xA5), read(DEV, 0x10, 2), write(DEV + 1, 0x10, 1)]
    rows = recorded_rows(ise_dir, txs, [(DEV, STRETCH)])
    g, fn = _compile(I2C, "i2c_regs")
    write_files(ise_dir, g, rows, cycle.run_cycles(fn, rows))
    (ise_dir / f"{g.top}.v").write_text((ise_dir / "d.v").read_text())
    (ise_dir / f"tb_{g.top}.v").write_text((ise_dir / "tb.v").read_text())
    result = ise.netlist_check(ise_dir, f"{g.top}.v", g.top, f"tb_{g.top}.v")
    assert result.ok, result.summary
