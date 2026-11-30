# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""External memory: the board catalog's SDRAM records, the SDR SDRAM controller against a behavioural chip (power-up,
refresh, open-page bursts, random reads and writes, timing checked by the model), and weight streaming: a model whose
weights are bigger than the (test) device's on-chip RAM runs with its weights in the SDRAM, bit-exact against Python.

Simulated only (Icarus): nothing here has been run on an SDRAM board.
"""

import dataclasses
import json
import importlib.util
import random
import re

import pytest

from siliconize import boards
from siliconize.boards import protocol, sdram
from siliconize.boards.spec import Board
from siliconize.tools import find_iverilog, find_verilator, lint, simulate

needs_icarus = pytest.mark.skipif(find_iverilog() is None, reason="iverilog not installed")
np = pytest.importorskip("numpy")

HDL = sdram.HDL
SDRAM_BOARDS = ["ulx3s_12f", "ulx3s_85f", "max1000"]
PERIOD_NS = 20.0

# A test chip: the ULX3S's timing with a small array (2 banks bits, 11 row bits, 8 column bits: 2M words) and a refresh
# interval short enough to see refreshes in a short run.  A test fixture: the controller's parameters still come
# from `sdram.parameters` of the board that carries it.
FAST = dict(row_bits=11, col_bits=8, refresh_ms=0.016, refresh_rows=8, t_init=2000.0)


def _test_board(name="ulx3s_85f", **over) -> Board:
    b = boards.get(name)
    m = dataclasses.replace(b.memory, **{**FAST, **over})
    return dataclasses.replace(b, memory=dataclasses.replace(m, pins={**m.pins, "a": m.pins["a"][:m.row_bits]}))


def _model_params(b: Board) -> str:
    p, m = sdram.parameters(b), b.memory
    t_wr = max(m.t_wr, m.t_wr_ck * 1e9 / b.clock_hz)
    return (f".PERIOD_NS({1e9 / b.clock_hz}), .MIN_INIT_REFS({m.init_refreshes}), .BA_BITS({p['BA_BITS']}), .ROW_BITS({p['ROW_BITS']}), .COL_BITS({p['COL_BITS']}), .T_RCD_NS({m.t_rcd}), "
            f".T_RP_NS({m.t_rp}), .T_RAS_NS({m.t_ras}), .T_RFC_NS({m.t_rfc}), .T_WR_NS({t_wr}), "
            f".REFRESH_NS({m.refresh_ms * 1e6 / m.refresh_rows})")


def _chip(b: Board, sig="") -> str:
    return (f"    sdram_model #({_model_params(b)}) chip(.clk(sdram_clk), .cke(sdram_cke), .cs_n(sdram_cs_n), "
            f".ras_n(sdram_ras_n), .cas_n(sdram_cas_n), .we_n(sdram_we_n), .ba(sdram_ba), .a(sdram_a), .dqm(sdram_dqm), "
            f".dq(sdram_dq));\n")


def _hex(path, values, width=4):
    path.write_text("\n".join(f"{v & (16 ** width - 1):0{width}x}" for v in values) + "\n")


def _run(tmp_path, top, tb, files, ok=True):
    (tmp_path / f"tb_{top}.v").write_text(tb)
    r = simulate(tmp_path, " ".join(str(f) for f in files), f"tb_{top}.v", top, simulator="iverilog")
    assert r.ok == ok, r.output[-3000:]
    return r


# ---------------------------------------------------------------------------------------------
# The catalog
# ---------------------------------------------------------------------------------------------
def test_catalog_memory_records():
    assert boards.get("mojo_v3").memory is None                      # no board gets special treatment: it has none
    for n in ("icebreaker", "basys3"):
        assert boards.get(n).memory is None
    for n in boards.names():
        m = boards.get(n).memory
        if m is None:
            continue
        assert m.sources and m.size_bytes > 0 and m.data_width in (16,)
        if m.controller:                                              # pins as the board's constraint files list them
            assert m.kind == "sdr_sdram" and len(m.pins["dq"]) == 16 and len(m.pins["dqm"]) == 2
            assert len(m.pins["a"]) == m.row_bits and len(m.pins["ba"]) == (m.banks - 1).bit_length()
            assert m.size_bytes == 2 * m.banks * (1 << m.row_bits) * (1 << m.col_bits)
            allpins = [p for v in m.pins.values() for p in v]
            assert len(allpins) == len(set(allpins))
            board_pins = {p for port in boards.get(n).ports for p in port.pins}
            assert not set(allpins) & board_pins
    assert boards.get("ulx3s_85f").memory.size_bytes == 32 << 20
    assert boards.get("max1000").memory.size_bytes == 8 << 20
    assert boards.get("tangnano9k").memory.kind == "hyperram" and not boards.get("tangnano9k").memory.controller
    assert boards.get("arty_a7_35").memory.kind == "ddr3" and not boards.get("arty_a7_35").memory.controller


def test_catalog_values_are_the_datasheets():
    """Pinned to the datasheets (see the comments in the catalog): Micron 256Mb_sdr rev W -75 grade for the ULX3S,
    Winbond W9864G6JT rev A03 table 9.5 for the MAX1000."""
    for n in ("ulx3s_12f", "ulx3s_25f", "ulx3s_45f", "ulx3s_85f"):
        m = boards.get(n).memory
        assert (m.t_rcd, m.t_rp, m.t_ras, m.t_rfc, m.t_wr, m.refresh_rows, m.refresh_ms, m.t_init, m.init_refreshes) == (
            20, 20, 44, 66, 15, 8192, 64, 100_000, 2)
        assert m.cas_latency(25_000_000) == 2 and m.cas_latency(133_000_000) == 3 and "Micron" in m.part
        assert m.datasheet.startswith("https://")
    m = boards.get("max1000").memory
    assert (m.t_rcd, m.t_rp, m.t_ras, m.t_rfc, m.t_wr_ck, m.refresh_rows, m.t_init, m.init_refreshes) == (
        15, 15, 42, 60, 2, 4096, 200_000, 8)
    assert m.cas_latency(12_000_000) == 2 and m.cas_latency(150_000_000) == 3 and m.datasheet.startswith("https://")


@pytest.mark.parametrize("name", SDRAM_BOARDS)
def test_parameters_from_clock_and_datasheet(name):
    b = boards.get(name)
    p = sdram.parameters(b)
    m = b.memory
    period = 1e9 / b.clock_hz
    for key, ns in (("RP", m.t_rp), ("RCD", m.t_rcd), ("RAS", m.t_ras), ("RFC", m.t_rfc)):
        assert p[key] * period >= ns > (p[key] - 1) * period              # the fewest whole cycles that cover it
    assert p["WR"] * period >= m.t_wr and p["WR"] >= m.t_wr_ck
    assert p["INIT_REFS"] == m.init_refreshes
    assert p["CL"] == m.cas_latency(b.clock_hz) and dict(m.cl_tck)[p["CL"]] <= period + 1e-9
    assert p["INIT_CYCLES"] * period >= m.t_init
    assert p["REFI"] * period * m.refresh_rows <= m.refresh_ms * 1e6      # every row inside the refresh time
    faster = sdram.parameters(dataclasses.replace(b, clock_hz=b.clock_hz * 4))
    assert faster["RFC"] > p["RFC"] and faster["INIT_CYCLES"] > p["INIT_CYCLES"]
    with pytest.raises(ValueError, match="no CAS latency"):
        m.cas_latency(1_000_000_000)
    with pytest.raises(ValueError, match="no SDR SDRAM"):
        sdram.parameters(boards.get("mojo_v3"))
    with pytest.raises(ValueError, match="no SDR SDRAM"):
        sdram.parameters(boards.get("arty_a7_35"))


def test_controller_lint_clean(tmp_path):
    if find_verilator() is None:
        pytest.skip("verilator not installed")
    r = lint(HDL, "sdram_ctrl.v", "siliconize_sdram")
    assert r.ok, r.output
    (tmp_path / "both.v").write_text((HDL / "weight_mem.v").read_text() + (HDL / "sdram_ctrl.v").read_text())
    r = lint(tmp_path, "both.v", "siliconize_weight_mem")
    assert r.ok, r.output


# ---------------------------------------------------------------------------------------------
# The controller against the behavioural chip
# ---------------------------------------------------------------------------------------------
_CTRL_TB = """`timescale 1ns/1ps
module tb_ctrl;
    localparam AW = {aw};
    localparam NOPS = {nops};
    reg clk = 0, rst = 1;
    always #{half} clk = ~clk;
    reg cmd_valid = 0, cmd_we = 0;
    reg [AW-1:0] cmd_addr = 0;
    wire cmd_ready, wr_take, rd_valid, ready;
    wire [15:0] rd_data;
    reg [15:0] wr_data;
    reg [AW-1:0] op_addr [0:NOPS-1];
    reg [15:0] op_we [0:NOPS-1];
    reg [15:0] op_data [0:NOPS*8-1];
    reg [15:0] expect_data [0:NOPS*8-1];
    wire sdram_clk, sdram_cke, sdram_cs_n, sdram_ras_n, sdram_cas_n, sdram_we_n;
    wire [{ba}-1:0] sdram_ba;
    wire [{row}-1:0] sdram_a;
    wire [1:0] sdram_dqm;
    wire [15:0] sdram_dq;
{inst}
{chip}
    integer wbeat = 0, op_i = 0, rd_i = 0, bad = 0, n_reads = 0;
    always @(*) wr_data = op_data[op_i * 8 + wbeat];
    always @(posedge clk) if (!rst) begin
        if (wr_take) wbeat <= (wbeat == 7) ? 0 : wbeat + 1;
        if (rd_valid) begin
            if (rd_data !== expect_data[rd_i]) begin
                bad = bad + 1;
                if (bad < 5) $display("MISMATCH read word %0d: %h expected %h", rd_i, rd_data, expect_data[rd_i]);
            end
            rd_i = rd_i + 1;
        end
    end
    integer i, wait_cycles;
    initial begin
        $readmemh("op_addr.hex", op_addr);
        $readmemh("op_we.hex", op_we);
        $readmemh("op_data.hex", op_data);
        $readmemh("expect.hex", expect_data);
        repeat (4) @(posedge clk);
        rst = 0;
        for (i = 0; i < NOPS; i = i + 1) begin
            op_i = i;
            cmd_valid <= 1; cmd_we <= op_we[i][0]; cmd_addr <= op_addr[i];
            if (!op_we[i][0]) n_reads = n_reads + 1;
            @(posedge clk);
            while (!cmd_ready) @(posedge clk);       // valid is held until the edge at which ready is high
            cmd_valid <= 0;
            // the write data is read combinationally while wr_take is high: keep op_i until the burst is done
            if (op_we[i][0]) begin
                wait_cycles = 0;
                while (!(wr_take || wait_cycles > 4000)) begin @(posedge clk); wait_cycles = wait_cycles + 1; end
                while (wr_take || wbeat != 0) @(posedge clk);
            end
        end
        wait_cycles = 0;
        while (rd_i < n_reads * 8 && wait_cycles < 200000) begin @(posedge clk); wait_cycles = wait_cycles + 1; end
        repeat (50) @(posedge clk);
        if (chip.errors != 0) $display("FAIL: %0d SDRAM protocol errors", chip.errors);
        else if (bad != 0 || rd_i != n_reads * 8) $display("FAIL: %0d wrong words, %0d of %0d read", bad, rd_i, n_reads * 8);
        else if (chip.refreshes < {min_refresh}) $display("FAIL: only %0d refreshes", chip.refreshes);
        else $display("PASS: %0d reads, %0d writes, %0d refreshes, 0 errors", chip.reads, chip.writes, chip.refreshes);
        $finish;
    end
endmodule
"""


def _ctrl_ops(b, rng, n_ops):
    """A random mix of burst writes and reads over a few rows of a few banks (runs inside one row, row and bank changes);
    a burst is read only after it was written."""
    p = sdram.parameters(b)
    aw = p["BA_BITS"] + p["ROW_BITS"] + p["COL_BITS"] - 3
    cb = p["COL_BITS"] - 3
    rows = [rng.randrange(1 << (aw - cb)) << cb for _ in range(5)]          # the burst address of a row's first burst
    pool = [r | c for r in rows for c in rng.sample(range(1 << cb), 6)]
    memory, ops, addr = {}, [], pool[0]
    for _ in range(n_ops):
        addr = rng.choice(pool) if rng.random() < 0.4 else rng.choice([a for a in pool if a >> cb == addr >> cb])
        we = addr not in memory or rng.random() < 0.4
        if we:
            memory[addr] = [rng.randrange(1 << 16) for _ in range(8)]
            ops.append((1, addr, memory[addr], [0] * 8))
        else:
            ops.append((0, addr, [0] * 8, list(memory[addr])))
    return aw, ops


@needs_icarus
@pytest.mark.parametrize("name,seed", [("ulx3s_85f", 1), ("max1000", 2), ("ulx3s_12f", 3)])
def test_controller_random_reads_writes_against_model(tmp_path, name, seed):
    """Power-up sequence, refresh (the model checks the interval), open-page bursts, row and bank changes, read/write
    turnarounds, every datasheet time checked by the chip model; all data read back equals what was written."""
    b = _test_board(name)
    p = sdram.parameters(b)
    aw, ops = _ctrl_ops(b, random.Random(seed), 150)
    _hex(tmp_path / "op_addr.hex", [o[1] for o in ops], 5)
    _hex(tmp_path / "op_we.hex", [o[0] for o in ops])
    _hex(tmp_path / "op_data.hex", [w for o in ops for w in o[2]])
    _hex(tmp_path / "expect.hex", [w for o in ops if not o[0] for w in o[3]] + [0] * 8 * len(ops))
    inst = sdram.instance(b, "ctrl", clk="clk", rst="rst", cmd_valid="cmd_valid", cmd_ready="cmd_ready", cmd_we="cmd_we",
                          cmd_addr="cmd_addr", wr_take="wr_take", wr_data="wr_data", rd_valid="rd_valid",
                          rd_data="rd_data", ready="ready", sdram_clk="sdram_clk", sdram_cke="sdram_cke",
                          sdram_cs_n="sdram_cs_n", sdram_ras_n="sdram_ras_n", sdram_cas_n="sdram_cas_n",
                          sdram_we_n="sdram_we_n", sdram_ba="sdram_ba", sdram_a="sdram_a", sdram_dqm="sdram_dqm",
                          sdram_dq="sdram_dq")
    tb = _CTRL_TB.format(aw=aw, nops=len(ops), half=1e9 / b.clock_hz / 2, ba=p["BA_BITS"], row=p["ROW_BITS"], inst=inst,
                         chip=_chip(b), min_refresh=3)
    r = _run(tmp_path, "ctrl", tb, [HDL / "sdram_ctrl.v", HDL / "sdram_model.v"])
    reads, writes = (int(v) for v in re.search(r"PASS: (\d+) reads, (\d+) writes", r.output).groups())
    assert reads >= 30 and writes >= 20, r.output


@needs_icarus
def test_controller_model_catches_bad_timing(tmp_path):
    """The chip model is a real check: a controller with a tRCD of one cycle too few is reported."""
    b = _test_board("ulx3s_85f")
    aw, ops = _ctrl_ops(b, random.Random(7), 40)
    _hex(tmp_path / "op_addr.hex", [o[1] for o in ops], 5)
    _hex(tmp_path / "op_we.hex", [o[0] for o in ops])
    _hex(tmp_path / "op_data.hex", [w for o in ops for w in o[2]])
    _hex(tmp_path / "expect.hex", [w for o in ops if not o[0] for w in o[3]] + [0] * 8 * len(ops))
    p = sdram.parameters(b)
    p["RCD"] = 1
    p["RFC"] = 1
    head = ",\n".join(f"        .{k}({v})" for k, v in p.items())
    ports = dict(clk="clk", rst="rst", cmd_valid="cmd_valid", cmd_ready="cmd_ready", cmd_we="cmd_we", cmd_addr="cmd_addr",
                 wr_take="wr_take", wr_data="wr_data", rd_valid="rd_valid", rd_data="rd_data", ready="ready",
                 sdram_clk="sdram_clk", sdram_cke="sdram_cke", sdram_cs_n="sdram_cs_n", sdram_ras_n="sdram_ras_n",
                 sdram_cas_n="sdram_cas_n", sdram_we_n="sdram_we_n", sdram_ba="sdram_ba", sdram_a="sdram_a",
                 sdram_dqm="sdram_dqm", sdram_dq="sdram_dq")
    inst = f"    siliconize_sdram #(\n{head}\n    ) ctrl (\n" + ",\n".join(f"        .{k}({v})" for k, v in ports.items()) + "\n    );"
    tb = _CTRL_TB.format(aw=aw, nops=len(ops), half=10.0, ba=p["BA_BITS"], row=p["ROW_BITS"], inst=inst, chip=_chip(b),
                         min_refresh=0)
    r = _run(tmp_path, "ctrl", tb, [HDL / "sdram_ctrl.v", HDL / "sdram_model.v"], ok=False)
    assert ("tRCD violated" in r.output or "tRFC violated" in r.output), r.output[-1500:]


# ---------------------------------------------------------------------------------------------
# Weight streaming
# ---------------------------------------------------------------------------------------------
_SYS_TB = """`timescale 1ns/1ps
module tb_sys;
    localparam N0 = {n0};
    localparam NINF = {ninf};
    localparam NOUT = {nout};
    localparam NWORDS = {nwords};
    reg clk = 0, rst = 1;
    always #{half} clk = ~clk;
    reg load_en = 1, load_valid = 0;
    reg [7:0] load_data = 0;
    wire load_ready, load_idle, mem_busy, mem_ok, mem_bad, ready, x_ready, in_valid, in_ready, in_end, out_valid;
    reg x_valid = 0;
    reg [7:0] x_data = 0;
    wire [7:0] in_data;
    reg out_ready = 1;
    wire [{rw}-1:0] result;
    wire sdram_clk, sdram_cke, sdram_cs_n, sdram_ras_n, sdram_cas_n, sdram_we_n;
    wire [{ba}-1:0] sdram_ba;
    wire [{row}-1:0] sdram_a;
    wire [1:0] sdram_dqm;
    wire [15:0] sdram_dq;
    reg [15:0] words [0:NWORDS-1];
    reg [7:0] xs [0:NINF*N0-1];
    reg [31:0] expect_out [0:NINF*NOUT-1];
    siliconize_weight_mem #({params}, .N0(N0), .WBYTES({wbytes}), .EXPECT_CRC(16'h{crc:04x})) wm (
        .clk(clk), .rst(rst), .load_en(load_en), .load_valid(load_valid), .load_ready(load_ready), .load_data(load_data),
        .load_idle(load_idle), .mem_busy(mem_busy), .mem_ok(mem_ok), .mem_bad(mem_bad),
        .ready(ready), .x_valid(x_valid), .x_ready(x_ready), .x_data(x_data), .x_end(1'b0), .in_valid(in_valid), .in_ready(in_ready),
        .in_data(in_data), .in_end(in_end), .sdram_clk(sdram_clk), .sdram_cke(sdram_cke), .sdram_cs_n(sdram_cs_n),
        .sdram_ras_n(sdram_ras_n), .sdram_cas_n(sdram_cas_n), .sdram_we_n(sdram_we_n), .sdram_ba(sdram_ba),
        .sdram_a(sdram_a), .sdram_dqm(sdram_dqm), .sdram_dq(sdram_dq));
{chip}
    {top} dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_ready(in_ready), .in_end(in_end), .s(in_data),
               .out_valid(out_valid), .out_ready(out_ready), .out_end(), .result(result));
    integer k = 0, o = 0, bad = 0, i, j, cycles = 0, weight_in = 0, stalls = 0;
    // random back-pressure on the results and gaps in the host's input
    reg [15:0] lfsr = 16'hACE1;
    always @(posedge clk) begin
        lfsr <= {{lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]}};
        out_ready <= {ready_expr};
        if (out_valid && out_ready) begin
            if ($signed(result) !== $signed(expect_out[o][{rw}-1:0])) begin
                bad = bad + 1;
                if (bad < 5) $display("MISMATCH result %0d: %0d expected %0d", o, $signed(result), $signed(expect_out[o]));
            end
            o = o + 1;
        end
        if (!rst && !load_en) cycles = cycles + 1;
        if (!rst && !load_en && in_ready && !in_valid && wm.in_w) stalls = stalls + 1;   // the design waits for the memory
    end
    initial begin
        $readmemh("words.hex", words);
        $readmemh("xs.hex", xs);
        $readmemh("expect.hex", expect_out);
        repeat (4) @(posedge clk);
        rst = 0;
        // load the weights into the SDRAM
        for (i = 0; i < 2 * NWORDS; i = i + 1) begin
            load_valid <= 1; load_data <= i % 2 ? words[i / 2][15:8] : words[i / 2][7:0];
            @(posedge clk);
            while (!load_ready) @(posedge clk);
        end
        load_valid <= 0;
        while (!load_idle) @(posedge clk);  // the last burst is written
        load_en <= 0;
        repeat (3) @(posedge clk);
        while (mem_busy) @(posedge clk);    // the image is read back and checked
        if (!mem_ok || mem_bad) begin bad = bad + 1; $display("MISMATCH: image verification ok=%b bad=%b", mem_ok, mem_bad); end
        for (j = 0; j < NINF; j = j + 1) begin
            for (i = 0; i < N0; i = i + 1) begin
                x_valid <= 1; x_data <= xs[j * N0 + i];
                @(posedge clk);
                while (!x_ready) @(posedge clk);
                if (lfsr[3:0] == 0) begin x_valid <= 0; repeat (3) @(posedge clk); end
            end
            x_valid <= 0;
            while (o < (j + 1) * NOUT && cycles < 4000000) @(posedge clk);
        end
        repeat (50) @(posedge clk);
        if (chip.errors != 0) $display("FAIL: %0d SDRAM protocol errors", chip.errors);
        else if (bad != 0 || o != NINF * NOUT) $display("FAIL: %0d wrong results, %0d of %0d", bad, o, NINF * NOUT);
        else $display("PASS: %0d inferences, %0d results, %0d cycles run, %0d memory-wait cycles, %0d refreshes, 0 errors",
                      NINF, o, cycles, stalls, chip.refreshes);
        $finish;
    end
endmodule
"""


def _random_mlp(seed, sizes):
    import siliconize.ml as ml

    rng = np.random.RandomState(seed)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(ml.Dense(rng.randn(b, a), rng.randn(b)))
        if i < len(sizes) - 2:
            layers.append(ml.ReLU())
    return ml.from_graph(ml.ModelGraph(layers, sizes[0]), rng.randn(80, sizes[0])), rng


def _load_module(path):
    spec = importlib.util.spec_from_file_location(f"_streamed_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_size_decision():
    """THE decision: weights bigger than their share of the device's RAM and a board with an SDRAM => streamed."""
    from siliconize.ml import streamed

    q, _ = _random_mlp(0, (16, 24, 8))
    bits = streamed.weight_bits(q)
    assert bits == 8 * (16 * 24 + 24 * 8)
    big = boards.get("ulx3s_85f")
    tiny = dataclasses.replace(big, device={**big.device, "ram_bits": int(bits / streamed.WEIGHT_RAM_SHARE) - 1})
    roomy = dataclasses.replace(big, device={**big.device, "ram_bits": int(bits / streamed.WEIGHT_RAM_SHARE) + 8})
    assert streamed.streams_weights(q, tiny) and not streamed.streams_weights(q, roomy)
    assert not streamed.streams_weights(q, boards.get("mojo_v3"))        # no SDRAM
    assert not streamed.streams_weights(q, boards.get("icebreaker"))
    assert not streamed.streams_weights(q, None)
    assert not streamed.streams_weights(q, dataclasses.replace(tiny, memory=None))
    assert not streamed.streams_weights(q, boards.get("tangnano9k"))     # a memory, but no controller
    assert not streamed.streams_weights(q, dataclasses.replace(
        tiny, memory=dataclasses.replace(tiny.memory, pins={})))
    # and the generated source follows it
    assert "Stream[" in q.to_siliconize_source("net", board=tiny)
    assert "Stream[" not in q.to_siliconize_source("net", board=roomy)
    assert q.to_siliconize_source("net") == q.to_siliconize_source("net", board=roomy)


@pytest.mark.parametrize("sizes", [(6, 10, 4), (8, 20, 12, 5)])
def test_streamed_model_python_ir_rtl(tmp_path, sizes):
    """The streamed stream design equals the integer model: Python generator = NumPy integer model = Verilator RTL."""
    import siliconize.device
    from siliconize.ml import streamed

    q, rng = _random_mlp(1, sizes)
    path = tmp_path / "net.py"
    path.write_text(streamed.generate_source(q, "net"))
    (tmp_path / "net_weights.bin").write_bytes(bytes(streamed.image_bytes(q)))
    mod = _load_module(path)
    xs = [q.quantize_input(rng.randn(sizes[0])) for _ in range(3)]
    stream = [e for x in xs for e in streamed.input_and_weights(q, x)]
    expected = [int(v) for x in xs for v in q.forward_int(x)]
    assert list(mod.net(stream)) == expected
    with siliconize.device.open(path, target="sim") as dev:       # the device takes the elements alone and adds the weights
        assert dev.stream([int(v) for x in xs for v in x]) == expected


@needs_icarus
@pytest.mark.parametrize("name,sizes,seed", [("ulx3s_85f", (6, 10, 4), 1), ("max1000", (8, 24, 10, 5), 2), ("ulx3s_12f", (40, 50, 12), 3)])
def test_weights_streamed_from_sdram_bit_exact(tmp_path, name, sizes, seed):
    """The whole path in RTL simulation: the weights are written into the SDRAM model through the controller, then
    inference after inference the stream design (compiled from the generated Python) takes the input vector from the
    host and its weights from the SDRAM; every logit equals the Python integer model, the chip model reports no
    protocol or timing error, and refreshes happen meanwhile.  The device is a test device whose RAM is smaller than
    the weights (the size decision picks streaming), the design waits for the memory through its own handshake."""
    from siliconize.frontend import compile_file
    from siliconize.ml import streamed
    from siliconize.stream import emit_stream

    q, rng = _random_mlp(seed, sizes)
    b = _test_board(name)
    b = dataclasses.replace(b, device={**b.device, "ram_bits": streamed.weight_bits(q)})      # the weights are 100% of it
    assert streamed.streams_weights(q, b)
    path = tmp_path / "net.py"
    path.write_text(q.to_siliconize_source("net", board=b, outputs="logits"))
    graph, _ = compile_file(path, "net")
    verilog, _ = emit_stream(graph, "net")
    (tmp_path / "net.v").write_text(verilog)
    n_inf = 3
    xs = [q.quantize_input(rng.randn(sizes[0])) for _ in range(n_inf)]
    words = streamed.memory_words(q)
    expected = [int(v) for x in xs for v in q.forward_int(x)]
    mod = _load_module(path)
    assert list(mod.net([e for x in xs for e in streamed.input_and_weights(q, x)])) == expected      # Python golden
    _hex(tmp_path / "words.hex", words)
    _hex(tmp_path / "xs.hex", [v for x in xs for v in x], 2)
    _hex(tmp_path / "expect.hex", expected, 8)
    p = sdram.parameters(b)
    params = ", ".join(f".{k}({v})" for k, v in p.items())
    rw = graph.outputs[0][2].width
    tb = _SYS_TB.format(n0=sizes[0], ninf=n_inf, nout=sizes[-1], nwords=len(words), half=1e9 / b.clock_hz / 2, rw=rw,
                        ba=p["BA_BITS"], row=p["ROW_BITS"], params=params, chip=_chip(b), top="net",
                        wbytes=len(streamed.weight_stream(q)), crc=protocol.crc16(bytes(streamed.image_bytes(q))), ready_expr="lfsr[2:0] != 3'd0")
    files = [tmp_path / "net.v", HDL / "weight_mem.v", HDL / "sdram_ctrl.v", HDL / "sdram_model.v"]
    r = _run(tmp_path, "sys", tb, files)
    assert "PASS" in r.output, r.output[-2000:]


# ---------------------------------------------------------------------------------------------
# The board wrapper: pins, load over the link, board-level simulation
# ---------------------------------------------------------------------------------------------
def _streamed_board_design(tmp_path, name="ulx3s_85f", sizes=(4, 6, 3), seed=1, **over):
    """A streamed model compiled for a test board (the chip of `name` with a small array): returns
    (graph, board, files, expected_outputs, q)."""
    from siliconize.boards import bridge
    from siliconize.frontend import compile_file
    from siliconize.ml import streamed
    from siliconize.stream import emit_stream, python_stream

    q, rng = _random_mlp(seed, sizes)
    b = _test_board(name, **over)
    b = dataclasses.replace(b, device={**b.device, "ram_bits": streamed.weight_bits(q)})
    src = tmp_path / "net.py"
    q.write(src, "net", board=b)
    graph, comp = compile_file(src, "net")
    (tmp_path / "net.v").write_text(emit_stream(graph, "net")[0])
    wm = graph.weight_memory
    fn = getattr(comp.module, "net")
    xs = [[(int(v),) for v in q.quantize_input(rng.randn(sizes[0]))] for _ in range(3)]
    tb_in = [xs[0] + xs[1], xs[2]]
    expected = [python_stream(fn, graph, sdram.interleave(st, wm)) for st in tb_in]
    files = bridge.write_files(tmp_path, graph, b, "net.v", tb_in, expected, tb_streams=(tb_in, expected),
                               toolchains=["trellis" if name.startswith("ulx3s") else "quartus"])
    return graph, b, files, expected, q


def test_wrapper_carries_the_sdram_pins(tmp_path):
    graph, b, files, _, _ = _streamed_board_design(tmp_path)
    top = (tmp_path / files["wrapper"]).read_text()
    for sig in ("clk", "cke", "cs_n", "ras_n", "cas_n", "we_n", "a", "ba", "dqm", "dq"):
        assert f"sdram_{sig}" in top
    assert "inout  wire [15:0] sdram_dq" in top
    lpf = (tmp_path / files["flows"]["trellis"][0]).read_text()
    for sig, pins in b.memory.pins.items():     # the catalog's pins (the test chip's), every one, in the constraints
        for i, pin in enumerate(pins):
            net = f"sdram_{sig}[{i}]" if len(pins) > 1 else f"sdram_{sig}"
            assert f'"{net}" SITE "{pin}"' in lpf, net
    layout = json.loads((tmp_path / files["layout"]).read_text())
    assert layout["memory"]["image"] == "net_weights.bin" and (tmp_path / "net_weights.bin").exists()
    assert layout["memory"]["crc16"] == protocol.crc16((tmp_path / "net_weights.bin").read_bytes())


def test_wrapper_lint_clean(tmp_path):
    if find_verilator() is None:
        pytest.skip("verilator not installed")
    graph, b, files, _, _ = _streamed_board_design(tmp_path)
    (tmp_path / "all.v").write_text((tmp_path / "net.v").read_text() + (tmp_path / files["wrapper"]).read_text())
    r = lint(tmp_path, "all.v", b.top)
    assert r.ok, r.output


def test_designs_without_memory_are_unchanged():
    """No SDRAM in a design: the wrapper has no memory text and the frame is the old one."""
    from siliconize.boards import bridge
    from siliconize.frontend import compile_file
    from .helpers import EXAMPLES

    g, _ = compile_file(EXAMPLES / "fir.py")
    for name in ("ulx3s_85f", "max1000", "mojo_v3"):
        w = bridge.emit_wrapper(g, boards.get(name))
        assert "sdram" not in w and "mem_ok" not in w and "weight_mem" not in w
        assert "memory" not in bridge.layout(g, boards.get(name))
    g.weight_memory = {"inputs": 4, "bytes": 8, "crc16": 0, "image": "x.bin"}
    with pytest.raises(ValueError, match="no SDR SDRAM"):
        bridge.layout(g, boards.get("mojo_v3"))


@needs_icarus
@pytest.mark.slow
@pytest.mark.parametrize("name", ["ulx3s_85f", "max1000"])
def test_board_level_simulation_loads_weights_over_the_link(tmp_path, name):
    """The complete board top (UART frames, CRC, FIFOs, the weight memory, the SDRAM controller) with the chip model:
    the testbench loads the weight image as LOAD frames, checks the read-back status through IDENTIFY, streams
    inputs as frames and compares every logit with the Python generator that had the weights."""
    graph, b, files, expected, q = _streamed_board_design(tmp_path, name)
    r = simulate(tmp_path, f"net.v {files['wrapper']}", files["tb"], b.top, simulator="iverilog")
    assert r.ok, r.output[-3000:]
    assert "matched the Python generator" in r.output


def _sim_device_design(tmp_path, name="ulx3s_85f", sizes=(6, 8, 3), seed=3):
    """(source path, test board, quantized model) of a streamed model, for the host's simulated board."""
    from siliconize.ml import streamed

    q, _ = _random_mlp(seed, sizes)
    b = _test_board(name)
    b = dataclasses.replace(b, device={**b.device, "ram_bits": streamed.weight_bits(q)})
    src = tmp_path / "net.py"
    q.write(src, "net", board=b)
    return src, b, q


@pytest.mark.slow
def test_host_loads_weights_and_runs_on_the_simulated_board(tmp_path):
    """siliconize.device on the simulated board (Verilator, the real wrapper, the chip model): the host writes the weight
    image over the link, the board's read-back check passes (identity status), and streamed inference equals the Python
    generator that had the weights and the NumPy integer model."""
    import siliconize.device as device

    src, b, q = _sim_device_design(tmp_path)
    with device.open(src, "net", target="fpga", port="sim", board=b) as dev:
        assert dev.layout["memory"]["bytes"] == 6 * 8 + 8 * 3
        assert dev.board.identify()["status"] & 0x08           # the memory was verified
        assert device.check_against_python(dev, count=40) > 0
        rng = np.random.RandomState(5)
        x = q.quantize_input(rng.randn(6))
        assert dev.stream([int(v) for v in x]) == [int(v) for v in q.forward_int(x)]


@pytest.mark.slow
def test_weight_load_survives_a_damaged_frame_and_refuses_a_wrong_image(tmp_path):
    """A flipped bit in a LOAD frame is caught by its CRC (the board counts it), and the host loads again from the start; an
    image that is not the design's is refused before anything is sent."""
    from siliconize.boards import board_sim
    from siliconize.boards.bridge import layout
    from siliconize.frontend import compile_file
    from siliconize.host import Board

    src, b, q = _sim_device_design(tmp_path)
    graph, _ = compile_file(src, "net")
    image = bytes(graph.weight_memory["image"].read_bytes())
    lay = layout(graph, b)
    link = board_sim.FaultyLink(board_sim.SimulatedBoard(graph, board=b))
    board = Board(None, lay, transport=link)
    link.rearm(to_board=board_sim.flip(60))                         # a byte inside the first LOAD frames
    board.load_memory(image)
    assert board.stats.retries >= 1 and board.stats.crc_errors >= 1
    assert board.identify()["status"] & 0x08
    with pytest.raises(ValueError, match="not the one this design"):
        board.load_memory(bytes(len(image)))
    board.close()
