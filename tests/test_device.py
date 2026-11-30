# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Device API (python / ir / sim / fpga targets), the pytest plugin, and the pipelined board link."""

import random
import subprocess
import sys
import time

import pytest

import siliconize.device
from siliconize.boards import bridge, mojo_v3, protocol
from siliconize.device import check_against_python
from siliconize.frontend import compile_file
from siliconize.host import Board, DesignMismatch, LinkError, LinkTimeout, pack, unpack
from siliconize.testbench import generate_inputs, golden_outputs
from siliconize.tools import simulate
from siliconize.verilog import emit_verilog
from .helpers import EXAMPLES, HERE, ROOT, mojo_layout, needs_sim, sim_cache  # noqa: F401  (autouse fixture)

PROGRAMS = HERE / "programs.py"
STALL_ADD = (HERE / "stall_add.v").read_text()


TARGETS = ["python", "ir", pytest.param("sim", marks=needs_sim)]
CASES = [(EXAMPLES / "add.py", None), (EXAMPLES / "neuron.py", None), (PROGRAMS, "big"),
         (PROGRAMS, "multi_out"), (PROGRAMS, "ternary_seq"), (PROGRAMS, "wraps")]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("source, top", CASES, ids=[t or s.stem for s, t in CASES])
def test_targets_match_python(target, source, top):
    with siliconize.device.open(source, top, target=target) as dev:
        assert check_against_python(dev, count=3000) > 0


@pytest.mark.parametrize("target", TARGETS)
def test_same_types_and_errors_on_every_target(target):
    with siliconize.device.open(EXAMPLES / "add.py", target=target) as dev:
        r = dev.add(200, 100)
        assert r == 300 and type(r) is int
        assert dev.call(1, 2) == 3 and dev.call_many([]) == []
        with pytest.raises(ValueError):
            dev.add(256, 0)
        with pytest.raises(TypeError):
            dev.add(1)
        with pytest.raises(AttributeError):
            dev.sub
    with siliconize.device.open(PROGRAMS, "multi_out", target=target) as dev:
        assert dev.multi_out(3, 9) == (12, -6, 27)
    with siliconize.device.open(PROGRAMS, "wraps", target=target) as dev:
        assert dev.wraps(200, 100) == 44          # declared UInt[8]: wraps exactly like hardware


def test_python_target_wraps_like_hardware():
    with siliconize.device.open(PROGRAMS, "wraps", target="python") as dev:
        assert dev.fn(200, 100) == 300 and dev.wraps(200, 100) == 300 % 256


@needs_sim
def test_sim_honours_in_ready_and_latency():
    """A hand-written `add` that stalls (in_ready low) and has latency 3 still matches Python."""
    with siliconize.device.open(EXAMPLES / "add.py", target="sim", verilog=STALL_ADD) as dev:
        assert dev.add(200, 100) == 300
        check_against_python(dev, count=3000)


@needs_sim
def test_sim_detects_wrong_hardware():
    broken = STALL_ADD.replace("{1'b0, a} + {1'b0, b}", "{1'b0, a} + {1'b0, b} + {8'd0, a[3] & b[5]}")
    with siliconize.device.open(EXAMPLES / "add.py", target="sim", verilog=broken) as dev:
        with pytest.raises(AssertionError, match="differ from Python"):
            check_against_python(dev, count=3000)


# --- the board link ----------------------------------------------------------------


class FakeBoard:
    """A pyserial-like Python model of the board wrapper (link protocol 4): FIFO depth, credit,
    tags, CRC-16, IDENTIFY, partial reads.  `legacy=True` models a protocol-1 bitstream (raw frames);
    `bad_crc=True` a board whose results all fail their CRC; `tolerant=True` ignores
    reserved header bytes (as the wrapper does) instead of failing the test."""

    def __init__(self, graph, fn, depth, drop_after=None, seed=0, legacy=False, ident_lay=None,
                 tag_offset=0, bad_crc=False, tolerant=False):
        self.lay = mojo_layout(graph, depth)
        self.ident_lay = ident_lay or self.lay        # what the "bitstream" reports
        self.graph, self.fn, self.depth = graph, fn, depth
        self.legacy, self.tag_offset, self.bad_crc = legacy, tag_offset, bad_crc
        self.crc_errors = 0            # call frames dropped for a bad CRC
        self.tolerant = tolerant
        self.rx = bytearray()          # bytes received from the host, not yet a whole frame
        self.chunks = []               # [kind, bytes] the host can read; kind "r" = a result
        self.inflight = 0              # calls received whose result the host has not read yet
        self.max_inflight = 0
        self.frames = 0
        self.writes = 0
        self.identifies = 0
        self.pings = 0
        self.drop_after = drop_after
        self.rng = random.Random(seed)

    def write(self, data):
        self.writes += 1
        self.rx += data
        nin = self.lay["in_bytes"] + (0 if self.legacy else 1 + protocol.CRC_BYTES)
        while self.rx:
            if not self.legacy and self.rx[0] in (protocol.CMD_ID, protocol.CMD_PING):   # barriers: lost calls are gone
                self.inflight = sum(c[0] == "r" for c in self.chunks)
            if not self.legacy and self.rx[0] == protocol.CMD_ID:
                del self.rx[:1]
                self.identifies += 1
                self.chunks.append(["i", bytearray(protocol.id_record(self.ident_lay, crc_errors=self.crc_errors))])
                continue
            if not self.legacy and self.rx[0] == protocol.CMD_PING:
                del self.rx[:1]
                self.pings += 1
                self.chunks.append(["p", bytearray([protocol.CMD_PING])])
                continue
            if self.legacy and len(self.rx) == 1 and self.rx[0] == protocol.CMD_ID and nin > 1:
                break                                          # partial frame: dropped after 1 ms
            if not self.legacy and not self.rx[0] & 0x80:
                assert self.tolerant, f"reserved header byte {self.rx[0]:#x}"
                del self.rx[:1]
                continue
            if len(self.rx) < nin:
                break
            if not self.legacy and protocol.crc16(self.rx[:nin]):
                self.crc_errors += 1                           # dropped, like the wrapper does
                del self.rx[:nin]
                continue
            tag = self.rx[0] & 0x7F
            lo = 0 if self.legacy else 1
            args = unpack(bytes(self.rx[lo:lo + self.lay["in_bytes"]]), self.lay["inputs"])
            del self.rx[:nin]
            self.frames += 1
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            assert self.inflight <= self.depth, "host exceeded its credit: FIFO overflow"
            if self.drop_after is not None and self.frames > self.drop_after:
                continue
            out = golden_outputs(self.fn, self.graph, [args])[0]
            payload = pack(out, self.lay["outputs"], self.lay["out_bytes"])
            if self.legacy:
                frame = payload
            else:
                frame = protocol.frame(0x80 | ((tag + self.tag_offset) & 0x7F), payload)
                if self.bad_crc:
                    frame = frame[:-1] + bytes([frame[-1] ^ 0x10])
            self.chunks.append(["r", bytearray(frame)])
        return len(data)

    @property
    def in_waiting(self):
        total = sum(len(c[1]) for c in self.chunks)
        return self.rng.randint(0, total)        # results trickle in, partial frames too

    def read(self, n):
        out = bytearray()
        while self.chunks and len(out) < n:
            kind, data = self.chunks[0]
            take = data[:n - len(out)]
            out += take
            del data[:len(take)]
            if not data:
                self.chunks.pop(0)
                if kind == "r":
                    self.inflight -= 1
        return bytes(out)

    def reset_input_buffer(self):
        self.rx.clear()                # (the host's pause before this lets the wrapper drop a partial frame)

    def close(self):
        pass
@pytest.mark.parametrize("depth", [2, 16, 32])
@pytest.mark.parametrize("source", [EXAMPLES / "add.py", EXAMPLES / "neuron.py"], ids=["add", "neuron"])
def test_board_link_pipelines_within_credit(source, depth):
    graph, compiler = compile_file(source)
    fn = getattr(compiler.module, graph.name)
    fake = FakeBoard(graph, fn, depth, seed=depth)
    board = Board(None, fake.lay, transport=fake)
    assert board.window == depth
    inputs, _ = generate_inputs(graph, 500, seed=4)
    inputs = inputs[:700]
    assert board.call_many(inputs) == golden_outputs(fn, graph, inputs)
    assert fake.max_inflight == depth                      # really pipelined, never over credit
    assert fake.writes < len(inputs)                       # frames are coalesced into bigger writes
    assert board.call(*inputs[0]) == golden_outputs(fn, graph, inputs[:1])[0]


def test_board_link_old_layout_is_stop_and_wait():
    """A protocol-1 layout (older siliconize): refused by default; unverified raw frames on request."""
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, 2, legacy=True)
    lay = dict(fake.lay)
    for key in ("fifo_depth", "protocol", "design_hash"):     # layout JSON of an older bitstream
        del lay[key]
    with pytest.raises(DesignMismatch, match="cannot be verified"):
        Board(None, lay, transport=fake)
    board = Board(None, lay, transport=fake, verify=False)
    assert board.window == 1 and board.identity is None
    assert board.call_many([(1, 2), (3, 4), (255, 255)]) == [(3,), (7,), (510,)]
    assert fake.max_inflight == 1


def test_board_link_reports_lost_results():
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, 8, drop_after=5)
    board = Board(None, fake.lay, transport=fake)
    with pytest.raises(LinkTimeout, match="answered 5 of 20.*still failing after 3 retries"):
        board.call_many([(i, i) for i in range(20)])
    assert board.stats.retries == 4 and board.stats.timeouts == 5      # one retry made progress, three did not


# --- design identity (protocol 2) -----------------------------------------------------


def test_board_identifies_its_design():
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, 16)
    board = Board(None, fake.lay, transport=fake)
    assert fake.identifies == 1                                # asked before any call
    ident = board.identity
    assert ident["design_hash"] == fake.lay["design_hash"] and ident["top"] == "add"
    assert (ident["in_bytes"], ident["out_bytes"], ident["fifo_depth"], ident["status"]) == (2, 2, 16, 0)
    assert board.call(200, 100) == (300,)


def test_board_refuses_a_different_design():
    """A stale bitstream (another design, or this design before the source changed) is refused."""
    add, c_add = compile_file(EXAMPLES / "add.py")
    neuron, _ = compile_file(EXAMPLES / "neuron.py")
    fake = FakeBoard(add, c_add.module.add, 16, ident_lay=mojo_layout(neuron, 16))
    with pytest.raises(DesignMismatch, match=r"board holds `layer`.*not `add`"):
        Board(None, fake.lay, transport=fake)
    assert fake.frames == 0                                    # nothing was run
    # Same ports, different logic: only the hash differs.
    changed = mojo_layout(add, 16, emit_verilog(add).replace("+", "-", 1))
    assert changed["design_hash"] != fake.lay["design_hash"]
    fake = FakeBoard(add, c_add.module.add, 16, ident_lay=changed)
    with pytest.raises(DesignMismatch, match="design_hash"):
        Board(None, fake.lay, transport=fake)
    board = Board(None, fake.lay, transport=fake, verify=False)        # explicit override
    assert board.identity["design_hash"] == changed["design_hash"] and board.call(1, 2) == (3,)


def test_board_refuses_a_protocol1_bitstream():
    """An older bitstream (raw frames, no IDENTIFY) never answers with an identity record."""
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, 16, legacy=True)
    board_lay = mojo_layout(graph, 16)
    with pytest.raises(DesignMismatch, match="did not identify itself"):
        Board(None, board_lay, transport=fake, id_timeout=0.2)


def test_board_rejects_results_with_wrong_tags():
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, 16, tag_offset=1)
    board = Board(None, fake.lay, transport=fake)
    with pytest.raises(LinkError, match="out of step"):
        board.call_many([(1, 2), (3, 4)])


def test_identity_skips_stale_results():
    """Results of an abandoned batch still in the pipe are dropped by the IDENTIFY barrier."""
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, 16)
    board = Board(None, fake.lay, transport=fake)
    fake.write(protocol.frame(0x80 | 5, pack((9, 9), fake.lay["inputs"], 2)))   # stale call, never read
    fake.chunks[-1][0] = "stale"
    board.resync()
    assert board.identity["skipped_bytes"] == 5
    assert board.call_many([(1, 1), (2, 2)]) == [(2,), (4,)]


def test_design_hash_ignores_comments_only():
    graph, _ = compile_file(EXAMPLES / "add.py")
    v = emit_verilog(graph, "somewhere/add.py:add")
    lay = bridge.frame_layout(graph, mojo_v3.BOARD)
    h = protocol.design_hash(v, lay)
    assert h == protocol.design_hash(emit_verilog(graph), lay)          # header comment differs
    assert h == protocol.design_hash(v.replace("\n", "\n  // note\n", 3), lay)
    assert h != protocol.design_hash(v.replace("+", "-", 1), lay)
    assert h != protocol.design_hash(v, bridge.frame_layout(graph, mojo_v3.BOARD, 32))  # FIFO depth is part of it
    ident, end = protocol.parse_id(b"\x81\x02" + protocol.id_record({**lay, "design_hash": h}, 3))
    assert ident["design_hash"] == h and ident["status"] == 3 and ident["top"] == "add"


def test_layout_records_fifo_depth():
    graph, _ = compile_file(EXAMPLES / "add.py")
    assert mojo_layout(graph)["fifo_depth"] == bridge.FIFO_DEPTH
    assert mojo_layout(graph, 8)["fifo_depth"] == 8
    with pytest.raises(ValueError):
        mojo_layout(graph, 12)
    assert "FIFO_DEPTH   = 8;" in bridge.emit_wrapper(graph, mojo_v3.BOARD, fifo_depth=8)


def test_throughput_figure_for_add():
    """add: 5 bytes each way (tag + 2 + CRC-16) at 500 kbaud 8N1 -> 10000 calls/s if the UART is kept busy."""
    graph, _ = compile_file(EXAMPLES / "add.py")
    lay = mojo_layout(graph)
    bits = (max(lay["in_bytes"], lay["out_bytes"]) + 3) * 10   # full duplex: the longer frame limits
    assert mojo_v3.BOARD.baud // bits == 10000


# --- the full board design in simulation --------------------------------------------


@needs_sim
@pytest.mark.parametrize("depth", [4, bridge.FIFO_DEPTH])
def test_board_wrapper_honours_in_ready(tmp_path, depth):
    """Board-level testbench (stop-and-wait, then pipelined + avr_rx_busy) with a stalling DUT."""
    graph, compiler = compile_file(EXAMPLES / "add.py")
    inputs, _ = generate_inputs(graph, 300, seed=2)
    outputs = golden_outputs(compiler.module.add, graph, inputs)
    (tmp_path / "d.v").write_text(STALL_ADD)
    files = mojo_v3.write_files(tmp_path, graph, "d.v", inputs, outputs, fifo_depth=depth)
    result = simulate(tmp_path, f"d.v {files['wrapper']}", files["tb"], "mojo_top", "verilator")
    assert result.ok, result.output[-2000:]
    assert f"up to {depth} in flight" in result.output


@needs_sim
@pytest.mark.parametrize("source, top", [(EXAMPLES / "add.py", None), (EXAMPLES / "neuron.py", None),
                                         (PROGRAMS, "ternary_seq"), (PROGRAMS, "big")],
                         ids=["add", "neuron", "one_byte", "big"])
def test_fpga_target_on_simulated_board(source, top):
    with siliconize.device.open(source, top, target="fpga", port="sim", board="mojo_v3") as dev:
        assert dev.board.window == bridge.FIFO_DEPTH
        check_against_python(dev, count=300)


@needs_sim
def test_simulated_board_with_avr_busy_and_stalling_dut():
    """Random avr_rx_busy + a DUT that stalls: the simulated AVR aborts on any flow-control slip."""
    from siliconize.boards.board_sim import SimulatedBoard

    graph, compiler = compile_file(EXAMPLES / "add.py")
    lay = mojo_layout(graph, design_verilog=STALL_ADD)     # the board must report this design
    board = Board(None, lay, transport=SimulatedBoard(graph, verilog=STALL_ADD, busy=True, board="mojo_v3"))
    try:
        inputs, _ = generate_inputs(graph, 0, seed=0)
        inputs = random.Random(3).sample(inputs, 400)
        assert board.call_many(inputs) == golden_outputs(compiler.module.add, graph, inputs)
    finally:
        board.close()


class WithholdingUSB:
    """Wraps a transport like the Mojo's AVR USB firmware without zero-length packets: bytes the
    board sends form one USB transfer until the line has been quiet for `quiet` seconds; a
    transfer whose length is a multiple of 64 is held back until more bytes arrive."""

    def __init__(self, inner, quiet=0.02, timeout=0.3):
        self.inner, self.quiet, self.timeout = inner, quiet, timeout
        self.pending, self.ready = bytearray(), bytearray()
        self.last_rx = time.monotonic()
        self.withheld = 0           # transfers that got stuck

    def _pump(self):
        k = self.inner.in_waiting
        if k:
            self.pending += self.inner.read(k)
            self.last_rx = time.monotonic()
        elif self.pending and time.monotonic() - self.last_rx > self.quiet:
            if len(self.pending) % 64:
                self.ready += self.pending
                self.pending.clear()
            elif self.last_rx != getattr(self, "_counted", None):
                self.withheld += 1
                self._counted = self.last_rx

    def write(self, data):
        return self.inner.write(data)

    def read(self, n):
        deadline = time.monotonic() + self.timeout
        while len(self.ready) < n and time.monotonic() < deadline:
            self._pump()
            time.sleep(0.001)
        data = bytes(self.ready[:n])
        del self.ready[:n]
        return data

    @property
    def in_waiting(self):
        self._pump()
        return len(self.ready)

    def reset_input_buffer(self):
        self.ready.clear()

    def close(self):
        self.inner.close()


@needs_sim
def test_host_survives_usb_without_zero_length_packets():
    """64 results of `add` (3 bytes each) = 192 bytes = 3 full USB packets: withheld by the
    bridge until more data comes.  Without flushes the host times out; with PING it recovers."""
    from siliconize.boards.board_sim import SimulatedBoard

    graph, compiler = compile_file(EXAMPLES / "add.py")
    lay = mojo_layout(graph)
    inputs = [(i, 255 - i) for i in range(64)]
    want = golden_outputs(compiler.module.add, graph, inputs)
    usb = WithholdingUSB(SimulatedBoard(graph, board="mojo_v3"))
    board = Board(None, lay, transport=usb)
    try:
        board.MAX_FLUSHES = 0                     # the old host: stuck
        with pytest.raises(LinkTimeout):
            board.call_many(inputs)
        assert usb.withheld >= 1
        board.MAX_FLUSHES = Board.MAX_FLUSHES
        stuck = usb.withheld
        for _ in range(3):
            assert board.call_many(inputs) == want
            assert board.call(200, 100) == (300,)
        assert usb.withheld > stuck               # it really happened again, and was flushed
        assert board.identify()["design_hash"] == lay["design_hash"]
    finally:
        board.close()


@needs_sim
def test_simulated_board_refuses_stale_bitstream():
    """The board runs a different `add` than the source compiles to: refused before any call."""
    from siliconize.boards.board_sim import SimulatedBoard

    graph, _ = compile_file(EXAMPLES / "add.py")
    with pytest.raises(DesignMismatch, match="design_hash"):
        Board(None, mojo_layout(graph), transport=SimulatedBoard(graph, verilog=STALL_ADD, board="mojo_v3"))
    board = Board(None, mojo_layout(graph), transport=SimulatedBoard(graph, verilog=STALL_ADD, board="mojo_v3"), verify=False)
    try:
        assert board.call(200, 100) == (300,)
        assert board.identify()["status"] == 0
    finally:
        board.close()


@needs_sim
def test_host_cli_checks_identity(tmp_path):
    """`python -m siliconize.host --port sim`: matches its own build, refuses one from a changed source."""
    from siliconize.cli import main as siliconize_main

    src = tmp_path / "add.py"
    src.write_text((EXAMPLES / "add.py").read_text())
    assert siliconize_main([str(src), "-o", str(tmp_path / "b"), "--board", "mojo_v3", "--quick", "--vectors", "50"]) == 0
    lay = str(tmp_path / "b" / "add_board.json")

    def host(*args):
        return subprocess.run([sys.executable, "-m", "siliconize.host", lay, "--port", "sim", "--source", str(src),
                               *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    r = host("--identify")
    assert r.returncode == 0 and "board holds `add`" in r.stdout and "matches the layout" in r.stdout, r.stdout
    r = host("--call", "200", "100")
    assert r.returncode == 0 and r.stdout.strip().endswith("300"), r.stdout
    src.write_text(src.read_text().replace("a + b", "a + b + 1"))   # source changed after the build
    r = host("--call", "200", "100")
    assert r.returncode == 2 and "error: the board holds `add`" in r.stdout and "design_hash" in r.stdout, r.stdout
    r = host("--call", "200", "100", "--no-verify")
    assert r.returncode == 0 and r.stdout.strip().endswith("301") and "does NOT match" in r.stdout, r.stdout


# --- the pytest plugin on the user-facing example tests -----------------------------


def _pytest(*args):
    proc = subprocess.run([sys.executable, "-m", "pytest", "-p", "siliconize.pytest_plugin", *args],
                          cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, proc.stdout


@pytest.mark.parametrize("target", ["python", "ir", pytest.param("sim", marks=needs_sim)])
def test_example_tests_on_target(target):
    code, out = _pytest("examples/test_add.py", "examples/test_neuron.py", "--siliconize-target", target)
    assert code == 0, out[-3000:]
    assert "14 passed" in out and f"siliconize target: {target}" in out


@needs_sim
def test_example_tests_on_simulated_board():
    code, out = _pytest("examples/test_add.py", "examples/test_neuron.py",
                        "--siliconize-target", "fpga", "--siliconize-port", "sim", "--siliconize-board", "mojo_v3")
    assert code == 0, out[-3000:]
    assert "14 passed" in out


def test_plugin_fails_a_wrong_design(tmp_path):
    """The example tests are real tests: point them at a different add and they must fail."""
    (tmp_path / "add.py").write_text("from siliconize import UInt\n\n\ndef add(a: UInt[8], b: UInt[8]) -> UInt[9]:\n"
                                     "    return a + b + (a == 7)\n")
    (tmp_path / "test_add.py").write_text((EXAMPLES / "test_add.py").read_text())
    code, out = _pytest(str(tmp_path / "test_add.py"), "--siliconize-target", "ir", "--rootdir", str(tmp_path))
    assert code != 0 and "test_many_calls_at_once" in out


def test_plugin_requires_port_for_fpga():
    code, out = _pytest("examples/test_add.py", "--siliconize-target", "fpga")
    assert code != 0 and "--siliconize-port" in out


def test_plugin_requires_board_for_fpga():
    code, out = _pytest("examples/test_add.py", "--siliconize-target", "fpga", "--siliconize-port", "sim")
    assert code != 0 and "--siliconize-board" in out


# -- output back-pressure: the checkers catch a design that ignores out_ready ----------------
def _ignores_out_ready(verilog: str) -> str:
    bad = verilog.replace("        if (advance) begin", "        if (1'b1) begin")   # results overwritten while held
    assert bad != verilog
    return bad


@needs_sim
def test_testbench_catches_ignored_back_pressure(tmp_path):
    from siliconize.testbench import emit_testbench, vector_file

    graph, compiler = compile_file(EXAMPLES / "add.py")
    inputs = [(a, b) for a in range(0, 256, 7) for b in range(0, 256, 11)]
    (tmp_path / "v.hex").write_text(vector_file(graph, inputs, golden_outputs(compiler.module.add, graph, inputs)))
    (tmp_path / "tb.v").write_text(emit_testbench(graph, len(inputs), "v.hex"))
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    assert simulate(tmp_path, "d.v", "tb.v", "add", "verilator").ok
    (tmp_path / "d.v").write_text(_ignores_out_ready(emit_verilog(graph)))
    r = simulate(tmp_path, "d.v", "tb.v", "add", "verilator")
    assert not r.ok and "changed or was withdrawn while out_ready was low" in r.output


@needs_sim
def test_sim_harness_catches_ignored_back_pressure():
    graph, _ = compile_file(EXAMPLES / "add.py")
    with siliconize.device.open(EXAMPLES / "add.py", target="sim", verilog=_ignores_out_ready(emit_verilog(graph))) as dev:
        with pytest.raises(Exception, match="changed or was withdrawn"):
            dev.call_many([(i % 256, 3) for i in range(500)])
