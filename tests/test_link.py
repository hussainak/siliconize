# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Link integrity: CRC-16 on every frame, and the host's retry when the link damages one.

The CRC itself is checked against published values and an independent bit-by-bit implementation;
the board's side (it drops and counts bad call frames) by the generated board-level Verilog
testbench (tests/test_boards.py); the host's retries against a Python model of the board
(``FakeBoard``) and against the real wrapper in Verilator (``SimulatedBoard``), through a link
that flips a bit, loses a byte or inserts one, in each direction.
"""

import itertools
import random

import pytest

from siliconize.boards import protocol
from siliconize.boards.board_sim import FaultyLink, SimulatedBoard, drop, flip, insert
from siliconize.frontend import compile_file
from siliconize.host import Board, DesignMismatch, LinkCrcError, LinkTimeout
from siliconize.stream import python_stream, stream_inputs
from siliconize.testbench import golden_outputs

from .helpers import EXAMPLES, mojo_layout, needs_sim, sim_cache  # noqa: F401  (autouse fixture)
from .test_device import FakeBoard


def reference_crc16(data: bytes, poly: int = 0x1021) -> int:
    """CRC-16/CCITT-FALSE, bit by bit (init 0xFFFF, MSB first, no reflection, no final XOR)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


# --- the CRC ------------------------------------------------------------------------------


def test_crc16_published_check_value():
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, xorout 0): check value 0x29B1 of "123456789"."""
    assert protocol.crc16(b"123456789") == 0x29B1 == reference_crc16(b"123456789")
    assert protocol.crc16(b"") == 0xFFFF


def test_crc16_matches_reference_and_has_zero_residue():
    rng = random.Random(8)
    for _ in range(300):
        msg = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 60)))
        assert protocol.crc16(msg) == reference_crc16(msg)
        assert protocol.crc16(protocol.with_crc(msg)) == 0
        assert protocol.crc16(msg[3:], protocol.crc16(msg[:3])) == protocol.crc16(msg)      # incremental
    assert protocol.crc16(protocol.frame(0x85, b"\x12\x34")) == 0


def test_crc16_detects_every_one_two_and_three_bit_error_and_burst_of_a_frame():
    frame = protocol.frame(0x93, bytes(range(40, 44)))              # 7 bytes: 56 bits
    bits = len(frame) * 8
    for i in range(bits):
        assert protocol.crc16(_flip_bits(frame, i)) != 0
        for j in range(i + 1, bits):
            assert protocol.crc16(_flip_bits(frame, i, j)) != 0
            for k in range(j + 1, bits):
                assert protocol.crc16(_flip_bits(frame, i, j, k)) != 0
    for i in range(bits - 15):                                       # every burst of up to 16 bits
        assert protocol.crc16(_flip_bits(frame, *range(i, i + 16))) != 0


def test_damaged_frame_escape_rate_is_one_in_65536():
    """A frame that is garbage (lost or inserted bytes, whatever) passes the CRC with probability 2^-16, not
    the 2^-8 of protocol 3 (a fault injection saw ~1 wrong result in 200 with CRC-8)."""
    body = bytes([0x85, 0x12, 0x34])
    good = protocol.crc16(body)
    assert [c for c in range(65536) if protocol.crc16(body + c.to_bytes(2, "big")) == 0] == [good]
    rng = random.Random(16)
    trials = 1 << 19                                                # expect 8 escapes (sigma 2.8)
    escapes = sum(not protocol.crc16(rng.randbytes(5)) for _ in range(trials))
    assert escapes <= 32, f"{escapes} of {trials} random frames passed the CRC (CRC-8 would pass ~{trials // 256})"


def _flip_bits(frame: bytes, *bits: int) -> bytes:
    out = bytearray(frame)
    for b in bits:
        out[b // 8] ^= 1 << (b % 8)
    return bytes(out)


def test_identity_record_has_a_crc():
    graph, _ = compile_file(EXAMPLES / "add.py")
    lay = mojo_layout(graph)
    rec = protocol.id_record(lay, 6, 9)
    assert protocol.crc16(rec) == 0
    ident, end = protocol.parse_id(b"\x81\x02" + rec + b"P")
    assert ident["status"] == 6 and ident["crc_errors"] == 9 and ident["stale"] == b"\x81\x02" and end == len(rec) + 2
    for i in range(len(rec)):                               # damage any byte: no valid record (the version byte
        damaged = protocol.parse_id(_flip_bits(rec, i * 8 + 2))      # included: it is covered by the CRC)
        assert damaged == (None, 0) or damaged[0]["protocol"] != protocol.PROTOCOL and i == protocol.STATUS_INDEX - 1, i
    assert protocol.parse_id(rec[:-1]) == (None, 0)         # incomplete
    old = bytes([protocol.CMD_ID]) + protocol.MAGIC + bytes([2, 0]) + bytes(30)
    assert protocol.parse_id(old)[0]["protocol"] == 2       # another version: reported as such
    assert protocol.status_text(4).startswith("a call frame was dropped for a bad CRC")


# --- the host's retry, against a Python model of the board ----------------------------------------


def _fake(depth=8, **kw):
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, depth, tolerant=True, **kw)
    link = FaultyLink(fake)
    board = Board(None, fake.lay, transport=link)
    return graph, compiler, fake, link, board


FAULTS = {"flip": flip, "drop": drop, "insert": insert}


@pytest.mark.parametrize("at", [1, 12, 27, 61])
@pytest.mark.parametrize("kind", FAULTS)
@pytest.mark.parametrize("direction", ["to_board", "from_board"])
def test_host_retries_a_damaged_frame(direction, kind, at):
    graph, compiler, fake, link, board = _fake()
    inputs = [(i, 3 * i) for i in range(40)]
    link.rearm(**{direction: FAULTS[kind](at)})
    assert board.call_many(inputs) == golden_outputs(compiler.module.add, graph, inputs)
    assert board.stats.retries >= 1 and board.stats.resyncs >= 1
    assert "link retries" in board.stats.summary()
    # still fine afterwards, and in step
    assert board.call_many([(7, 8)]) == [(15,)] and board.call(1, 2) == (3,)
    if direction == "to_board" and kind == "flip":                   # the board counted the dropped frame
        assert fake.crc_errors == 1 and board.identify()["crc_errors"] == 1


def test_host_counts_the_kinds_of_fault():
    graph, compiler, fake, link, board = _fake()
    link.rearm(from_board=flip(2))                                    # a payload byte: CRC
    board.call_many([(1, 2)] * 3)
    assert (board.stats.crc_errors, board.stats.retries) == (1, 1)
    link.rearm(from_board=flip(0))                                    # a header byte: wrong tag
    board.call_many([(1, 2)] * 3)
    assert board.stats.out_of_step == 1
    link.rearm(from_board=drop(1))                                    # a lost byte: shifts everything
    board.call_many([(1, 2)] * 3)
    assert board.stats.retries == 3 and "3 link retries" in board.stats.summary()


def test_clean_link_reports_no_retries():
    _, compiler, fake, link, board = _fake()
    assert board.call_many([(i, i) for i in range(100)]) == [(2 * i,) for i in range(100)]
    assert board.stats.summary() == "0 link retries" and fake.crc_errors == 0


def test_persistent_bad_results_raise_after_the_retry_limit():
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, 8, bad_crc=True)
    board = Board(None, fake.lay, transport=fake)
    with pytest.raises(LinkCrcError, match="failed its CRC.*still failing after 3 retries"):
        board.call_many([(1, 2), (3, 4)])
    assert board.stats.retries == 3 and board.stats.crc_errors == 4 and board.MAX_RETRIES == 3


def test_persistent_bad_call_frames_raise_after_the_retry_limit():
    _, _, fake, link, board = _fake()
    link.rearm(to_board=lambda i, b: bytes([b ^ 1 if b & 0x80 else b]))   # every call header damaged
    with pytest.raises(LinkTimeout, match="still failing after 3 retries"):
        board.call_many([(1, 2)])
    assert board.stats.retries == 3 and fake.crc_errors >= 4


def test_progress_resets_the_retry_budget():
    """A long batch may meet more than MAX_RETRIES faults as long as every retry gets somewhere."""
    graph, compiler, fake, link, board = _fake(depth=2)
    link.rearm(from_board=lambda i, b: bytes([b ^ 1]) if i % 50 == 2 else bytes([b]))   # a fault every ~10 results
    inputs = [(i, i) for i in range(120)]
    assert board.call_many(inputs) == golden_outputs(compiler.module.add, graph, inputs)
    assert board.stats.retries > board.MAX_RETRIES


def test_old_protocol_layouts_and_bitstreams_are_refused():
    graph, compiler = compile_file(EXAMPLES / "add.py")
    fake = FakeBoard(graph, compiler.module.add, 8)
    with pytest.raises(DesignMismatch, match="protocol 2.*rebuild"):
        Board(None, {**fake.lay, "protocol": 2}, transport=fake)
    with pytest.raises(DesignMismatch, match="protocol 3.*rebuild"):                  # CRC-8 bitstreams and layouts
        Board(None, {**fake.lay, "protocol": 3}, transport=fake)
    old = bytes([protocol.CMD_ID]) + protocol.MAGIC + bytes([2, 0, 0]) + bytes(40)      # a protocol-2 board's answer

    class OldBoard(FakeBoard):
        def write(self, data):
            self.chunks.append(["i", bytearray(old)])
            return len(data)

    with pytest.raises(DesignMismatch, match=f"speaks link protocol 2, this siliconize {protocol.PROTOCOL}"):
        Board(None, fake.lay, transport=OldBoard(graph, compiler.module.add, 8))
    old3 = bytearray(protocol.id_record(fake.lay))
    old3[protocol.STATUS_INDEX - 1] = 3                                    # a protocol-3 board's version byte
    OldBoard.write = lambda self, data: (self.chunks.append(["i", bytearray(old3)]), len(data))[1]
    with pytest.raises(DesignMismatch, match=f"speaks link protocol 3, this siliconize {protocol.PROTOCOL}"):
        Board(None, fake.lay, transport=OldBoard(graph, compiler.module.add, 8))


# --- the real wrapper in Verilator behind a damaging link -----------------------------------------------


@needs_sim
@pytest.mark.parametrize("direction, kind", list(itertools.product(["to_board", "from_board"], FAULTS)))
def test_simulated_board_recovers_from_a_damaged_frame(direction, kind):
    graph, compiler = compile_file(EXAMPLES / "add.py")
    lay = mojo_layout(graph, 8)
    link = FaultyLink(SimulatedBoard(graph, fifo_depth=8, timeout=0.3, board="mojo_v3"))
    board = Board(None, lay, transport=link)
    try:
        inputs = [(i, 255 - i) for i in range(50)]
        link.rearm(**{direction: FAULTS[kind](37)})                   # inside the pipelined batch
        assert board.call_many(inputs) == golden_outputs(compiler.module.add, graph, inputs)
        assert board.stats.retries >= 1
        ident = board.identify()
        if direction == "from_board":                                 # the board only ever saw good frames
            assert ident["crc_errors"] == 0 and not ident["status"] & 4
        elif kind != "drop":                                          # (a lost byte is caught by the 1 ms timeout)
            assert ident["crc_errors"] >= 1 and ident["status"] & 4
        assert board.call(200, 100) == (300,)                        # still in step
    finally:
        board.close()


@needs_sim
def test_simulated_board_persistent_fault_raises():
    graph, _ = compile_file(EXAMPLES / "add.py")
    link = FaultyLink(SimulatedBoard(graph, fifo_depth=8, timeout=0.2, board="mojo_v3"))
    board = Board(None, mojo_layout(graph, 8), transport=link)
    try:
        link.rearm(to_board=lambda i, b: bytes([b ^ 0x04 if b & 0x80 else b]))
        with pytest.raises(LinkTimeout, match="still failing after 3 retries"):
            board.call_many([(1, 2), (3, 4)])
        assert board.stats.retries == 3
        link.rearm()
        assert board.call(5, 6) == (11,)                              # and the link works again once repaired
        assert board.identify()["crc_errors"] >= 4
    finally:
        board.close()


@needs_sim
@pytest.mark.parametrize("direction, kind", [("to_board", "flip"), ("to_board", "drop"), ("from_board", "flip"),
                                             ("from_board", "drop"), ("from_board", "insert")])
def test_simulated_board_restarts_a_damaged_stream(direction, kind):
    """Streams are restarted from the start: the same outputs as the Python generator."""
    src = EXAMPLES / "rle.py"
    graph, compiler = compile_file(src)
    fn = getattr(compiler.module, graph.name)
    lay = mojo_layout(graph, 8)
    stream = max(stream_inputs(graph, 6, 4), key=len)
    link = FaultyLink(SimulatedBoard(graph, fifo_depth=8, timeout=0.3, board="mojo_v3"))
    board = Board(None, lay, transport=link)
    try:
        assert len(stream) > 8
        link.rearm(**{direction: FAULTS[kind](17)})
        assert board.stream(stream) == python_stream(fn, graph, stream)
        assert board.stats.retries >= 1
        assert board.stream(stream) == python_stream(fn, graph, stream)      # and the design is in its initial state
        assert board.stream([]) == python_stream(fn, graph, [])
    finally:
        board.close()
