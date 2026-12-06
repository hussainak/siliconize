# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The host under faults of the serial port itself, not only of the bytes (tests/test_link.py).

A port can return short reads, raise pyserial's SerialException (a USB hiccup, another program
reading the port: "device reports readiness to read but returned no data"), or vanish and come back
(the USB device re-enumerating, e.g. after a bitstream load).  Every such fault must be retried (calls
are pure) or end in one clear error line with the link statistics, never in a traceback.

The board is the Python model of the wrapper (tests/test_device.py ``FakeBoard``) behind
``FaultyLink`` (byte faults) and :class:`FlakyPort` below (port faults); `serial.Serial` is replaced
by :class:`Ports`, so the host opens, loses and reopens the fake port as it would a real one.
"""

import json
import random

import pytest
import serial

from siliconize import boards, host
from siliconize.boards import protocol
from siliconize.boards.board_sim import FaultyLink, SimulatedBoard
from siliconize.boards.mojo_loader import LoaderError
from siliconize.frontend import compile_file
from siliconize.host import Board, DesignMismatch, LinkError, LinkTimeout
from siliconize.stream import python_stream, stream_inputs
from siliconize.testbench import golden_outputs, vector_file

from .helpers import EXAMPLES, mojo_layout, needs_sim, sim_cache  # noqa: F401  (autouse fixture)
from .test_device import FakeBoard

GRAPH, COMPILER = compile_file(EXAMPLES / "add.py")
ADD = COMPILER.module.add
PORT_FAULT = "device reports readiness to read but returned no data (device disconnected or multiple access on port?)"


class FlakyPort(FaultyLink):
    """A FaultyLink that also fails as a serial port: `rng` draws short reads (probability `short`) and a
    SerialException per operation (probability `p_error`, and at the operations numbered in `fail_at`);
    :meth:`vanish` unplugs it (every operation raises OSError until it is opened again through :class:`Ports`)."""

    def __init__(self, inner, rng=None, short=0.0, p_error=0.0, fail_at=(), **faults):
        super().__init__(inner, **faults)
        self.rng, self.short, self.p_error, self.fail_at = rng or random.Random(0), short, p_error, fail_at
        self.gone = False
        self.timeout = None           # set by the host (as on a pyserial port)
        self.ops = 0                  # operations (write, read, in_waiting, reset_input_buffer)
        self.errors = 0               # SerialExceptions raised

    def _op(self):
        self.ops += 1
        if self.gone:
            raise serial.SerialException(5, "Input/output error")
        if self.ops in self.fail_at or self.p_error and self.rng.random() < self.p_error:
            self.errors += 1
            raise serial.SerialException(PORT_FAULT)

    def write(self, data):
        self._op()
        return super().write(data)

    def read(self, n):
        self._op()
        if self.short and self.rng.random() < self.short:
            n = self.rng.randint(0, n)
        return super().read(n)

    @property
    def in_waiting(self):
        self._op()
        return FaultyLink.in_waiting.fget(self)

    def reset_input_buffer(self):
        self._op()
        super().reset_input_buffer()

    def vanish(self):
        self.gone = True


class Ports:
    """Stands in for `serial.Serial`: opening gives `port` (plugged back in), except that the next
    `missing` opens fail as for a device that is not there (yet)."""

    def __init__(self, port, missing=0):
        self.port, self.missing, self.opens = port, missing, 0

    def __call__(self, name, baudrate=None, timeout=None):
        if self.missing:
            self.missing -= 1
            raise serial.SerialException(2, f"could not open port {name}: [Errno 2] No such file or directory")
        self.opens += 1
        self.port.gone, self.port.timeout = False, timeout
        return self.port


def _setup(monkeypatch, depth=8, missing=0, pyserial=False, **port):
    """A FakeBoard behind a FlakyPort that `serial.Serial` opens; `pyserial`: the host treats it as a real
    pyserial port (short read timeouts while it waits for results, flushes, a silence budget)."""
    fake = FakeBoard(GRAPH, ADD, depth, tolerant=True)
    fake.depth = 1 << 30           # duplicated call frames may overfill the model's FIFO; the host is not at fault
    link = FlakyPort(fake, **port)
    ports = Ports(link, missing)
    monkeypatch.setattr(serial, "Serial", ports)
    monkeypatch.setattr(Board, "REOPEN_TIMEOUT", 2.0)
    monkeypatch.setattr(host, "_is_pyserial", lambda ser: pyserial and isinstance(ser, FlakyPort))
    return fake, link, ports


def _inputs(rng, n=120):
    return [(rng.randrange(256), rng.randrange(256)) for _ in range(n)]


# --- each fault that used to end in a traceback ---------------------------------------------------


@pytest.mark.parametrize("at", [5, 6, 7, 40, 41, 42, 43])        # writes, reads and in_waiting checks
def test_a_serial_exception_during_a_batch_is_retried(monkeypatch, at):
    fake, link, ports = _setup(monkeypatch)
    board = Board("/dev/fake", fake.lay)
    link.fail_at, link.ops = {at}, 0
    inputs = _inputs(random.Random(1))
    assert board.call_many(inputs) == golden_outputs(ADD, GRAPH, inputs)
    assert link.errors == 1 and board.stats.port_errors == 1 and board.stats.retries == 1
    assert ports.opens == 2 and "1 serial-port faults" in board.stats.summary()          # reopened


def test_a_serial_exception_while_resynchronising_is_retried(monkeypatch):
    """The fault hits the IDENTIFY of the resynchronisation after a first fault (was: a traceback)."""
    fake, link, ports = _setup(monkeypatch)
    board = Board("/dev/fake", fake.lay)
    link.rearm(from_board=lambda i, b: bytes([b ^ 1]) if i == 6 else bytes([b]))     # a damaged result ...
    real = board.identify

    def identify(*a, **k):                                                            # ... then a port fault
        if board.stats.resyncs == 1 and not link.errors:
            link.errors += 1
            raise serial.SerialException(PORT_FAULT)
        return real(*a, **k)

    monkeypatch.setattr(board, "identify", identify)
    inputs = _inputs(random.Random(2))
    assert board.call_many(inputs) == golden_outputs(ADD, GRAPH, inputs)
    assert (board.stats.crc_errors, board.stats.port_errors, board.stats.retries) == (1, 1, 2)


def test_a_silent_board_while_resynchronising_is_a_link_timeout(monkeypatch):
    """A board that stops answering mid-run fails its resynchronising IDENTIFY: that is a link fault,
    retried and then raised as LinkTimeout (was: DesignMismatch, "not an siliconize design", a traceback)."""
    fake, link, ports = _setup(monkeypatch)
    board = Board("/dev/fake", fake.lay, id_timeout=0.2)
    link.rearm(from_board=lambda i, b: b"" if i >= 10 else bytes([b]))
    with pytest.raises(LinkTimeout, match="still failing after 3 retries") as exc:
        board.call_many(_inputs(random.Random(3)))
    assert exc.value.link_stats is board.stats and board.stats.timeouts == board.stats.retries + 1 >= 4
    link.rearm()
    assert board.call(200, 100) == (300,)                    # the link works again once repaired


def test_a_damaged_protocol_byte_in_the_identity_record_is_asked_again(monkeypatch):
    """The record's version byte has no CRC (another version's record has an unknown length): a damaged
    one must be asked for again, not reported as a board of another protocol version."""
    fake, link, ports = _setup(monkeypatch, from_board=lambda i, b: bytes([b ^ 4]) if i == 7 else bytes([b]))
    board = Board("/dev/fake", fake.lay)
    assert board.identity["protocol"] == protocol.PROTOCOL and board.call(1, 2) == (3,)
    old = bytes([protocol.CMD_ID]) + protocol.MAGIC + bytes([2, 0, 0]) + bytes(40)   # a real protocol-2 board ...
    fake2 = FakeBoard(GRAPH, ADD, 8)
    fake2.write = lambda data: fake2.chunks.append(["i", bytearray(old)]) if protocol.CMD_ID in data else None
    with pytest.raises(DesignMismatch, match="link protocol 2"):                     # ... is still refused
        Board(None, fake2.lay, transport=fake2)


def test_the_port_vanishes_and_comes_back(monkeypatch):
    """The USB device drops off the bus mid-batch and re-enumerates: the host reopens it and goes on."""
    fake, link, ports = _setup(monkeypatch)
    board = Board("/dev/fake", fake.lay)
    link.rearm(from_board=lambda i, b: (link.vanish(), ports.__setattr__("missing", 3), bytes([b]))[-1]
               if i == 100 else bytes([b]))
    inputs = _inputs(random.Random(4))
    assert board.call_many(inputs) == golden_outputs(ADD, GRAPH, inputs)
    assert board.stats.port_errors == 1 and ports.opens == 2 and ports.missing == 0


def test_the_port_is_missing_for_a_moment_when_opened(monkeypatch):
    """Right after a bitstream load the port may not be back yet: opening waits for it."""
    fake, link, ports = _setup(monkeypatch, missing=4)
    board = Board("/dev/fake", fake.lay)
    assert board.call(7, 8) == (15,) and ports.opens == 1


def test_a_port_gone_for_good_raises_the_port_error(monkeypatch):
    fake, link, ports = _setup(monkeypatch)
    board = Board("/dev/fake", fake.lay)
    monkeypatch.setattr(Board, "REOPEN_TIMEOUT", 0.2)
    link.vanish()
    ports.missing = 10 ** 6
    with pytest.raises(serial.SerialException, match="could not open port.*still failing after 3 retries") as exc:
        board.call_many([(1, 2)])
    assert exc.value.link_stats.port_errors == 4


# --- randomized: every fault is retried, or ends in a clean link error ---------------------------------


@pytest.mark.parametrize("pyserial", [False, True], ids=["transport", "pyserial"])
@pytest.mark.parametrize("seed", range(16))
def test_random_port_faults_end_in_right_results_or_a_clean_error(monkeypatch, seed, pyserial):
    """Short reads, SerialExceptions, bit flips (which the CRC always catches) and an unplugged port, at
    random: the results are right, or a link error is raised after the retries; never anything else."""
    rng = random.Random(seed)
    p_flip = rng.choice([0.0, 0.002, 0.01])
    fake, link, ports = _setup(monkeypatch, rng=rng, short=rng.choice([0.0, 0.3, 0.8]),
                               p_error=rng.choice([0.0, 0.002, 0.01]), pyserial=pyserial)
    board = Board("/dev/fake", fake.lay, id_timeout=0.4, timeout=0.2)
    gone_at = rng.randrange(2000) if rng.random() < 0.5 else -1

    def damage(i, b):
        if i == gone_at:
            link.vanish()
            ports.missing = rng.randrange(4)
        return bytes([b ^ (1 << rng.randrange(8))]) if rng.random() < p_flip else bytes([b])

    link.rearm(to_board=damage, from_board=damage)
    for _ in range(2):
        inputs = _inputs(rng)
        try:
            assert board.call_many(inputs) == golden_outputs(ADD, GRAPH, inputs)
        except (LinkError, OSError) as exc:          # OSError: LinkTimeout and the port's SerialException
            assert "still failing after 3 retries" in str(exc) and exc.link_stats is board.stats
    link.rearm()
    link.p_error = 0
    assert board.call_many([(1, 2), (3, 4)]) == [(3,), (7,)]       # fine again once the faults stop


@pytest.mark.parametrize("seed", range(16))
def test_random_byte_loss_and_insertion_never_end_in_a_traceback(monkeypatch, seed):
    """Lost, doubled and inserted bytes in both directions (with short reads): only link errors escape.

    The results are not compared: a lost or inserted byte shifts a frame, which the CRC-16 misses one
    time in 65536 (a limit of the protocol, not of the host); see the module docstring of test_link.py."""
    rng = random.Random(1000 + seed)
    p = rng.choice([0.002, 0.01, 0.03])
    fake, link, ports = _setup(monkeypatch, rng=rng, short=0.3)
    board = Board("/dev/fake", fake.lay, id_timeout=0.4)

    def damage(i, b):
        if rng.random() >= p:
            return bytes([b])
        return rng.choice([b"", bytes([b, b]), bytes([rng.randrange(256), b]), bytes([b ^ 0x10])])

    link.rearm(to_board=damage, from_board=damage)
    inputs = _inputs(rng)
    try:
        assert len(board.call_many(inputs)) == len(inputs)
    except (LinkError, OSError) as exc:
        assert "still failing after 3 retries" in str(exc)
    link.rearm()
    assert board.call(9, 9) == (18,)


# --- python -m siliconize.host: one error line, never a traceback ---------------------------------------


@pytest.fixture
def layout(tmp_path):
    fake = FakeBoard(GRAPH, ADD, 8)
    inputs = _inputs(random.Random(5), 200)
    (tmp_path / "add_vectors.hex").write_text(vector_file(GRAPH, inputs, golden_outputs(ADD, GRAPH, inputs)))
    (tmp_path / "add_board.json").write_text(json.dumps({**fake.lay, "golden_vectors": "add_vectors.hex"}))
    (tmp_path / "top.bin").write_bytes(bytes(2000))
    return tmp_path


def test_main_after_a_load_that_re_enumerates_the_port(monkeypatch, capsys, layout):
    fake, link, ports = _setup(monkeypatch)

    def load(board, bitstream, port, flash=False, progress=None):
        link.vanish()
        ports.missing = 5                         # the port is gone for half a second after the load

    monkeypatch.setattr(boards, "load_bitstream", load)
    code = host.main([str(layout / "add_board.json"), "--port", "/dev/fake", "--load", str(layout / "top.bin")])
    out = capsys.readouterr().out
    assert code == 0 and "PASS: 200/200" in out, out


def test_main_reports_a_lost_port_in_one_line(monkeypatch, capsys, layout):
    fake, link, ports = _setup(monkeypatch)
    monkeypatch.setattr(Board, "REOPEN_TIMEOUT", 0.2)
    link.rearm(from_board=lambda i, b: (link.vanish(), ports.__setattr__("missing", 10 ** 6), bytes([b]))[-1]
               if i == 200 else bytes([b]))
    code = host.main([str(layout / "add_board.json"), "--port", "/dev/fake"])
    err = capsys.readouterr().err
    assert code == 2 and err.count("\n") == 1 and "Traceback" not in err, err
    assert err.startswith("error: serial port /dev/fake: SerialException: [Errno 2] could not open port") and \
        "still failing after 3 retries" in err and "5 serial-port faults" in err, err     # the loss, 4 reopens


def test_main_reports_a_link_fault_in_one_line(monkeypatch, capsys, layout):
    fake, link, ports = _setup(monkeypatch)
    link.rearm(to_board=lambda i, b: bytes([b ^ 1 if b & 0x80 else b]) if i > 20 else bytes([b]))
    code = host.main([str(layout / "add_board.json"), "--port", "/dev/fake"])
    err = capsys.readouterr().err
    assert code == 2 and err.count("\n") == 1 and err.startswith("error: board answered"), err
    assert "still failing after 3 retries" in err and "4 link retries (0 CRC, 5 timeout" in err, err


def test_main_reports_a_loader_error_in_one_line(monkeypatch, capsys, layout):
    def load(*a, **k):
        raise LoaderError("Mojo bootloader: expected b'R' after the load command, got b'\\x00' (attempt 1 of 3)")

    monkeypatch.setattr(boards, "load_bitstream", load)
    code = host.main([str(layout / "add_board.json"), "--port", "/dev/fake", "--load", str(layout / "top.bin")])
    err = capsys.readouterr().err
    assert code == 2 and err == "error: Mojo bootloader: expected b'R' after the load command, got b'\\x00' " \
        "(attempt 1 of 3)\n", err


@needs_sim
@pytest.mark.parametrize("at", [3, 10])     # (each chunk: a write, then reads until its PING answer)
def test_a_serial_exception_restarts_a_stream_on_the_simulated_board(at):
    """Streams (stateful) are restarted after a port fault, on the real wrapper in Verilator."""
    graph, compiler = compile_file(EXAMPLES / "rle.py")
    fn = getattr(compiler.module, graph.name)
    stream = max(stream_inputs(graph, 6, 4), key=len)
    link = FlakyPort(SimulatedBoard(graph, fifo_depth=8, timeout=0.3, board="mojo_v3"))
    board = Board(None, mojo_layout(graph, 8), transport=link)
    try:
        link.fail_at, link.ops = {at}, 0
        assert board.stream(stream) == python_stream(fn, graph, stream)
        assert link.errors == 1 and board.stats.port_errors == 1 and board.stats.retries == 1
        assert board.stream(stream) == python_stream(fn, graph, stream)
    finally:
        board.close()


def test_mojo_load_retries_after_a_stray_byte_from_the_running_design(monkeypatch, tmp_path, capsys):
    """A pin design still driving the serial line can put a byte where the bootloader's b'R' answer belongs:
    the loader reboots and repeats the documented sequence instead of failing (seen once in hw_regress)."""
    import serial

    from siliconize.boards import mojo_loader

    answers = [b"\x03", b"R", b"O", b"D"]
    written = []

    class FakeSerial:
        dtr = True

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def reset_input_buffer(self):
            pass

        def write(self, b):
            written.append(bytes(b))

        def read(self, n):
            return answers.pop(0)

    monkeypatch.setattr(serial, "Serial", FakeSerial)
    monkeypatch.setattr(mojo_loader.time, "sleep", lambda s: None)
    bit = tmp_path / "x.bin"
    bit.write_bytes(bytes(5000))
    mojo_loader.load(bit, "fake")
    assert not answers and written[:2] == [b"R", b"R"]
    assert "got b'\\x03' instead of b'R'" in capsys.readouterr().err


def _fake_mojo(monkeypatch, tmp_path, answers):
    import serial

    from siliconize.boards import mojo_loader

    written, flushes = [], []

    class FakeSerial:
        dtr = True

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def reset_input_buffer(self):
            flushes.append(len(written))

        def write(self, b):
            written.append(bytes(b))

        def read(self, n):
            return answers.pop(0) if answers else b""

    monkeypatch.setattr(serial, "Serial", FakeSerial)
    monkeypatch.setattr(mojo_loader.time, "sleep", lambda s: None)
    bit = tmp_path / "x.bin"
    bit.write_bytes(bytes(5000))
    return mojo_loader, bit, written, flushes


def test_mojo_load_retries_after_a_stray_byte_where_the_o_belongs(monkeypatch, tmp_path, capsys):
    """After concurrent_echo three loads got a stray byte instead of b'O' (M16.26): the handshake is repeated."""
    answers = [b"R", b"\x07", b"R", b"O", b"D"]
    loader, bit, written, flushes = _fake_mojo(monkeypatch, tmp_path, answers)
    loader.load(bit, "fake")
    assert not answers
    assert written[:4] == [b"R", (5000).to_bytes(4, "little"), b"R", (5000).to_bytes(4, "little")]
    assert 1 in flushes  # pending input dropped between 'R' and the length
    assert "instead of b'O' after the length" in capsys.readouterr().err


def test_mojo_load_still_reports_a_real_length_error(monkeypatch, tmp_path):
    answers = [b"R", b"\x07"] * 3
    loader, bit, written, _ = _fake_mojo(monkeypatch, tmp_path, answers)
    with pytest.raises(loader.LoaderError, match=r"expected b'O' after the length, got b'\\x07' \(attempt 3 of 3"):
        loader.load(bit, "fake")
    assert all(len(w) <= 4 for w in written)  # no bitstream byte was sent


def test_mojo_load_failure_after_the_bitstream_is_not_retried(monkeypatch, tmp_path):
    answers = [b"R", b"O", b"X"]
    loader, bit, written, _ = _fake_mojo(monkeypatch, tmp_path, answers)
    with pytest.raises(loader.LoaderError, match="expected b'D' after the bitstream"):
        loader.load(bit, "fake")
