# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Run a compiled design on a real board over USB serial and check it against Python.

    python -m siliconize.host build/add_board.json --port <port>            # verify golden vectors
    python -m siliconize.host build/add_board.json --port <port> --call 200 100
    python -m siliconize.host build/add_board.json --port <port> --load build/ise/<board>_top.bin
    python -m siliconize.host build/add_board.json --port sim --source examples/add.py   # simulated board

Fixed-point ports (layout fields with a "frac" entry) carry raw integers; with
--call they take and print decimal values (inputs rounded to nearest, ties to even).  Float ports ("float":
[E, M]) carry the bit pattern; with --call they take and print decimal numbers (`inf`, `nan`) of that format.

Calls are pipelined: :meth:`Board.call_many` writes input frames back to back and reads the
results as they arrive, keeping at most ``window`` frames outstanding.  The window is the
host's *credit*: it equals the board wrapper's FIFO depth (``fifo_depth`` in the layout JSON),
so the FPGA's input and output FIFOs can never overflow.  A layout without ``fifo_depth`` (an
older bitstream) falls back to one frame at a time.

Before any call the host asks the board which design it holds (link protocol 4, see
siliconize/boards/protocol.py) and refuses to run if the answer does not match the layout's
``design_hash`` (a stale or wrong bitstream); ``--no-verify`` overrides, ``--identify`` only asks.

Link integrity: every frame carries a CRC-16.  The host checks every result (CRC, then the echoed tag)
and the FPGA drops and counts call frames with a bad CRC.  Calls are pure functions, so when a result
is bad, wrong or missing (a timeout) the host resynchronises (IDENTIFY is a barrier: stale bytes are
discarded) and re-sends every call whose result was not yet verified; after ``MAX_RETRIES`` (3)
attempts in a row without progress it raises.  An error of the serial port itself (pyserial's
SerialException or another OSError: a USB hiccup, the device re-enumerating, another program reading
the port) is a link fault too: the host reopens the port it opened (waiting up to ``REOPEN_TIMEOUT``
for the device to come back) and retries.  Streams are stateful: a failed stream is restarted
from its first element, after ending whatever the design was in the middle of with an end marker,
and the board's CRC error counter must not have moved during a stream (a dropped input frame is
invisible otherwise).  ``Board.stats`` counts retries, CRC errors, resyncs, ...

Stream designs (layout ``"stream": true``, siliconize.stream): :meth:`Board.stream` sends one whole
stream, one frame per element plus an end-marker frame (the end flag follows the fields), and
reads output frames (tagged with a running count) up to the design's end marker.  Outputs do not
pair with inputs, so the credit works in chunks: at most ``window`` frames, then a PING, whose
answer (a barrier) means the chunk has been consumed and every output before it sent.  The
golden check runs the layout's ``golden_streams`` file (``--stream 1 2 3`` streams given values).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .boards import protocol
from .boards.mojo_loader import LoaderError


def pack_word(values, fields) -> int:
    """Pack values into one integer: first field in the least significant bits."""
    word = 0
    for v, f in zip(values, fields):
        word |= (int(v) & ((1 << f["width"]) - 1)) << f["offset"]
    return word


def unpack_word(word: int, fields) -> tuple[int, ...]:
    out = []
    for f in fields:
        v = (word >> f["offset"]) & ((1 << f["width"]) - 1)
        if f["signed"] and v >> (f["width"] - 1):
            v -= 1 << f["width"]
        out.append(v)
    return tuple(out)


def field_format(f: dict):
    """The FixedType / FloatType of a layout field, or None for an integer field."""
    if "float" in f:
        from .floats import FloatType

        return FloatType(*f["float"], fn=f.get("fn", False))
    if "frac" not in f:
        return None
    from .fixed import FixedType

    return FixedType(f["width"] - f["frac"], f["frac"], f["signed"])


def parse_arg(text: str, f: dict) -> int:
    """A --call argument as the raw field value (decimals allowed for fixed-point fields; a float field takes
    any number, `inf` and `nan`, and is rounded to its format)."""
    fmt = field_format(f)
    if fmt is None:
        return int(text)
    return fmt.raw_of(int(text) if text.lstrip("+-").isdigit() and "float" not in f else float(text))


def show(raw: int, f: dict) -> str:
    fmt = field_format(f)
    return str(raw) if fmt is None else str(fmt.from_raw(raw))


def pack(values, fields, nbytes) -> bytes:
    return pack_word(values, fields).to_bytes(nbytes, "little")


def unpack(data: bytes, fields) -> tuple[int, ...]:
    return unpack_word(int.from_bytes(data, "little"), fields)


def read_golden(path: Path, lay: dict):
    """Vectors file: per line, inputs then outputs packed MSB-first (see testbench.vector_file)."""
    fields = lay["inputs"] + lay["outputs"]
    vectors = []
    for line in path.read_text().split():
        word = int(line, 16)
        vals = []
        for f in reversed(fields):
            v = word & ((1 << f["width"]) - 1)
            word >>= f["width"]
            if f["signed"] and v >> (f["width"] - 1):
                v -= 1 << f["width"]
            vals.append(v)
        vals.reverse()
        n = len(lay["inputs"])
        vectors.append((tuple(vals[:n]), tuple(vals[n:])))
    return vectors


class LinkTimeout(TimeoutError):
    pass


def _is_pyserial(obj) -> bool:
    try:
        import serial
    except ImportError:
        return False
    return isinstance(obj, serial.SerialBase)


class LinkError(RuntimeError):
    """The board's answers are out of step with the calls (wrong tag, garbage): results unusable."""


class LinkCrcError(LinkError):
    """A result frame (or a stream, see the board's CRC error counter) failed its CRC check."""


@dataclass
class LinkStats:
    """What the link did since the board was opened: nonzero counts are worth looking at."""

    retries: int = 0           # times a batch (or stream) was re-sent
    crc_errors: int = 0        # faults: result frames with a bad CRC, or a stream during which the board dropped frames
    timeouts: int = 0          # faults: results that never came
    out_of_step: int = 0       # faults: wrong header byte / tag, stray bytes
    port_errors: int = 0       # faults: the serial port itself failed (SerialException / OSError)
    resyncs: int = 0           # IDENTIFY barriers to get back in step
    fpga_crc_errors: int = 0   # call frames the board itself has dropped for a bad CRC (its counter, last identify)

    def summary(self) -> str:
        text = f"{self.retries} link retries"
        if self.retries or self.fpga_crc_errors:
            text += (f" ({self.crc_errors} CRC, {self.timeouts} timeout, {self.out_of_step} out-of-step, "
                     f"{self.port_errors} serial-port faults; "
                     f"{self.resyncs} resyncs; the board dropped {self.fpga_crc_errors} call frame(s) for a bad CRC)")
        return text


class DesignMismatch(RuntimeError):
    """The board does not hold the design the host expects (or cannot say which one it holds)."""


class Board:
    """The UART bridge of a board wrapper (link protocol: siliconize/boards/protocol.py).

    `transport` is anything with pyserial's ``write``, ``read(n)`` (blocking up to the timeout),
    ``in_waiting``, ``reset_input_buffer`` and ``close``; by default a pyserial port is opened.

    On opening, the board is asked which design it holds (IDENTIFY); unless ``verify=False`` the
    answer must match the layout's ``design_hash``, frame sizes and FIFO depth, or
    :class:`DesignMismatch` is raised and nothing is run.  A layout without ``protocol`` (a
    bitstream from an older siliconize, raw frames without identity) is refused unless
    ``verify=False``; it then runs with the old raw framing.  Layouts of protocols 2 and 3 (no CRC, CRC-8) are
    refused: rebuild and reload the bitstream.
    """

    MAX_RETRIES = 3      # attempts in a row without progress before a link fault is raised
    REOPEN_TIMEOUT = 5.0  # seconds to wait for a serial port that is missing (re-enumerating) or failing

    def __init__(self, port: str | None, lay: dict, timeout: float = 1.0, transport=None,
                 window: int | None = None, verify: bool = True, id_timeout: float = 2.0):
        self.lay = lay
        self.id_timeout = id_timeout
        self.protocol = lay.get("protocol", 1)
        if self.protocol == 1 and verify:
            raise DesignMismatch(
                f"the layout for {lay.get('top', '?')} has no design identity (made by an older siliconize, "
                "protocol 1), so the loaded bitstream cannot be verified; rebuild it with this siliconize, "
                "or pass verify=False (--no-verify) to run it unverified")
        if self.protocol > protocol.PROTOCOL:
            raise DesignMismatch(f"layout uses link protocol {self.protocol}; this siliconize speaks "
                                 f"{protocol.PROTOCOL} (upgrade siliconize)")
        if 1 < self.protocol < protocol.PROTOCOL:
            raise DesignMismatch(f"the layout for {lay.get('top', '?')} is for link protocol {self.protocol} (an "
                                 f"older frame check); this siliconize speaks {protocol.PROTOCOL}: rebuild the design "
                                 "with this siliconize and load the new bitstream")
        self.port, self.timeout = (port, timeout) if transport is None else (None, None)
        self.ser = transport or self._open_port()
        depth = lay.get("fifo_depth", 1)
        self.window = max(1, min(depth, window) if window else depth)
        if self.protocol >= 2:
            self.window = min(self.window, protocol.MAX_TAGS - 1)
        self._tag = 0
        self._stray_pongs = 0           # answers to earlier PINGs still to come (skipped)
        self.identity = None
        self.stats = LinkStats()
        if self.protocol >= 2:
            try:
                self.identity = self._with_retries(self.identify, lambda: 0)
                if verify:
                    self.check_identity(self.identity)
                if lay.get("stream"):
                    self._with_retries(self._stream_sync, lambda: 0)
            except BaseException:
                self.close()
                raise

    def _open_port(self):
        """Open the serial port `self.port`, waiting up to REOPEN_TIMEOUT for it to appear (a USB
        device that re-enumerates is missing for a moment)."""
        import serial  # pyserial

        deadline = time.monotonic() + self.REOPEN_TIMEOUT
        while True:
            try:
                ser = serial.Serial(self.port, baudrate=self.lay.get("baud", 500000), timeout=self.timeout)
                break
            except OSError:              # SerialException: missing, busy or failing
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
        time.sleep(0.1)
        ser.reset_input_buffer()
        return ser

    # -- identity ------------------------------------------------------------------
    def identify(self, timeout: float | None = None) -> dict:
        """Ask the board which design it holds.  Also a barrier: every byte the board sent before
        its answer (results of earlier calls) is discarded.  A reply that does not arrive, or fails
        its CRC, is asked for again (MAX_RETRIES times, within `timeout`).

        If the board goes quiet before the record is complete, PINGs release data a USB bridge
        may be withholding (see :data:`FLUSH_AFTER`); their one-byte answers follow the record."""
        total = self.id_timeout if timeout is None else timeout
        self._id_seen = 0
        ident = None
        for attempt in range(self.MAX_RETRIES + 1):
            if attempt:
                time.sleep(self.QUIET)         # a partial frame the board is waiting for times out
            ident = self._identify_once(total / (self.MAX_RETRIES + 1))
            if ident is not None and ident["protocol"] == protocol.PROTOCOL:
                self.stats.fpga_crc_errors = ident["crc_errors"]
                return ident
            # (another protocol's record is asked for again: its version byte has no CRC, it may be damaged)
        if ident is not None:
            raise DesignMismatch(
                f"the board speaks link protocol {ident['protocol']}, this siliconize {protocol.PROTOCOL}: it "
                "was built by another siliconize version; rebuild the design and load the new bitstream")
        what = f"{self._id_seen} byte(s) that are not an identity record" if self._id_seen else "nothing"
        raise DesignMismatch(
            f"the board did not identify itself (it sent {what}): the loaded bitstream is not an "
            f"siliconize design with link protocol {protocol.PROTOCOL} (an older siliconize build, another "
            "design, no bitstream loaded, or the wrong port?)")

    def _identify_once(self, timeout: float) -> dict | None:
        pings = 0
        with self._short_reads():
            self.ser.write(bytes([protocol.CMD_ID]))
            buf = bytearray()
            deadline = time.monotonic() + timeout
            while True:
                ident, end = protocol.parse_id(bytes(buf))
                if ident is not None:
                    if ident["protocol"] != protocol.PROTOCOL:
                        return ident         # another protocol's record: its length is unknown
                    break
                if time.monotonic() > deadline:
                    self._id_seen = len(buf)
                    return None
                data = self.ser.read(max(1, self.ser.in_waiting))
                buf += data
                if not data and pings < self.MAX_FLUSHES:
                    self.ser.write(bytes([protocol.CMD_PING]))
                    pings += 1
            # Only answers to our PINGs may follow the record (they come after it: barrier); the
            # ones still on their way are skipped by the next call.
            tail = bytes(buf[end:])
            if tail != bytes([protocol.CMD_PING]) * len(tail) or len(tail) > pings:
                raise LinkError(f"unexpected byte(s) {tail!r} after the board's identity record "
                                f"({pings} PING answer(s) expected)")
            self._stray_pongs = pings - len(tail)
        return ident

    def check_identity(self, ident: dict):
        lay = self.lay
        want = {"design_hash": lay.get("design_hash"), "in_bytes": lay["in_bytes"], "out_bytes": lay["out_bytes"],
                "fifo_depth": lay.get("fifo_depth", 1), "protocol": self.protocol}
        diffs = [f"{k} {ident[k]} (expected {v})" for k, v in want.items() if ident[k] != v]
        got_fns = [(f["name"], f["design_hash"]) for f in ident.get("functions", [])]
        want_fns = [(f["name"], f["design_hash"]) for f in lay.get("functions", [])]
        if got_fns != want_fns:
            diffs.append(f"functions {[n for n, _ in got_fns]} (expected {[n for n, _ in want_fns]})")
        if diffs:
            board = f"`{ident['top']}` (design hash {ident['design_hash']})"
            if got_fns:
                board = f"the bundle {board} of {', '.join(n for n, _ in got_fns)}"
            raise DesignMismatch(
                f"the board holds {board}, not `{lay['top']}` (design hash {lay.get('design_hash')}): "
                + ", ".join(diffs) + ". Load the right bitstream (rebuild it if the source changed), "
                "or pass verify=False (--no-verify) to run anyway")

    # -- calls ---------------------------------------------------------------------
    # The Mojo's USB-serial firmware does not end a transfer with a zero-length packet, so when
    # exactly a multiple of 64 bytes (one full USB packet) is waiting, the PC's driver holds it
    # back until more data arrives (found on real hardware: a burst of 64 one-byte results came
    # back as 0 bytes, and one more frame released all 65).  If the board goes quiet while
    # answers are outstanding, the host sends a flush: a PING (one-byte answer that
    # is skipped), or for protocol-1 bitstreams an extra side-effect-free call of the pure
    # design whose result is recognised by position and discarded.
    QUIET = 0.005        # seconds of silence after which the board has dropped a partial frame (it waits ~1 ms)
    FLUSH_AFTER = 0.05   # seconds of silence before a flush (real serial ports)
    MAX_FLUSHES = 3      # per stall; after that it is a real timeout

    @contextlib.contextmanager
    def _short_reads(self):
        """On a real serial port, read with a FLUSH_AFTER timeout (to notice a stall quickly).
        Nested uses (an IDENTIFY inside a retried attempt) keep the port's own timeout as the budget."""
        if not _is_pyserial(self.ser) or getattr(self, "_port_timeout", None) is not None:
            yield
            return
        saved = self._port_timeout = self.ser.timeout
        self.ser.timeout = self.FLUSH_AFTER
        try:
            yield
        finally:
            self._port_timeout = None
            self.ser.timeout = saved

    def call(self, *args: int) -> tuple[int, ...]:
        return self.call_many([args])[0]

    def call_many(self, arg_list) -> list[tuple[int, ...]]:
        """Pipelined calls: results in order, never more than `window` frames in flight.

        Link faults (a result with a bad CRC or tag, or none) are retried: resynchronise, then
        re-send every call whose result is not yet verified, up to MAX_RETRIES times in a row
        without any new verified result; then the fault is raised."""
        if not arg_list:
            return []
        try:
            if self.protocol == 1:
                with self._short_reads():
                    return self._call_many_v1(arg_list)
            lay = self.lay
            tags = [(self._tag + i) % protocol.MAX_TAGS for i in range(len(arg_list))]
            frames = [protocol.frame(0x80 | t, pack(a, lay["inputs"], lay["in_bytes"])) for t, a in zip(tags, arg_list)]
            results: list[tuple[int, ...]] = []
            self._with_retries(lambda: self._call_frames(frames, tags, results), lambda: len(results))
            self._tag = (self._tag + len(arg_list)) % protocol.MAX_TAGS
            return results
        except BaseException:
            self.resync()
            raise

    def _with_retries(self, attempt, progress):
        """Run `attempt()`; on a link fault resynchronise and run it again, until it returns or
        MAX_RETRIES attempts in a row have not advanced `progress()`.  A link fault is a LinkError,
        a LinkTimeout or an error of the serial port (an OSError, such as pyserial's SerialException:
        the port is reopened); a resynchronisation that fails is one, too."""
        failures, fault = 0, None
        while True:
            before = progress()
            try:
                if fault is not None:
                    self._resync(reopen=_is_port_error(fault))
                with self._short_reads():
                    return attempt()
            except (LinkError, OSError) as exc:
                if isinstance(exc, LinkCrcError):
                    self.stats.crc_errors += 1
                elif isinstance(exc, LinkTimeout):
                    self.stats.timeouts += 1
                elif _is_port_error(exc):
                    self.stats.port_errors += 1
                else:
                    self.stats.out_of_step += 1
                failures = 0 if progress() > before else failures + 1
                if failures > self.MAX_RETRIES:
                    err = type(exc)(f"{exc} [still failing after {self.MAX_RETRIES} retries]")
                    err.link_stats = self.stats          # for the error report (siliconize.host's main)
                    raise err from exc
                self.stats.retries += 1
                fault = exc

    def _silence_budget(self) -> float:
        """How long the board may stay silent (while flushes are tried) before it is a timeout."""
        if _is_pyserial(self.ser):
            return getattr(self, "_port_timeout", None) or 1.0
        return 0.0       # other transports' reads already block for their own timeout

    def _call_frames(self, frames, tags, results):
        """One attempt: send the frames for the calls after the verified `results`, append the
        verified results as they arrive (hence the order check and CRC check of every frame)."""
        lay = self.lay
        nres = lay["out_bytes"] + 1 + protocol.CRC_BYTES     # tag, payload, CRC
        n = len(frames)
        buf = bytearray()
        sent = len(results)
        pings: list[int] = []         # per PING not yet answered: calls sent before it
        flushes, quiet_since = 0, None
        budget = self._silence_budget()
        while len(results) < n:
            credit = self.window - (sent - len(results))
            if credit > 0 and sent < n:
                k = min(credit, n - sent)
                self.ser.write(b"".join(frames[sent:sent + k]))
                sent += k
            outstanding = (sent - len(results)) * nres - len(buf)
            data = self.ser.read(max(1, min(outstanding, self.ser.in_waiting)))
            buf += data
            while buf:
                if buf[0] == protocol.CMD_PING:                       # answer to a flush PING
                    del buf[:1]
                    if self._stray_pongs:                     # an earlier PING's answer
                        self._stray_pongs -= 1
                        continue
                    before = pings.pop(0) if pings else 0
                    if len(results) < before:     # PING is a barrier: those results are lost
                        raise LinkTimeout(
                            f"board answered {len(results)} of {n} calls, then {len(buf)} of {nres} bytes "
                            "(results were lost: is the bitstream loaded, for this design, and the port right?)")
                    continue
                expected = 0x80 | tags[len(results)]
                if buf[0] != expected:
                    raise LinkError(
                        f"result {len(results)} of {n} has header byte {buf[0]:#04x}, expected the call's "
                        f"tag {expected:#04x}: the link is out of step (results discarded)")
                if len(buf) < nres:
                    break
                if protocol.crc16(buf[:nres]):
                    raise LinkCrcError(f"result {len(results)} of {n} (tag {expected:#04x}) failed its CRC check: "
                                       "a byte was lost, added or changed on the link")
                results.append(unpack(bytes(buf[1:nres - protocol.CRC_BYTES]), lay["outputs"]))
                del buf[:nres]
            if data:
                quiet_since, flushes = None, 0
                continue
            now = time.monotonic()
            quiet_since = quiet_since or now
            if flushes >= self.MAX_FLUSHES and now - quiet_since >= budget:
                raise LinkTimeout(
                    f"board answered {len(results)} of {n} calls, then {len(buf)} of {nres} bytes "
                    "(is the bitstream loaded, for this design, and the port right?)")
            if flushes < self.MAX_FLUSHES:
                self.ser.write(bytes([protocol.CMD_PING]))
                pings.append(sent)
                flushes += 1
        self._stray_pongs += len(pings)     # answers still on their way: the next call skips them

    # -- streams -------------------------------------------------------------------
    def stream(self, elements) -> list[tuple[int, ...]]:
        """One whole stream through a stream design: raw element tuples in, raw output tuples out.

        A stream is stateful, so it cannot be resumed after a link fault: it is restarted from its
        first element (up to MAX_RETRIES times) once the design has been ended with an end marker.
        The board's CRC error counter must stay put while a stream runs, else it dropped one of
        the stream's input frames (a missing element would otherwise go unnoticed)."""
        lay = self.lay
        if not lay.get("stream"):
            raise TypeError(f"{lay.get('top')} is not a stream design (use call / call_many)")
        elements = list(elements)
        try:
            return self._with_retries(lambda: self._stream_checked(elements), lambda: 0)
        except BaseException:
            self.resync()
            raise

    def _stream_checked(self, elements) -> list[tuple[int, ...]]:
        before = self.stats.fpga_crc_errors
        outputs = self._stream(elements)
        after = self.identify()["crc_errors"]       # a barrier, too
        if after != before or after == 0xFF:
            raise LinkCrcError(f"the board dropped {after - before} input frame(s) of the stream for a bad CRC "
                               f"(its error counter went from {before} to {after}"
                               + ("; at 255 it can no longer tell: reset the board" if after == 0xFF else "") + ")")
        return outputs

    def _stream(self, elements) -> list[tuple[int, ...]]:
        lay = self.lay
        nin, nout = lay["in_bytes"], lay["out_bytes"] + 1 + protocol.CRC_BYTES
        in_end, out_end = lay["in_end"], lay["out_end"]
        frames = [protocol.frame(0x80 | (i % protocol.MAX_TAGS), pack(e, lay["inputs"], nin))
                  for i, e in enumerate(elements)]
        frames.append(protocol.frame(0x80 | (len(elements) % protocol.MAX_TAGS), (1 << in_end).to_bytes(nin, "little")))
        window = max(1, self.window)
        outputs: list[tuple[int, ...]] = []
        ended = False
        buf = bytearray()
        sent = 0
        budget = self._silence_budget()
        while sent < len(frames):
            chunk = frames[sent:sent + window]
            self.ser.write(b"".join(chunk) + bytes([protocol.CMD_PING]))
            sent += len(chunk)
            pongs_due = 1
            flushes, quiet_since = 0, None
            while pongs_due:
                data = self.ser.read(max(1, self.ser.in_waiting))
                buf += data
                while buf:
                    if buf[0] == protocol.CMD_PING:                  # a barrier: the chunk is consumed
                        del buf[:1]
                        if self._stray_pongs:
                            self._stray_pongs -= 1
                        else:
                            pongs_due -= 1
                        continue
                    want = 0x80 | (len(outputs) + ended) % protocol.MAX_TAGS
                    if buf[0] != want:
                        raise LinkError(f"stream output {len(outputs)} has header byte {buf[0]:#04x}, expected "
                                        f"{want:#04x}: the link is out of step (outputs discarded)")
                    if len(buf) < nout:
                        break
                    if protocol.crc16(buf[:nout]):
                        raise LinkCrcError(f"stream output {len(outputs)} (tag {want:#04x}) failed its CRC check: "
                                           "a byte was lost, added or changed on the link")
                    word = int.from_bytes(bytes(buf[1:nout - protocol.CRC_BYTES]), "little")
                    del buf[:nout]
                    if ended:
                        raise LinkError("the board sent outputs after the stream's end marker")
                    if word >> out_end & 1:
                        ended = True
                    else:
                        outputs.append(unpack_word(word, lay["outputs"]))
                if data:
                    quiet_since, flushes = None, 0
                    continue
                now = time.monotonic()
                quiet_since = quiet_since or now
                if flushes >= self.MAX_FLUSHES and now - quiet_since >= budget:
                    raise LinkTimeout(f"stream: the board sent {len(outputs)} output(s) after {sent} of {len(frames)} "
                                      "frames, then went quiet (is the bitstream loaded, for this design?)")
                if flushes < self.MAX_FLUSHES:     # release data a USB bridge may hold back (see FLUSH_AFTER)
                    self.ser.write(bytes([protocol.CMD_PING]))
                    pongs_due += 1
                    flushes += 1
        if buf or not ended:
            raise LinkError(f"stream: {'no end marker' if not ended else f'{len(buf)} stray byte(s)'} after the "
                            f"last chunk")
        return outputs

    # -- external memory -----------------------------------------------------------
    def load_memory(self, image: bytes):
        """Write the weight image of a design whose weights live in the board's external memory and check it.

        One LOAD frame (an ordinary link frame, CRC and tag as every frame; the stream element's bit layout plus the layout's
        ``load_bit``) per byte, in chunks of `window` frames each ended by a PING, then a COMMIT frame; the board then reads the
        image back and compares its CRC-16 with the one compiled into the design, which IDENTIFY reports (status bit 3 verified,
        bit 4 mismatch).  A link fault restarts the load from the first byte (the COMMIT frame that opens every attempt ends
        a load that was left half done).  The board's CRC error counter must stay put: a dropped frame is a missing byte."""
        m = self.lay.get("memory")
        if m is None:
            raise TypeError(f"{self.lay.get('top')} has no external memory")
        if len(image) % 16 or len(image) < m["bytes"]:
            raise ValueError(f"the weight image must be {m['bytes']} bytes padded to a multiple of 16, got {len(image)}")
        if protocol.crc16(bytes(image)) != m["crc16"]:
            raise ValueError("the weight image is not the one this design was compiled for (CRC-16 differs)")
        self._with_retries(lambda: self._load_once(bytes(image)), lambda: 0)

    MEM_OK, MEM_BAD = 1 << 3, 1 << 4        # status bits of the identity record

    def _load_once(self, image: bytes):
        lay, m = self.lay, self.lay["memory"]
        nin = lay["in_bytes"]
        load, commit = 1 << m["load_bit"], 1 << (m["commit_bit"])
        before = self.identify()["crc_errors"]        # a barrier, too
        frames = [protocol.frame(0x80, (load | commit).to_bytes(nin, "little"))]      # ends a load left half done
        frames += [protocol.frame(0x80 | (i % protocol.MAX_TAGS), (load | b).to_bytes(nin, "little"))
                   for i, b in enumerate(image)]
        frames.append(protocol.frame(0x80, (load | commit).to_bytes(nin, "little")))
        window = max(1, self.window)
        for i in range(0, len(frames), window):
            self.ser.write(b"".join(frames[i:i + window]) + bytes([protocol.CMD_PING]))
            self._await_pong()
        ident = self.identify()                       # answered once the read-back check is done
        if ident["crc_errors"] != before:
            raise LinkCrcError(f"the board dropped {ident['crc_errors'] - before} frame(s) of the weight image for a bad "
                               "CRC: the load is repeated")
        if ident["status"] & self.MEM_BAD or not ident["status"] & self.MEM_OK:
            raise LinkError("the board's external memory does not hold the weight image: the read-back CRC differs "
                            f"(identity status {ident['status']:#04x}; is the SDRAM wired and initialised?)")

    # -- tables loaded at run time -------------------------------------------------
    def load_tables(self, tables: dict[str, list[int]]):
        """Write the words of run-time tables (docs/BOARDS.md, "Weights loaded at run time"): `tables` maps a table's name
        (``layout["tables"]["list"]``) to its words, which must be the table's whole depth, each within its type.

        One table-write frame per word (an ordinary link frame, CRC and tag as every frame; the call layout plus the layout's
        ``ld_bit``), in chunks of `window` frames each ended by a PING (the board answers a write with nothing, the PING is
        the barrier that says the chunk was consumed).  The design must be idle: no call is in flight (the loads wait for the
        calls before them in the input FIFO, but a call after a load may overtake nothing).  The board's CRC error counter
        must stay put: a dropped frame is a missing word, so the whole load is repeated (writes are idempotent)."""
        t = self.lay.get("tables")
        if t is None:
            raise TypeError(f"{self.lay.get('top')} has no run-time tables (compile it with runtime weights)")
        known = {e["name"]: i for i, e in enumerate(t["list"])}
        if set(tables) - set(known):
            raise ValueError(f"unknown table(s) {sorted(set(tables) - set(known))}; the design has {sorted(known)}")
        nin, ma = self.lay["in_bytes"], t["data_bits"]
        mw = ma + t["addr_bits"]
        frames = []
        for name, words in tables.items():
            e, k = t["list"][known[name]], known[name]
            if len(words) != e["depth"]:
                raise ValueError(f"table {name}: {len(words)} words, the design has {e['depth']}")
            lo, hi = (-(1 << e["width"] - 1), (1 << e["width"] - 1) - 1) if e["signed"] else (0, (1 << e["width"]) - 1)
            bad = next((v for v in words if not lo <= v <= hi), None)
            if bad is not None:
                raise ValueError(f"table {name}: the value {bad} does not fit the design's {'SInt' if e['signed'] else 'UInt'}"
                                 f"[{e['width']}] words ({lo}..{hi}): the bitstream was built for smaller ones")
            frames += [(1 << t["ld_bit"]) | (k << mw) | (a << ma) | (int(v) & ((1 << e["width"]) - 1))
                       for a, v in enumerate(words)]
        frames = [protocol.frame(0x80 | (i % protocol.MAX_TAGS), w.to_bytes(nin, "little")) for i, w in enumerate(frames)]

        def once():
            before = self.identify()["crc_errors"]        # a barrier, too
            window = max(1, self.window)
            for i in range(0, len(frames), window):
                self.ser.write(b"".join(frames[i:i + window]) + bytes([protocol.CMD_PING]))
                self._await_pong()
            after = self.identify()["crc_errors"]
            if after != before:
                raise LinkCrcError(f"the board dropped {after - before} table-write frame(s) for a bad CRC: the load is repeated")
        self._with_retries(once, lambda: 0)

    def _await_pong(self):
        """Wait for the answer to one PING (a barrier: the frames before it were consumed), skipping stale ones."""
        budget = max(self._silence_budget(), 1.0)
        deadline = time.monotonic() + budget * 5
        while True:
            data = self.ser.read(1)
            if data == bytes([protocol.CMD_PING]):
                if self._stray_pongs:
                    self._stray_pongs -= 1
                    continue
                return
            if data:
                raise LinkError(f"unexpected byte {data[0]:#04x} while loading the weight image")
            if time.monotonic() > deadline:
                raise LinkTimeout("the board did not answer a PING while loading the weight image")

    def _call_many_v1(self, arg_list) -> list[tuple[int, ...]]:
        """Protocol 1 (raw frames, older bitstreams): flush with an extra call of the design."""
        lay = self.lay
        nin, nout = lay["in_bytes"], lay["out_bytes"]
        frames = [pack(a, lay["inputs"], nin) for a in arg_list]
        n = len(frames)
        results: list[tuple[int, ...]] = []
        buf = bytearray()
        kinds: list[bool] = []    # one entry per frame sent and not yet answered: True = flush call
        sent = 0
        flushes = 0
        quiet_since = None
        real_serial = _is_pyserial(self.ser)  # the USB-firmware workaround only applies to real ports
        deadline_s = self._silence_budget()
        # On a real port, keep one FIFO slot free so a flush call can always be sent.
        window = max(1, self.window - 1) if real_serial and self.window > 1 else self.window
        while len(results) < n:
            credit = window - len(kinds)
            if credit > 0 and sent < n:
                k = min(credit, n - sent)
                self.ser.write(b"".join(frames[sent:sent + k]))
                kinds += [False] * k
                sent += k
            need = nout - len(buf)                               # to complete one result
            outstanding = len(kinds) * nout - len(buf)
            want = max(need, min(outstanding, self.ser.in_waiting))
            data = self.ser.read(want)
            buf += data
            while len(buf) >= nout:
                word = bytes(buf[:nout])
                del buf[:nout]
                if not kinds.pop(0):
                    results.append(unpack(word, lay["outputs"]))
            if data:
                quiet_since, flushes = None, 0
                continue
            now = time.monotonic()
            quiet_since = quiet_since or now
            if not real_serial or now - quiet_since >= deadline_s or flushes >= self.MAX_FLUSHES:
                raise LinkTimeout(
                    f"board answered {len(results)} of {n} calls, then {len(buf)} of {nout} bytes "
                    "(is the bitstream loaded, for this design, and the port right?)")
            if len(kinds) < self.window:                         # flush call (see above)
                self.ser.write(frames[0])
                kinds.append(True)
                flushes += 1
        return results

    def _stream_sync(self):
        """Stream designs: end whatever stream the board may be in the middle of (an earlier
        session, an error) with an end-marker frame, and discard its outputs (IDENTIFY barrier).
        The board answers an end marker with its own end marker frame, which must be the last
        frame before the identity record (else the end marker was lost: send it again)."""
        lay = self.lay
        end = protocol.frame(0x80, (1 << lay["in_end"]).to_bytes(lay["in_bytes"], "little"))
        for _ in range(self.MAX_RETRIES + 1):
            self.ser.write(end)
            self.identity = self.identify()
            if self._ends_with_end_frame(self.identity["stale"]):
                return
            time.sleep(self.QUIET)
        raise LinkError("could not end the stream the board was in the middle of (no end marker came back)")

    def _ends_with_end_frame(self, stale: bytes) -> bool:
        """Whether `stale` (bytes the board sent) ends in a valid output frame with its end flag set,
        not counting PING answers that may follow it."""
        lay = self.lay
        size = lay["out_bytes"] + 1 + protocol.CRC_BYTES
        while True:
            frame = stale[-size:]
            if len(frame) == size and frame[0] & 0x80 and not protocol.crc16(frame):
                return bool(int.from_bytes(frame[1:-protocol.CRC_BYTES], "little") >> lay["out_end"] & 1)
            if stale[-1:] != bytes([protocol.CMD_PING]):
                return False
            stale = stale[:-1]

    def _resync(self, reopen: bool = False):
        """After a fault: get back in step with the board (stale results are discarded).  With
        `reopen` (the serial port failed), a port this Board opened is closed and opened again."""
        self.stats.resyncs += 1
        if reopen and self.port is not None:
            self.close()
            self.ser = self._open_port()
        time.sleep(self.QUIET)             # > the wrapper's ~1 ms partial-frame timeout
        self.ser.reset_input_buffer()
        if self.protocol < 2:
            return
        try:
            if self.lay.get("stream"):
                self._stream_sync()
            else:
                self.identity = self.identify()   # barrier: everything older arrives before it
        except DesignMismatch as exc:      # it identified itself before: now a link fault
            raise LinkTimeout(f"resynchronising after a link fault: {exc}") from exc

    def resync(self):
        """After an error: best-effort :meth:`_resync` (never raises)."""
        try:
            self._resync()
        except Exception:  # noqa: BLE001 - best effort
            pass

    def close(self):
        with contextlib.suppress(OSError):     # a port that has failed may fail to close, too
            self.ser.close()


def _is_port_error(exc: BaseException) -> bool:
    """An error of the serial port itself (pyserial's SerialException is an OSError), not a link timeout."""
    return isinstance(exc, OSError) and not isinstance(exc, LinkTimeout)


def open_board(port: str, lay: dict, graph=None, verilog: str | None = None, timeout: float = 1.0,
               window: int | None = None, verify: bool = True, board=None) -> Board:
    """A Board on a serial port, or on a Verilator-simulated board when port == "sim".

    The simulated board is built from `graph` (and `verilog`, default: the generated design)
    for the layout's board, and is checked against the layout like a real one.
    """
    if port == "sim":
        from .boards import board_sim

        if graph is None:
            raise ValueError("port 'sim' needs the compiled graph")
        transport = board_sim.SimulatedBoard(graph, verilog=verilog, fifo_depth=lay.get("fifo_depth"),
                                            board=board or lay["board"])
        return Board(None, lay, transport=transport, window=window, verify=verify)
    return Board(port, lay, timeout=timeout, window=window, verify=verify)


@dataclass
class GoldenResult:
    """The outcome of running a design's golden vectors through a board."""
    checked: int
    errors: int
    mismatches: list          # (inputs, board result, Python result), the first ten
    seconds: float


def check_golden(board: "Board", lay: dict, base: Path, limit: int = 2000, vectors_file: Path | None = None) -> GoldenResult:
    """Run (at most `limit` of) the design's golden vectors, files in `base` (or `vectors_file`), through `board` and compare."""
    vectors = read_golden(vectors_file or base / lay["golden_vectors"], lay)
    step = max(1, len(vectors) // limit)
    vectors = vectors[::step][:limit]
    start = time.perf_counter()
    got_all = board.call_many([ins for ins, _ in vectors])
    dt = time.perf_counter() - start
    bad = [(ins, got, expected) for (ins, expected), got in zip(vectors, got_all) if got != expected]
    return GoldenResult(len(vectors), len(bad), bad[:10], dt)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m siliconize.host", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("layout", type=Path, help="<name>_board.json written by `siliconize ... --board`")
    p.add_argument("--port", required=True, help="serial port, e.g. /dev/ttyUSB0 or COM3 ('sim': simulated board)")
    p.add_argument("--call", nargs="+", metavar="ARG", help="evaluate once with these arguments")
    p.add_argument("--stream", nargs="*", metavar="ELEM",
                   help="stream designs: run one stream of these elements (comma-separated fields for a tuple "
                        "element) and print the outputs")
    p.add_argument("--load", type=Path, metavar="BIN", help="first load this bitstream into the FPGA (RAM: temporary)")
    p.add_argument("--flash", action="store_true", help="with --load: write SPI flash instead (persists across power cycles)")
    p.add_argument("--limit", type=int, default=2000, help="max golden vectors to check (default 2000)")
    p.add_argument("--tables", type=Path, metavar="JSON",
                   help="designs with run-time tables (weights loaded at run time): write these table words (name -> words, "
                        "e.g. another network's <name>_tables.json) over the link before the check; default: the layout's own")
    p.add_argument("--vectors", type=Path, metavar="HEX",
                   help="check these golden vectors instead of the layout's (the other network's <name>_vectors.hex)")
    p.add_argument("--window", type=int, help="max frames in flight (default: the layout's fifo_depth)")
    p.add_argument("--source", type=Path, help="with --port sim: the Python source of the design")
    p.add_argument("--identify", action="store_true", help="only ask the board which design it holds")
    p.add_argument("--no-verify", action="store_true",
                   help="run even if the board's design identity does not match the layout (unsafe)")
    args = p.parse_args(argv)
    try:
        return _run(p, args)
    except (DesignMismatch, LinkError, LoaderError, OSError) as exc:
        # a fault the link could not recover from (after its retries): one line, not a traceback
        cause = str(exc) if isinstance(exc, (DesignMismatch, LinkError, LinkTimeout, LoaderError)) else \
            f"serial port {args.port}: {type(exc).__name__}: {exc}"
        stats = getattr(exc, "link_stats", None)
        print(f"error: {' '.join(cause.split())}" + (f" [{stats.summary()}]" if stats else ""), file=sys.stderr)
        return 2


def _run(p, args) -> int:
    lay = json.loads(args.layout.read_text())
    if args.load and args.port == "sim":
        p.error("--load needs a real board, not --port sim")
    if args.load:
        from .boards import load_bitstream

        where = "SPI flash" if args.flash else "FPGA RAM"
        print(f"loading {args.load} into {where} ...", flush=True)
        load_bitstream(lay["board"], args.load, args.port, flash=args.flash,
                       progress=lambda f: print(f"\r  {f:4.0%}", end="", flush=True))
        print("\r  done")
        time.sleep(0.3)
    if lay.get("kind") == "pins":          # a cycle-level design (siliconize.cycle): no link protocol, its pins are the test
        if args.port == "sim":
            p.error("a cycle-level design is simulated by its own testbenches (siliconize --sim), not by --port sim")
        return _main_pins(args, lay)
    graph = verilog = None
    if args.port == "sim":
        from .board_design import compile_board_design

        if not args.source:
            p.error("--port sim needs --source <program.py>")
        if lay.get("functions"):       # a bundle (siliconize.bundle): every function of the layout, from the source
            from . import bundle

            design = bundle.design_of([bundle.compile_member(args.source, f["name"], lay["board"])
                                       for f in lay["functions"]], lay["board"])
            graph, verilog = design.graph, design.verilog
        else:
            graph, _, verilog = compile_board_design(args.source, lay["top"], lay["board"])
    board = open_board(args.port, lay, graph=graph, verilog=verilog, window=args.window,
                       verify=not (args.no_verify or args.identify))
    with contextlib.closing(board):
        return _exercise(p, args, lay, board)


def _exercise(p, args, lay, board) -> int:
    """Check (or call, or stream through) the design on an open board."""
    ident = board.identity
    if ident is None:
        print("warning: protocol-1 layout: the board's design is NOT verified", file=sys.stderr)
    else:
        same = ident["design_hash"] == lay.get("design_hash")
        print(f"board holds `{ident['top']}` (design hash {ident['design_hash']}, protocol {ident['protocol']}, "
              f"{ident['in_bytes']}/{ident['out_bytes']} bytes, FIFO {ident['fifo_depth']}, status: "
              f"{protocol.status_text(ident['status'])}, {ident['crc_errors']} CRC error(s) so far)"
              + (f", functions {', '.join(f['name'] for f in ident['functions'])}" if ident.get("functions") else "")
              + (": matches the layout" if same else ": does NOT match the layout"))
        if args.identify:
            return 0 if same else 2
        if not same:
            print("warning: --no-verify: running a design that does not match the layout", file=sys.stderr)
    if lay.get("stream"):
        return _main_stream(args, lay, board)
    if args.call:
        if len(args.call) != len(lay["inputs"]):
            p.error(f"--call needs {len(lay['inputs'])} arguments")
        result = board.call(*[parse_arg(a, f) for a, f in zip(args.call, lay["inputs"])])
        shown = [show(v, f) for v, f in zip(result, lay["outputs"])]
        print(shown[0] if len(shown) == 1 else "(" + ", ".join(shown) + ")")
        return 0
    if lay.get("tables"):       # weights loaded at run time: the network to check is written first (default: the layout's)
        words = args.tables or args.layout.parent / lay["tables"]["words"]
        print(f"loading the tables of {words.name} ...", flush=True)
        board.load_tables(json.loads(words.read_text()))
    elif args.tables:
        p.error("--tables: this design has no run-time tables")
    r = check_golden(board, lay, args.layout.parent, args.limit, args.vectors)
    for ins, got, expected in r.mismatches:
        print(f"MISMATCH {lay['top']}{ins}: board {got}, Python {expected}")
    status = "PASS" if r.errors == 0 else "FAIL"
    print(f"{status}: {r.checked - r.errors}/{r.checked} results from the FPGA matched Python "
          f"({r.checked / r.seconds:.0f} calls/s, {board.window} in flight, {board.stats.summary()})")
    return 0 if r.errors == 0 else 1


def _main_pins(args, lay) -> int:
    """A cycle-level design: print what is on which pin, then run its serial exchanges over the board's USB-UART
    (every byte sent must be answered with exactly the bytes the Python model answers with)."""
    import serial

    print(f"design `{lay['name']}` on {lay['board']}: " + ", ".join(
        f"{b['name']} ({b['kind']}) = {'+'.join(b['board_ports'])} [package pin {', '.join(b['board_pins'])}]"
        for b in lay["pins"]))
    exchanges = lay.get("exchanges") or []
    if not exchanges:
        print("no serial exchanges: the pins are the observable (the bitstream is loaded)")
        return 0
    errors = 0
    with serial.Serial(args.port, lay["baud"], timeout=0.5) as ser:
        ser.reset_input_buffer()
        for byte, answers in exchanges:
            ser.write(bytes([byte]))
            got = ser.read(len(answers))
            extra = ser.read(1)                 # nothing else may follow (the port times out after 0.5 s)
            if list(got) != answers or extra:
                errors += 1
                print(f"MISMATCH after sending 0x{byte:02x}: board answered {got.hex()}{extra.hex()}, "
                      f"Python {bytes(answers).hex()}")
    status = "PASS" if errors == 0 else "FAIL"
    print(f"{status}: {len(exchanges) - errors}/{len(exchanges)} serial exchanges with the FPGA matched the Python model "
          f"({lay['baud']} baud)")
    return 0 if errors == 0 else 1


def _main_stream(args, lay, board) -> int:
    """Stream designs: --stream ELEMS, or the golden streams from Python."""
    if args.stream is not None:
        elems = [tuple(parse_arg(v, f) for v, f in zip(e.split(","), lay["inputs"])) for e in args.stream]
        for e in elems:
            if len(e) != len(lay["inputs"]):
                print(f"error: each element needs {len(lay['inputs'])} comma-separated field(s)", file=sys.stderr)
                return 2
        outs = board.stream(elems)
        print(" ".join("(" + ", ".join(show(v, f) for v, f in zip(o, lay["outputs"])) + ")"
                       if len(o) > 1 else show(o[0], lay["outputs"][0]) for o in outs))
        return 0
    golden = json.loads((args.layout.parent / lay["golden_streams"]).read_text())
    start = time.perf_counter()
    n_in = n_out = errors = 0
    for s, want in zip(golden["streams"], golden["outputs"]):
        got = board.stream([tuple(e) for e in s])
        n_in += len(s)
        n_out += len(got)
        want = [tuple(o) for o in want]
        if got != want:
            errors += 1
            if errors <= 10:
                k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                print(f"MISMATCH stream of {len(s)} element(s): board gave {len(got)} output(s), Python {len(want)}; "
                      f"first difference at output {k}")
    dt = time.perf_counter() - start
    status = "PASS" if errors == 0 else "FAIL"
    print(f"{status}: {len(golden['streams']) - errors}/{len(golden['streams'])} streams from the FPGA matched Python "
          f"({n_in} elements in, {n_out} out, {n_in / dt:.0f} elements/s, chunks of {board.window}, {board.stats.summary()})")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
