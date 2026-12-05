# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The board link protocol (version 5): CRC-16-checked, tagged call frames, and a design identity query.

Shared by the Verilog board wrapper (:mod:`siliconize.boards.bridge`), its testbench, the simulated
board and the host (:mod:`siliconize.host`), so that all of them agree byte for byte.

Host -> FPGA.  Every frame starts with a header byte:

    1ttttttt  + IN_BYTES payload + CRC16  CALL with 7-bit tag t (the arguments, packed little-endian)
    0x49 'I'                         IDENTIFY: ask the board which design it holds
    0x50 'P'                         PING: the board answers with one 'P' byte
    other 0x00-0x7f                  reserved; ignored (and remembered in the status byte)

FPGA -> host:

    1ttttttt  + OUT_BYTES payload + CRC16 the result of the CALL with tag t (results come in call order)
    0x49 'I'  + identity record      the answer to IDENTIFY (see below; ends in a CRC-16)
    0x50 'P'                         the answer to PING

Frame check (protocol 3 had a CRC-8, protocol 4 a CRC-16).  Every call and result frame ends in two CRC
bytes, high byte first: CRC-16/CCITT-FALSE (polynomial 0x1021, initial value 0xFFFF, no reflection, no
final XOR; check value 0x29B1 for b"123456789"), over the header byte and the payload.  Hence the CRC
of a whole good frame, CRC bytes included, is 0.  The FPGA checks every call frame: a frame with a
bad CRC is dropped (no result, nothing reaches the design), counted in a saturating 8-bit counter
(identity record, ``crc_errors``) and noted in status bit 2.  The host checks every result frame.
A byte lost or inserted inside a frame is caught the same way (or by the ~1 ms partial-frame
timeout).  The CRC detects every burst of up to 16 bits, every error of an odd number of bits and
every 3-bit error in frames of up to 4 000 bytes; any other error escapes it with probability 1/65536.
IDENTIFY and PING are single bytes without CRC: a damaged one is simply not answered (or answered
wrongly) and the host's timeout and IDENTIFY retry handle it; the PING answer 'P' is a single byte as
well.  The identity record has its own CRC-16 (covering everything from the 'I', the protocol version
byte included: a record is only accepted when it checks, so a flipped version byte is never believed).

A design with run-time tables (siliconize.memory, docs/BOARDS.md "Weights loaded at run time") has one more flag bit after its
arguments in the call frame (``layout["tables"]["ld_bit"]``): a frame with it set is not a call but the write of one table word
(``mem``, ``addr``, ``data`` from bit 0), consumed without an answer; the frame format and the protocol number are unchanged.

IDENTIFY and PING are barriers: the wrapper answers them only once every call received before
them has been answered.  So after an error the host can send IDENTIFY and discard everything up to the
reply, and is then exactly in step with the board again.  The echoed tag lets the host check
every single result belongs to the call it thinks it does: a lost, extra or stale byte can
never shift results silently, it raises an error.  A pause of more than ~1 ms in the middle of
a frame still discards the partial frame.

PING exists for USB-serial bridges that never send a zero-length packet (the Mojo's AVR
firmware): when exactly a multiple of 64 bytes is waiting, the PC's driver withholds them until
more data arrives.  When the board goes quiet with answers outstanding, the host sends a PING;
its one-byte answer releases the withheld packet and is skipped (it can only appear between
frames, and its top bit is 0, unlike a result's tag).  The identity record is at most 57 bytes,
so it is never a multiple of 64 on its own; with stale bytes in front it could be, and the
host pings then too.

Identity record (after the 'I'), all multi-byte numbers little-endian::

    6  b"siliconize"           magic
    1  protocol version    (4)
    1  status              bit 0: an input frame was dropped (input FIFO full: credit violated)
                           bit 1: a reserved header byte was received
                           bit 2: a call frame was dropped for a bad CRC
                           (sticky since the last reset)
                           bits 3, 4 (only in a design whose weights are in the board's external memory,
                           docs/BOARDS.md): the memory image was read back and its CRC-16 matched / differed
    1  crc_errors          call frames dropped for a bad CRC since the last reset (saturates at 255)
    8  design hash         first 8 bytes of :func:`design_hash`
    2  in_bytes, 2 out_bytes, 1 log2(fifo_depth)
    1  n = len(name), n bytes name (the compiled function, ASCII, at most 32 bytes)
    1  nf = number of functions of a bundle (0: the design is one function, `name`)
    nf x (1 len, len bytes name, 8 bytes: the function's own design hash)
    2  CRC-16 of all the bytes before it (from the 'I'), high byte first

A bundle (siliconize.bundle) holds several functions in one board design, one core each.  Its call frame
carries the function select as its first field (``fn``, the low bits of the argument word), the arguments of
the selected function follow in the field ``pay``; the result is one field ``res`` (zero padded to the widest
function's result).  The identity record lists the functions, so that the host can tell which board holds a
bundle containing a given function (the function's own hash is the design hash it has compiled alone).
Version 5 differs from 4 only by that list (the call and result frames of a single-function design are
unchanged).  A bundle with a stream among its functions is a stream design on the link (the frame also carries the
end flag, as every stream design's does; docs/BOARDS.md "Bundles"): no change of the protocol.

The design hash covers the *hardware-relevant* text of the generated design Verilog (comments
and whitespace removed), the frame layout (ports, widths, fixed-point formats, FIFO depth,
baud rate, board) and :data:`WRAPPER_VERSION`.  It is computed when the wrapper is generated,
baked into the bitstream as a constant, and written into ``<name>_board.json``.

Cost: three extra bytes per frame in each direction, the tag and the CRC-16 (e.g. ``add``: 5 bytes each way
instead of 2, so the UART limit drops from 25 000 to 10 000 calls/s at 500 kbaud; the Mojo's AVR
bridge, at ~1 900 calls/s, is the real bottleneck).
"""

from __future__ import annotations

import hashlib
import json
import re

PROTOCOL = 5
MAX_FUNCTIONS = 16      # functions in one bundle
WRAPPER_VERSION = "5.1"   # bump whenever the wrapper's logic changes (2.2: Mojo toggle-ACK flow control,
#                          2.3: output back-pressure (out_ready), stream designs, 3.0: CRC-8 per frame,
#                          3.1: input register before the design, 2-entry FIFOs as registers,
#                          4.0: byte FIFOs in block RAM (a frame is held in registers once, in the input
#                          register), depth from the frame sizes; the wire protocol is still 3,
#                          5.0: CRC-16 per frame, link protocol 4,
#                          5.1: the identity record lists the functions of a bundle, link protocol 5)
CMD_ID = 0x49
CMD_PING = 0x50
MAGIC = b"silicz"    # 6 bytes, as before the rename: the identity ROM, and so the wrapper LUTs, stay the same size
CRC_POLY = 0x1021       # CRC-16/CCITT-FALSE
CRC_INIT = 0xFFFF
CRC_BYTES = 2
ID_FIXED = 1 + len(MAGIC) + 1 + 1 + 1 + 8 + 2 + 2 + 1 + 1    # bytes before the name
STATUS_INDEX = 1 + len(MAGIC) + 1                        # byte offset of the status byte
CRC_ERRORS_INDEX = STATUS_INDEX + 1                      # ... and of the CRC error counter
MAX_NAME = 32
MAX_TAGS = 128


def _crc_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        c = byte << 8
        for _ in range(8):
            c = ((c << 1) ^ CRC_POLY) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
        table.append(c)
    return tuple(table)


_CRC_TABLE = _crc_table()


def crc16(data: bytes, crc: int = CRC_INIT) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, no final XOR) of `data`, continuing from `crc`.
    Appended high byte first, it makes the CRC of the whole frame 0."""
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC_TABLE[(crc >> 8) ^ b]
    return crc


def with_crc(body: bytes) -> bytes:
    """`body` followed by its CRC-16 (high byte first)."""
    return body + crc16(body).to_bytes(CRC_BYTES, "big")


def frame(header: int, payload: bytes) -> bytes:
    """A call or result frame: header byte (1ttttttt), payload, CRC-16 of both."""
    return with_crc(bytes([header]) + payload)


def normalize_verilog(text: str) -> str:
    """Verilog with comments removed and whitespace collapsed (what synthesis actually sees)."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return " ".join(text.split())


def _layout_identity(lay: dict) -> dict:
    keep = ("board", "top", "baud", "inputs", "outputs", "in_bytes", "out_bytes", "fifo_depth",
            "arg_shapes", "out_shapes", "out_is_tuple", "protocol", "clock_hz", "stream", "in_end", "out_end", "memory",
            "functions", "tables")
    return {k: lay[k] for k in keep if k in lay}


def design_hash(design_verilog: str, lay: dict) -> str:
    """64-bit identity of a board design, as 16 hex digits."""
    h = hashlib.sha256()
    h.update(json.dumps({"protocol": PROTOCOL, "wrapper": WRAPPER_VERSION, "layout": _layout_identity(lay)},
                        sort_keys=True).encode())
    h.update(b"\0")
    h.update(normalize_verilog(design_verilog).encode())
    return h.hexdigest()[:16]


def id_record(lay: dict, status: int = 0, crc_errors: int = 0) -> bytes:
    """The bytes the wrapper sends in answer to IDENTIFY (including the leading 'I' and the CRC)."""
    name = lay["top"].encode("ascii", "replace")[:MAX_NAME]
    depth = lay["fifo_depth"]
    rec = bytes([CMD_ID]) + MAGIC + bytes([PROTOCOL, status, crc_errors]) + bytes.fromhex(lay["design_hash"])
    rec += lay["in_bytes"].to_bytes(2, "little") + lay["out_bytes"].to_bytes(2, "little")
    rec += bytes([depth.bit_length() - 1, len(name)]) + name
    assert len(rec) == ID_FIXED + len(name)
    funcs = lay.get("functions", [])
    rec += bytes([len(funcs)])
    for f in funcs:
        fname = f["name"].encode("ascii", "replace")[:MAX_NAME]
        rec += bytes([len(fname)]) + fname + bytes.fromhex(f["design_hash"])
    return with_crc(rec)


def parse_id(buf: bytes) -> tuple[dict | None, int]:
    """Find a valid identity record in `buf` (stale bytes before it are skipped).

    Returns (identity, end offset), or (None, 0) if no complete record with a good CRC is in `buf`
    yet.  A record of another link protocol version is returned as just ``{"protocol": n, ...}``
    (its layout is unknown), so the caller can say so.
    """
    magic = bytes([CMD_ID]) + MAGIC
    p = len(magic)
    start = buf.find(magic)
    while start >= 0:
        rec = buf[start:]
        if len(rec) <= p:
            return None, 0
        if rec[p] != PROTOCOL:
            return {"protocol": rec[p], "skipped_bytes": start, "stale": buf[:start]}, start + p + 1
        if len(rec) < ID_FIXED:
            return None, 0
        n = rec[ID_FIXED - 1]
        if n <= MAX_NAME:
            pos = ID_FIXED + n                      # the function count follows the name
            if len(rec) <= pos:
                return None, 0
            nf = rec[pos]
            pos += 1
            funcs, ok = [], True
            for _ in range(nf):
                if len(rec) <= pos:
                    return None, 0
                k = rec[pos]
                if k > MAX_NAME:
                    ok = False
                    break
                end = pos + 1 + k + 8
                if len(rec) < end:
                    return None, 0
                funcs.append({"name": rec[pos + 1:pos + 1 + k].decode("ascii", "replace"),
                              "design_hash": rec[pos + 1 + k:end].hex()})
                pos = end
            total = pos + CRC_BYTES
            if ok and len(rec) < total:
                return None, 0
            if ok and crc16(rec[:total]) == 0:
                ident = {
                    "protocol": rec[p],
                    "status": rec[p + 1],
                    "crc_errors": rec[p + 2],
                    "design_hash": rec[p + 3:p + 11].hex(),
                    "in_bytes": int.from_bytes(rec[p + 11:p + 13], "little"),
                    "out_bytes": int.from_bytes(rec[p + 13:p + 15], "little"),
                    "fifo_depth": 1 << rec[p + 15],
                    "top": rec[ID_FIXED:ID_FIXED + n].decode("ascii", "replace"),
                    "functions": funcs,              # a bundle's functions (empty: a single-function design)
                    "skipped_bytes": start,          # stale bytes before the record
                    "stale": buf[:start],
                }
                return ident, start + total
        start = buf.find(magic, start + 1)
    return None, 0


def holds(ident: dict, function_hash: str) -> bool:
    """True if the board that sent `ident` holds the design with this hash alone, or as one function of a bundle."""
    return ident["design_hash"] == function_hash or any(f["design_hash"] == function_hash
                                                       for f in ident.get("functions", ()))


def status_text(status: int) -> str:
    parts = []
    if status & 1:
        parts.append("an input frame was dropped because the input FIFO was full")
    if status & 2:
        parts.append("a reserved/garbled header byte was received")
    if status & 4:
        parts.append("a call frame was dropped for a bad CRC")
    return "; ".join(parts) or "ok"
