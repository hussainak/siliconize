# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Load a bitstream (.bin) onto a Mojo V3 through its ATmega32U4 bootloader.

Protocol (Mojo V3 AVR firmware): pulsing DTR reboots the AVR into a short
loader window, then a one-byte command selects the target:

    'R' -> load FPGA RAM (temporary)    'F' -> write SPI flash (persistent)
    the AVR answers 'R', we send the length (uint32 little-endian), it answers
    'O', we send the bitstream, it answers 'D' when done. After a flash write,
    'L' makes the FPGA load from flash (answer 'D').

After loading, the AVR goes back to forwarding USB serial to the FPGA.
Flash verification is deliberately not offered: it is unreliable on this
bootloader.
"""

from __future__ import annotations

import struct
import sys
import time
from pathlib import Path


class LoaderError(RuntimeError):
    pass


LOAD_ATTEMPTS = 3   # reboots tried when the bootloader does not answer the load command at all


def _expect(ser, want: bytes, step: str):
    got = ser.read(1)
    if got != want:
        raise LoaderError(f"Mojo bootloader: expected {want!r} after {step}, got {got!r}")


def _reboot(ser):
    ser.dtr = True
    time.sleep(0.005)
    for _ in range(5):
        ser.dtr = False
        time.sleep(0.005)
        ser.dtr = True
        time.sleep(0.005)
    time.sleep(0.5)


def load(bitstream: str | Path, port: str, flash: bool = False, progress=None) -> None:
    import serial  # pyserial

    data = Path(bitstream).read_bytes()
    if len(data) < 1000:
        raise LoaderError(f"{bitstream} is only {len(data)} bytes; not a Spartan-6 bitstream")
    with serial.Serial(port, 115200, timeout=10) as ser:
        # The AVR takes the command only in a short window after the reboot; on a busy host the window can
        # be missed (seen under full CPU load: no answer at all). A design already in the FPGA that drives the
        # serial line (a pin design) can also leave a stray byte in flight that arrives in place of the answer
        # (seen: b'\x03' after i2c_probe). Nothing of the bitstream was sent yet, so in both cases the same
        # documented sequence is simply repeated; any later failure is raised at once.
        # The handshake (command, 'R', length, 'O') is repeated as a unit while nothing of the bitstream has been
        # sent: the free-running design left in the FPGA can also put a byte after the 'R' (seen after
        # concurrent_echo: three loads in a row got a stray byte where 'O' belongs). Pending input is dropped
        # before the length goes out, and a stray byte there only costs another reboot. Later failures raise.
        for attempt in range(1, LOAD_ATTEMPTS + 1):
            _reboot(ser)
            ser.reset_input_buffer()
            ser.write(b"F" if flash else b"R")
            step, want, got = "the load command", b"R", ser.read(1)
            if got == want:
                ser.reset_input_buffer()
                ser.write(struct.pack("<I", len(data)))
                step, want = "the length", b"O"
                got = ser.read(1)
            if got == want:
                break
            if attempt == LOAD_ATTEMPTS:
                raise LoaderError(f"Mojo bootloader: expected {want!r} after {step}, got {got!r}"
                                  f" (attempt {attempt} of {LOAD_ATTEMPTS})")
            what = f"got {got!r} instead of {want!r}" if got else "no answer"
            print(f"Mojo bootloader: {what} after {step} (attempt {attempt}), rebooting it again",
                  file=sys.stderr)
        for i in range(0, len(data), 4096):
            ser.write(data[i:i + 4096])
            if progress:
                progress(min(len(data), i + 4096) / len(data))
        _expect(ser, b"D", "the bitstream")
        if flash:
            ser.write(b"L")
            _expect(ser, b"D", "load-from-flash")
