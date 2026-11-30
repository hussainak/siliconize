# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""I2C bit sequencing as stream functions: write commands -> (SCL, SDA) samples -> bytes.

``i2c_write`` turns one (7-bit address, data byte) command into the waveform of a write
transaction: START, address + W, ACK slot, data byte, ACK slot, STOP.  Every bit takes four
samples (SCL low, SCL rising, SCL high, SCL falling), so the data changes only while SCL is low;
the samples are then paced by the pin interface.  A sample is (scl, sda),
1 = released (the line floats high).  The master releases SDA in the ACK slots; in a stream the
target's answer cannot be read back (that needs a pin port).

``i2c_decode`` is the target's view: it watches (scl, sda) samples, detects START and STOP (SDA
changes while SCL is high), samples SDA on every rising SCL edge and yields (is_address, byte)
for each completed 8-bit group (the address byte includes the R/W bit).

    >>> from examples.i2c import i2c_write, i2c_decode
    >>> list(i2c_decode(i2c_write([(0x50, 0xA5)])))
    [(1, 160), (0, 165)]
"""

from siliconize import Stream, UInt


def i2c_write(cmds: Stream[tuple[UInt[7], UInt[8]]]) -> Stream[tuple[UInt[1], UInt[1]]]:
    for addr, data in cmds:
        # address, W = 0, ACK slot, data, ACK slot; the ACK slots are 1: the master lets go of SDA
        word = 2048 * addr + 512 + 2 * data + 1
        yield 1, 1                                # idle
        yield 1, 0                                # START: SDA falls while SCL is high
        yield 0, 0                                # SCL falls (SDA and SCL never change in the same sample)
        for i in range(18):
            sda = (word >> (17 - i)) & 1
            yield 0, sda                          # SCL low: SDA may change
            yield 1, sda                          # SCL rises: the target samples SDA
            yield 1, sda
            yield 0, sda                          # SCL falls
        yield 0, 0
        yield 1, 0                                # STOP: SDA rises while SCL is high
        yield 1, 1


def i2c_decode(samples: Stream[tuple[UInt[1], UInt[1]]]) -> Stream[tuple[UInt[1], UInt[8]]]:
    prev_scl = 1
    prev_sda = 1
    active = 0                                    # between START and STOP
    nbits = 0                                     # SDA samples taken in this group (8 data, then the ACK slot)
    first = 0                                     # the group is the address byte
    shift = 0
    for scl, sda in samples:
        if scl == 1 and prev_scl == 1 and prev_sda != sda:
            if sda == 0:                          # START (also a repeated START)
                active = 1
                nbits = 0
                first = 1
            else:                                 # STOP
                active = 0
        elif scl == 1 and prev_scl == 0 and active == 1:     # rising SCL edge: sample SDA
            if nbits < 8:
                shift = (2 * shift + sda) % 256
                nbits += 1
                if nbits == 8:
                    yield first, shift
            else:                                 # the ACK slot ends the group
                nbits = 0
                first = 0
        prev_scl = scl
        prev_sda = sda


def _examples() -> dict:
    """Streams that exercise the protocol (random SCL/SDA samples almost never contain a transaction): the
    compiler and the board check run them in addition to the random ones (STREAM_EXAMPLES, see siliconize.stream)."""
    import random

    rng = random.Random(5)
    cmds = [(0x50, 0xA5), (0, 0), (127, 255)] + [(rng.randrange(128), rng.randrange(256)) for _ in range(9)]
    wave = list(i2c_write(cmds))
    noise = [(rng.randrange(2), rng.randrange(2)) for _ in range(300)]
    return {
        "i2c_write": [[], [(0x50, 0xA5)], [(0, 0), (127, 255)], cmds],
        "i2c_decode": [[], wave, wave[:70], wave + wave[:300], noise],
    }


STREAM_EXAMPLES = _examples()


if __name__ == "__main__":
    wave = list(i2c_write([(0x50, 0xA5), (0x3C, 0x00)]))
    print(len(wave), "samples ->", [(a, hex(b)) for a, b in i2c_decode(wave)])
