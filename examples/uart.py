# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""UART framing (8N1) as stream functions: bytes -> line samples -> bytes.

The line is a stream of samples, one per clock tick of an oversampled bit clock: OS samples per bit
(the oversampling factor, a Python constant).  A frame is a start bit (0), 8 data bits LSB first
and a stop bit (1).  The line idles at 1, which in a stream is just "no samples".

    >>> from examples.uart import uart_tx, uart_rx
    >>> line = list(uart_tx(b"A"))             # 10 bits x OS samples
    >>> list(uart_rx(line))                    # (byte, framing error)
    [(65, 0)]

The receiver finds the start bit's falling edge, then samples every bit in its middle (sample
OS // 2 of the bit), so it tolerates a transmitter whose bit time differs by a fraction of a sample.
A false start (the line is back at 1 in the middle of the start bit) is ignored; a stop bit that
reads 0 sets the framing error flag of that byte.

Pacing the samples to a baud rate (one every clock / (baud * OS) cycles) is the job of the pin
interface, not of this protocol logic.
"""

from siliconize import Stream, UInt

OS = 4                                   # samples per bit


def uart_tx(data: Stream[UInt[8]]) -> Stream[UInt[1]]:
    for byte in data:
        frame = 512 + 2 * byte           # stop bit (bit 9), data bits (1..8), start bit 0 = 0
        for i in range(10):
            for k in range(OS):
                yield (frame >> i) & 1


def uart_rx(line: Stream[UInt[1]]) -> Stream[tuple[UInt[8], UInt[1]]]:
    busy = 0                             # inside a frame
    bit = 0                              # 0: start bit, 1..8: data bits, 9: stop bit
    tick = 0                             # samples of the current bit already seen
    shift = 0
    for s in line:
        if busy == 0:
            if s == 0:                   # falling edge: the first sample of the start bit
                busy = 1
                bit = 0
                tick = 1
        else:
            if tick == OS // 2:          # the middle of the bit
                if bit == 0:
                    if s != 0:           # false start
                        busy = 0
                elif bit < 9:
                    shift = (shift >> 1) + 128 * s
                else:                    # the stop bit: the frame is complete
                    yield shift, 1 - s
                    busy = 0
            if tick == OS - 1:
                tick = 0
                if bit < 9:                  # (a bound the range analysis can see)
                    bit += 1
            else:
                tick += 1


def _examples() -> dict:
    """Streams that exercise the protocol (random line samples almost never contain a frame): the compiler
    and the board check run them in addition to the random ones (STREAM_EXAMPLES, see siliconize.stream)."""
    import random

    rng = random.Random(5)
    data = [0, 255, 0x55, 0xAA, 0x80, 1] + [rng.randrange(256) for _ in range(34)]
    good = [s for b in data for s in uart_tx([b])]
    framing = list(uart_tx([0x3C]))
    framing[9 * OS + OS // 2] = 0                       # the stop bit reads 0
    glitch = [1] * 3 + [0] * (OS // 2 - 1) + [1] * 10   # shorter than half a bit: no frame
    idle = [1] * (3 * OS + 1)
    noise = [rng.randrange(2) for _ in range(200)]
    return {
        "uart_tx": [[], [0x55], [0, 255, 0x80, 1], data],
        "uart_rx": [[], good, framing + idle + good[:3 * 10 * OS], glitch + good[:2 * 10 * OS],
                    [1] * 50 + good[:5 * 10 * OS] + idle, noise],
    }


STREAM_EXAMPLES = _examples()


if __name__ == "__main__":
    line = list(uart_tx(b"Hi!"))
    print(len(line), "samples ->", [chr(b) for b, err in uart_rx(line)])
