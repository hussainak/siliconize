# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""UART 8N1 as cycle-level designs: the pins, the baud timing and the framing in Python.

Unlike examples/uart.py (a stream of samples), these are generators in which every ``yield`` is one clock
cycle and the parameters are the FPGA's pins (siliconize/cycle.py).  The only user input is ``BAUD``: the number of
clock cycles per bit comes from the board's clock (``clock_hz()``, 50 MHz unless the board says otherwise).

    uart_tx    send=1 (while busy=0) transmits `data`; busy=1 until the stop bit is done
    uart_rx    one-cycle pulse on `valid` with `data` for every received frame; `frame_error`=1 if the stop bit was 0
    uart_echo  sends every received byte back (the board test: the host's USB-serial link is the other end)

Run them in Python (the golden model) with siliconize.cycle.run_cycles / CycleSim, compile with
``python -m siliconize examples/uart_pins.py --top uart_echo --board <your-board>``.
"""

from siliconize import In, Out, UInt, clock_hz

BAUD = 500_000        # the board's serial link rate (set it to your board's, see --list-boards); cycles per bit come from the board clock


def send_byte(tx, byte):
    """Send one byte: start bit, 8 data bits (LSB first), stop bit; each bit takes `bit_clks` clock cycles."""
    bit_clks = (clock_hz() + BAUD // 2) // BAUD
    frame = 512 + 2 * byte                      # stop bit, data bits, start bit 0
    for i in range(10):
        tx.value = (frame >> i) & 1
        for t in range(bit_clks):
            yield


def receive_byte(rx):
    """Wait for a frame; returns the byte, plus 256 if the stop bit was not 1 (framing error).

    The start bit is found by its falling edge and checked again in its middle (a shorter pulse is a glitch);
    every following bit is sampled in its middle."""
    bit_clks = (clock_hz() + BAUD // 2) // BAUD
    while True:
        while rx.value == 1:
            yield
        for t in range(bit_clks // 2):
            yield
        if rx.value == 0:                       # a real start bit
            break
    byte = 0
    for i in range(8):
        for t in range(bit_clks):
            yield
        byte = (byte >> 1) + 128 * rx.value
    for t in range(bit_clks):
        yield
    return byte + 256 * (1 - rx.value)


def uart_tx(send: In[UInt[1]], data: In[UInt[8]], tx: Out[UInt[1], 1], busy: Out[UInt[1]]):
    while True:
        yield
        if send.value == 1:
            busy.value = 1
            yield from send_byte(tx, data.value)
            busy.value = 0


def uart_rx(rx: In[UInt[1], 1], data: Out[UInt[8]], valid: Out[UInt[1]], frame_error: Out[UInt[1]]):
    while True:
        word = yield from receive_byte(rx)
        data.value = word & 255
        frame_error.value = word >> 8
        valid.value = 1
        yield
        valid.value = 0


def uart_echo(uart_rx: In[UInt[1], 1], uart_tx: Out[UInt[1], 1]):
    """Echo every byte back.  The pins are named after the board's USB-UART pins (boards/spec.py roles)."""
    while True:
        word = yield from receive_byte(uart_rx)
        yield from send_byte(uart_tx, word & 255)
