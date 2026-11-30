# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Concurrent processes on the pins: processes connected by channels, all clocked
every cycle.

    concurrent_echo   a UART receiver and a UART transmitter running at the same time, connected by a FIFO:
                      every byte received is sent back (the board test: the host's USB-serial link is the other end).
                      Unlike examples/uart_pins.py:uart_echo, the receiver keeps listening while a byte is sent.
    concurrent_probe  UART receiver -> I2C master -> UART transmitter, three processes and two channels: the
                      answers of examples/i2c_probe.py (3 = nothing at the address), but the UART keeps receiving
                      while the I2C transaction runs.

The processes are ordinary cycle-level generators (each one also compiles on its own); the protocol helpers are
those of examples/uart_pins.py and examples/i2c_pins.py.
"""

from i2c_pins import i2c_write
from uart_pins import receive_byte, send_byte

from siliconize import Channel, In, OpenDrain, Out, UInt, get, put

DEPTH = 4            # words per channel


def uart_receiver(uart_rx: In[UInt[1], 1], data: Out[UInt[8]], push: Out[UInt[1]], full: In[UInt[1]]):
    """Every byte received on `uart_rx` goes into a channel."""
    while True:
        word = yield from receive_byte(uart_rx)
        yield from put(data, push, full, word & 255)


def uart_sender(head: In[UInt[8]], valid: In[UInt[1]], pop: Out[UInt[1]], uart_tx: Out[UInt[1], 1]):
    """Every byte taken from a channel is sent on `uart_tx`."""
    while True:
        byte = yield from get(head, valid, pop)
        yield from send_byte(uart_tx, byte)


def i2c_prober(head: In[UInt[8]], valid: In[UInt[1]], pop: Out[UInt[1]], scl: OpenDrain, sda: OpenDrain,
               data: Out[UInt[8]], push: Out[UInt[1]], full: In[UInt[1]]):
    """For every address taken from one channel: write 0xA5 to it over I2C, put the ACK slots into the other."""
    while True:
        addr = yield from get(head, valid, pop)
        nack = yield from i2c_write(scl, sda, addr & 127, 0xA5)
        yield from put(data, push, full, nack)


def concurrent_echo(uart_rx: In[UInt[1], 1], uart_tx: Out[UInt[1], 1]):
    ch = Channel(UInt[8], DEPTH)
    return [uart_receiver(uart_rx, ch.data, ch.push, ch.full),
            uart_sender(ch.head, ch.valid, ch.pop, uart_tx)]


def concurrent_probe(uart_rx: In[UInt[1], 1], uart_tx: Out[UInt[1], 1], scl: OpenDrain, sda: OpenDrain):
    addrs, answers = Channel(UInt[8], DEPTH), Channel(UInt[8], DEPTH)
    return [uart_receiver(uart_rx, addrs.data, addrs.push, addrs.full),
            i2c_prober(addrs.head, addrs.valid, addrs.pop, scl, sda, answers.data, answers.push, answers.full),
            uart_sender(answers.head, answers.valid, answers.pop, uart_tx)]
