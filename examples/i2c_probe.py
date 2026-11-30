# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""An I2C bus scanner you can run with nothing attached: UART in, I2C on the header, UART out.

Send a byte `a` over the board's USB serial port: the FPGA writes the byte 0xA5 to the 7-bit I2C address `a & 0x7f` and
answers with one byte, the two ACK slots: 0 = address and data acknowledged, 1 = the address was not acknowledged,
3 = neither slot acknowledged.  With no device on the bus every slot reads 1 (the pull-up), so the answer is 3; a
device at the address, or SDA tied to ground, makes the slots read 0.

It shows the open-drain pins and a design that does two protocols one after the other: the helpers are the
generators of examples/uart_pins.py and examples/i2c_pins.py, inlined by ``yield from``.
"""

from i2c_pins import i2c_write
from uart_pins import receive_byte, send_byte

from siliconize import In, OpenDrain, Out, UInt


def i2c_probe(uart_rx: In[UInt[1], 1], uart_tx: Out[UInt[1], 1], scl: OpenDrain, sda: OpenDrain):
    while True:
        word = yield from receive_byte(uart_rx)
        nack = yield from i2c_write(scl, sda, word & 127, 0xA5)
        yield from send_byte(uart_tx, nack)
