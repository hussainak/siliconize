# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""I2C as cycle-level designs with open-drain pins: a write master that reads the ACK, and a
simple target to test it against.

``SCL`` and ``SDA`` are ``OpenDrain`` pins: ``p.value = 0`` pulls the line low, ``p.value = 1`` lets go (the board's
pull-up makes it high), and ``p.value`` reads the line, which is low when anybody pulls it low.  So the master
reads the target's ACK by releasing SDA in the ACK slot and looking at it.  The only user input is ``SCL_HZ``;
the cycles per quarter bit come from the board's clock.

    i2c_master  start=1 (while busy=0) writes `data` to the 7-bit address `addr`; `nack` has bit 0 set if the
                address was not acknowledged and bit 1 if the data byte was not (both 0: all good)
    i2c_regs    the master of a register-file part (24C02, a sensor): writes `data` to register `ptr` of the device at
                `addr`, or (rw=1) sets the register pointer and reads `count` bytes (at least one) from it after a repeated START,
                ACKing every byte but the last; `rdata` carries each byte with a one-cycle pulse on `rvalid`;
                `nack` has bit 0 set if the address + W was not acknowledged, bit 1 the register byte, bit 2 the
                data byte (write) or the address + R (read); a NACK ends the transaction with a STOP
    i2c_target  acknowledges the address ``TARGET_ADDR`` (write) and the data byte after it; the byte shows up on
                `data` with a one-cycle pulse on `valid`

The master follows clock stretching (it waits until the SCL line is really high).
"""

from siliconize import In, OpenDrain, Out, UInt, clock_hz

SCL_HZ = 100_000          # the bus clock; the clock cycles per quarter bit are computed from the board's clock
TARGET_ADDR = 0x50


def i2c_bit(scl, sda, bit):
    """One bit time: SDA changes while SCL is low, SCL rises, is high for a while (SDA is sampled), falls.
    Returns the SDA line level seen while SCL was high (for an ACK slot: 0 = acknowledged)."""
    quarter = clock_hz() // (4 * SCL_HZ)
    sda.value = bit
    for t in range(quarter):
        yield
    scl.value = 1
    while scl.value == 0:                 # waits for the line to rise (a target may hold it low: clock stretching)
        yield
    for t in range(quarter):
        yield
    seen = sda.value
    for t in range(quarter):
        yield
    scl.value = 0
    for t in range(quarter):
        yield
    return seen


def i2c_stop(scl, sda):
    """STOP: SDA rises while SCL is high.  Entered with SCL low; waits for SCL to really be high first (a target that
    stretches the clock after the last bit holds it low, and an SDA edge then would not be a STOP)."""
    quarter = clock_hz() // (4 * SCL_HZ)
    sda.value = 0
    for t in range(quarter):
        yield
    scl.value = 1
    while scl.value == 0:
        yield
    for t in range(quarter):
        yield
    sda.value = 1
    for t in range(quarter):
        yield


def i2c_start(scl, sda):
    """START, or a repeated START when SCL is low (after a byte): release SDA, release SCL, then pull SDA low."""
    quarter = clock_hz() // (4 * SCL_HZ)
    sda.value = 1
    for t in range(quarter):
        yield
    scl.value = 1
    while scl.value == 0:
        yield
    for t in range(quarter):
        yield
    sda.value = 0
    for t in range(quarter):
        yield
    scl.value = 0
    for t in range(quarter):
        yield


def i2c_send(scl, sda, byte):
    """Send a byte (MSB first) and read the ACK slot: returns 0 if the target acknowledged, 1 if not."""
    for k in range(8):
        yield from i2c_bit(scl, sda, (byte >> (7 - k)) & 1)
    nack = yield from i2c_bit(scl, sda, 1)
    return nack


def i2c_recv(scl, sda, nack):
    """Read a byte (SDA released, the target drives it), then answer it: nack=0 acknowledges (more bytes follow),
    nack=1 refuses (this was the last one)."""
    byte = 0
    for k in range(8):
        seen = yield from i2c_bit(scl, sda, 1)
        byte = (2 * byte + seen) & 255
    yield from i2c_bit(scl, sda, nack)
    return byte


def i2c_write(scl, sda, addr, data):
    """One write transaction (START, address + W, ACK slot, data, ACK slot, STOP) on the bus; returns the ACK slots
    as a number: bit 0 set if the address was not acknowledged, bit 1 if the data byte was not."""
    quarter = clock_hz() // (4 * SCL_HZ)
    # address + W (0), ACK slot, data, ACK slot; the ACK slots are sent as 1: the master lets go of SDA
    word = ((2 * addr) << 10) + 512 + (data << 1) + 1
    sda.value = 0                           # START: SDA falls while SCL is high
    for t in range(quarter):
        yield
    scl.value = 0
    for t in range(quarter):
        yield
    ack1 = 0
    ack2 = 0
    for k in range(18):
        seen = yield from i2c_bit(scl, sda, (word >> (17 - k)) & 1)
        if k == 8:
            ack1 = seen
        if k == 17:
            ack2 = seen
    yield from i2c_stop(scl, sda)
    return ack1 + 2 * ack2


def i2c_master(start: In[UInt[1]], addr: In[UInt[7]], data: In[UInt[8]], scl: OpenDrain, sda: OpenDrain,
               busy: Out[UInt[1]], nack: Out[UInt[2]]):
    while True:
        yield
        if start.value == 1:
            busy.value = 1
            result = yield from i2c_write(scl, sda, addr.value, data.value)
            nack.value = result
            busy.value = 0


def i2c_regs(start: In[UInt[1]], rw: In[UInt[1]], addr: In[UInt[7]], ptr: In[UInt[8]], data: In[UInt[8]],
             count: In[UInt[4]], scl: OpenDrain, sda: OpenDrain, busy: Out[UInt[1]], nack: Out[UInt[3]],
             rdata: Out[UInt[8]], rvalid: Out[UInt[1]]):
    while True:
        yield
        if start.value == 1:
            busy.value = 1
            result = 0
            yield from i2c_start(scl, sda)
            n = yield from i2c_send(scl, sda, 2 * addr.value)               # address + W
            result = n
            if n == 0:
                n = yield from i2c_send(scl, sda, ptr.value)                 # register pointer
                result = 2 * n
            if n == 0 and rw.value == 0:
                n = yield from i2c_send(scl, sda, data.value)
                result = 4 * n
            elif n == 0:
                yield from i2c_start(scl, sda)                               # repeated START
                n = yield from i2c_send(scl, sda, 2 * addr.value + 1)        # address + R
                result = 4 * n
                left = count.value
                if left == 0:
                    left = 1                                                 # (a read ends with a NACKed byte)
                while n == 0 and left > 0:
                    left = left - 1
                    last = 0
                    if left == 0:
                        last = 1
                    byte = yield from i2c_recv(scl, sda, last)
                    rdata.value = byte
                    rvalid.value = 1
                    yield
                    rvalid.value = 0
            yield from i2c_stop(scl, sda)
            nack.value = result
            busy.value = 0


def target_byte(scl, sda):
    """Receive 8 bits, MSB first, each sampled when SCL rises."""
    byte = 0
    for i in range(8):
        while scl.value == 1:
            yield
        while scl.value == 0:
            yield
        byte = (2 * byte + sda.value) & 255
        yield                              # (every loop iteration waits at least one clock cycle)
    return byte


def ack_slot(scl, sda, ack):
    """The ninth clock pulse: pull SDA low (acknowledge) while SCL is low, hold it through the pulse."""
    while scl.value == 1:
        yield
    if ack == 1:
        sda.value = 0
    while scl.value == 0:
        yield
    while scl.value == 1:
        yield
    sda.value = 1


def i2c_target(scl: In[UInt[1], 1], sda: OpenDrain, data: Out[UInt[8]], valid: Out[UInt[1]]):
    while True:
        valid.value = 0
        while not (scl.value == 1 and sda.value == 1):      # wait for an idle bus
            yield
        while scl.value == 1 and sda.value == 1:            # START: SDA falls while SCL stays high
            yield
        if scl.value == 1:
            address = yield from target_byte(scl, sda)
            mine = 0
            if address == 2 * TARGET_ADDR:                  # a write to our address
                mine = 1
            yield from ack_slot(scl, sda, mine)
            if mine == 1:
                byte = yield from target_byte(scl, sda)
                yield from ack_slot(scl, sda, 1)
                data.value = byte
                valid.value = 1
        yield                                               # (every pass through the loop takes a clock cycle)
