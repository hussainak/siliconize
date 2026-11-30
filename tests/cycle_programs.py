# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Small cycle-level programs (siliconize/cycle.py) for tests/test_cycle.py."""

from siliconize import Channel, In, OpenDrain, Out, UInt, SInt, clock_hz, get, put


def blink(en: In[UInt[1]], led: Out[UInt[1]], count: Out[UInt[4]]):
    """A divider: led toggles every 5 cycles while `en` is 1; `count` counts the toggles (wraps at 16)."""
    n = 0
    while True:
        yield
        if en.value == 1:
            n += 1
            if n == 5:
                n = 0
                led.value = 1 - led.value
                count.value = (count.value + 1) & 15


def halts(go: In[UInt[1]], out: Out[UInt[4], 3]):
    """Runs to the end: the outputs keep their last values."""
    while go.value == 0:
        yield
    out.value = 7
    yield
    out.value = 9
    for i in range(3):
        yield
    out.value = 8 + i


def branches(a: In[SInt[6]], b: In[UInt[3]], r: Out[SInt[9]], flag: Out[UInt[1]]):
    """Branches that rejoin, continue, a for loop with a yield, signed values."""
    acc = 0
    while True:
        yield
        if a.value < 0:
            acc = (acc + 61) % 64
            if b.value > 4:
                acc = (acc + a.value + 64) % 64
        elif a.value == 0:
            flag.value = 1
            continue
        else:
            for i in range(3):
                acc = (acc + i) % 64
                yield
            acc = (acc + a.value) % 64
        flag.value = 0
        r.value = 3 * acc - 100


def open_drain(release: In[UInt[1], 1], line: OpenDrain, seen: Out[UInt[2]]):
    """Drives the line low while `release` is 0 and reports what the line (and so the others) look like."""
    while True:
        line.value = release.value
        yield
        seen.value = line.value + 2 * release.value


def shared_loop_var(go: In[UInt[1]], out: Out[UInt[8]]):
    """The same loop variable in two loops, and a helper generator."""
    while True:
        yield
        if go.value == 1:
            yield from wait_n(5)
            out.value = 1
            yield from wait_n(7)
            out.value = 2
            for t in range(2):
                for t in range(3):
                    yield
            out.value = 3


def wait_n(n):
    for t in range(n):
        yield


def two_results(a: In[UInt[4]], r: Out[UInt[8]]):
    while True:
        x = yield from square(a.value)
        yield from wait_n(2)
        r.value = x


def square(v):
    yield
    return v * v


def drive(line, level):
    line.value = level                       # (the helper's first statement: a constant argument is written to a pin)
    yield


def const_pin_argument(go: In[UInt[1]], line: OpenDrain, seen: Out[UInt[1]]):
    """A helper that starts by writing its argument to a pin, called with a variable and with constants
    (regression: the write with the constant 1 was taken for a compile-time constant and dropped)."""
    while True:
        yield
        if go.value == 1:
            yield from drive(line, go.value ^ 1)
            yield from drive(line, 1)
            seen.value = line.value
            yield from drive(line, 0)
            yield from drive(line, 1)


# ---------------------------------------------------------------------------------------------
# Concurrent processes and channels (siliconize/procs.py)
# ---------------------------------------------------------------------------------------------
def raw_producer(go: In[UInt[1]], data: Out[UInt[4]], push: Out[UInt[1]]):
    """Pushes a new number in every cycle `go` is 1, without looking at `full` (pushes into a full FIFO are dropped)."""
    n = 0
    while True:
        yield
        push.value = go.value
        if go.value == 1:
            n = (n + 1) & 15
            data.value = n


def raw_consumer(take: In[UInt[1]], head: In[UInt[4]], valid: In[UInt[1]], full: In[UInt[1]], pop: Out[UInt[1]],
                 seen: Out[UInt[4]], flags: Out[UInt[2]]):
    """Pops whenever `take` is 1 (also when empty) and shows the FIFO's head and flags."""
    while True:
        yield
        pop.value = take.value
        seen.value = head.value
        flags.value = valid.value + 2 * full.value


def fifo_raw(go: In[UInt[1]], take: In[UInt[1]], seen: Out[UInt[4]], flags: Out[UInt[2]]):
    """A FIFO of 3 (not a power of two) driven without handshakes: full, empty, dropped pushes, empty pops."""
    ch = Channel(UInt[4], 3)
    return [raw_producer(go, ch.data, ch.push), raw_consumer(take, ch.head, ch.valid, ch.full, ch.pop, seen, flags)]


def fifo_raw_reversed(go: In[UInt[1]], take: In[UInt[1]], seen: Out[UInt[4]], flags: Out[UInt[2]]):
    """fifo_raw with the processes listed the other way round: the same behaviour (everything is registered)."""
    ch = Channel(UInt[4], 3)
    return [raw_consumer(take, ch.head, ch.valid, ch.full, ch.pop, seen, flags), raw_producer(go, ch.data, ch.push)]


def counter_source(en: In[UInt[1]], data: Out[SInt[6]], push: Out[UInt[1]], full: In[UInt[1]]):
    v = -20
    while True:
        while en.value == 0:
            yield
        yield from put(data, push, full, v)
        if v < 28:
            v = v + 3
        else:
            v = -20


def slow_sink(en: In[UInt[1]], head: In[SInt[6]], valid: In[UInt[1]], pop: Out[UInt[1]], out: Out[SInt[6]],
              count: Out[UInt[4]]):
    while True:
        while en.value == 1:
            yield
        x = yield from get(head, valid, pop)
        out.value = x
        count.value = (count.value + 1) & 15


def mailbox(en: In[UInt[1]], out: Out[SInt[6]], count: Out[UInt[4]]):
    """A one-word mailbox of signed values with put / get; the input pin `en` goes to both processes."""
    ch = Channel(SInt[6], 1)
    return [counter_source(en, ch.data, ch.push, ch.full), slow_sink(en, ch.head, ch.valid, ch.pop, out, count)]
