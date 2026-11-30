# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Designs for the source-reference tests (tests/test_srcmap.py): each is plain Python. A comment `#: tag` marks
a line the tests look for in the generated Verilog's source comments."""

from siliconize import Array, Channel, In, Out, SInt, Stream, UInt, get, put, share


def _square(v):
    return v * v                                  #: sq-body


def cse(a: UInt[8], b: UInt[8]) -> UInt[10]:
    s = a + b                                     #: cse-1
    t = a + b                                     #: cse-2
    return s + t                                  #: cse-ret


def helper(a: UInt[8], b: UInt[8]) -> UInt[17]:
    d = a - b
    return _square(d) + 1                         #: sq-call


def unrolled(xs: Array[UInt[8], 4]) -> UInt[10]:
    acc = 0
    for x in xs:
        acc = acc + x                             #: loop-body
    return acc


def branch(a: UInt[8], b: UInt[8]) -> UInt[9]:
    if a > b:                                     #: if-test
        r = a - b                                 #: if-then
    else:
        r = b + 1                                 #: if-else
    return r


def gcd(a: UInt[8], b: UInt[8]) -> UInt[8]:
    while b != 0:                                 #: gcd-while
        a, b = b, a % b                           #: gcd-step
    return a                                      #: gcd-ret


@share(multipliers=1)
def dot(x: Array[SInt[8], 4], w: Array[SInt[8], 4]) -> SInt[18]:
    return (x[0] * w[0] + x[1] * w[1]             #: dot-1
            + x[2] * w[2] + x[3] * w[3])          #: dot-2


@share(multipliers=1)
def histogram(xs: Array[UInt[7], 16], n: UInt[4], k: UInt[7]) -> UInt[8]:
    h = [0] * 128
    for i in range(n):                            #: hist-loop
        h[xs[i]] += 1                             #: hist-store
    return h[k] + h[3]                            #: hist-ret


def running_sum(xs: Stream[UInt[8]]) -> Stream[UInt[12]]:
    total = 0
    for x in xs:                                  #: stream-loop
        total = UInt[12](total + x)               #: stream-acc
        yield total                               #: stream-yield


def _pulse(o):
    o.value = 1                                   #: pulse-set
    yield
    o.value = 0                                   #: pulse-clear


def blinker(go: In[UInt[1]], led: Out[UInt[1]], count: Out[UInt[4]]):
    n = 0
    while True:
        yield
        if go.value == 1:                         #: blink-test
            n = UInt[4](n + 1)                    #: blink-count
            count.value = n
            yield from _pulse(led)                #: blink-call


def producer(go: In[UInt[1]], data: Out[SInt[8]], push: Out[UInt[1]], full: In[UInt[1]]):
    k = -20
    while True:
        while go.value == 0:
            yield
        yield from put(data, push, full, k)       #: prod-put
        if k < 28:
            k = k + 3                             #: prod-step
        else:
            k = -20


def consumer(head: In[SInt[8]], valid: In[UInt[1]], pop: Out[UInt[1]], o: Out[SInt[8]]):
    while True:
        v = yield from get(head, valid, pop)
        o.value = v & 127                         #: cons-and


def system(go: In[UInt[1]], o: Out[SInt[8]]):
    ch = Channel(SInt[8], 2)
    return [producer(go, ch.data, ch.push, ch.full), consumer(ch.head, ch.valid, ch.pop, o)]
