# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Run-length encoding as a stream: bytes in, (value, run length) pairs out.

The number of outputs depends on the data: nothing while a run continues, one pair when it ends,
and the last run is flushed by the code after the loop, which runs when the input stream ends.
Runs longer than 255 are split, so a count always fits a byte.

    >>> from examples.rle import rle
    >>> list(rle([7, 7, 7, 1, 2, 2]))
    [(7, 3), (1, 1), (2, 2)]
"""

from siliconize import Stream, UInt


def rle(data: Stream[UInt[8]]) -> Stream[tuple[UInt[8], UInt[8]]]:
    value = 0
    count = 0                            # length of the current run (0: none yet)
    for x in data:
        if count == 255 or (count != 0 and x != value):
            yield value, count           # the run ended: a new one starts with x
            count = 1
        else:
            count += 1                   # count < 255 here, so a byte is enough
        value = x
    if count != 0:                       # end of the stream: flush the last run
        yield value, count


if __name__ == "__main__":
    print(list(rle(b"aaaabccddddd")))
