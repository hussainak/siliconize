# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Sobel edge magnitude over an image streamed row by row, with line buffers.

The image (W pixels per row, any number of rows) arrives one pixel per handshake, row-major. Two
line buffers hold the previous two rows: each is a W-entry shift register (`line1[1:] + [p]`),
exactly the structure an FPGA line buffer has, so no address logic is needed.  A 3x3 window
slides along; once it lies fully inside the image (from row 2, column 2 on) every pixel yields
|Gx| + |Gy| for the window centred one row up and one column left.  An image of H rows gives
(H - 2) * (W - 2) outputs; the end of the stream ends the image (the registers reset for the next).

    >>> from examples.sobel import sobel, W
    >>> img = [255 if c >= W // 2 else 0 for r in range(4) for c in range(W)]
    >>> list(sobel(img))[:8]
    [0, 0, 0, 0, 0, 0, 1020, 1020]
"""

from siliconize import Stream, UInt

W = 16          # pixels per row


def sobel(pixels: Stream[UInt[8]]) -> Stream[UInt[11]]:
    line1 = [0] * W          # the previous row (line1[0] is the pixel above the incoming one)
    line2 = [0] * W          # the row before that
    win = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]   # 3x3 window, win[row][col], newest column last
    col = 0
    row = 0                  # saturates at 2: only "first rows or not" matters
    for p in pixels:
        top, mid = line2[0], line1[0]
        line2 = line2[1:] + [mid]
        line1 = line1[1:] + [p]
        win = [win[0][1:] + [top], win[1][1:] + [mid], win[2][1:] + [p]]
        if row == 2 and col >= 2:
            gx = (win[0][2] + 2 * win[1][2] + win[2][2]) - (win[0][0] + 2 * win[1][0] + win[2][0])
            gy = (win[2][0] + 2 * win[2][1] + win[2][2]) - (win[0][0] + 2 * win[0][1] + win[0][2])
            yield abs(gx) + abs(gy)
        if col == W - 1:
            col = 0
            if row < 2:
                row += 1
        else:
            col += 1


if __name__ == "__main__":
    image = [[(16 * r + 8 * c) % 256 for c in range(W)] for r in range(5)]
    print(list(sobel([p for line in image for p in line])))
