# SHA-256 compression

`sha256.py`: the FIPS 180-4 compression function for one 512-bit block, as plain Python that
also runs unchanged on the FPGA. Padding and chaining over several blocks are host code
(`sha256_digest`, which takes the block function, so it works with Python, the simulator or the
board).

```python
def compress(msg: Array[UInt[32], 16], state: Array[UInt[32], 8]) -> Array[UInt[32], 8]
```

## Architecture

One hardware `while i < 64` loop, **one round per clock**. The loop registers are the 8 working
variables, the 8-word input state (needed for the final addition), a rolling 16-word message
window (`w`, shifted by one word per round, so `W[i+16]` is computed as it enters the window and
no variable indexing is needed) and the 7-bit round counter. The only ROM is `K[i]`. Sigma,
Ch, Maj and the rotations are shifts, masks and XORs; every 32-bit addition is masked with
`& 0xFFFFFFFF`, so the compiler proves a 32-bit width.

## Numbers

| | |
|---|---|
| Cycles per block | 66 (1 accept + 64 rounds + 1 leave), so 50 MHz gives about 0.76 M blocks/s (about 48 MB/s of message) |
| Yosys `synth_xilinx -family xc6s` | 1549 LUT, 1321 FF, 0 DSP (XC6SLX9: 5720 LUT, 11440 FF, 16 DSP48A1) |
| ISE timing, design alone, 50 MHz | met, slack +6.55 ns, Fmax 74.4 MHz (12 logic levels) |
| ISE netlist vs reference | pass |

## Verification

`tests/test_bench_crypto.py`: the Python design against `hashlib.sha256` (single-block RTL
vectors, and padded multi-block messages of 0 to 1000 bytes through the host chaining code, also
through the Verilator-simulated device) and the FIPS 180-4 examples ("abc" and the 448-bit
two-block message); then IR, Verilator RTL, Yosys fit, ISE netlist and ISE timing.

## UART frames at 500 kbaud

Link protocol 2 adds one tag byte each way: **97 bytes in** (16 + 8 words) and **33 bytes
out** (8 words), each byte 10 bits at 500 kbaud: 1940 us in + 660 us out, about 2.6 ms of link
time per block (full duplex, so about 385 blocks/s at best) against 1.3 us of compute. The link,
not the FPGA, is the limit. A host that hashes a long message sends the blocks pipelined, but
each block's input state depends on the previous block's result, so chaining is serial: about
3 ms per block, plus the USB round trip.

## What does not fit yet

* The Python design has no list comprehensions in the compiler (written as loops); a variable
  called `new` is emitted as a Verilog keyword (renamed `wn`). Both are `xfail` tests in
  `tests/test_bench_gaps.py`.
* No unrolled variant: 64 rounds of 32-bit adders would need roughly 64 x the round logic and
  does not fit in 5720 LUTs; the iterative design is the fit.
* Timing is only checked at 50 MHz (slack +6.55 ns); a faster clock would need the round split over two cycles.

## Running on a board

Board design (UART wrapper included, FIFO depth 4): 2302 LUT, 2530 FF, ISE timing met at 50 MHz
(measured with wrapper 3.x, whose LUT-RAM FIFOs did not fit at the default 64 frames and needed
a small FIFO depth; wrapper 4.0 uses block-RAM byte FIFOs and derives the depth from the frame size,
no flag). The board-level UART testbench passes in Verilator.

```console
python -m siliconize benchmarks/sha256/sha256.py --board <your-board> -o build/sha256
# build the bitstream with the board's flow (the generated build script, or --build), load it with the board's programmer, then:
python -m siliconize.host build/sha256/compress_board.json --port <port> --limit 200
```
