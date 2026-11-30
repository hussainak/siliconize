# AES-128 encryption

`aes128.py`: FIPS-197 AES-128 encryption of one block, as plain Python that also runs unchanged
on the FPGA.

```python
def encrypt(block: Array[UInt[8], 16], key: Array[UInt[8], 16]) -> Array[UInt[8], 16]
```

Ports are **bytes** (`UInt[8]`), in the FIPS-197 byte order of the input and output sequences
(`block_0 ... block_15`, `key_0 ... key_15`, `result_0 ... result_15`): state byte `4*c + r` is
row `r` of column `c`. Bytes keep every S-box index and XOR at its natural width, and make the
host code (`bytes(...)`, `list(...)`) trivial. A 32-bit word port would only move the byte
extraction into the design.

## Architecture

SubBytes, ShiftRows, MixColumns (`xtime`), AddRoundKey and the key expansion are plain Python
helpers. The hardware is one `while r < 11` loop, **one round per clock**: the loop registers
are the 16 state bytes, the 16 bytes of the current round key and the round counter. Each cycle
derives round key `r` from round key `r-1` (4 S-box lookups, `RCON` ROM) and applies the round
(16 S-box lookups, folded with ShiftRows as a byte permutation; MixColumns is skipped in round
10 by a select). The initial AddRoundKey is computed combinationally when the block is accepted.
`SBOX` is a module-level table (generated from the GF(2^8) inverse and affine map at import);
every lookup is a 256 x 8 ROM: 20 per cycle.

## Numbers

| | |
|---|---|
| Cycles per block | 12 (1 accept + 10 rounds + 1 leave): about 4.2 M blocks/s at 50 MHz (about 67 MB/s) |
| Yosys `synth_xilinx -family xc6s` | 1714 LUT, 558 FF, 0 DSP (XC6SLX9: 5720 LUT, 11440 FF, 16 DSP48A1) |
| ISE timing, design alone, 50 MHz | met, slack +11.55 ns, Fmax 118.3 MHz |
| ISE netlist vs reference | pass |

## Verification

`tests/test_bench_crypto.py`: the Python design against the FIPS-197 vectors (Appendix B and
C.1) and `pycryptodome` (`pip install -e .[bench]`; random keys and blocks, and blocks that
touch every S-box row), then IR, Verilator RTL (expected values from the reference, not from the
design), Yosys fit, ISE netlist and ISE timing.

## UART frames at 500 kbaud

Link protocol 3 adds a tag byte and a CRC byte each way: **34 bytes in** (block + key) and **18 bytes out**,
10 bits per byte at 500 kbaud: 680 us in + 360 us out, so about 1 ms per block on the link
(full duplex: about 1500 blocks/s at best) against 0.24 us of compute. The link, not the FPGA,
is the limit.

## What does not fit yet

* **Fully unrolled variant: does not fit.** Replacing the loop by `for r in range(1, 11)` compiles, but Yosys counts about 25 300 LUTs (5720 available; 200 S-box ROMs) and the timing model estimates 8.3 MHz as one combinational block. The iterative design is the one that fits.
* Encryption only (no decryption, no 192/256-bit keys, no modes); the key is an input per block.
* Compiler gap: list comprehensions are unsupported (written as `append` loops), recorded as an
  `xfail` in `tests/test_bench_gaps.py`.

## Running on a board

Board design (UART wrapper included, FIFO depth 4; measured with wrapper 3.x, on a Spartan-6): 1439 LUT, 916 FF, ISE timing met at 50 MHz.
The board-level UART testbench passes in Verilator. The design also passed on the hardware-regression board
([HW_RESULTS.md](../../docs/HW_RESULTS.md)).

```console
python -m siliconize benchmarks/aes/aes128.py --board <your-board> -o build/aes128
# build the bitstream with the board's flow (the generated build script, or --build), load it with the board's programmer, then:
python -m siliconize.host build/aes128/encrypt_board.json --port <port> --limit 200
```
