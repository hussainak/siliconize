# Multiplier architectures

16 x 16 -> 32 bit multipliers, signed (`SInt[16]`) and unsigned (`UInt[16]`), written in plain
Python from bit operations ([multipliers.py](multipliers.py)):

| design | what it is |
|---|---|
| `mul_plain_*` | `a * b`: whatever the synthesizer maps (a DSP48A1 on Spartan-6) |
| `mul_shiftadd_*` | iterative shift-and-add: a hardware loop (`for i in range(16)` + `break`), one adder, one result per 17 cycles |
| `mul_array_*` | array multiplier: one carry-save row (word-level full adder) per partial product, then one carry-propagate adder |
| `mul_booth_*` | radix-4 Booth: recode `b` into 8 (signed) or 9 (unsigned) digits in -2..2, select `0, +-a, +-2a`, add with a balanced adder tree |
| `mul_wallace_*` | Wallace tree: 3:2 compressor layers (6 for 16 partial products) down to two words, then one adder |

Everything runs as ordinary Python (and `python benchmarks/multipliers/multipliers.py`); the
helpers take the width `n`, so the tests check array, Wallace and Booth **exhaustively at 8 bits**
(every pair, signed and unsigned) and all ten 16-bit designs against Python's `*` on corner pairs
and random pairs. Words are 32-bit two's complement (`& 0xFFFFFFFF`), so signed and unsigned share
the partial-product code: only the top partial product of a signed `b` is negated (weight -2^15),
and Booth uses 8 instead of 9 digits. A "Wallace tree" here works on whole words (a 3:2 compressor
is `x ^ y ^ z` and `majority << 1`), not on single bit columns; Dadda is not included.

## Results

yosys = `synth_xilinx -family xc6s` (LUT / FF / DSP48A1); XST = Xilinx ISE 14.7 synthesis of the bare
design (same columns); estimate = `siliconize.timing.critical_path` (the model is deliberately
pessimistic: it counts carry chains per adder, see docs/TIMING.md); ISE = place and route of the design
inside a register harness (every input and output bit is a flip-flop) on the XC6SLX9-2, the best
period `trce` found for a 50 MHz constraint. All ten meet 50 MHz with no pipelining.

| design | yosys LUT / FF / DSP | XST LUT / FF / DSP | siliconize estimate | ISE min period | cycles per result |
|---|---|---|---|---|---|
| `mul_plain_u` (a * b, unsigned) | 0 / 1 / 1 | 0 / 1 / 1 | 5.2 ns | 3.46 ns | 1 |
| `mul_plain_s` (a * b, signed) | 0 / 1 / 1 | 0 / 1 / 1 | 5.2 ns | 3.00 ns | 1 |
| `mul_shiftadd_u` (shift-add (loop), unsigned) | 132 / 119 / 0 | 156 / 119 / 0 | 8.1 ns | 4.83 ns | 17 |
| `mul_shiftadd_s` (shift-add (loop), signed) | 148 / 119 / 0 | 196 / 119 / 0 | 10.4 ns | 4.69 ns | 17 |
| `mul_array_u` (array, unsigned) | 519 / 33 / 0 | 353 / 33 / 0 | 76.8 ns | 14.44 ns | 1 |
| `mul_array_s` (array, signed) | 531 / 33 / 0 | 416 / 33 / 0 | 76.8 ns | 14.74 ns | 1 |
| `mul_booth_u` (radix-4 Booth, unsigned) | 515 / 33 / 0 | 485 / 33 / 0 | 26.2 ns | 12.97 ns | 1 |
| `mul_booth_s` (radix-4 Booth, signed) | 507 / 33 / 0 | 576 / 33 / 0 | 23.4 ns | 11.46 ns | 1 |
| `mul_wallace_u` (Wallace tree, unsigned) | 502 / 33 / 0 | 434 / 33 / 0 | 34.3 ns | 9.30 ns | 1 |
| `mul_wallace_s` (Wallace tree, signed) | 550 / 33 / 0 | 527 / 33 / 0 | 34.3 ns | 10.07 ns | 1 |

Reading it:

* A DSP48A1 beats every LUT design in area (0 LUTs) and speed (3 to 3.5 ns) when one is free; the XC6SLX9 has 16.
* Without DSPs, shift-add is by far the smallest (about 150 to 200 LUTs, 119 flip-flops) and the
  slowest to deliver: 17 cycles per product, one new input every 17 cycles. Its clock is fast (4.7 ns).
* The three parallel designs are the same size in yosys (500 to 550 LUTs); in XST the array multiplier is
  smallest (353 / 416 LUTs unsigned / signed), then Wallace (434 / 527), then Booth (485 / 576):
  the digit-selection logic costs about what the halved adder count saves at 16 bits.
* Speed (ISE): Wallace is fastest (9.3 / 10.1 ns), Booth next (13.0 / 11.5 ns), the array slowest (14.4 /
  14.7 ns): it chains one carry-save row per partial product. siliconize's own estimates are 2 to 5 times
  pessimistic for these hand-built trees (array 77 ns, Wallace 34, Booth 23 to 26): they get the array
  last but put Booth ahead of Wallace, which ISE does not. The model is calibrated on adders,
  multipliers and dividers (docs/TIMING.md), not on carry-save trees.
* Signed costs about 20% more LUTs than unsigned in XST for the three parallel designs (the negated top partial product).

Reproduce: `python -m benchmarks.harness mul_booth_s --ise` (one row), `pytest tests/test_bench_dataflow.py -k multipliers`.

## What does not fit yet

Nothing: all ten fit (the parallel ones use about 9% of the device's LUTs). The 32-bit sizes
listed in the work plan are not built (the task scope is 16 bit).
