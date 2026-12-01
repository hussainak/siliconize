# Floating point

How to write float programs (the `Float[E, M]` types, operators, promotion, conversions) is in
[REFERENCE.md, "Floating point"](REFERENCE.md#floating-point). This page describes the arithmetic and how it is verified.

## Arithmetic and its verification

[siliconize/softfloat.py](../siliconize/softfloat.py) implements binary floating point for **any** format
`Format(e, m)` (sign, `e` exponent bits, `m` stored mantissa bits, bias `2**(e-1) - 1`, subnormals, infinities, NaN) as
ordinary Python over unsigned bit patterns, in the subset the compiler accepts. Rounding is to nearest, ties to even,
on every operation; subnormals are supported on input and output; every NaN result is the canonical quiet NaN
(sign 0, exponent all ones, mantissa MSB 1, the rest 0).

Operations: `add sub mul div` (correctly rounded), `neg abs`, `lt le eq ne gt ge` (a NaN makes all false except `ne`;
`+0 == -0`), `min max` (NaN if either is NaN, `min(-0, +0) = -0`), `from_int` and `to_int` (any `SInt[n]`/`UInt[n]`;
truncation toward zero, NaN gives 0, out of range and infinities saturate), `convert` between any two formats
(overflow to infinity). `function_source(fmt, op, int_type=None, to=None)` returns the source text and the function name;
`python_op(fmt, op, *args, int_type=None, to=None)` runs *the same text* as Python, so there is one implementation. Not
done: `sqrt`.

### How it is checked

* **Exact rational model** (`tests/softfloat_oracle.py`, `fractions.Fraction`, explicit round-to-nearest-even; it shares no
  code with the module): every pair of patterns of Float[5,2] and Float[4,3] for all 12 binary operations, every pattern
  for neg/abs/to_int/from_int/convert (int widths 3 to 40, 8-bit formats to and from 16/32/64-bit and odd formats, every
  16-bit pattern to 8-bit), and corner values plus seeded random pairs (cancellation, ties, alignment shifts, overflow,
  underflow) on float16, bfloat16, float32, float64 and the odd formats Float[3,4], Float[6,9], Float[2,3], Float[7,20].
* **NumPy** (correctly rounded float16/32/64): corner and random pairs for add, sub, mul, div and the six comparisons,
  float-to-float, float-to-int and int-to-float conversions.
* **The compiler**: the generated functions are compiled by the normal front end and checked Python = IR =
  Verilator RTL (lint clean) for every operation on float16 and float32 (plus add/mul/div/min on bfloat16, float64,
  Float[5,2], Float[3,4] and seven conversions), and Python = Yosys netlist simulation (Spartan-6, iCE40 UltraPlus,
  ECP5 cell models) for float16 add/mul/div/lt/from_int/to_int and float32 add/mul/div/min. Known tool problem:
  YoWASP Yosys 0.71 `synth_ice40` dies with `wasm trap: call stack exhausted` on float32 `div` (an expected failure in the
  tests; Spartan-6 and ECP5 pass).

`pytest -n 2 tests/test_softfloat.py`.

### Hardware cost

Whole combinational function, no pipelining, as the compiler emits it (`scripts/float_cost.py`; Yosys cell counts;
Fmax is the timing model's estimate of the unpipelined path on the Spartan-6 model, which the pipeliner cuts for a faster
clock). Division is one array divider of `m + 4` quotient bits, so it is large and slow; it is the operation to share or
schedule (`@share(dividers=...)`).

| op | Spartan-6 (xc6s) | iCE40 | ECP5 (no DSP) | path, Spartan-6 model |
|---|---|---|---|---|
| f16 add | 302 LUT, 0 DSP | 389 LUT4 | 321 LUT4 | 80.7 ns (12.4 MHz) |
| f16 mul | 238 LUT, 1 DSP48A1 | 643 LUT4 | 830 LUT4 | 71.4 ns (14.0 MHz) |
| f16 div | 618 LUT, 1 DSP48A1 | 822 LUT4 | 1046 LUT4 | 167.3 ns (6.0 MHz) |
| f32 add | 670 LUT, 0 DSP | 839 LUT4 | 731 LUT4 | 95.3 ns (10.5 MHz) |
| f32 mul | 650 LUT, 4 DSP48A1 | 2922 LUT4 | 3904 LUT4 | 98.4 ns (10.2 MHz) |
| f32 div | 2402 LUT, 4 DSP48A1 | Yosys crash | 4017 LUT4 | 341.5 ns (2.9 MHz) |

(Spartan-6 LUT counts are the sum of the LUT1..LUT6 cells.) The float64 operations compile (add, mul and div are in the
test matrix at RTL level) but were not synthesized for this table.
