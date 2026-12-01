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
(overflow to infinity), and `sqrt` (correctly rounded, below). `function_source(fmt, op, int_type=None, to=None)` returns
the source text and the function name; `python_op(fmt, op, *args, int_type=None, to=None)` runs *the same text* as Python,
so there is one implementation. `Format(e, m, fn=True)` is the "finite and NaN" variant (no infinities, see
[Float8E4M3FN](#float8e4m3fn)).

### Square root

`sqrt` is correctly rounded (nearest, ties to even) for every format: `sqrt(-0) = -0`, `sqrt(+inf) = +inf`, a negative
non-zero number (including a negative subnormal and `-inf`) and NaN give the canonical NaN; subnormal inputs are
normalised first. The algorithm normalises the significand, makes the exponent even, and computes the integer square
root of `S * 4**k` by digit recurrence (one restoring step per result bit, a compare and a subtract, unrolled), which is
the form the compiler handles well: no multiplier, no DSP block, and the pipeliner can cut between the steps. The root
has at least `m + 2` bits; the remainder being non-zero is the sticky bit, and the shared rounding routine of the other
operations rounds and packs it (so subnormal results and the tie cases are the same code as in `add` and `mul`).

Cost (`scripts/float_cost.py --ops sqrt`, whole combinational function, no pipelining, Yosys counts):

| op | Spartan-6 (xc6s) | iCE40 | ECP5 (no DSP) | path, Spartan-6 model |
|---|---|---|---|---|
| f16 sqrt | 258 LUT, 0 DSP | 178 LUT4 + 131 carry | 169 LUT4 + 80 CCU2C | 138.9 ns (7.2 MHz) |
| f32 sqrt | 1964 LUT, 0 DSP | 1222 LUT4 + 792 carry | 1142 LUT4 + 424 CCU2C | 241.1 ns (4.1 MHz) |

So a half-precision root costs about as much as a half-precision adder, and a single-precision root is about the size of
a single-precision divider, with a long path (one compare-subtract per result bit): the compiler pipelines it for the
board clock like any other operation, and it is the operation to share when several roots are needed.

### Float8E4M3FN

The OCP 8-bit float of machine learning (`Float8E4M3FN`, `Format(4, 3, fn=True)`, as `float8_e4m3fn` in ml_dtypes): 1 sign
bit, 4 exponent bits (bias 7), 3 mantissa bits, subnormals, and **no infinities**. The exponent field `1111` holds
ordinary numbers; the only NaN is `S.1111.111` (both signs; every NaN result is the canonical `0.1111.111` = `0x7F`).
The largest finite value is 448 (`S.1111.110`), the smallest subnormal `2**-9`. Semantics chosen where the format leaves a
choice (they follow ml_dtypes and are checked against it):

* **Overflow is NaN, not saturation.** A result that rounds beyond 448 is NaN (the exact tie at 464 rounds to the even 448;
  anything above is NaN). Conversion from a wider format to `Float8E4M3FN` behaves the same way, and an infinity converts
  to NaN. (The OCP specification also defines a saturating conversion mode; it is not offered, convert with
  `min`/`max` clamps in the program if saturation is wanted.)
* Division by zero has no infinity to produce: `x / 0` is NaN (also `0 / 0`). `sqrt` never overflows.
* Comparisons, `min`/`max`, `neg`, `abs`, integer conversions (NaN to 0, out of range saturates the integer) are as for the
  other formats; `-0` exists and `+0 == -0`.
* Promotion: `Float8E4M3FN` with `Float16`, `BFloat16`, `Float32` or `Float64` is the wider format (its values are all
  exact there); with `Float8E5M2` or a format with at most 4 exponent bits there is no common format (an explicit
  conversion is required), because no infinity-free value set contains the other.

Verification: the arithmetic is checked against the exact rational model with the FN rules for every input pair of all
twelve binary operations, for `Float8E4M3FN` and the other 8-bit FN formats `Float[3, 4]`, `Float[5, 2]`, `Float[2, 3]`;
against ml_dtypes for every pair of `add sub mul div` and the six comparisons, every pattern converted to float32, and
every float16 pattern and random float32 patterns converted to it; and Python = IR = Verilator RTL on the generated
functions.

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
