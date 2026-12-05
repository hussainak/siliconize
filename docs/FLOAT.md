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

### Addition and subtraction

`sub` is `add` with the sign of the second operand flipped. The adder is a near / far path design (`softfloat._ADD`), so
that its longest path is short: this is the recurrence of a running sum (below) and of every float loop that accumulates.

* Both operands are unpacked at once; a magnitude compare picks the big one, and the alignment distance is one of two
  subtractions of the exponents (selected by the same compare), so the shifter does not wait for the swap.
* **Far path** (an addition, or a subtraction with distance 2 or more): the small significand is shifted right (a shift of
  `2**k` or more bits leaves only the sticky bit). The sum has at most two leading zeros (more only when the big operand
  is subnormal, and then the left shift is limited by its exponent), so normalisation is a three-way select on the top two
  bits, not a leading-zero count and a barrel shifter.
* **Near path** (a subtraction with distance 0 or 1): there are no sticky bits and the cancellation can be of any depth:
  the leading zeros are counted by a tree (the zero flag of every chunk of bits is read from the difference, a merge of two
  chunks is one mux level), then one shift.
* Both paths round to nearest even with one addition (half an ulp minus one, plus the lowest kept bit) and meet in a
  single mux with the special cases (NaN, infinity, an exact zero result), which are decided from the operands alone.

The result is bit for bit that of the previous swap, align, add, count, shift and round algorithm for every input
(`tests/test_softfloat_add_equiv.py`: exhaustive on the 8-bit formats, all pairs of special patterns and 60,000 random pairs
per format on Float16, BFloat16 and Float32, both operations). Unrolled as plain Python the new text costs more per call
(about 3x: it evaluates both paths), which only matters for the golden model, not for the hardware.

### Square root

`sqrt` is correctly rounded (nearest, ties to even) for every format: `sqrt(-0) = -0`, `sqrt(+inf) = +inf`, a negative
non-zero number (including a negative subnormal and `-inf`) and NaN give the canonical NaN; subnormal inputs are
normalised first. The algorithm normalises the significand, makes the exponent even, and computes the integer square
root of `S * 4**k` by digit recurrence (one restoring step per result bit, a compare and a subtract, unrolled), which is
the form the compiler handles well: no multiplier, no DSP block, and the pipeliner can cut between the steps. The root
has at least `m + 2` bits; the remainder being non-zero is the sticky bit, and the shared rounding routine of the other
operations rounds and packs it (so subnormal results and the tie cases are the same code as in `add` and `mul`).

`np.sqrt` of NumPy floats (`np.float16/32/64` scalars and `NDArray`s) is the same operation: NumPy's square root is correctly
rounded (float16 is computed in float32 and rounded, which is innocuous for a root), `np.sqrt(-1.0)` is NaN with a warning,
and the hardware gives the canonical NaN (tests/test_float8_sqrt.py: Python = IR = Verilator RTL, scalar and array).

Cost (`scripts/float_cost.py --ops sqrt`, whole combinational function, no pipelining, Yosys counts):

| op | Spartan-6 (xc6s) | iCE40 | ECP5 (no DSP) | path, Spartan-6 model |
|---|---|---|---|---|
| f16 sqrt | 258 LUT, 0 DSP | 178 LUT4 + 131 carry | 169 LUT4 + 80 CCU2C | 138.9 ns (7.2 MHz) |
| f32 sqrt | 1964 LUT, 0 DSP | 1222 LUT4 + 792 carry | 1142 LUT4 + 424 CCU2C | 241.1 ns (4.1 MHz) |

So a half-precision root costs about as much as a half-precision adder, and a single-precision root is about the size of
a single-precision divider, with a long path (one compare-subtract per result bit): the compiler pipelines it for the
board clock like any other operation, and it is the operation to share when several roots are needed.

### Exponential

`exp` (`siliconize.exp(x)` in programs, op `exp` in softfloat) is `e**x` in the format of `x`, for any `Format(e, m)`, in the
same compilable integer subset like the other operations. It is **not correctly rounded**: it is
within 0.52 ulp of the exact value for every format tested and equals the correctly rounded result for about 99.5% of the inputs
(an error of at most 0.02 ulp more than rounding the exact value; `exp(0) = 1` exactly). `exp(+inf) = +inf`, `exp(-inf) = 0`, a
NaN gives the canonical NaN, an argument above `ln(max)` is `+inf` (NaN for a `fn` format, which has no infinity) and below the
half of the smallest subnormal 0; the result is subnormal where the exact value is. Python's `math.exp` is not offered (it is a
double-precision Python float, and NumPy's `np.exp` is another algorithm): `siliconize.exp` is the one operation, and
`python_op(fmt, "exp", bits)` runs the very text the hardware is built from.

Algorithm, with `P = m + 8` fraction bits of working precision: the argument becomes a fixed-point number (`P` fraction bits;
arguments of magnitude beyond `ln(2) * (bias + m + 2)` saturate at once) and is multiplied by `log2(e)` (`P + IB + 2` bits,
`IB` the integer bits of that bound): the product is `k + f` with `k` an integer and `f` in `[0, 1)` (a negative argument
takes the complement of the fraction and one off `k`). `2**f` is `T[i] * 2**r`: `i` the top four bits of `f`, `T[i] = 2**(i/16)`
a 16-entry table, and `2**r` for `r < 1/16` a Horner polynomial of the Taylor series of `e**(r ln 2)` with all-positive
coefficients and unsigned fixed point (degree 2 for float16 to 5 for float32: the first omitted term is below `2**-(P+1)`).
The result `T[i] * 2**r * 2**k` goes through the shared rounding routine of the other operations (subnormals and overflow
included). Accuracy against `math.exp` (`tests/test_float_exp.py`, `ulp` = unit in the last place of the result):

| format | inputs | largest error | correctly rounded |
|---|---|---|---|
| float16 | all 65,536 patterns | 0.515 ulp | 99.50% |
| bfloat16 | all 65,536 patterns | 0.520 ulp | 99.89% |
| float32 | 32,000 random (wide range, near 0 and +-1e-3) | 0.516 ulp | 99.41% |

Cost (`scripts/float_cost.py --ops exp`, whole combinational function, Yosys, Spartan-6): float16 414 LUT, 11 DSP48A1, path
157.5 ns; bfloat16 362 LUT, 6 DSP, 128.6 ns; float32 1,079 LUT, 31 DSP, 241.1 ns. The multipliers (range reduction and the
table and polynomial products) make it the largest float operation in DSP blocks: a Softmax of `n` entries unrolled needs `n`
of them (docs/ML.md, "Float inference": LayerNorm, RMSNorm and Softmax).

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
  ECP5 cell models) for float16 add/mul/div/lt/from_int/to_int and float32 add/mul/div/min. YoWASP Yosys 0.71
  `synth_ice40` dies with `wasm trap: call stack exhausted` (abc9, about 400 chained carry cells) on the combinational
  float32 `div`; the synthesis helper (and the iCE40 build script) repeats such a run without abc9 (`-noabc` plus a classic `abc -lut 4`).

`pytest -n 2 tests/test_softfloat.py`.

### Hardware cost

Whole combinational function, no pipelining, as the compiler emits it (`scripts/float_cost.py`; Yosys cell counts;
Fmax is the timing model's estimate of the unpipelined path on the Spartan-6 model, which the pipeliner cuts for a faster
clock). Division is one array divider of `m + 4` quotient bits, so it is large and slow; it is the operation to share or
schedule (`@share(dividers=...)`).

| op | Spartan-6 (xc6s) | iCE40 | ECP5 (no DSP) | path, Spartan-6 model |
|---|---|---|---|---|
| f16 add | 263 LUT, 0 DSP | 411 LUT4 | 365 LUT4 | 34.2 ns (29.3 MHz) |
| f16 mul | 238 LUT, 1 DSP48A1 | 643 LUT4 | 830 LUT4 | 71.4 ns (14.0 MHz) |
| f16 div | 618 LUT, 1 DSP48A1 | 822 LUT4 | 1046 LUT4 | 167.3 ns (6.0 MHz) |
| f32 add | 554 LUT, 0 DSP | 882 LUT4 | 839 LUT4 | 38.7 ns (25.8 MHz) |
| f32 mul | 650 LUT, 4 DSP48A1 | 2922 LUT4 | 3904 LUT4 | 98.4 ns (10.2 MHz) |
| f32 div | 2402 LUT, 4 DSP48A1 | Yosys crash | 4017 LUT4 | 341.5 ns (2.9 MHz) |

(Spartan-6 LUT counts are the sum of the LUT1..LUT6 cells.) The float64 operations compile (add, mul and div are in the
test matrix at RTL level) but were not synthesized for this table.

## Floats in loops: shared units

In a `while`-loop design (an FSM with hardware loops) every float operation used to become its own copy of the soft-float
logic, cut into phases for the clock: a Float32 adder is about 550 LUTs (table above), so a loop body with a few of them
was mostly adders. Since M14.8 the float operations of one kind and format in such a design run on **one shared unit**,
the way multipliers do ([REFERENCE.md, scheduling](REFERENCE.md#floating-point)).

**Design.** `siliconize.floats.lower_graph` keeps the operations of the shared classes as opaque `fop` nodes;
`siliconize.scheduling` treats each class as a multi-cycle shared unit (the scheduler's existing `mc` machinery for
multipliers and dividers):

* The unit is the class's soft-float function, compiled as for the combinational designs, **pipelined for the clock with
  the datapath pipeliner** (`siliconize.pipeline`: the same stage cuts, the same timing model; the operand multiplexer
  is charged to the first stage). It is emitted as a module `<design>_fop_<op>_<format>_pipe` and instantiated once in
  the FSM core. Its operands are multiplexed by the FSM state exactly like a shared multiplier's; its registers advance
  every cycle.
* An operation takes its operands in some phase `p` and its result is read in phase `p + L - 1` (`L` = the unit's
  stages, 5 to 9 for the Float16/Float32 operations at 50 MHz). The unit is **pipelined**: it accepts an operation
  every cycle (initiation interval 1), so independent operations queue behind each other by one cycle, not by `L`. The
  scheduler reserves only the cycle in which the operands are taken, also under modulo scheduling (pipelined loops).
* **Which operations.** Classes with two or more operations in the design, no run-time integer division in their
  function, and `L >= 2` at the clock. A subtraction is an addition of the operand with its sign flipped (what
  `softfloat.sub` is), so it runs on the adder; `a > b`, `a >= b`, `a != b` run on the `<`, `<=`, `==` units (with the
  operands swapped / the result inverted: a NaN gives false for all but `!=`, which is the inverse of `==`). Conversions
  (per source and destination format), `to_int` (per integer type), `sqrt`, `mul`, `add` and so on are classes of their
  own. An operation that fits one clock cycle (a Float32 compare, `neg`, `abs`) is plain logic as before, and the sharing
  would cost more multiplexers than it saves.
* **Division stays lowered.** A pipelined float divider is the array divider, 2,400 LUTs for a Float32; lowered, the
  divisions of the loop run on the scheduler's shared iterative `div` unit (3 quotient bits per cycle, a few LUTs), and
  only the small rest of the function is repeated. The multiplier of a lowered multiplication is the shared integer `mul`
  unit; with two or more float multiplications on a clock the whole multiplication (normalisation, rounding) is a
  float unit instead, and `multipliers=` does not apply to it (one unit per class and format).
* **How many units.** One per class to begin with: the pipelined unit already takes an operation per cycle, so a second
  one only saves the queueing of independent operations (and the clock decides the depth of the unit: a faster clock gives
  more stages and more cycles per iteration, as before). When the schedule is bound by the unit (many independent
  operations of one class per iteration) and the device has room, the compiler adds units, from the program and the device
  alone (no flag): it tries one more unit for every class with more operations than units, keeps the one that improves
  *cycles of a loop iteration x estimated LUTs of the float units* most (two units that halve the cycles qualify; two units
  that save one cycle in nine do not), and repeats. Limits: the units' estimated LUTs (the unit graph's result bits x 0.3,
  `scheduling.LUTS_PER_BIT`, calibrated on the Yosys counts above) stay within half of the device's LUTs per lane
  (`scheduling.FLOAT_LUT_SHARE`; the rest is the FSM, multiplexers, the program's own logic and the wrapper) and their DSP
  blocks within what the multipliers leave. Without a device (`fit` unset) there is one unit per class. The compile report
  says `more float units, 2 x add_Float32 (a loop iteration takes 8 cycles instead of 16; ...)`. Not shared: designs without
  loops (combinational and pipelined designs keep one pipeline per operation, and their Verilog is unchanged), designs
  without a clock (one-cycle phases), stream and cycle-level designs.
* **DSP blocks.** The multipliers inside a unit (a Float32 multiplier is 4 DSP blocks on a Spartan-6, a Float16 one 1) are
  counted in the device's budget (`fit`, per lane), once per unit: the integer multipliers (`mul`) share what is left
  (`xc6slx9: 5 of 16 DSP blocks needed (4 used by float units)`, the compile report names the 4). A unit class whose DSP
  blocks do not fit is lowered (the class with the most blocks first), its multiplications then share the integer
  multipliers; when the units leave no block for even one of the design's own multipliers, every class with multipliers
  is lowered (the adders stay units) and the usual one-multiplier error applies if that does not fit either.
* **Exactness.** The unit computes the same function as the lowered copy (it is the same compiled function). The
  reference model evaluates a unit's operation at its result phase from the operands of its first phase, like the other
  multi-cycle units, and every design is checked Python = float-level IR = scheduled model = Verilator RTL
  (`tests/test_float_loops.py`).

**Measured** (`scripts/float_loop_cost.py`: the board flow with the board's defaults - the board's clock (50 MHz for
all three) and device - then Yosys cell counts of the bare design (`synth_xilinx -family xc6s`, `synth_ice40`, `synth_ecp5`;
LUT6/LUT4 plus inverters), and the average cycles of one call over 20 generated inputs from the cycle-accurate model):

| design (clock 50 MHz) | shared units | xc6s LUT / DSP before -> after | ice40 LUT4 before -> after | ecp5 LUT4 before -> after | cycles / call before -> after (xc6s) |
|---|---|---|---|---|---|
| `examples/float_newton.py` (Float32 Newton sqrt) | add (add + sub) | 4303 / 4 -> 3282 / 4 (-24%) | 6578 -> 5387 (-18%) | 3678 -> 2829 (-23%) | 328.6 -> 338.0 (+3%) |
| `newton_recip` (Float32, `x * (2 - d * x)`) | add (2), mul (3) | 5068 / 2 -> 2269 / 4 (-55%) | 7715 -> 4129 (-46%) | 4635 -> 2104 (-55%) | 840.3 -> 919.0 (+9%) |
| `accumulate_until` (Float32 accumulator) | add (2) | 2170 / 0 -> 1343 / 0 (-38%) | 2674 -> 1550 (-42%) | 2053 -> 1121 (-45%) | 231.3 -> 308.1 (+33%) |
| `products` (Float16, 3 add, 4 mul per iteration) | add (3), mul (4) | 3187 / 3 -> 1041 / 1 (-67%) | 4363 -> 1534 (-65%) | 2685 -> 932 (-65%) | 75.0 -> 96.0 (+28%) |

(`tests/float_loop_programs.py` has the last three.) Newton has one operation of every other class, so only the adder
and the subtractor share. The cycles go up by the queueing of independent operations at the unit and by the extra phase
register in front of a dependent operation (a unit's result is read at the end of its last stage, so an operation that
uses it starts in the next phase); the area drops by 24 to 67%. The numbers are the Yosys counts of
the bare design with the generic per-family synthesis (no wrapper; the board flow maps iCE40 multipliers to SB_MAC16 blocks, so its
LUT4 counts are lower: 3,673 for the Newton design). For the Spartan-6 board (Mojo V3) the compile report's estimate
for the whole board design (`fit`, wrapper included) of the Newton square root goes from 4,631 to 3,788 of 5,720 LUTs (66%).
The shared-unit Newton design passes the full board flow on the Mojo V3, iCEBreaker and ULX3S: lint, RTL simulation,
board (UART) simulation and the Yosys netlist simulation of the family's cell models against the Python vectors (this measurement table is Yosys-only;
`float_newton` itself passes on the Mojo V3, see [HW_RESULTS.md](HW_RESULTS.md)).

**Not changed by M14.8** (the add of M14.16 changes every float design's Verilog): combinational (non-loop) float designs, integer designs and loop designs without float operations
compile to byte-identical Verilog (compared before and after on float_axpy, the Newton and `products` loops without a clock,
gcd, fir, horner, mlp_shared, digit_sum, gcd_lanes, a float dot product and two stream designs).

**Streams with a recurrence.** A float register updated inside a `Stream` design (a running sum, a moving average) takes
`k` cycles per element (`docs/TIMING.md`). The part of the update that does not read the register is hoisted into a front
pipeline at one element per cycle, found from the registers' cone in the graph (no flag), so `k` is the latency of the
state-dependent part only. The float add is one operation on both operands, so for `acc + x` and `y + (x - y) * 0.25` almost
nothing is independent of the register and there is no front pipeline: `k` is the latency of the adder itself, which is why
the adder is a near / far path design ([Addition and subtraction](#addition-and-subtraction), M14.16). On the Spartan-6 board
flow at 50 MHz (Yosys LUTs of the whole Mojo V3 design):

| stream | cycles per element before -> after | LUTs before -> after |
|---|---|---|
| Float32 running sum `acc = acc + x` | 7 -> 3 | 1363 -> 1017 |
| Float32 moving average `y + (x - y) * 0.25` | 19 -> 11 | 3164 -> 2520 |
| Float16 `acc + x * 0.5` (with the front pipeline) | 6 -> 3 | 1191 -> 1005 |

**Limits.** A float loop with the clock unset has no units. The LUT estimate for a further unit is a rough count of the
unit graph, not the vendor tool's. A class is only duplicated, never split further (a unit is the whole operation);
`tests/float_loop_programs.py:wide_sum` (16 independent Float32 additions per iteration) is the case where two adders pay:
a loop iteration 16 -> 8 cycles (still, with the M14.16 adder), 127.8 -> 75.4 cycles per call (xc6s, board flow) and
1653 -> 2605 LUTs (Yosys, bare design), the last two measured with the earlier, larger adder; Newton and the other designs above keep one unit per class (nothing is independent enough to pay for a second).
