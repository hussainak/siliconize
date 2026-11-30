# Fixed-point radix-2 FFT

32-point and 64-point complex FFT on scaled integers ([fft.py](fft.py)): ports are
`re, im: Array[SInt[12], n]` in and `tuple[Array[SInt[13], n], Array[SInt[13], n]]` out
(`result_0_<k>` = real part, `result_1_<k>` = imaginary part).

## Algorithm and number format

Constant-geometry (Pease) decimation in frequency: every stage has the same wiring, butterfly `i`
reads `x[i]`, `x[i + n/2]` and writes `y[2i]`, `y[2i+1]`:

    y[2i]   = (a + b) / 2
    y[2i+1] = (a - b) * W / 2        W = exp(-2j*pi*e/n), e = (i >> s) << s, stage s = 0 .. log2(n)-1

The output is `X[k] / n` in bit-reversed order (undone by a constant permutation). Twiddles are
constant tables of Q1.14 integers (computed with `math` at import, so they are module constants for
the compiler); `a - b` times `W` is rounded to nearest (half up) *and* halved in one shift,
`(v + 2^14) >> 15`; the sum path rounds `(a + b + 1) >> 1`; every stage output is wrapped to `SInt[13]`
(never changes a value: magnitudes stay below `sqrt(2) * 2^11`). Per-stage scaling by 1/2 means the
result is exactly `numpy.fft.fft(x) / n`, up to rounding, and nothing can overflow.

**Error bound** (units: 1 LSB of the output, i.e. `X[k]/n`; per component, and also for the complex
magnitude): each stage adds at most `sqrt(2)/2` of rounding and `0.125` of twiddle quantization
(`|dW| <= sqrt(2) * 2^-15`, `|a-b|/2 <= sqrt(2) * 2^11`), and later stages only average
errors, so `|X_hw[k] - X[k]/n| <= 0.832 * log2(n)`: **4.16 LSB for 32 points, 5.0 for 64**
(relative to a full-scale output of 2048 that is 0.2% and 0.24%). Measured on 240 inputs per size
(random, all +-full-scale, pure tones, DC at -2048): worst 2.5 LSB (32) and 2.9 LSB (64), see
`test_fft_error_bound_against_numpy`.

## Verification

* **Independent reference: `numpy.fft.fft`** (floating point, shares no code): the Python design stays
  within the bound above.
* `fft32` (unrolled) and `fft32_loop` (stage loop) call the same `stage()` and are checked **bit-exact
  against each other** in Python; each is bit-exact against its own RTL simulation and XST netlist
  (the golden vectors come from the Python function).

## Results

yosys = `synth_xilinx -family xc6s` (LUT / FF / DSP48A1), XST = ISE synthesis of the bare design,
ISE = place and route in a register harness on the XC6SLX9-2 at 50 MHz.

| design | yosys LUT / FF / DSP | XST LUT / FF / DSP | est. path | cycles per FFT | ISE at 50 MHz |
|---|---|---|---|---|---|
| `fft32` unrolled, 32 points | 5816 / 831 / 122 | 22409 / 831 / 16 | 42.2 ns | 1 | does not fit |
| `fft32_loop` 32 points, 16 shared multipliers | 3212 / 3538 / 16 | 4310 / 3511 / 16 | 13.5 ns | 21 | 19.43 ns, slack +0.57 |
| `fft64_loop` 64 points, 16 shared multipliers, data in RAM | 2894 / 4908 / 4 (+2 RAMB8) | not measured | 15.7 ns | 528 | Spartan-6 board build (with the wrapper): ISE map 4987 LUTs, 98% of the slices, 50 MHz met |

(The `fft32_loop` row predates the break rule, which also removed its fallback exit multiplexer: the Spartan-6 board build ISE map
took 4062 LUTs instead of 4488, with a bare-design count not re-measured here.)

* **`fft32` unrolled**: 80 butterflies, 34 of them with a non-trivial constant twiddle (136 real
  constant multiplies, 122 DSP48A1 in yosys; XST uses its 16 and builds the rest from LUTs): far over
  the device's 5720 LUTs. It is the reference for the loop version.
* **`fft32_loop`** (`@share(multipliers=16)`, the five stages as a hardware loop): the twiddles come
  from a ROM indexed by the stage, the 64 multiplies of a stage share 16 DSP48A1 (4 cycles), five
  iterations, 21 cycles per FFT. Meets 50 MHz in ISE.
* **`fft64_loop`**: same code, six stages. Before the RAM pass it needed 6490 LUTs / 7465 FFs (yosys), all 64
  complex values in registers behind muxes, 49 cycles per FFT: did not fit. Then the two 64-value lists became RAMs
  (double-buffered, 2 RAMB8, `siliconize/memory.py`): one read and one write per cycle per RAM, so a stage takes 66
  cycles and an FFT 528, on 4 multipliers. That was 5310 LUTs in yosys, but the board build (400-byte frames in the
  wrapper) needed 6819 of 5720 in the ISE map: refused. The rest was the loop's exit: `if s == 5: break` made the
  exit values `mux(break, new, carried)`, so every old list element read in the iteration stayed in a register for
  the 64 phases (3354 bits of phase registers, 128 muxes). A counted loop whose break is certain in its last
  iteration now exits with the break's values: 1690 bits of phase registers, board design 4128 LUTs / 6674 FFs
  in yosys, ISE map 4987 of 5720 LUTs, 1410 of 1430 slices, timing met at 50 MHz (scripts/hw_regress.py, `fft64_loop`).

## What does not fit yet, and what would fix it

* `fft64_loop` fits the XC6SLX9, but only just: 98% of the slices (its 6889 flip-flops: the wrapper holds one
  input frame and the design a second copy of it, and holds the result frame as well).
* Unrolled, even the 32-point FFT needs about 22k LUTs in XST (136 constant multiplies): the stage loop is
  the formulation that fits.
