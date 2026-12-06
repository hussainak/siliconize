# Timing: delay model, automatic pipelining, vendor timing reports

Measured numbers below come from the hardware-regression board (the *reference board*: a Spartan-6 XC6SLX9 at 50 MHz, the only
Spartan-6 board in `--list-boards`, `<spartan6-board>` in commands). See [HW_RESULTS.md](HW_RESULTS.md).

This page covers how siliconize estimates delays
(`siliconize/timing.py`), how `--clock` pipelines a design (`siliconize/pipeline.py`), how the estimates
were checked against Xilinx ISE, and how `--timing ise` reports real slack.

## 1. The delay model

Every IR operation (and every internal signal of an operation the emitter expands, such as each
step of an array divider) gets a delay in nanoseconds. **The delay includes the net that brings
its operands**: one typical net per logic level. A path's delay is the sum of its operations
plus `reg_overhead`, which is clock-to-out + setup + clock uncertainty of the registers at its ends.

| Parameter (`Family`) | Spartan-6 -2 | What it covers |
|---|---:|---|
| `lut` | 1.15 | one LUT level (mux, bitwise op, ROM level) + its input net |
| `carry_base` + `carry_per_bit`·w | 1.25 + 0.025·w | adder / subtractor / `<`: LUT, carry chain (4 bits per CARRY4), exit, net |
| `carry_chained` + ¼·`carry_per_bit`·w | 1.35 + … | an adder fed by another adder *in the same stage*: the two ripples overlap |
| `dsp_mul` | 5.2 | one DSP48A1 multiplier (≤18×18 signed), mid-path, nets in and out |
| `dsp_step` | 3.1 | per extra DSP row/column of a wider multiplier (cascade + fabric adders) |
| `dsp_add` | 2.75 | an adder fed by a product: XST builds sums of products as DSP post-adders / PCIN→PCOUT cascades, *even for constant weights* |
| `div_base` + `div_per_bit`·m | 2.3 + 0.09·m | one restoring-divider step (subtract + select) with an m-bit divisor |
| `reg_overhead` | 1.15 | Tcko + Tas + clock uncertainty + first-net fanout |
| `fanout_ns` | 0.4 | extra net delay per doubling of a signal bit's fanout beyond 8 loads (a compare result selecting wide muxes) |
| `input_delay` | 1.8 | how late input ports arrive in the board wrapper (input FIFO is distributed RAM) |

Other rules: multiplying by a constant with two canonical-signed-digit terms (e.g. 3, 5, 7, -2+…)
is one adder. More terms cost the slower of an adder tree and a DSP, because XST picks either
one. Barrel shifters cost one LUT per 2 amount bits plus the high-fanout amount nets. `==` and
`!=` are LUT trees.

`ice40`, `ecp5` and `xilinx7` are calibrated against nextpnr (section 2a) and Vivado (section 2b). The open families have a few more
parameters, neutral for Spartan-6: `lut_inputs` (4-input LUTs: reductions take log4 levels), `cmp_extra` (a
comparator's result LUT) and `const_mul_dsp` (Yosys puts every constant product that is not a shift-add tree in a
DSP, so the "slower of tree and DSP" rule below does not apply).

| Parameter (`Family`) | iCE40UP5K | ECP5-25F -6 |
|---|---:|---:|
| `lut` | 5.5 | 1.5 |
| `carry_base` + `carry_per_bit`·w | 5.2 + 0.35·w | 1.5 + 0.04·w (+ `cmp_extra` 0.9 for `<`) |
| `carry_chained` | 2.4 | 1.5 |
| `dsp_mul` / `dsp_step` / `dsp_add` | 9.0 / 5.0 / 3.0 (estimates, see 2a) | 6.1 / 1.65 / 3.3 |
| `div_base` + `div_per_bit`·m | 5.7 + 0.43·m | 2.65 + 0.07·m |
| `reg_overhead` | 2.6 | 1.0 |
| `fanout_ns` | 1.2 | 0.4 |
| `input_delay` | 2.0 | 1.8 (estimates) |

The public interface is stable for other schedulers: `family()`, `op_delay(node, fam)`,
`arrival_times()`, `critical_path()`, plus the new `min_period()`, `wire_delay()`, `mul_delay()`,
`const_mul_delay()`, `is_carry_source()` and `op_delay(..., chained=False)` (operands come from
registers).

## 2. Calibration against ISE (Spartan-6 XC6SLX9-2, ISE 14.7)

**Method.** `scripts/timing_probes.py` compiles 59 probe designs, places and routes each one with
the full ISE flow (XST `-opt_mode Speed` → ngdbuild → map → par → trce, slow corner) and reads the
`.twr`. Each design sits in a register harness (`siliconize.vendors.ise.timing_harness`): every input
port comes from a flip-flop of a shift chain and every output goes to a parallel-load shift
register, so all of the design's paths are register to register. The measured value is
`requirement − worst slack`, which is the worst path's data delay − clock skew + uncertainty.
trce's "minimum period" is floored at 2.666 ns by the clock tree's switching limit, so it is not
used. The constraint was 100 MHz for all probes. The "model" column is what the pipeliner uses
(its own signal-level view: `pipeline(g, 1 MHz).est_period`).

```console
PYTHONPATH=. python scripts/timing_probes.py --jobs 6        # ~10 min with Docker ISE
PYTHONPATH=. python scripts/timing_probes.py --report        # re-read the reports vs the current model
PYTHONPATH=. python scripts/timing_probes.py --clock 50 --pipeline 50 --only mlp_iris prog_div_wide
```

**Residuals.** For the 37 probes above 3 ns (below that the harness and clock tree dominate),
model/ISE has median **1.27**, minimum **0.96** and maximum 2.5. Two probes are under-estimated,
by at most **0.30 ns** (`sum8_16`, `cmul8_3`). The model is deliberately pessimistic where XST
does something better that cannot be relied on:

* **Isolated multipliers** (`mul8`–`mul18`, `cdiv16_10`, `cmul16_12345`: ratio 1.6 to 4.7). When
  a multiply sits directly between registers, XST moves those registers *into* the DSP
  (AREG/BREG/MREG/PREG), and only the DSP's internal setup time remains. In the middle of a path,
  a DSP costs ~5–6.6 ns (seen in the MLP: B→M 3.9 ns + nets).
* **Long combinational dividers** (1.3 to 1.5). XST packs an unbroken subtract/select chain
  tighter (~2.9 ns per step at m=16) than the chain broken by pipeline registers (3.3–3.7 ns per
  step, measured in the pipelined reports). The model uses the pipelined figure, because that is
  the case where it decides where registers go.
* **Dense layers** (`mlp_iris`, `fixed_neuron`: 1.5 to 2.0). XST maps some products to LUTs and some
  to DSP cascades. The model assumes the cascade for every non-power-of-two product, because a
  100 MHz build of the MLP placed exactly such a cascade on its critical path (MREG → 2 cascade
  adds → fabric add, 11 ns) and failed with the cheaper assumption.

A regression test (`tests/test_pipeline.py::test_model_against_ise_calibration`, data in
`tests/data/ise_spartan6_probes.json`) fails if a model change makes any probe more than 10%
optimistic, or moves the median outside 1.0–1.3.

| probe | model (ns) | ISE (ns) | model/ISE |
|---|---:|---:|---:|
| add4 / add16 / add32 / add64 | 2.52 / 2.83 / 3.23 / 4.03 | 2.58 / 2.58 / 2.86 / 3.54 | 0.98 / 1.10 / 1.13 / 1.14 |
| sum4_8 / sum8_8 (adder chains/trees) | 5.45 / 6.88 | 4.14 / 6.67 | 1.31 / 1.03 |
| sum4_16 / sum8_16 | 5.75 / 7.22 | 4.56 / 7.53 | 1.26 / **0.96** |
| lt8 / lt32 / lt64 | 2.60 / 3.20 / 4.00 | 2.71 / 2.71 / 3.62 | 0.96 / 1.18 / 1.11 |
| eq32 / max16 / mux16 / xor32 | 3.45 / 3.95 / 2.30 / 2.30 | 2.50 / 3.85 / 2.29 / 2.32 | 1.38 / 1.03 / 1.00 / 0.99 |
| mul8 / mul16 / mul18 (registers absorbed into DSP) | 6.35 | 2.90 / 2.82 / 4.04 | 2.19 / 2.25 / 1.57 |
| mul24 / mul32 / mul40 | 15.65 / 15.65 / 21.85 | 14.88 / 15.02 / 18.80 | 1.05 / 1.04 / 1.16 |
| cmul8×91 / cmul8×3 / cmul24×1234567 | 6.35 / 3.23 / 15.65 | 5.40 / 3.37 / 14.99 | 1.18 / **0.96** / 1.04 |
| mac16 (a·b+c) | 9.10 | 6.91 | 1.32 |
| div8_8 / div16_8 / div16_16 / div32_16 | 26.5 / 50.6 / 62.1 / 122.0 | 18.6 / 38.2 / 46.1 / 94.5 | 1.43 / 1.32 / 1.35 / 1.29 |
| divs16_8 (signed) / div8_4 | 58.6 / 23.6 | 41.8 / 9.4 | 1.40 / 2.50 |
| rom 16 / 64 / 256 entries, vidx8 | 2.88 / 2.88 / 4.60 / 2.88 | 2.23 / 2.33 / 3.70 / 2.59 | 1.29 / 1.23 / 1.24 / 1.11 |
| shlv16 (barrel shift) | 4.25 | 4.18 | 1.02 |
| programs: div_var / div_wide / div_const | 35.1 / 92.6 / 13.6 | 24.0 / 72.7 / 9.5 | 1.46 / 1.27 / 1.44 |
| programs: big (40×40) / mixed / sort4 | 27.0 / 12.0 / 13.7 | 21.3 / 9.2 / 7.8 | 1.27 / 1.30 / 1.75 |
| examples: neuron / fixed_neuron | 14.3 / 26.1 | 9.35 / 13.2 | 1.53 / 1.98 |
| mlp_iris / dot8 / poly / div_chain / mul_wide | 62.5 / 25.6 / 45.4 / 98.9 / 15.7 | 41.0 / 22.3 / 33.6 / 45.1 / 15.0 | 1.52 / 1.15 / 1.35 / 2.20 / 1.04 |

Full per-probe table with logic/route split: `scripts/timing_probes.py --report`.

## 2a. Calibration against nextpnr (iCE40UP5K and ECP5-25F -6)

The same method as section 2, with Yosys + nextpnr in place of ISE. `scripts/timing_probes.py --flow ice40|ecp5` takes the
59 probe designs and the same register harness (`siliconize.vendors.ise.timing_harness`; the harness text is plain Verilog),
synthesises it with the board flow's own Yosys command (`flows.open_synth`: `synth_ice40 -dsp` for the iCEBreaker,
`synth_ecp5` for the ULX3S) and places and routes it with nextpnr on the iCE40UP5K-SG48 or the ECP5-25F (CABGA381, speed
grade 6), seed 1, no pin constraints. The measured value is `1000 / Fmax` of the post-route report, which includes clock-to-out
and setup, so it compares with `pipeline(g, 1 MHz).est_period` like the ISE numbers do. The target is 200 MHz, which no probe
reaches, so nextpnr works as hard as it can and its Fmax is the limit of the design (with a reachable target it stops early).
Versions: `yowasp-nextpnr-ice40/ecp5` 0.11.1 and `yowasp-yosys` 0.71. The measurements are in `tests/data/nextpnr_probes.json`.

```console
PYTHONPATH=. python scripts/timing_probes.py --flow ice40 --jobs 2     # ~15 min; --flow ecp5 the same
PYTHONPATH=. python scripts/timing_probes.py --flow ecp5 --report      # the current model against the stored results
PYTHONPATH=. python scripts/timing_probes.py --flow ice40 --pipeline 40 --clock 40 --only div16_16 mlp_iris
python scripts/calibrate_open.py --board icebreaker --jobs 2           # every hw_regress design on a board, nextpnr verdicts
```

**What the data said.**

* **iCE40UP5K: the old estimate was far too fast.** Registers cost 1.39 ns clock-to-out plus 1.23 ns setup, a net between
  logic cells 1.8-3.4 ns, a carry hop 0.28 ns a bit with 0.35 ns on average (a hop to the next tile every 8 bits), and a
  carry chain needs 0.66 + 0.87 ns and another net to leave it. Before, the model was 0.3 to 0.7 times nextpnr on every
  adder, compare, divider and LUT path (37 of 56 probes more than 10% optimistic, 10 of them by more than half); a
  design planned by it for 40 MHz missed 25 ns in 12 of 20 built probes. Now `reg_overhead` 2.6, `carry_base` 5.2 + 0.35 ns a bit,
  `lut` 5.5, a divider step 5.7 + 0.43 ns a divisor bit (div16_16: 13.1 ns a step measured, 13.0 modelled).
* **ECP5: the old estimate was close** (median 1.01) but optimistic by up to 26% on compares, LUT paths and the remainder
  of a constant division, and 1.3 to 1.5 times pessimistic on wide multipliers and constant products. Now carries are 0.04 ns
  a bit, a compare pays 0.9 ns more than an add (`cmp_extra`: the signed fix-up and the result LUT; lt8 3.8 ns, add4 2.7 ns),
  a DSP row costs 1.65 ns (`dsp_step`, mul40 15.2 ns).
* **4-input LUTs.** A 64-input compare tree is three levels, not two (`Family.lut_inputs`, used by `==`, `!=`, reductions and
  by the ROM-sized `sel` rule through the LUT count).
* **Constant products are DSPs.** Yosys maps every `*` by a constant that is not a shift-add tree to a DSP (`cmul16x12345`
  and `cdiv16_10` are one DSP, 6.9 ns, where the "slower of tree and DSP" rule said 28.8 ns on the iCE40), and the
  remainder's `q * d` too: `div_const` has two DSPs in series (`const_mul_dsp`, `const_star_delay`; the compiler's own
  shift-add trees stay LUTs and are costed as adders).
* **Not calibrated, and why.** The iCE40's SB_MAC16: Yosys moves the registers around a multiplier into the block, and
  nextpnr then reports the path of its control logic (7.4 to 8.4 ns for `mul8`-`mul16`), not the multiplier's. Its
  `dsp_*` values stay the earlier estimates and are 1.4 to 3.6 times (up to 12 on `dot8`) pessimistic on the probes;
  this is the safe side. The iCE40HX parts have no DSP: their multipliers are LUTs, much slower, and not modelled.
  A 256-entry ROM (`rom8`) is inferred as block RAM; the ECP5 number is the RAM's clock-to-out (5.6 ns), 20% above the
  model, and the iCE40's 8.0 ns is 2.4 times below it. Neither is a LUT path and the test leaves `rom8` out.
* **Input delay.** `input_delay` (the wrapper's FIFO register to the design) stays 2.0 ns (iCE40) and 1.8 ns (ECP5):
  in the board builds the first net from the wrapper's frame register is 3.6 ns on the iCE40 against 1.76 for a typical
  one. It is not fitted separately.
* **Fanout.** `fanout_ns` (1.2 iCE40, 0.4 ECP5) is the one parameter chosen without a probe of its own: `max16` (compare
  selecting 16 muxes) is 20.0 ns on the iCE40 and the model gives 20.1 ns with it, 18.4 without.

Model against nextpnr, before and after (ratio model / nextpnr; 1.00 is exact, below 0.90 is more than 10% optimistic):

iCE40UP5K (nextpnr post-route, probes in the register harness):

| probe | model after (ns) | nextpnr (ns) | before | after |
|---|---:|---:|---:|---:|
| add4 / add16 / add64 | 9.6 / 13.8 / 30.6 | 9.2 / 13.6 / 30.3 | 0.47 / 0.54 / 0.64 | 1.04 / 1.01 / 1.01 |
| sum4_8 / sum8_8 (adder chains) | 17.5 / 20.9 | 14.1 / 22.1 | 0.69 / 0.55 | 1.24 / 0.95 |
| lt8 / lt32 / lt64 | 10.6 / 19.0 / 30.2 | 9.5 / 17.9 / 29.0 | 0.53 / 0.62 / 0.66 | 1.11 / 1.06 / 1.04 |
| eq32 / max16 / mux16 / xor32 | 19.1 / 20.1 / 8.1 / 8.1 | 13.7 / 20.0 / 8.6 / 7.4 | 0.34 / 0.43 / 0.36 / 0.42 | 1.39 / 1.00 / 0.94 / 1.09 |
| mul8 / mul16 / mul18 | 11.6 / 11.6 / 26.6 | 7.4 / 8.4 / 12.8 | 1.42 / 1.25 / 1.99 | 1.57 / 1.38 / 2.08 |
| mul24 / mul32 | 26.6 / 36.6 | 16.5 / 21.5 | 1.54 / 1.65 | 1.61 / 1.70 |
| cmul8x91 / cmul16x12345 / cmul24x1234567 | 23.7 / 21.6 / 26.6 | 13.4 / 8.1 / 15.8 | 0.97 / 3.57 / 3.34 | 1.76 / 2.68 / 1.68 |
| mac16 (a*b+c) | 28.4 | 8.0 | 2.56 | 3.57 |
| div8_8 / div16_8 / div16_16 / div32_16 | 81.2 / 154.3 / 209.4 / 410.7 | 76.8 / 156.5 / 210.1 / 425.5 | 0.54 / 0.51 / 0.56 / 0.55 | 1.06 / 0.99 / 1.00 / 0.97 |
| divs16_8 / cdiv16_10 | 198.6 / 42.2 | 169.2 / 7.6 | 0.58 / 6.47 | 1.17 / 5.56 |
| rom4 / rom6 / rom8 / vidx8 | 13.6 / 13.6 / 19.1 / 13.6 | 6.9 / 12.2 / 8.0 / 12.9 | 0.56 / 0.32 / 0.79 / 0.30 | 1.97 / 1.11 / 2.39 / 1.05 |
| shlv16 | 17.4 | 13.8 | 0.42 | 1.26 |
| programs: div_var / div_wide / div_const | 125.1 / 319.6 / 47.2 | 99.2 / 290.7 / 19.7 | 0.58 / 0.58 / 1.52 | 1.26 / 1.10 / 2.40 |
| programs: sort4 / mixed | 63.1 / 27.9 | 41.0 / 13.8 | 0.55 / 1.43 | 1.54 / 2.02 |
| examples: neuron / fixed_neuron | 43.0 / 97.5 | 29.8 / 43.3 | 0.73 / 0.93 | 1.44 / 2.25 |
| mlp_iris / dot8 / poly / div_chain | 177.1 / 91.8 / 124.5 / 300.6 | 133.9 / 7.4 / 22.2 / 171.5 | 0.68 / 7.15 / 4.23 / 0.91 | 1.32 / 12.39 / 5.61 / 1.75 |

ECP5-25F -6:

| probe | model after (ns) | nextpnr (ns) | before | after |
|---|---:|---:|---:|---:|
| add4 / add16 / add64 | 2.7 / 3.2 / 5.1 | 2.7 / 3.1 / 4.8 | 0.97 / 1.06 / 1.28 | 1.01 / 1.02 / 1.06 |
| sum4_8 / sum8_8 (adder chains) | 6.1 / 7.7 | 4.9 / 7.9 | 1.04 / 0.80 | 1.23 / 0.97 |
| lt8 / lt32 / lt64 | 3.7 / 4.7 / 6.0 | 3.8 / 4.8 / 5.8 | 0.74 / 0.88 / 1.05 | 0.98 / 0.98 / 1.02 |
| eq32 / max16 / mux16 / xor32 | 5.5 / 5.9 / 2.5 / 2.5 | 4.0 / 4.8 / 2.3 / 2.6 | 0.75 / 0.88 / 0.87 / 0.78 | 1.38 / 1.23 / 1.09 / 0.97 |
| mul8 / mul16 / mul18 | 7.1 / 7.1 / 7.1 | 7.0 / 7.0 / 7.2 | 0.93 / 0.93 / 0.90 | 1.02 / 1.02 / 0.98 |
| mul24 / mul32 | 12.1 / 12.1 | 11.2 / 12.1 | 1.38 / 1.28 | 1.07 / 1.00 |
| cmul8x91 / cmul16x12345 / cmul24x1234567 | 7.2 / 7.1 / 12.1 | 4.7 / 6.9 / 11.7 | 1.32 / 1.49 / 1.46 | 1.52 / 1.02 / 1.03 |
| mac16 (a*b+c) | 10.4 | 10.3 | 0.95 | 1.01 |
| div8_8 / div16_8 / div16_16 / div32_16 | 28.2 / 53.9 / 62.8 / 123.1 | 25.1 / 52.1 / 58.5 / 120.0 | 0.96 / 0.89 / 1.05 / 1.01 | 1.12 / 1.03 / 1.07 / 1.03 |
| divs16_8 / cdiv16_10 | 64.2 / 14.9 | 60.8 / 6.9 | 0.90 / 2.66 | 1.06 / 2.16 |
| rom4 / rom6 / rom8 / vidx8 | 4.0 / 4.0 / 5.5 / 4.0 | 2.4 / 2.9 / 6.8 / 3.4 | 1.05 / 0.85 / 0.58 / 0.74 | 1.68 / 1.36 / 0.80 / 1.19 |
| shlv16 | 5.0 | 4.8 | 0.78 | 1.06 |
| programs: div_var / div_wide / div_const | 39.4 / 98.2 / 18.2 | 34.1 / 91.4 / 18.1 | 0.96 / 0.98 / 0.80 | 1.15 / 1.07 / 1.01 |
| programs: sort4 / mixed | 21.3 / 13.6 | 9.1 / 9.6 | 1.51 / 1.23 | 2.35 / 1.41 |
| examples: neuron / fixed_neuron | 14.7 / 28.9 | 10.1 / 14.4 | 1.09 / 1.43 | 1.45 / 2.01 |
| mlp_iris / dot8 / poly / div_chain | 57.3 / 30.2 / 42.0 / 105.2 | 47.0 / 18.1 / 30.4 / 57.6 | 0.91 / 1.52 / 1.54 / 1.57 | 1.22 / 1.67 / 1.38 / 1.83 |

**Residuals.** iCE40: median 1.26, minimum 0.94, no probe more than 10% optimistic (37 were before), the large ratios are
the DSP probes. ECP5: median 1.06, minimum 0.97 (`rom8`, block RAM, aside), none optimistic by more than 3%
(16 by more than 10% before). The regression test (`tests/test_timing_open.py::test_model_against_nextpnr_calibration`)
fails if a model change makes any probe more than 10% optimistic or moves the median outside 1.0-1.35.

**Pipelined designs (the pipeliner uses these numbers).** The probes pipelined for a clock (`--pipeline`), nextpnr's period
against the target period; before = the old model. At 40 MHz on the iCE40 (25 ns): before, 12 of 20 built designs missed
(div16_16 31.6 ns, div32_16 32.9, div_wide 37.3, div_var 42.6, div_chain 44.4, mlp_iris 38.2, sort4 33.6, fixed_neuron 28.8,
neuron 26.9, sum8_16 26.1, and the single-stage add64 and lt64); after, 2 of 20 miss (add64 30.3 ns, lt64 29.0: one adder
or compare, which is not split, and the plan says so), the others are between 7 and 24.8 ns, latencies up from 4 to 7
(div_var), 6 to 14 (mlp_iris), 9 to 17 (div_chain); mul40 and prog_big do not build on the iCE40 at all. At 100 MHz on the
ECP5 (10 ns) all 22 met before and after; latency changes: sum8_16 1 to 2, mul24 3 to 2, cdiv16_10 3 to 2, div_wide 14 to 15,
div_var 6 to 7, sort4 2 to 4, neuron 2 to 3, prog_big 7 to 6, fixed_neuron 3 to 4, div_chain 16 to 17, poly 10 to 9, mlp_iris 7 to 9.

**Every hw_regress design on a board** (`scripts/calibrate_open.py`, the board's own clock, nextpnr verdict; before = the
model of 0.9.0):

| | iCEBreaker (iCE40UP5K, 12 MHz) before | after | ULX3S 25F (ECP5, 25 MHz) before | after |
|---|---:|---:|---:|---:|
| clock met | 36 | **50** | 54 | **56** |
| clock missed | **15** | 0 | 3 | 1 |
| does not fit the device | 12 | 13 | 6 | 6 |
| no free pins on the board (`i2c_probe`, `concurrent_probe`) | 2 | 2 | 2 | 2 |
| generated Verilog unchanged | | 40 of 65 | | 39 of 65 |

* iCEBreaker, fixed: `float_axpy`, `ml_float16`, `div_var_50mhz`, `div_wide_50mhz`, `ratios_1div`, the six Iris
  classifiers (`iris_torch` ... `iris_tflite`), `ml_nonlinear`, `ml_softmax` and `ml_layernorm`, all of which missed 12 MHz
  (periods 56 to 100 ns against 83 ns) with the old model; none that met before misses now. `float_moving_average`
  missed before (4,512 cells) and no longer fits (the extra pipeline registers need more than the 5,280 cells).
  Latency: `float_axpy` 6 to 12, `float_moving_average` 7 to 15, `ml_softmax` 5 to 9, `div_wide_50mhz` 3 to 5,
  `mul_wallace_u` 1 to 3, `div_var_50mhz`, `fixed_neuron`, `mul_booth_s`, `iris_forest` 1 to 2, `bitonic16` 2 to 3.
  Cells: 23 designs differ, 67,909 before and 70,865 after in total (+4%).
* ULX3S 25F, fixed: `bitonic16` (1 to 2 stages, 10,101 to 7,343 LUTs: the pipeline registers let the placer do better) and
  `ml_float16_norm`. `tiny_transformer` (21,908 of 24,288 LUTs, a multi-cycle design with no estimate) misses 25 MHz before
  and after (44.9 ns). Latency: `float_axpy` 5 to 6, `div_var_50mhz` and `bitonic16`, `mul_wallace_u` 1 to 2,
  `ml_int4_sigmoid` 2 to 3, `float_moving_average` 6 to 7, `ml_layernorm` 9 to 10. LUTs: 26 designs differ, 130,757 before and
  131,540 after in total (+0.6%).
* "Does not fit" on the ULX3S-25F was nextpnr running out of multipliers: the 25k die has 28 `MULT18X18D` (nextpnr's
  utilisation report for `--12k`, `--25k`, `--45k`, `--85k`: 28, 28, 72, 156, which are also the data sheet's counts of 18x18
  multipliers; `scheduling.DEVICES` said 56 and 80 for the 25F and 45F), and the board's part string (`LFE5U-25F-6BG381C`) did not
  match any `DEVICES` key, so an ECP5 board got no multiplier budget at all. Both are fixed in M16.14 (section 2c).
* The Spartan-6 results do not move: `scripts/snapshot_verilog.py`, 1,470 design x variant runs (the two new open-flow
  variants included), the `default`, `clock50` and `mojo_v3` variants compare identical in every file (two programs whose
  `main` prints run times, `riscv/build_board.py` and `sha256`, differ in their console text in every run). The
  iCE40 and ECP5 variants change in 236 and 240 runs: 80 and 73 designs get different Verilog (more stages), the others
  only a different timing estimate in the console.

**Limits.** One seed and one nextpnr version. The harness has no board wrapper: the whole-board Fmax of a design that
fits (`add`: 30.7 MHz on the iCE40UP5K) is the UART wrapper's, not the datapath's. Multi-cycle designs and loops are
scheduled into phases under the budget and print no estimate, so the table has no model number for them; their verdict is
nextpnr's alone. The iCE40's DSP, a block-RAM ROM and nets of more than 8 loads are the known weak points above.

## 2b. Calibration against Vivado (Artix-7 -1, xc7a35ticsg324-1L, Vivado 2026.1)

The `xilinx7` family was an estimate until M16.15. It is now calibrated the way section 2a calibrates the open families: the
same 59 probe designs through the register harness, `scripts/timing_probes.py --flow vivado` (the flow of
`siliconize/vendors/vivado.py`, out-of-context synthesis, place and route, `report_timing_summary`; the measured period is the
clock period minus the worst setup slack), data in `tests/data/vivado_probes.json`. The parameters were fitted to the
measurements (`lut` 0.88, `carry_per_bit` 0.04, `reg_overhead` 1.7, `fanout_ns` 0: Vivado replicates high-fanout nets),
keeping every probe above the measurement (the safe side).

| | before (estimated) | after (calibrated) |
|---|---|---|
| median model / Vivado | 0.87 | 1.29 |
| smallest model / Vivado | 0.59 (`lt8`) | 1.07 |
| probes more than 10% optimistic | 31 of 59 | 0 |
| optimistic examples | add64 0.65, xor32 0.63, lt8 0.59 | add4 1.20, add64 1.17, lt32 1.27, div16_16 1.23, xor32 1.08 |

Two properties of Vivado explain the probes the model stays pessimistic on: it moves the harness's registers into the
DSP48E1 (input, multiplier and output registers), so a probe with a DSP multiplier times only the paths inside the DSP
(2.1-4.6 ns), and a divider by a 4-bit divisor is built far faster than the model's per-step cost (`div8_4`, 2.5x).

**The safety margin is computed, not chosen.** The pipeliner and the scheduler keep each stage at
`period * (1 - margin)` of estimated delay. If the model under-estimates a path by the factor r = (Vivado's post-route critical
path) / (the model's estimate of it), the path takes `period * (1 - margin) * r`, which fits the period when
`margin >= 1 - 1/r`. So `margin = 1 - 1/max(r)` over every measured design, rounded up to 0.01 (`timing.safe_margin`,
`Family.margin`). The ratios are taken for the probes (all below 1: the model is above Vivado) and for the ML designs built
for the Arty (`scripts/calibrate_margin.py` writes `tests/data/vivado_margin.json`: the model's longest per-cycle path of the
design, from its schedule and pipelines, and Vivado's, 100 MHz clock):

| design (built at margin 0.27) | model (ns) | Vivado (ns) | Vivado / model |
|---|---|---|---|
| `ml_conv_dilated` | 7.24 | 8.32 | 1.15 |
| `ml_conv_grouped` | 7.24 | 9.29 | 1.28 |
| `ml_bilstm` | 7.66 | 9.87 | 1.29 |
| `ml_groupnorm` | 7.66 | 11.18 | 1.46 |

The largest, 1.46, gives `margin = 0.32` for `xilinx7` (Spartan-6's 0.10 was not derived this way: it was set from the ISE
runs of section 4 and left alone; the other open families use it too). `tests/test_timing_vivado.py` recomputes the margin
from the data and requires `Family.margin` to equal it. The first margin of this calibration was 0.10 (the probes alone),
which left the larger designs short: the ratios of the designs are larger than the probes' because routing is 57-85% of
a path in a design that fills 20-70% of the device.

Rebuilt at the derived margin (`scripts/hw_regress.py --board arty_a7_35`, 100 MHz):

| design | before calibration | margin 0.10 (probes) | margin 0.32 (derived) | LUTs / FFs / DSP / BRAM at 0.32 |
|---|---|---|---|---|
| small MLP (`test_vivado.py`) | 83.9 MHz | 105.9 MHz | 111.5 MHz (met) | 2654 / 2251 / 8 / 1 |
| `ml_conv_grouped` | 102.1 | | 102.0 (met) | 5143 / 5899 / 2 / 4 |
| `ml_conv_dilated` | 108.0 | | 121.4 (met) | 4659 / 4646 / 2 / 3 |
| `ml_bilstm` | 61.5 | 91.7 | 101.1 (met) | 6837 / 5284 / 40 / 6 |
| `ml_groupnorm` | 80.1 | 89.6 | **93.1 (misses 100 MHz)** | 14272 / 18760 / 22 / 3 |

**`ml_groupnorm` and the first cycle of a multi-cycle unit (M16.23).** Its critical path was the first cycle of a shared
multi-cycle multiplier: the FSM state register (fanout 385) selects the operand among 10 sources (5 LUT levels with 1.0 ns
nets) and the product starts in a DSP48E1 whose A input is not registered (3.7 ns setup). The estimate of that cycle
(`mc_geometry`: two LUTs for the operand multiplexer and the DSP, 7.66 ns) did not contain the select decode of the state
register that `_select_levels` prices for a shared one-cycle unit, so no margin shortened it. Now `mc_geometry` takes the
select levels of the unit (`_select_levels`, one for an unshared unit) and the first cycle pays them, for every family and
for both the multiplier and the divider. Counting them alone is not enough: the first cycle of a chunked multiplier is then
no faster than the one-cycle operation, so a multiplier that cannot meet the period starts with a cycle of its own that only
registers the operands (`reg` in the geometry; the unit takes one cycle more; the multiplier then runs from registers, like
its other cycles). Such a multiplier's last cycle only adds the registered last chunk product, so the next operation may register its operands in it: the unit takes a new operation every L - 1 cycles (`occupancy`). Its result comes from its registers only, so another unit's result may be its operand in the same state (it is only registered; the Verilog emits the unit's registers and result before its operand multiplexers). `fir_acc` on one multiplier at 100 MHz: 7 cycles per iteration, pipelined II 6, as before. The unit keeps its old shape when the first cycle fits. Measured (Vivado 2026.1, Arty A7-35T, 100 MHz): `ml_groupnorm` 93.1 MHz (misses) -> 103.1 MHz (met), 22 DSP48E1 as before,
13772 LUTs (14272). A first version that only counted the levels made the unit look no faster than the plain operation, so the
scheduler dropped the multi-cycle unit (88 DSP48E1, 70.3 MHz); the operand register cycle is what meets the clock. Over the
snapshot set (1470 design variants of all five clock/board variants) one changes: `wide_among_narrow` on the Mojo V3
(Spartan-6, ISE: 54.9 -> 54.8 MHz against the 50 MHz clock, both met; its multi-cycle first cycle is estimated 16.0 ns, was 13.7).
The iCE40 and ECP5 variants and the other designs are byte-identical; a divider that cannot fit its first cycle
(`div_by_expr`, 2 dividers, 100 MHz) now registers its operands first (exhaustive simulation equal to Python).

Fit estimate (`fit.py`): the Artix-7 LUT estimate is calibrated against Vivado's synthesis (M16.24). `scripts/calibrate_fit.py --board
arty_a7_35` compiles every `scripts/hw_regress.py` design for the Arty A7 (75 designs; the two cycle-level pin designs have no board
wrapper), runs `synth_design` and `report_utilization` on the board design (synthesis only, a few minutes each, two Vivado runs at once),
counts the same design with Yosys (`synth_xilinx`) and writes `tests/data/vivado_map_luts.json` (slice LUTS, registers, DSP48E1 and block
RAM tiles of both). The estimate is `1484 + 0.305 LUT + 2.18 CARRY4 + 48.4 DSP48E1` over the Yosys counts (`fit.XILINX7`), a linear
programme as for Spartan-6 and MAX 10: never below Vivado's LUT count of any design, its overestimate smallest where the designs are big
(1.00 / 1.06 / 1.26 minimum / mean / maximum of estimate over Vivado for the 7 designs above 5,000 LUTs). Flip-flops and ROM bits earned no
weight (the coefficient is 0). The DSP term is the one new in this fit: Yosys maps the multipliers of a design to DSP48E1 blocks, Vivado builds
many of them from LUTs (`matmul4_fit`: 64 Yosys DSP blocks, none in Vivado, 5,123 LUTs against Yosys' 787; `ml_conv_dilated` 56 against 2);
without the term the fit needs a constant of 4,700 LUTs and refuses designs that fit. `tests/test_fit.py` recomputes the coefficients from the data
and pins "estimate >= Vivado" on every design. Artix-7 is now an enforced family: a board build whose estimate is above the 20,800 LUTs
is refused, the ML layout loop (`QuantizedModel.write(board=...)`) judges layouts with it, and a design above 90% gets the routing warning.

## 2c. ECP5 board fixes (M16.14)

Found by the whole-board builds of section 2a (`scripts/calibrate_open.py --board ulx3s_25f`).

* **Device matching.** `board_defaults` cut the part at the first `-` (`LFE5U`), which names no `DEVICES` entry. It now
  matches the whole part string, longest key first (`lfe5u-25f` for `LFE5U-25F-6BG381C`), for every board of the catalog:
  mojo_v3 `xc6slx9`, icebreaker `ice40up5k`, ulx3s_12f/25f/45f/85f `lfe5u-*`, arty_a7_35 and basys3 `xc7a35t`, max1000
  `10m08`; the Tang Nano 9K has no `DEVICES` entry (no device budget, as before). The ULX3S boards now get the board's multiplier
  budget and the `fit` device.
* **DSP counts** of the ECP5 entries are the `MULT18X18D` that nextpnr reports for the die: 28 (12F, 25F), 72 (45F), 156 (85F).
* **Sharing.** With the budget, `mlp_fit`, `matmul4_fit`, `seq_lstm`, `ocr8_cnn`, `ocr8_jax` and `ocr8_cnn4` share their
  multipliers and place on the 25F (before: "no BELs remaining for MULT18X18D").
* **Compare / add after a mux (`Family.lut_to_carry`).** The six designs placed but four missed 25 MHz by 1.1 to 1.2 times
  (ocr8_cnn 46.6 ns, seq_lstm 44.5, ocr8_jax 42.8, ocr8_cnn4 41.8; the loop scheduler had planned phases of up to 35 ns). The
  critical path of ocr8_cnn is an argmax: eight times compare, select. New probes `argmax2/4/8` (a chain of compare and
  select) measure 5.3 / 18.9 / 43.0 ns on the ECP5 and the model said 5.6 / 15.9 / 36.6: 1.0 ns a stage too little, the net from
  a LUT into the carry chain's input pins (the compares of the other probes read registers). An adder or comparator with an
  operand that a mux or gate of the same stage computes pays `lut_to_carry` (ECP5 1.0 ns; neutral, 0, for the other families:
  the iCE40 measures 18.2 / 55.0 / 127.6 against the model's 19.6 / 56.7 / 131.3 and needs nothing). After: argmax4 and
  argmax8 0.95 and 0.99 of nextpnr, and ocr8_cnn 32.6 ns, ocr8_jax 37.0, ocr8_cnn4 37.7.
* **Crowded device (`Family.crowd_slope`).** With the argmax term `seq_lstm` still missed: 44.8 ns for phases planned at
  34.9. Its critical path is a shared DSP with a clamp and an add or compare behind it and nets of 2.3 to 3.9 ns, where the
  probes (small, logic close together) have 1 ns. The effect is not specific to one design: over the multi-cycle designs built
  for the ULX3S-25F, nextpnr's period divided by the model's slowest phase (plus the 1.0 ns register overhead) grows with the
  share of the device that Yosys' LUT4 count takes (the compiler's own number, `siliconize.fit`; nextpnr's `TRELLIS_COMB` is
  about 1.4 times larger). Data in `tests/data/crowding_points.json` (the ratio is the model's slowest phase against the
  whole board's nextpnr period; below 15 ns that period is the UART wrapper's own, about 11 ns, and the design is not
  measured: those rows are kept and marked):

| design | Yosys LUT4 | share of 24,288 | slowest model phase (ns) | nextpnr period (ns) | nextpnr / (phase + 1.0) | used in the fit |
|---|---:|---:|---:|---:|---:|---|
| ratios_1div | 534 | 2.2% | 34.0 | 31.6 | 0.90 | yes |
| mul_shiftadd_s | 645 | 2.7% | 7.3 | 10.6 | 1.28 | no (wrapper floor) |
| gcd | 647 | 2.7% | 7.8 | 7.7 | 0.88 | no (wrapper floor) |
| systolic2 | 779 | 3.2% | 17.1 | 11.7 | 0.65 | no (wrapper floor) |
| gcd_lanes | 820 | 3.4% | 7.8 | 8.1 | 0.92 | no (wrapper floor) |
| bundle_add_gcd | 831 | 3.4% | 7.8 | 11.2 | 1.27 | no (wrapper floor) |
| systolic4 | 1047 | 4.3% | 18.7 | 17.2 | 0.87 | yes |
| matmul4_fit | 1300 | 5.4% | 17.6 | 17.8 | 0.96 | yes |
| matmul4_fit (round 2) | 1300 | 5.4% | 17.6 | 17.8 | 0.96 | yes |
| matmul4_fit (round 1) | 1300 | 5.4% | 17.6 | 17.8 | 0.96 | yes |
| mlp_shared | 1749 | 7.2% | 32.6 | 21.6 | 0.64 | yes |
| mlp_fit | 1938 | 8.0% | 34.8 | 23.2 | 0.65 | yes |
| mlp_fit (round 1) | 1958 | 8.1% | 34.3 | 22.7 | 0.64 | yes |
| mlp_fit (round 2) | 2026 | 8.3% | 32.4 | 24.2 | 0.72 | yes |
| sha256 | 2301 | 9.5% | 20.2 | 12.0 | 0.57 | no (wrapper floor) |
| matmul8_loop | 2503 | 10.3% | 19.8 | 18.0 | 0.87 | yes |
| float_newton | 3210 | 13.2% | 34.8 | 30.3 | 0.85 | yes |
| ml_float16 | 3293 | 13.6% | 34.5 | 24.6 | 0.69 | yes |
| fft32_loop | 4531 | 18.7% | 16.4 | 18.8 | 1.08 | yes |
| ml_float16_norm | 5363 | 22.1% | 35.0 | 39.4 | 1.10 | yes |
| aes128 | 5675 | 23.4% | 19.5 | 13.7 | 0.67 | no (wrapper floor) |
| riscv | 5836 | 24.0% | 34.5 | 20.9 | 0.59 | yes |
| ocr8_jax (round 2) | 5858 | 24.1% | 25.7 | 29.1 | 1.09 | yes |
| ocr8_cnn (round 3) | 5901 | 24.3% | 25.2 | 29.3 | 1.12 | yes |
| ocr8_cnn (round 2) | 5981 | 24.6% | 26.4 | 29.6 | 1.08 | yes |
| ocr8_jax | 6026 | 24.8% | 34.0 | 37.0 | 1.06 | yes |
| ocr8_jax (round 3) | 6030 | 24.8% | 24.2 | 29.4 | 1.17 | yes |
| ocr8_cnn | 6039 | 24.9% | 33.9 | 32.6 | 0.93 | yes |
| ocr8_cnn (round 1) | 6044 | 24.9% | 29.0 | 31.6 | 1.05 | yes |
| bitonic32_loop | 6152 | 25.3% | 18.0 | 18.7 | 0.98 | yes |
| ocr8_jax (round 1) | 6189 | 25.5% | 28.6 | 31.7 | 1.07 | yes |
| fft64_loop | 7447 | 30.7% | 25.0 | 26.3 | 1.01 | yes |
| ocr8_cnn4 (round 3) | 7667 | 31.6% | 22.8 | 37.0 | 1.56 | yes |
| ocr8_cnn4 (round 1) | 7777 | 32.0% | 25.8 | 38.6 | 1.44 | yes |
| ocr8_cnn4 (round 2) | 7809 | 32.2% | 23.1 | 36.2 | 1.50 | yes |
| ocr8_cnn4 | 7869 | 32.4% | 34.1 | 37.7 | 1.07 | yes |
| tiny_transformer (round 3) | 9085 | 37.4% | 20.4 | 30.6 | 1.43 | yes |
| tiny_transformer (round 1) | 9158 | 37.7% | 22.6 | 32.1 | 1.36 | yes |
| tiny_transformer (round 2) | 9190 | 37.8% | 21.2 | 29.0 | 1.31 | yes |
| tiny_transformer | 9395 | 38.7% | 27.5 | 41.4 | 1.45 | yes |
| tiny_transformer | 9712 | 40.0% | 34.8 | 44.9 | 1.26 | yes |
| seq_lstm (round 1) | 11219 | 46.2% | 21.6 | 26.8 | 1.19 | yes |
| seq_lstm_uncrowded | 11251 | 46.3% | 34.9 | 44.8 | 1.25 | yes |
| seq_lstm | 11296 | 46.5% | 27.9 | 33.0 | 1.14 | yes |
| seq_lstm (round 3) | 11434 | 47.1% | 19.0 | 23.2 | 1.16 | yes |
| seq_lstm (round 2) | 11544 | 47.5% | 20.3 | 24.8 | 1.17 | yes |

  The 39 rows with a period of 15 ns or more fit the line `ratio = 1 + slope * max(0, use - free)` that lies on the safe
  side of every one of them (nobody slower than the line says) and, among those, has the least squared excess over
  `max(ratio, 1)` (`timing.fit_crowd`: `free` in steps of 0.01, the slope rounded up to 0.01): **free = 0.00, slope = 1.76**.
  `tests/test_timing_open.py` recomputes the fit from the data file and checks that `timing.CROWD_FREE` and the ECP5
  `crowd_slope` equal it and that every point is under the line. The rows are the multi-cycle designs of the M16.4 build
  (compiler as of that milestone: phase estimates without `lut_to_carry`, which can only make their ratios larger, so the line
  stays on the safe side) and the six designs of this milestone, from the builds before the crowding rule (`seq_lstm` twice: 44.8
  ns for phases of 34.9 ns, and 33.0 ns for phases of 27.9 ns under a first rule). Every build of the milestone is a row: the rows without a label are the M16.4 builds and the first rule (free 0.08 / slope 0.80), round 1 is the
  rule 0.14 / 1.84 (the six designs and `tiny_transformer`), round 2 is 0.06 / 1.70 and round 3 is 0.06 / 1.93 (`ocr8_jax`, `ocr8_cnn`, `ocr8_cnn4`,
  `seq_lstm`, `tiny_transformer`; `mlp_fit` and `matmul4_fit` did not change between rounds 2 and 3), each with the phases that schedule had. 15 rows are above 30% of the device, so the line rests on few points: more measurements move it (rerun `scripts/calibrate_open.py`, add the rows, the test
  shows the new constants).
  The compiler uses it in `board_design.fit_crowding`: Yosys' LUT4 count of the whole board design, as a share of the device,
  above `timing.CROWD_FREE` shrinks the multi-cycle phase budget by `1 + slope * (share - free)` and the design is scheduled
  again (`Options.crowding`, `scheduling.phase_budget`; the lane count and the pipelining already chosen stay). `crowd_slope`
  is 0 for the other families: Spartan-6 and iCE40 are untouched, there is no data for them.
  When the fit check itself fails (Yosys missing or erroring, or a board with no device budget) the rule cannot apply and the compile
  warns: "fit check failed (...): crowding not applied, timing estimate may be optimistic".

* **The ECP5 fit estimate (`siliconize.fit`).** Building `tiny_transformer` with the rule showed a second error: the board
  design needed 170% of the device (nextpnr: 41,410 `TRELLIS_COMB` of 24,288, "unable to find legal placement"). It had two lanes.
  The compiler lowers an automatic lane count until the LUT estimate fits, and for the ECP5 that estimate was the Spartan-6 one
  applied to Yosys' counts, which has no CARRY4 or FD cells in `synth_ecp5` output: it saw only the LUT4 count and said 7,100 for
  11,300 LUT4 and 1,800 carry cells (nextpnr: 16,400). `tools.synthesize` did not count `CCU2C` either. Now the ECP5 estimate is
  its own linear model of nextpnr's `TRELLIS_COMB` from the LUT4 and CCU2C counts, fitted as the Spartan-6 one (never below
  nextpnr on any design, least overestimate; `ECP5_*` in `fit.py`) to the 63 ULX3S-25F builds of
  `tests/data/nextpnr_comb.json`: `185 + 0.987 * LUT4 + 2.786 * CCU2C`, 1.07 times nextpnr in the median, never below it; `ecp5` is in
  `fit.CALIBRATED`, so a design that would not fit is refused with numbers. `tiny_transformer` now builds with one lane,
  estimated at 21,429 of 24,288 (88%) under the first rule. It still missed (41.4 ns: ratio 1.45 at 38.7% of the device, above the
  line of the six smaller designs); that point went into the data and the refit gave the final constants, under which it builds
  with one lane at 87% (nextpnr 21,235 `TRELLIS_COMB` with the committed constants) and routes at 30.9 ns.

  Result (nextpnr, ULX3S-25F, 25 MHz = 40 ns; all place, route and simulate equal to Python). `mlp_fit`, `ocr8_cnn4` and `tiny_transformer`
  were built again with the committed constants (free 0.00, slope 1.76; factors 1.14, 1.57 and 1.72). The other rows are from the
  last build round, with free 0.06 / slope 1.93, and were not built again with the committed constants (`matmul4_fit` is
  unchanged by either, 17.8 ns). `ocr8_cnn4` meets the clock with 0.7 ns to spare:

  | design | share of the device | before (ns) | with the rule (ns) |
  |---|---:|---:|---:|
  | matmul4_fit | 5% | 17.8 | 17.8 |
  | mlp_fit | 8% | 23.2 | 25.6 |
  | ocr8_jax | 25% | 37.0 | 29.4 |
  | ocr8_cnn | 25% | 32.6 | 29.3 |
  | ocr8_cnn4 | 32% | 37.7 | 39.3 |
  | seq_lstm | 46% | 44.8 | 23.2 |
  | tiny_transformer | 37% | 44.9 | 30.9 |

## 3. Automatic pipelining (`--clock`)

```python
from siliconize.pipeline import pipeline
plan = pipeline(graph, clock_mhz=50, family="spartan6")   # margin=0.10, retime=True
plan.latency, plan.fmax_mhz, plan.stage_delays, plan.reg_bits, plan.notes
verilog = plan.verilog()
```

* **Budget per stage** = period × (1 − margin) − `reg_overhead`. At 50 MHz that is 16.85 ns.
  Inputs arrive at `input_delay`.
* **What is scheduled** is the list of signals the ordinary emitter writes (one per IR operation,
  plus the internals of expanded operations). So cuts can fall *inside* an operation:
  * run-time `//` / `%`: between any two quotient bits of the restoring array divider (also
    around the magnitude and floor-correction logic);
  * `//`, `%` by a constant: between the reciprocal multiply, the correction and the remainder;
  * `x ** k`: between the multiplies of square-and-multiply;
  * run-time multipliers whose single delay exceeds the budget (wider than one DSP, e.g. 32×32 at
    100 MHz, 40×40 at 50 MHz) are **re-emitted as DSP-sized partial products** (17-bit unsigned
    fields, signed top field, no replicated sign bits) summed by a balanced adder tree, one
    signal per adder. This happens only in pipelined builds.
  * **Not split**: a single adder, comparator, mux, ROM `sel`, barrel shifter, constant
    multiply, or one DSP-sized multiply. If one of these alone exceeds the budget (only at very
    high clocks), the plan says so in `notes`, `Plan.meets` is false and the CLI warns.
  * FSM designs (hardware loops) are not pipelined by `--clock` (loops are scheduled instead, section 7). `--clock` leaves them unchanged.
* **Schedule.** ASAP within the budget gives the minimum latency. Adders whose carry-chain operand
  ended up in an earlier stage are charged a full carry chain, not the overlapped one. Then a
  retiming-style pass moves single signals one stage earlier or later while every stage stays
  within budget and the pipeline-register bit count goes down (30–40% fewer bits for the MLP,
  2–8% for dividers). `reg_bits` is an upper bound: XST also removes register bits that nothing
  reads, such as quotient bits the divider no longer needs.
* **Emission.** `<name>_pipe` holds the stages, with `reg` copies of every value that crosses a
  boundary (same width and signedness, no reset: data registers). `<name>` keeps the contract:
  a `valid_q` shift register (synchronous reset) gives `out_valid` = `in_valid` delayed by the
  latency. Output back-pressure: every pipeline register, `valid_q` and the output
  registers share one enable, `!out_valid || out_ready`, which is also `in_ready`; with
  `out_ready` tied high it is constant 1 (the timing without back-pressure). A design that fits one stage
  is emitted **byte for byte** like the default (latency 1). Without `--clock`, nothing changes
  (verified on all 68 programs and examples against the base commit).
* **Verification.** The testbench checks results in order on `out_valid`, so it works at any
  latency. 28 pipelined designs and clocks are simulated with Verilator and lint-clean. The reference board
  wrapper is simulated with a 4-deep FIFO that stalls the pipeline. Six pipelined designs pass
  the XST netlist check (`tests/test_pipeline.py`).

## 4. Before / after on real ISE place and route

"Before" is the unpipelined design (from the calibration runs). "After" is the design pipelined
for the clock and placed and routed with that PERIOD constraint, in the register harness.
**Every pipelined design met its clock.**

### 50 MHz (Spartan-6 reference board)

| design | before: ISE ns (slack) | after: latency | model ns | ISE ns | slack |
|---|---:|---:|---:|---:|---:|
| **div_var** (hardware regression) | 23.98 (**−3.98**) | 3 | 17.66 | 13.88 | **+6.12** |
| **div_wide** | 72.72 (**−52.72**) | 7 | 16.11 | 15.20 | **+4.80** |
| **fixed_neuron** (example) | 13.21 (+6.79) | 2 | 17.60 | 11.37 | +8.63 |
| **mlp_iris** (4→8→3 int8 MLP) | 40.98 (**−20.98**) | 5 | 17.65 | 15.29 | **+4.71** |
| div16_16 | 46.12 (−26.12) | 4 | 17.91 | 15.85 | +4.15 |
| div32_16 | 94.48 (−74.48) | 8 | 17.91 | 17.45 | +2.55 |
| div_chain (two dependent divides) | 45.07 (−25.07) | 7 | 16.25 | 17.15 | +2.85 |
| poly (Horner, 12-bit) | 33.65 (−13.65) | 4 | 15.82 | 13.90 | +6.10 |
| dot8 (8 run-time 8×8 MACs) | 22.27 (−2.27) | 2 | 16.40 | 11.64 | +8.36 |
| big (40×40 multiply, split) | 21.26 (−1.26) | 2 | 17.50 | 12.39 | +7.61 |
| neuron, mixed, div_const, mul_wide | meet already | 1 (unchanged) | | | +4.6 … +9.9 |

**On the whole reference board** (the `--board <spartan6-board>` build, UART wrapper included, trce on
`ise/<board>_top.twr`):

| design | unpipelined | `--clock 50MHz` |
|---|---|---|
| div_var | FAILED, slack −5.461 ns (Fmax 39.3 MHz) | **MET, +3.351 ns** (latency 3, Fmax 60.1 MHz) |
| div_wide | FAILED, slack −54.678 ns (Fmax 13.4 MHz) | **MET, +4.847 ns** (latency 7, Fmax 66.0 MHz) |
| mlp_iris | FAILED, slack −21.972 ns (Fmax 23.8 MHz) | **MET, +3.328 ns** (latency 5, Fmax 60.0 MHz) |

The board's input path (FIFO read in distributed RAM) is ~2 ns slower than the harness's
flip-flop: div_wide is 74.7 ns on the board and 72.7 ns in the harness. That gap is what
`input_delay` covers.

### 100 MHz (stress test of the model)

| design | before ISE ns | after: latency | model ns | ISE ns | slack |
|---|---:|---:|---:|---:|---:|
| div_wide | 72.72 | 14 | 8.45 | 8.20 | +1.80 |
| div32_16 | 94.48 | 17 | 8.63 | 8.26 | +1.74 |
| div_chain | 45.07 | 16 | 8.99 | 7.42 | +2.58 |
| mlp_iris | 40.98 | 10 | 8.97 | 9.19 | +0.81 |
| poly | 33.65 | 7 | 8.75 | 9.04 | +0.96 |
| dot8 | 22.27 | 5 | 8.15 | 5.65 | +4.35 |
| big / mul40 | 21.26 / 18.80 | 4 / 3 | 8.15 | 6.19 / 6.50 | +3.81 / +3.50 |
| mul_wide (32×32) | 15.02 | 2 | 8.15 | 7.35 | +2.65 |
| fixed_neuron / neuron | 13.21 / 9.35 | 4 / 3 | 8.70 / 7.80 | 6.54 / 7.76 | +3.46 / +2.24 |
| div_const / mixed / sort4 / sum8_16 / rom8 | ≤ 9.5 | 3 / 2 / 2 / 2 / 1 | | | +1.76 … +6.30 |

At 100 MHz, mlp_iris and poly come within 0.3 ns of the model, which is inside the 10% margin.
The pessimism has a cost: some designs that would just meet unpipelined (neuron and mixed at
100 MHz) get one extra stage.

## 5. Vendor timing reports (`--timing ise`)

* `python -m siliconize design.py --clock 50MHz --timing ise` places and routes the design in the
  register harness on the XC6SLX9-2 (ISE native or in Docker). It prints `timing MET/FAILED at
  … MHz: worst slack …, minimum period …, worst path …` and fails the command if timing fails.
* `python -m siliconize.vendors.ise build/ise/<board>_top.twr` reports on a full board build
  (`build_ise.sh` already runs trce). Its exit status is 1 if timing failed.
* The test harness (`benchmarks.harness.build(source, top, board="mojo_v3")`) compiles a design exactly as `--board` does
  (same code: `compile_for_board`, `siliconize.steps`), at the board's clock and device, so a netlist or timing check of a
  test design is a check of the design the board gets. Without `board=` it compiles with the given options only.
* From Python: `ise.timing_check(dir, "design.v", graph, 50.0)` returns a result whose `.report`
  is a `TimingReport` (period, min_period, worst_slack, errors, worst_path, `met`), and
  `ise.parse_twr(text)` parses any trce report.
* Tests: the parser is tested on two trimmed real reports (`tests/data/*.twr`). With ISE
  present, div_wide and div_var are checked end to end: FAILED unpipelined, MET pipelined, at
  50 MHz.

## 6. Limits and open points

* Spartan-6 (ISE), iCE40UP5K and ECP5 (nextpnr, section 2a) and Artix-7 (Vivado, section 2b) are calibrated. Quartus and
  the Gowin tools are open; the Gowin and MAX 10 boards use the Spartan-6 delays and say so.
* The model is per operation, not per bit: it cannot see XST's own restructuring (adder trees,
  DSP cascades, registers absorbed into DSPs). It errs on the safe side, so latency is sometimes
  one or two cycles more than needed.
* Retiming moves one signal at a time. A min-cost-flow retiming would save more register bits
  on dividers.
* Not yet in CI on every hardware test. The tests and the CLI are in place,
  and each P&R takes about 30–60 s in Docker.

## Calibration against the hardware regression

With every hw_regress design built by `--board <spartan6-board>` alone (the board's 50 MHz as the target), the model's
estimated critical path was compared with ISE's minimum period. Where the estimate is close to the period the
model underestimated by up to 14% (bitonic16 16.95 vs 19.40 ns, iris_keras 17.79 vs 20.11 ns, iris_torch
17.64 vs 19.37 ns, mlp_shared 16.25 vs 17.61 ns); elsewhere it is pessimistic (up to 2.6x on the multiplier
architectures). Two general fixes followed:

* a product in a DSP whose operand is an add/sub pays the pre-adder (`Family.dsp_preadd`; Spartan-6:
  Tdspdo_D_P 7.38 ns vs Tdspdo_A_P/B_P 5.15-5.22 ns, measured): XST folds such adds into the DSP48A1;
* the pipeliner's and scheduler's safety margin was raised to 15% of the period (was 10%) to cover the worst
  measured underestimate. The remaining error was thought to be the adder-tree delay (XST `ADDERTREE_INTERNAL`,
  ~0.8 ns nets); it turned out to be something else (next section), and the margin is back at 10%.

## What the 14% underestimate was: XST folds the stage register into a DSP pre-adder

The worst path of `iris_keras` in ISE (20.1 ns, planned at 17.8) runs from the board's input register through
an adder chain (`Madd_n38`, `Msub_n87`, `Madd_acc_16`, three `ADDERTREE_INTERNAL` adders) straight into
`DSP48A1:D15->P29` (7.376 ns) and on to a stage-2 register, although the plan has a pipeline register
(`acc_19_s1`) between the last adder and the product. XST's report says why: "Adder/Subtractor
`<Madd_acc_19>` and `<Maddsub_n0472>` are combined into a MAC with pre-adder ... The following registers are
also absorbed by the MAC with pre-adder: `<acc_19_s1>`". So when an add/sub feeds a product in the next stage,
the stage boundary is not a timing boundary: the adder's whole path continues through the DSP. The model had
the adder chain (12.6 ns) and the product (8.35 ns) in two stages; ISE saw their sum (20.1 ns, model 20.9).
Per-adder costs along the chain were fine (~1.2 ns per hop against the model's 1.4), so no adder-tree term is
needed in `timing.py`.

The pipeliner now models it (`_Sig.merge` / `_Sig.start`): a product whose operand is an add/sub (through
wiring) starts at the adder's arrival time when the adder is in the stage right before it, so the product
moves one stage later (an empty stage between the adder and the product) when the pair would exceed the budget.
The retiming pass checks the neighbouring stages for the same reason. Measured in ISE at margin 0.10 on the
board build (50 MHz), slack in ns, with the old model and with this one:

| design | 15% margin, old model | 10% margin, old model | 10% margin, merge model |
|---|---:|---:|---:|
| iris_torch | +0.617 | +0.591 | +4.989 |
| iris_keras | +0.319 | **-0.142** | +1.879 |
| iris_jax | +3.289 | +1.646 | +1.523 |

The cost is one more pipeline stage on these designs (latency +1) and about 4-5% more LUTs on torch and keras (the extra copies of
the adder results).

### High-fanout nets (`bitonic16`)

`bitonic16` (a 16-input compare/swap network, one stage) was the other design the model underestimated: ISE 19.4 ns
in the first build and 21.6 ns once the board wrapper's text changed without any change to the design (so it sat
on the edge; route 16.8 ns of 21.6 ns), where the model said 16.95. Its path is four compare -> mux levels; each
compare result selects 32-64 mux bits, and those nets measure 1.0-2.3 ns in the ISE report where "one typical net" is
~0.6 ns. `timing.fanouts(graph)` counts the loads of every node's output bit (a mux select drives all the bits of
the mux) and `timing.fanout_delay` charges `Family.fanout_ns` (0.4 ns, Spartan-6) per doubling beyond 8 loads.
Only the pipeliner uses it (`op_delay(..., fanout=)`; the loop scheduler's phase estimates do not yet).

ISE slack at 50 MHz on the reference-board build, every design whose generated Verilog changed with the margin / model:

| design | before (15% margin) | after (10% margin, merge + fanout model) |
|---|---:|---:|
| bitonic16 | +0.60 (21.6 ns, -1.57, with the lint-clean wrapper) | +1.80 (3 stages) |
| iris_torch | +0.62 | +4.99 |
| iris_keras | +0.32 | +2.80 |
| iris_jax | +3.29 | +1.52 |
| fixed_neuron, mul_booth_s, mul_wallace_u | met | met (+8.4, +11.7, +13.1) |
| div_var_50mhz, mlp_fit, systolic4, fir | met | met (+4.7, +2.0, +5.6, +8.7) |

### Stream designs: a recurrence longer than the clock

A `Stream[T]` design whose register update (the loop-carried dependency, e.g. a float running sum) is estimated longer
than the clock period (`critical path + register overhead + input delay > period`) cannot overlap elements: element
k+1 needs the register element k is still computing. The pipeliner then cuts the whole step (the yields and the next
register values, so the operations are shared) for the clock like any datapath, and the stream accepts one element per
`latency` cycles (the initiation interval): `in_ready` is low while an element is inside, the registers load when its
result leaves the datapath, and the end marker loads the initial values. Float32 running sum: 3 cycles per element at 50 MHz
(Spartan-6 model; 7 before the near / far path adder of M14.16); Float32 moving average: 11 (19); a stream without a register stays at one element per cycle. A recurrence
whose update fits the period keeps its single-cycle update (byte-identical Verilog).

The work that does not read the registers (the product `w * x` of `acc = acc + w * x`, a yield that depends on the
element only) is not part of the recurrence: the compiler takes the cone of the registers from the graph and cuts
everything outside it into a *front* pipeline (`<top>_front`, one element per cycle, one global enable). The front's
results enter the recurrence (`<top>_yield`) behind its registers, so the initiation interval is the latency of the
state-dependent part alone; `in_ready` is the front's (it stalls while the recurrence is busy and nothing is lost).
The front is used only when it makes the interval shorter. Float16 `acc + x * 0.5`: 10 -> 6 cycles per element (5
more cycles of latency); the Float32 running sum and moving average have nothing but the operand classification
outside the recurrence (the adder itself is the recurrence, see docs/FLOAT.md "Addition and subtraction").

## 7. Pipelined loops (modulo scheduling)

A hardware loop whose iteration takes D+1 > 1 cycles (phases from `--clock`, shared units, RAM reads) is also scheduled
with overlapping iterations: iteration k+1 starts II cycles after iteration k. `_modulo_schedule` in
`siliconize/scheduling.py` list-schedules one iteration with every shared unit and RAM port reserved modulo II, starting at the
resource bound (operations per unit class / units, RAM accesses per port, the longest multi-cycle unit), checks the
result and retries at the II it needs (a register read placed too early for the next iteration is first moved later at
the same II). It is used when `trips * II + X + 1` (worst case, exit phases included) is less than the plain
schedule's; there is no option and nothing per design. Legality rule:

* the loop condition (every `break` included) is known within the first II phases, so an iteration starts only
  after the previous one decided to continue: nothing runs speculatively. A loop whose `break` depends on a long
  computation (tests/modulo_programs.py `mac_limit`) keeps the plain schedule;
* a loop register written in phase w (gated by `stay` and by a valid bit per stage) is read by the next iteration no
  earlier than phase w - II + 1; a read later than w in its own iteration takes a copy;
* RAM accesses keep their order only where two iterations can touch the same word: a read after an earlier
  iteration's write of that word, a write after its read and after its write. The distance d (in iterations) at which
  they can meet gives `d * II >= (write phase + 1 - read phase)`, so a larger d allows a smaller II. d comes from the
  address analysis (`_address_traces`): an address that is a function of constants and of loop registers following
  constants (a counter, a stride, a modulo) is evaluated for every iteration, and the smallest distance at which an
  access of iteration k+d meets one of iteration k is used (`a[i + 3] = f(a[i])`: d = 3, no wait at II 1). Accesses whose
  address ranges (from the range analysis) do not overlap never meet. An address that depends on data (the `h[x[i]]`
  of a histogram) or on a value known only at run time stays at d = 1: the next iteration waits for the store, as before
  (see "Why no bypass" below);
* a multi-cycle unit is busy at most II cycles per operation.

The FSM has II kernel states, one valid bit per stage and the exit phases after the last iteration; values held longer
than II cycles move along a chain of phase registers (phase-register sharing is off for such a loop). The cycle model
(`ScheduledGraph.run`) runs the iterations in flight phase by phase and applies all writes at the end of each cycle.
Not done: accepting a new input before the previous result is done (overlapping whole calls; `--lanes` remains the way).

Why no bypass. The standard hardware answer for a read-modify-write at data-dependent addresses is to compare the
address of the read with the addresses of the stores still in flight and forward the stored value. It is not done:
the comparator and the forwarding multiplexer sit between the RAM's output register and its consumers (the cycle model,
the register sharing, the exit phases and the RTL all assume that a read's value is the RAM register), a store needs the
read's value one cycle after it, so the loop recurrence through the RAM would still bound II at the add's latency, and
the gain is one cycle per sample for a design that already pays the RAM's two-cycle read. A histogram keeps II as it
was; it is exact for every input (all samples in one bin included, tests/test_modulo.py `test_aliasing_addresses_*`).

Cycles per call (worst case, `--board <spartan6-board>`, 50 MHz). Only the three CNNs change; the generated files of every
other design are byte-identical (`scripts/snapshot_verilog.py`: 858 design x variant runs, none differ; gcd, fft32/64,
matmul8, bitonic32 and systolic4 compared separately: unchanged). Their loops are already at the bound: fft32_loop
and matmul8_loop are limited by 16 multipliers (4 cycles), fft64_loop, bitonic32_loop and the CNN conv/pool loops
by their RAMs (each iteration rewrites the whole list), gcd and systolic4 run one cycle per iteration, mlp_shared
has no loop.

With the address analysis (M16.7) the generated files of 882 design x variant runs were compared
(`scripts/snapshot_verilog.py`, before and after). Only RAM loops changed: the stage loop of `bitonic.sort32_loop` (49 -> 33
cycles per iteration, 818 -> 584 cycles per call at 50 MHz; its board build fits, 3,805 of 5,720 LUTs by the fit estimate)
and `fft.fft64_loop`, which could now overlap at II 64 of 67 cycles. Overlapping costs registers (a chain of phase
registers per value, no phase-register sharing), and fft64_loop fills the LX9: pipelined it needs an estimated 12,474 of
5,720 LUTs. So the decision follows the device, not a ratio: for a board build (`board_design.fit_pipelining`), a design
with a pipelined loop is checked with the same LUT estimate every build makes (`siliconize.fit`, the whole board design
through Yosys); if the estimate refuses it, or finds it crowded (above 90% of the LUTs, `fit.CROWDED`), the design is compiled again with pipelining off (found by M16.16: `ocr8_cnn4` pipelined is estimated at 5,596 of 5,720 LUTs, maps at 99% of the slices and runs at 31.5 ns against the 20 ns clock; unpipelined it is 4,202 LUTs, 73%, as on the board in HW_RESULTS.md). Without a board, without Yosys or for a device whose estimate is not enforced (iCE40) nothing changes (always pipelined, as before); Artix-7 (the Vivado-calibrated estimate, M16.24) and MAX 10 are judged
like Spartan-6 (Quartus' synthesis, docs/ML.md "The fit judge"). fft64_loop is therefore as before
on the Mojo V3 (byte-identical in the snapshot), while without a board it overlaps (535 -> 518 cycles at 50 MHz). Pipelining that does not shorten the loop is already ruled out by the cycle counts (`trips * II + exit`
must be below the plain schedule's). RTL and cycle model of both were checked against Python
(tests/test_bench_dataflow.py).

| design | before | after | what changed | ISE (board build): LUTs, slices, DSP, slack at 50 MHz |
|---|---:|---:|---|---|
| ocr8_cnn | 25429 | 25297 | RAM load 2 -> 1 cycle per word, dense layer 6 -> 3 cycles per output | 2,812 -> 2,825 LUTs, 1,056 -> 1,047 slices, 14 DSP, met, +0.74 ns |
| ocr8_cnn4 | 43100 | 42922 | RAM load 2 -> 1, dense 7 -> 3 | 3,646 -> 3,804 LUTs, 1,255 -> 1,263 slices, 16 DSP, met, +0.86 ns |
| ocr8_jax | 25429 | 25288 | RAM load 2 -> 1, dense 6 -> 2 | 2,836 -> 2,941 LUTs, 1,056 -> 1,058 slices, 16 DSP, met, +0.85 ns |

RAM address analysis (M16.7), `--board mojo_v3` (50 MHz), ISE build, before -> after:

| design | II of the RAM loop | cycles per call | LUTs | FFs | Fmax (MHz) |
|---|---|---:|---:|---:|---:|
| ram_scan (reads 3i, writes i, mod 64) | 2 cycles per iteration -> 1 | 194 -> 131 | 710 -> 742 | 715 -> 725 | 97.3 -> 119.3 |
| ram_stride (`a[i + 3] = f(a[i])`) | 2 -> 1 | 97 -> 66 | 676 -> 719 | 708 -> 717 | 100.8 -> 138.5 |
| ram_alias (histogram-like, data-dependent) | unchanged | 130 | 626 | 594 | 103.0 |

Timing is met at 50 MHz in all three; the pipelined loops cost a few LUTs more (stage valid bits, phase registers).

Targeted loops at `--clock 100` (tests/modulo_programs.py), cycles per iteration and worst-case cycles per call:
dot 2 -> 1 (35 -> 19), fir_acc 4 -> 1 (65 -> 20; one shared multiplier: 7 -> 6, the resource bound), ram_scan
4 -> 1 (322 -> 132 with the address analysis; 195 before it), until_over (`break`) 2 -> 1, while_dot 3 -> 1, two_dots 2 -> 1 and 3 -> 1
(81 -> 36); mac_limit (late `break`) and fib_mul (a product on the recurrence) stay as they were.


## When a design is too big for its board

`siliconize --board` always writes the Verilog and the other outputs. If the LUT estimate (`siliconize/fit.py`) is above the
device's LUTs, it then prints why, in numbers (LUTs and their share, flip-flops, carry cells, the largest hardware loops by
register bits) and does not start the vendor tools. Between 90% and 100% of the LUTs it prints a warning and goes on:
the design may map but not route. Evidence for the threshold on the XC6SLX9: `ml_conv_grouped` mapped at 97% of the LUTs
and 100% of the slices and ISE's router had not finished after an hour; `fft64_loop` is estimated at 99% but maps at 87%
of the LUTs (98% of the slices) and routes. The estimate is conservative for some designs, so it cannot be a refusal.
Convolution feature maps are registers (one flip-flop and about one LUT per bit); only Dense, recurrent and
transformer layers have a block-RAM layout.

Spartan-6, ECP5 and Artix-7 have an estimate calibrated against ISE, nextpnr and Vivado (`fit.CALIBRATED`); MAX 10 is judged by Quartus' own synthesis, and by the Fitter
where the synthesis puts the design up to 20% over the device (without Quartus: a Yosys count calibrated against Quartus over all
hw_regress designs; `fit.VENDOR`, `fit.PROXY`, docs/ML.md "The fit judge"). For a model, `QuantizedModel.write(board=...)`
compiles each candidate layout for the board and measures it with that judge, moving one more stage to a loop with block-RAM weights
until the design fits (`siliconize/ml/fitloop.py`). For the other families (iCE40) the estimate is reported but not
enforced and the layout is the formula's choice (`siliconize/ml/layout.py`)
