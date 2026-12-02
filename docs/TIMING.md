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

`xilinx7`, `ice40` and `ecp5` use the same structure with **estimated, uncalibrated** numbers.
Their tools (Vivado, nextpnr) were not run for this work.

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
* From Python: `ise.timing_check(dir, "design.v", graph, 50.0)` returns a result whose `.report`
  is a `TimingReport` (period, min_period, worst_slack, errors, worst_path, `met`), and
  `ise.parse_twr(text)` parses any trce report.
* Tests: the parser is tested on two trimmed real reports (`tests/data/*.twr`). With ISE
  present, div_wide and div_var are checked end to end: FAILED unpipelined, MET pipelined, at
  50 MHz.

## 6. Limits and open points

* Only Spartan-6 is calibrated. Vivado/Quartus/nextpnr timing for the other families is open.
  nextpnr is the cheapest next step (`yowasp-nextpnr-ice40/ecp5`).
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
* RAM accesses are not address-analysed: for every RAM, the next iteration reads after this one's writes and writes
  after its reads and writes (so read-modify-write loops such as `histogram` keep their II);
* a multi-cycle unit is busy at most II cycles per operation.

The FSM has II kernel states, one valid bit per stage and the exit phases after the last iteration; values held longer
than II cycles move along a chain of phase registers (phase-register sharing is off for such a loop). The cycle model
(`ScheduledGraph.run`) runs the iterations in flight phase by phase and applies all writes at the end of each cycle.
Not done: accepting a new input before the previous result is done (overlapping whole calls; `--lanes` remains the way).

Cycles per call (worst case, `--board <spartan6-board>`, 50 MHz). Only the three CNNs change; the generated files of every
other design are byte-identical (`scripts/snapshot_verilog.py`: 858 design x variant runs, none differ; gcd, fft32/64,
matmul8, bitonic32 and systolic4 compared separately: unchanged). Their loops are already at the bound: fft32_loop
and matmul8_loop are limited by 16 multipliers (4 cycles), fft64_loop, bitonic32_loop and the CNN conv/pool loops
by their RAMs (each iteration rewrites the whole list), gcd and systolic4 run one cycle per iteration, mlp_shared
has no loop.

| design | before | after | what changed | ISE (board build): LUTs, slices, DSP, slack at 50 MHz |
|---|---:|---:|---|---|
| ocr8_cnn | 25429 | 25297 | RAM load 2 -> 1 cycle per word, dense layer 6 -> 3 cycles per output | 2,812 -> 2,825 LUTs, 1,056 -> 1,047 slices, 14 DSP, met, +0.74 ns |
| ocr8_cnn4 | 43100 | 42922 | RAM load 2 -> 1, dense 7 -> 3 | 3,646 -> 3,804 LUTs, 1,255 -> 1,263 slices, 16 DSP, met, +0.86 ns |
| ocr8_jax | 25429 | 25288 | RAM load 2 -> 1, dense 6 -> 2 | 2,836 -> 2,941 LUTs, 1,056 -> 1,058 slices, 16 DSP, met, +0.85 ns |

Targeted loops at `--clock 100` (tests/modulo_programs.py), cycles per iteration and worst-case cycles per call:
dot 2 -> 1 (35 -> 19), fir_acc 4 -> 1 (65 -> 20; one shared multiplier: 7 -> 6, the resource bound), ram_scan
4 -> 2 (322 -> 195; the RAM bounds it), until_over (`break`) 2 -> 1, while_dot 3 -> 1, two_dots 2 -> 1 and 3 -> 1
(81 -> 36); mac_limit (late `break`) and fib_mul (a product on the recurrence) stay as they were.
