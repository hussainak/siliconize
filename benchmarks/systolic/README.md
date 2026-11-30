# Systolic array matrix multiplier

An output-stationary systolic array, 2x2 (`systolic2`) and 4x4 (`systolic4`), int8 inputs,
`Array[SInt[8], n*n]` ports, `Array[SInt[17|18], n*n]` results ([systolic.py](systolic.py)).

It is written **PE by PE**, as a model of per-step register updates over time:

* every PE `(i, j)` has an accumulator `acc`, and two pass-through registers `ar` (A value, handed right)
  and `br` (B value, handed down);
* `step()` is one time step of the whole grid: every PE reads its left neighbour's `ar` (or, in column 0,
  the skewed edge feed `A[i][t-i]`) and its upper neighbour's `br` (row 0: `B[t-j][j]`), does
  `acc += a_in * b_in` (the MAC cell) and registers both inputs for its neighbours;
* all PEs read the *previous* step's registers (they are written into fresh lists), as hardware does;
* `A[i][k]` and `B[k][j]` meet in PE `(i, j)` at step `i + j + k`, so `3n - 2` steps finish the product
  (4 steps for 2x2, 10 for 4x4). The tests replay the step function and check that data flow too.

## How siliconize maps it

The time loop (`for t in range(3n-2): ... if t == last: break`) is a **hardware loop**: one step per
clock cycle, and `ar`, `br`, `acc` become real registers (3 x n^2 of them, the loop-carried lists).
The grid inside a step is unrolled: n^2 parallel MAC cells, so `systolic4` has 16 multipliers, each
used once per cycle: the structure *is* the DSP budget of the XC6SLX9 (16 DSP48A1). The skew is
free: it is only the `0 <= t-i < n` window in `edge_a`/`edge_b`, a run-time-indexed read of the input
ports that gives zero outside the window.

Had the time loop been unrolled (no `break`) the registers would be plain renamings and the
whole array would collapse into the same combinational dataflow as `matmul` (n^3 products, no
registers). `break` is what turns it into hardware. The time loop lives in the helper `run(a, b, n)`
(which calls `step()`), and `systolic2` / `systolic4` are `return run(a, b, 2)` / `run(a, b, 4)`: a
helper with a hardware loop, called as a top-level statement, gives the same FSM as the loop written
out in the compiled function (the generated Verilog is unchanged).

## Results

yosys = `synth_xilinx -family xc6s` (LUT / FF / DSP48A1), XST = ISE synthesis of the bare design,
ISE = place and route in a register harness on the XC6SLX9-2 at 50 MHz. Both designs pass: Python
against `numpy` matrix multiplication (random int8, extreme values, and all 3^8 matrix pairs over
{-128, 0, 127} for 2x2), RTL simulation, the XST netlist.

| design | yosys LUT / FF / DSP | XST LUT / FF / DSP | est. path | latency (cycles per result) | ISE at 50 MHz |
|---|---|---|---|---|---|
| `systolic2` | 205 / 205 / 4 | 144 / 212 / 4 | 19.3 ns | 6 (5) | 10.47 ns, slack +9.53 |
| `systolic4` | 944 / 966 / 16 | 756 / 931 / 16 | 21.1 ns | 12 (11) | 13.52 ns, slack +6.48 |

## Against plain matmul (4x4)

| design | LUT / FF / DSP (yosys) | est. path | cycles per product |
|---|---|---|---|
| `matmul4` fully parallel | 0 / 1 / 64 (all products in DSPs) | 13.4 ns | 1 (does not fit) |
| `matmul4` `--fit xc6slx9` | 869 / 1061 / 16 | 10.9 ns | 4 |
| `systolic4` | 944 / 966 / 16 | 21.1 ns | 11 |

The systolic array is **not** smaller or faster than the same product through `--fit xc6slx9`
(which time-multiplexes the 64 products of the parallel version onto the 16 DSP blocks in 4 cycles):
both use all 16 DSPs, but the array needs 10 steps instead of 4 because its edge PEs idle
while the pipeline fills and drains (utilisation 64/160), and it carries three registers per PE. What it buys
is locality: each PE only talks to its neighbours, there is no 16-way fan-out or operand mux
per multiplier, and the structure scales to a bigger device without a global schedule. Its
estimated critical path is longer than matmul's because siliconize's model charges a multiplier,
an adder and the operand mux in one cycle (about 21 ns); ISE's own number is in the table.

## What does not fit yet

Nothing in this size range: 4x4 fits in 944 LUTs. An 8x8 array would need 64 DSPs (one per PE), which is
four times the XC6SLX9; fitting it would need `@share` inside the grid (each PE then takes several
cycles, which changes the systolic timing and is not modelled here).
