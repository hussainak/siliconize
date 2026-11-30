# Bitonic sorting network

Sorts 16 or 32 `UInt[16]` values, ascending, through `Array[UInt[16], n]` ports (`x_0` .. `x_31` in,
`result_0` .. out). [bitonic.py](bitonic.py) is the classic network: for block size `k = 2, 4, .., n`
and distance `j = k/2, .., 1` every element `i` with `i ^ j > i` is compared with `i ^ j`, ascending
when bit `k` of `i` is clear. A comparator is `(min, max)`. `network(n)` lists the comparators as a
constant table and `run_network` applies them, so the compiler unrolls it into a combinational
network (80 comparators for 16 inputs, 240 for 32).

## Verification

* **Reference: `sorted()`.** `test_bitonic_zero_one_principle_exhaustive_16` runs the Python design on
  all 2^16 inputs made of two values (0 and 65535): a comparator network sorts every input if and
  only if it sorts every 0/1 input, so this *proves* `sort16` correct for all inputs. `sort32` and
  `sort32_loop` are compared with `sorted()` on random, duplicate-heavy, 0/1, sorted and reversed
  inputs (2^32 0/1 inputs are too many for Python).
* RTL: Verilator against golden vectors from the Python; XST netlist (`--netlist ise`) against the same.

## Results

yosys = `synth_xilinx -family xc6s` (LUT / FF), XST = ISE synthesis of the bare design; ISE = place
and route in a register harness on the XC6SLX9-2 (50 MHz constraint); latency in cycles.

| design | yosys LUT / FF | XST LUT / FF | est. path | latency | ISE at 50 MHz | fits XC6SLX9 (5720 LUT) |
|---|---|---|---|---|---|---|
| design | yosys LUT / FF | XST LUT / FF | est. path | latency | ISE at 50 MHz | fits |
|---|---|---|---|---|---|---|
| `sort16` unpipelined | 3590 / 257 | 3760 / 257 | 28.0 ns | 1 | min period 43.09 ns: **misses** by 23 ns | yes (3760 LUT), but too slow |
| `sort16` `--clock 80MHz` | 3578 / 1036 | 3808 / 1052 | 9.6 ns | 4 | min period 12.62 ns: meets, +7.4 ns slack | yes |
| `sort32` unrolled | 10907 / 513 | 11280 / 513 | 42.0 ns | 1 | does not fit | **no** (2x the LUTs) |
| `sort32_loop` | 3648 / 1039 | 2766 / 1066 | 17.2 ns | 17 (16 per result) | min period 13.23 ns: meets, +6.77 ns slack | yes |

* **`sort16`** is 80 comparators in 10 layers. Unpipelined, ISE's best period is 43 ns (misses 50 MHz
  by 23 ns), so the registered design uses `--clock 80MHz` (`clock=80` in
  `benchmarks/harness.py`): the pipeliner puts registers between layers (latency 4 cycles), still one
  result per cycle. (`--clock 50MHz` also works, latency 2, but meets 50 MHz by only 0.01 ns.)
* **`sort32` unrolled** (240 comparators) needs about 11k LUTs: 2x the device. `--clock` only adds
  registers, so pipelining does not help; `@share` does not apply (no multipliers).
* **`sort32_loop`** is the same network folded in time: one layer per loop iteration (15 layers), a
  hardware loop whose body compares every element with its partner `i ^ d` (`d` and the block size
  come from constant tables indexed by the iteration). Both elements of a pair compute their own
  min or max, so each comparator is evaluated twice, but the network is 32 muxes wide instead of 240
  comparators. It fits with room to spare and meets 50 MHz; it needs 16 cycles per result.

## What does not fit yet, and what would fix it

* `sort32` as the unrolled network (about 11k LUTs). Fix: none needed in the compiler as such (it is
  a size problem); a loop formulation is the answer, shown above. A *comparator-per-cycle* iterative
  network would need in-place writes with run-time indices to stay small.
* The compare-exchange is still written inline in `run_network`. A helper that swaps in place and is
  called as a statement is supported now (`tests/programs.py::mut_network`), but `run_network` was
  left as it is so the generated hardware does not change.
