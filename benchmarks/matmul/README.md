# Software matrix multiplication

`C = A x B` for int8 matrices in row-major `Array[SInt[8], n*n]` ports (`a_0` .. `a_15`, `b_0` ..),
exact `SInt[18]` (4x4) / `SInt[19]` (8x8) results in `result_0` .. ([matmul.py](matmul.py)). The Python is the
textbook triple loop:

```python
for i in range(n):
    for j in range(n):
        acc = 0
        for k in range(n):
            acc += a[i * n + k] * b[k * n + j]
        c.append(acc)
```

## Verification

* **Reference: numpy** (`a @ b` in int64, no shared code): random matrices, all -128, all 127 and
  mixed extreme matrices (the widest sums, +-131072 needs 19 bits at 8x8), and the all-zero matrix, for every
  size and formulation; plus 6561 4x4 pairs over {-128, 0, 127}.
* RTL: Verilator against the golden vectors from the Python (corner + random inputs); XST netlist against the same.

## Formulations and results

yosys = `synth_xilinx -family xc6s` (LUT / FF / DSP48A1), XST = ISE synthesis of the bare design,
ISE = place and route in a register harness on the XC6SLX9-2 (16 DSP48A1, 5720 LUTs) at 50 MHz.
"Cycles" = cycles per result with back-to-back inputs.

| design | yosys LUT / FF / DSP | XST LUT / FF / DSP | est. path | cycles | ISE at 50 MHz |
|---|---|---|---|---|---|
| `matmul4` fully parallel (4x4) | 0 / 1 / 64 | 4560 / 217 / 16 | 13.4 ns | 1 | does not fit |
| `matmul4` `--fit xc6slx9` (4x4) | 869 / 1061 / 16 | 842 / 1075 / 16 | 10.9 ns | 4 | 13.71 ns, slack +6.29 |
| `matmul8` `@share(multipliers=16)` (8x8) | 7895 / 9926 / 16 | (not run) | 10.9 ns | 32 | does not fit (ISE map: 8761 LUT / 12190 FF, over by 53%) |
| `matmul8_loop` (8x8, k loop) | 3839 / 5369 / 16 | 4896 / 5375 / 16 | 10.2 ns | 41 | 19.35 ns, slack +0.65 |

* **`matmul4`, fully parallel**: 64 multipliers in one combinational block. yosys infers 64 DSP48A1;
  XST uses the 16 it has and builds the other 48 products from LUTs, and ISE `map` then
  fails (`This design requires 1140 slices [with carry chains]`, only 715 can hold carry chains):
  **does not fit** the XC6SLX9.
* **`matmul4_fit`** (`--fit xc6slx9`): the same function with the 64 products time-multiplexed
  onto the 16 DSP blocks: 4 cycles per matrix, 842 LUTs. Fits, meets 50 MHz.
* **`matmul8`, straightforward + `@share(multipliers=16)`**: the scheduler keeps every
  intermediate in registers (about 9.9k flip-flops, 7.9k LUTs by yosys; 8.8k LUTs / 12.2k registers in ISE
  map): **does not fit** (`tests/test_bench_gaps.py::test_shared_matmul8_fits_xc6slx9`).
* **`matmul8_loop`**: the same 8x8 product with the `k` loop as a hardware loop: one outer-product update
  (`c += column k of A x row k of B`, 64 products shared over 16 DSPs, 4 cycles) per iteration,
  8 iterations, 41 cycles per matrix. Fits (4.9k of 5.7k LUTs) and meets 50 MHz in ISE, with +0.65 ns
  slack: tight.

## What does not fit yet, and what would fix it

* 4x4 fully parallel (64 multipliers) and 8x8 with `@share` as written: a lifetime-aware or loop-re-rolling
  scheduler (interchange `i, j, k` so the reduction runs in time, as `matmul8_loop` does by hand)
  would remove the hand-written loop. Until then the loop formulation is the supported one.
* ISE's DSP48A1 inference reaches all 16 blocks, so the multiplier count is the device limit; a bigger
  device (or sharing below 16) is the only other lever.
