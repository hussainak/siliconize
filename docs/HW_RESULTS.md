# Hardware regression results

**Verified on hardware: the project's hardware regression ran on a Mojo V3 board (Spartan-6 XC6SLX9, 50 MHz).**
Other boards are supported and pass simulation, but have not been run on hardware by the project (see
[BOARDS.md](BOARDS.md)). Results for other boards are welcome as contributions.

Each design: RTL + board-level simulation, ISE build, ISE timing, then loaded into FPGA RAM and
checked against the Python golden vectors over USB. Run by `scripts/hw_regress.py` (it needs Xilinx ISE 14.7
and the board). Last full run: 2026-12-05 late evening (release 0.10.0, commit `9170eb8`, link protocol 5): 76 of 77 designs PASS on the board, `ml_groupnorm` is refused by the fit check (it does not fit the XC6SLX9: about 6,016 of 5,720 LUTs; the Verilog is written and the message says why, M16.12). Three designs (`concurrent_probe`, `aes128`, `sha256`) failed to load in the full run: the Mojo bootloader answered a stray byte instead of its `O` acknowledgement, right after the free-running `concurrent_echo` design; rerun on their own they passed (aes128 and sha256 1512/1512, concurrent_probe 10/10), the table shows the rerun. The load failure is open (WORKPLAN M16.26).

Link retries: how often the CRC-checked UART link had to re-send (0 = no link fault seen; `?` = the
design uses the pins directly and has no framed link). Resources as ISE reports them.

All 76 designs that fit pass on link protocol 5 (0.10.0 added `bundle_noparam`, `bundle_streams`, `ram_stride`, `ram_scan`, `ram_alias`, `numpy_loop_mix`, `numpy_loop_lfsr`, `ml_conv_grouped`, `ml_conv_dilated`, `ml_bilstm`, `ml_runtime_weights` and `ml_groupnorm`; 0.9.0 ran 65/65) (CRC-16 on every frame, and the function select for bundles), including the model layers since 0.2.0: LSTM (`seq_lstm`), GELU
(`ml_nonlinear`), Softmax (`ml_softmax`), LayerNorm (`ml_layernorm`), int4 weights with a sigmoid table (`ml_int4_sigmoid`)
and a tiny transformer (`tiny_transformer`: token embedding, attention, LayerNorm, GELU MLP and residuals, added
2026-12-01 and run with `seq_lstm` against the same commit). `float_axpy` (Float32 `a * x + y`, IEEE-754 bit-exact, M14) was added and run on 2026-12-01. `float_newton` (Float32 Newton square root in a `while` loop, M14.6) likewise. `float_moving_average` (a Float32 stream whose update takes several cycles per element, M14.10) and `ml_float16`
(float16 inference folded into loops, M14.9) were added and run on 2026-12-02. `float_newton` and `ml_float16` were rerun after M14.8
(float units shared inside loops): 3,363 -> 2,678 and 2,168 -> 1,680 LUTs. `bundle_add_gcd` (two hardware functions of one
program in one design, selected per call, M15.1) was added and run on 2026-12-03: 2,000/2,000 calls matched Python.

| Design | Result | Timing met | Fmax (MHz) | LUTs | FFs | DSP/mult | BRAM | Build | Link retries | Board (vs Python) |
|---|---|---|---|---|---|---|---|---|---|---|
| add | PASS | met | 136.9 | 437 | 248 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (1915 calls/s, 64 in flight, 0 link retries) |
| neuron | PASS | met | 111.0 | 482 | 304 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1754 calls/s, 64 in flight, 0 link retries) |
| fixed_neuron | PASS | met | 85.0 | 587 | 341 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1735 calls/s, 64 in flight, 0 link retries) |
| neuron_array | PASS | met | 98.6 | 469 | 304 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1770 calls/s, 64 in flight, 0 link retries) |
| gcd | PASS | met | 121.1 | 453 | 255 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2123 calls/s, 64 in flight, 0 link retries) |
| bundle_add_gcd | PASS | met | 131.1 | 577 | 308 | 0 | 2 | built | 0 | PASS: 2000/2000 results from the FPGA matched Python (1756 calls/s, 64 in flight, 0 link retries) |
| bundle_noparam | PASS | met | 139.9 | 641 | 308 | 0 | 2 | built | 0 | PASS: 1002/1002 results from the FPGA matched Python (1779 calls/s, 64 in flight, 0 link retries) |
| bundle_streams | PASS | met | 107.7 | 766 | 421 | 0 | 2 | built | 0 | PASS: 2018/2018 streams from the FPGA matched Python (5010 elements in, 7310 out, 59 elements/s, chunks of 64, 0 link retries) |
| float_axpy | PASS | met | 59.2 | 1669 | 880 | 4 | 2 | cached | 0 | PASS: 1506/1506 results from the FPGA matched Python (1538 calls/s, 64 in flight, 0 link retries) |
| float_newton | PASS | met | 60.9 | 2637 | 1364 | 4 | 2 | cached | 0 | PASS: 1041/1041 results from the FPGA matched Python (2166 calls/s, 64 in flight, 0 link retries) |
| float_moving_average | PASS | met | 83.2 | 2089 | 1104 | 0 | 2 | cached | 0 | PASS: 6/6 streams from the FPGA matched Python (1002 elements in, 1002 out, 1204 elements/s, chunks of 64, 0 link retries) |
| ml_float16 | PASS | met | 66.6 | 1694 | 1050 | 1 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1680 calls/s, 64 in flight, 0 link retries) |
| ml_float16_norm | PASS | met | 55.6 | 4349 | 2756 | 6 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1650 calls/s, 64 in flight, 0 link retries) |
| rom_big | PASS | met | 135.3 | 431 | 242 | 0 | 2 | cached | 0 | PASS: 64/64 results from the FPGA matched Python (642 calls/s, 64 in flight, 0 link retries) |
| sort4 | PASS | met | 110.4 | 456 | 260 | 0 | 2 | cached | 0 | PASS: 65536/65536 results from the FPGA matched Python (1926 calls/s, 64 in flight, 0 link retries) |
| wraps | PASS | met | 123.6 | 446 | 242 | 0 | 2 | cached | 0 | PASS: 65536/65536 results from the FPGA matched Python (2134 calls/s, 64 in flight, 0 link retries) |
| div_var_50mhz | PASS | met | 60.0 | 572 | 307 | 0 | 2 | cached | 0 | PASS: 65536/65536 results from the FPGA matched Python (2063 calls/s, 64 in flight, 0 link retries) |
| div_wide_50mhz | PASS | met | 60.0 | 1194 | 518 | 0 | 2 | cached | 0 | PASS: 1081/1081 results from the FPGA matched Python (1895 calls/s, 64 in flight, 0 link retries) |
| ram_stride | PASS | met | 138.5 | 719 | 717 | 1 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1266 calls/s, 64 in flight, 0 link retries) |
| ram_scan | PASS | met | 119.3 | 742 | 725 | 1 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1228 calls/s, 64 in flight, 0 link retries) |
| ram_alias | PASS | met | 103.0 | 626 | 594 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1497 calls/s, 64 in flight, 0 link retries) |
| mlp_shared | PASS | met | 56.8 | 1872 | 1172 | 4 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1976 calls/s, 64 in flight, 0 link retries) |
| mlp_fit | PASS | met | 59.7 | 1724 | 1154 | 16 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1952 calls/s, 64 in flight, 0 link retries) |
| gcd_lanes | PASS | met | 124.5 | 625 | 382 | 0 | 2 | cached | 0 | PASS: 65536/65536 results from the FPGA matched Python (2162 calls/s, 64 in flight, 0 link retries) |
| ratios_1div | PASS | met | 79.3 | 511 | 386 | 0 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2144 calls/s, 64 in flight, 0 link retries) |
| fir | PASS | met | 88.5 | 475 | 348 | 0 | 2 | cached | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 1003 out, 1334 elements/s, chunks of 64, 0 link retries) |
| rle | PASS | met | 149.1 | 454 | 259 | 0 | 2 | cached | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 691 out, 1450 elements/s, chunks of 64, 0 link retries) |
| sobel | PASS | met | 105.3 | 734 | 544 | 0 | 2 | cached | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 787 out, 1438 elements/s, chunks of 64, 0 link retries) |
| rle_decode | PASS | met | 136.2 | 462 | 252 | 0 | 2 | cached | 0 | PASS: 6/6 streams from the FPGA matched Python (1004 elements in, 3811 out, 963 elements/s, chunks of 64, 0 link retries) |
| uart_tx | PASS | met | 105.4 | 547 | 266 | 0 | 2 | cached | 0 | PASS: 10/10 streams from the FPGA matched Python (1048 elements in, 41920 out, 242 elements/s, chunks of 64, 0 link retries) |
| uart_rx | PASS | met | 113.6 | 426 | 246 | 0 | 2 | cached | 0 | PASS: 12/12 streams from the FPGA matched Python (3333 elements in, 76 out, 1892 elements/s, chunks of 64, 0 link retries) |
| i2c_write | PASS | met | 85.8 | 841 | 328 | 0 | 2 | cached | 0 | PASS: 10/10 streams from the FPGA matched Python (1019 elements in, 79482 out, 137 elements/s, chunks of 64, 0 link retries) |
| i2c_decode | PASS | met | 133.9 | 439 | 245 | 0 | 2 | cached | 0 | PASS: 11/11 streams from the FPGA matched Python (3550 elements in, 62 out, 1974 elements/s, chunks of 64, 0 link retries) |
| uart_echo | PASS | met | 165.8 | 109 | 71 | 0 | 0 | cached | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| i2c_probe | PASS | met | 135.9 | 285 | 165 | 0 | 0 | cached | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_echo | PASS | met | 188.1 | 173 | 109 | 0 | 0 | cached | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_probe | PASS | met | 128.4 | 353 | 222 | 0 | 0 | cached | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| aes128 | PASS | met | 121.3 | 1208 | 892 | 0 | 12 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (699 calls/s, 32 in flight, 0 link retries) |
| sha256 | PASS | met | 76.8 | 2450 | 2750 | 0 | 3 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (292 calls/s, 16 in flight, 0 link retries) |
| riscv | PASS | met | 65.4 | 3497 | 2483 | 0 | 2 | cached | 0 | PASS: 4096/4096 results from the FPGA matched Python (973 calls/s, 32 in flight, 0 link retries) |
| matmul4_fit | PASS | met | 68.7 | 1433 | 1303 | 16 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (523 calls/s, 32 in flight, 0 link retries) |
| matmul8_loop | PASS | met | 56.9 | 3827 | 5798 | 16 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (138 calls/s, 8 in flight, 0 link retries) |
| systolic2 | PASS | met | 97.5 | 590 | 511 | 4 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1569 calls/s, 64 in flight, 0 link retries) |
| systolic4 | PASS | met | 82.0 | 1409 | 1489 | 16 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (525 calls/s, 32 in flight, 0 link retries) |
| bitonic16 | PASS | met | 51.8 | 3546 | 1271 | 0 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (552 calls/s, 32 in flight, 0 link retries) |
| bitonic32_loop | PASS | met | 61.9 | 3403 | 3212 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (294 calls/s, 16 in flight, 0 link retries) |
| fft32_loop | PASS | met | 52.4 | 3889 | 4498 | 16 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (188 calls/s, 16 in flight, 0 link retries) |
| fft64_loop | PASS | met | 52.5 | 5563 | 7196 | 4 | 4 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (96 calls/s, 8 in flight, 0 link retries) |
| mul_booth_s | PASS | met | 114.2 | 966 | 491 | 0 | 2 | cached | 0 | PASS: 1081/1081 results from the FPGA matched Python (2194 calls/s, 64 in flight, 0 link retries) |
| mul_wallace_u | PASS | met | 120.1 | 930 | 564 | 0 | 2 | cached | 0 | PASS: 1025/1025 results from the FPGA matched Python (1926 calls/s, 64 in flight, 0 link retries) |
| mul_shiftadd_s | PASS | met | 131.6 | 594 | 386 | 0 | 2 | cached | 0 | PASS: 1081/1081 results from the FPGA matched Python (2089 calls/s, 64 in flight, 0 link retries) |
| numpy_matvec | PASS | met | 116.3 | 639 | 332 | 0 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1964 calls/s, 64 in flight, 0 link retries) |
| numpy_dot_wrapping | PASS | met | 85.9 | 395 | 272 | 4 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1649 calls/s, 64 in flight, 0 link retries) |
| numpy_saturate | PASS | met | 118.5 | 743 | 382 | 0 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1660 calls/s, 64 in flight, 0 link retries) |
| numpy_loop_mix | PASS | met | 133.2 | 554 | 326 | 0 | 2 | built | 0 | PASS: 1045/1045 results from the FPGA matched Python (1808 calls/s, 64 in flight, 0 link retries) |
| numpy_loop_lfsr | PASS | met | 125.2 | 517 | 356 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1939 calls/s, 64 in flight, 0 link retries) |
| iris_torch | PASS | met | 64.6 | 1586 | 798 | 8 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2175 calls/s, 64 in flight, 0 link retries) |
| iris_keras | PASS | met | 58.3 | 1913 | 839 | 5 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1883 calls/s, 64 in flight, 0 link retries) |
| iris_jax | PASS | met | 55.3 | 1694 | 927 | 6 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2168 calls/s, 64 in flight, 0 link retries) |
| iris_onnx | PASS | met | 67.1 | 1582 | 798 | 8 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2192 calls/s, 64 in flight, 0 link retries) |
| iris_sklearn | PASS | met | 60.0 | 1782 | 863 | 6 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2018 calls/s, 64 in flight, 0 link retries) |
| iris_tflite | PASS | met | 62.2 | 1747 | 836 | 6 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2189 calls/s, 64 in flight, 0 link retries) |
| ocr8_cnn | PASS | met | 51.9 | 3384 | 4397 | 14 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (363 calls/s, 16 in flight, 0 link retries) |
| ocr8_jax | PASS | met | 51.5 | 3318 | 4269 | 16 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (365 calls/s, 16 in flight, 0 link retries) |
| ocr8_cnn4 | PASS | met | 51.6 | 3795 | 3941 | 16 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (381 calls/s, 16 in flight, 0 link retries) |
| seq_lstm | PASS | met | 55.6 | 2447 | 1849 | 8 | 6 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1298 calls/s, 64 in flight, 0 link retries) |
| tiny_transformer | PASS | met | 56.8 | 4899 | 2932 | 4 | 26 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (892 calls/s, 64 in flight, 0 link retries) |
| ml_nonlinear | PASS | met | 61.8 | 1796 | 865 | 8 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2010 calls/s, 64 in flight, 0 link retries) |
| ml_softmax | PASS | met | 55.2 | 3363 | 951 | 3 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1740 calls/s, 64 in flight, 0 link retries) |
| ml_layernorm | PASS | met | 53.7 | 2405 | 1142 | 8 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2025 calls/s, 64 in flight, 0 link retries) |
| ml_int4_sigmoid | PASS | met | 58.4 | 1727 | 796 | 15 | 5 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1811 calls/s, 64 in flight, 0 link retries) |
| ml_conv_grouped | PASS | met | 51.5 | 4083 | 4936 | 14 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (351 calls/s, 16 in flight, 0 link retries) |
| ml_conv_dilated | PASS | met | 61.3 | 3527 | 4227 | 14 | 4 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (536 calls/s, 32 in flight, 0 link retries) |
| ml_groupnorm | does not fit mojo_v3 | - | - | - | - | - | - | - | - | - |
| ml_bilstm | PASS | met | 57.3 | 3149 | 2487 | 8 | 6 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1562 calls/s, 64 in flight, 0 link retries) |
| ml_runtime_weights | PASS | met | 73.7 | 1392 | 1157 | 3 | 3 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1338 calls/s, 64 in flight, 0 link retries); second network: PASS: 256/256 results from the FPGA matched Python (1294 calls/s, 64 in flight, 0 link retries) |
| iris_forest | PASS | met | 93.7 | 573 | 347 | 0 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (1765 calls/s, 64 in flight, 0 link retries) |
