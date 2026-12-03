# Hardware regression results

**Verified on hardware: the project's hardware regression ran on a Mojo V3 board (Spartan-6 XC6SLX9, 50 MHz).**
Other boards are supported and pass simulation, but have not been run on hardware by the project (see
[BOARDS.md](BOARDS.md)). Results for other boards are welcome as contributions.

Each design: RTL + board-level simulation, ISE build, ISE timing, then loaded into FPGA RAM and
checked against the Python golden vectors over USB. Run by `scripts/hw_regress.py` (it needs Xilinx ISE 14.7
and the board). Last full run: 2026-12-03 evening (release 0.9.0, commit `d90d6b2`, link protocol 5), 65/65 PASS.

Link retries: how often the CRC-checked UART link had to re-send (0 = no link fault seen; `?` = the
design uses the pins directly and has no framed link). Resources as ISE reports them.

All 65 designs pass on link protocol 5 (CRC-16 on every frame, and the function select for bundles), including the model layers since 0.2.0: LSTM (`seq_lstm`), GELU
(`ml_nonlinear`), Softmax (`ml_softmax`), LayerNorm (`ml_layernorm`), int4 weights with a sigmoid table (`ml_int4_sigmoid`)
and a tiny transformer (`tiny_transformer`: token embedding, attention, LayerNorm, GELU MLP and residuals, added
2026-12-01 and run with `seq_lstm` against the same commit). `float_axpy` (Float32 `a * x + y`, IEEE-754 bit-exact, M14) was added and run on 2026-12-01. `float_newton` (Float32 Newton square root in a `while` loop, M14.6) likewise. `float_moving_average` (a Float32 stream whose update takes several cycles per element, M14.10) and `ml_float16`
(float16 inference folded into loops, M14.9) were added and run on 2026-12-02. `float_newton` and `ml_float16` were rerun after M14.8
(float units shared inside loops): 3,363 -> 2,678 and 2,168 -> 1,680 LUTs. `bundle_add_gcd` (two hardware functions of one
program in one design, selected per call, M15.1) was added and run on 2026-12-03: 2,000/2,000 calls matched Python.

| Design | Result | Timing met | Fmax (MHz) | LUTs | FFs | DSP/mult | BRAM | Build | Link retries | Board (vs Python) |
|---|---|---|---|---|---|---|---|---|---|---|
| add | PASS | met | 136.9 | 437 | 248 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (1918 calls/s, 64 in flight, 0 link retries) |
| neuron | PASS | met | 111.0 | 482 | 304 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1814 calls/s, 64 in flight, 0 link retries) |
| fixed_neuron | PASS | met | 85.0 | 587 | 341 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1787 calls/s, 64 in flight, 0 link retries) |
| neuron_array | PASS | met | 98.6 | 469 | 304 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1808 calls/s, 64 in flight, 0 link retries) |
| gcd | PASS | met | 121.1 | 453 | 255 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2122 calls/s, 64 in flight, 0 link retries) |
| bundle_add_gcd | PASS | met | 131.1 | 577 | 308 | 0 | 2 | built | 0 | PASS: 2000/2000 results from the FPGA matched Python (1753 calls/s, 64 in flight, 0 link retries) |
| float_axpy | PASS | met | 59.2 | 1669 | 880 | 4 | 2 | built | 0 | PASS: 1506/1506 results from the FPGA matched Python (1474 calls/s, 64 in flight, 0 link retries) |
| float_newton | PASS | met | 60.9 | 2637 | 1364 | 4 | 2 | built | 0 | PASS: 1041/1041 results from the FPGA matched Python (1816 calls/s, 64 in flight, 0 link retries) |
| float_moving_average | PASS | met | 83.2 | 2089 | 1104 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1002 elements in, 1002 out, 1208 elements/s, chunks of 64, 0 link retries) |
| ml_float16 | PASS | met | 66.6 | 1694 | 1050 | 1 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1704 calls/s, 64 in flight, 0 link retries) |
| ml_float16_norm | PASS | met | 55.6 | 4349 | 2756 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1663 calls/s, 64 in flight, 0 link retries) |
| rom_big | PASS | met | 135.3 | 431 | 242 | 0 | 2 | built | 0 | PASS: 64/64 results from the FPGA matched Python (642 calls/s, 64 in flight, 0 link retries) |
| sort4 | PASS | met | 110.4 | 456 | 260 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (1928 calls/s, 64 in flight, 0 link retries) |
| wraps | PASS | met | 123.6 | 446 | 242 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2137 calls/s, 64 in flight, 0 link retries) |
| div_var_50mhz | PASS | met | 60.0 | 572 | 307 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2078 calls/s, 64 in flight, 0 link retries) |
| div_wide_50mhz | PASS | met | 60.0 | 1194 | 518 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (1997 calls/s, 64 in flight, 0 link retries) |
| mlp_shared | PASS | met | 56.8 | 1872 | 1172 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1985 calls/s, 64 in flight, 0 link retries) |
| mlp_fit | PASS | met | 59.7 | 1724 | 1154 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1997 calls/s, 64 in flight, 0 link retries) |
| gcd_lanes | PASS | met | 124.5 | 625 | 382 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2130 calls/s, 64 in flight, 0 link retries) |
| ratios_1div | PASS | met | 79.3 | 511 | 386 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1997 calls/s, 64 in flight, 0 link retries) |
| fir | PASS | met | 88.5 | 475 | 348 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 1003 out, 1327 elements/s, chunks of 64, 0 link retries) |
| rle | PASS | met | 149.1 | 454 | 259 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 691 out, 1445 elements/s, chunks of 64, 0 link retries) |
| sobel | PASS | met | 105.3 | 734 | 544 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 787 out, 1435 elements/s, chunks of 64, 0 link retries) |
| rle_decode | PASS | met | 136.2 | 462 | 252 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1004 elements in, 3811 out, 965 elements/s, chunks of 64, 0 link retries) |
| uart_tx | PASS | met | 105.4 | 547 | 266 | 0 | 2 | built | 0 | PASS: 10/10 streams from the FPGA matched Python (1048 elements in, 41920 out, 242 elements/s, chunks of 64, 0 link retries) |
| uart_rx | PASS | met | 113.6 | 426 | 246 | 0 | 2 | built | 0 | PASS: 12/12 streams from the FPGA matched Python (3333 elements in, 76 out, 1891 elements/s, chunks of 64, 0 link retries) |
| i2c_write | PASS | met | 85.8 | 841 | 328 | 0 | 2 | built | 0 | PASS: 10/10 streams from the FPGA matched Python (1019 elements in, 79482 out, 138 elements/s, chunks of 64, 0 link retries) |
| i2c_decode | PASS | met | 133.9 | 439 | 245 | 0 | 2 | built | 0 | PASS: 11/11 streams from the FPGA matched Python (3550 elements in, 62 out, 1973 elements/s, chunks of 64, 0 link retries) |
| uart_echo | PASS | met | 165.8 | 109 | 71 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| i2c_probe | PASS | met | 135.9 | 285 | 165 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_echo | PASS | met | 188.1 | 173 | 109 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_probe | PASS | met | 128.4 | 353 | 222 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| aes128 | PASS | met | 121.3 | 1208 | 892 | 0 | 12 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (684 calls/s, 32 in flight, 0 link retries) |
| sha256 | PASS | met | 76.8 | 2450 | 2750 | 0 | 3 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (291 calls/s, 16 in flight, 0 link retries) |
| riscv | PASS | met | 65.4 | 3497 | 2483 | 0 | 2 | built | 0 | PASS: 4096/4096 results from the FPGA matched Python (966 calls/s, 32 in flight, 0 link retries) |
| matmul4_fit | PASS | met | 68.7 | 1433 | 1303 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (524 calls/s, 32 in flight, 0 link retries) |
| matmul8_loop | PASS | met | 56.9 | 3827 | 5798 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (139 calls/s, 8 in flight, 0 link retries) |
| systolic2 | PASS | met | 97.5 | 590 | 511 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1473 calls/s, 64 in flight, 0 link retries) |
| systolic4 | PASS | met | 82.0 | 1409 | 1489 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (525 calls/s, 32 in flight, 0 link retries) |
| bitonic16 | PASS | met | 51.8 | 3546 | 1271 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (555 calls/s, 32 in flight, 0 link retries) |
| bitonic32_loop | PASS | met | 61.3 | 3469 | 3139 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (291 calls/s, 16 in flight, 0 link retries) |
| fft32_loop | PASS | met | 52.4 | 3889 | 4498 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (188 calls/s, 16 in flight, 0 link retries) |
| fft64_loop | PASS | met | 52.5 | 5563 | 7196 | 4 | 4 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (96 calls/s, 8 in flight, 0 link retries) |
| mul_booth_s | PASS | met | 114.2 | 966 | 491 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (2239 calls/s, 64 in flight, 0 link retries) |
| mul_wallace_u | PASS | met | 120.1 | 930 | 564 | 0 | 2 | built | 0 | PASS: 1025/1025 results from the FPGA matched Python (2185 calls/s, 64 in flight, 0 link retries) |
| mul_shiftadd_s | PASS | met | 131.6 | 594 | 386 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (2163 calls/s, 64 in flight, 0 link retries) |
| numpy_matvec | PASS | met | 116.3 | 639 | 332 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1977 calls/s, 64 in flight, 0 link retries) |
| numpy_dot_wrapping | PASS | met | 85.9 | 395 | 272 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1627 calls/s, 64 in flight, 0 link retries) |
| numpy_saturate | PASS | met | 118.5 | 743 | 382 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1725 calls/s, 64 in flight, 0 link retries) |
| iris_torch | PASS | met | 64.6 | 1586 | 798 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2148 calls/s, 64 in flight, 0 link retries) |
| iris_keras | PASS | met | 58.3 | 1913 | 839 | 5 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2201 calls/s, 64 in flight, 0 link retries) |
| iris_jax | PASS | met | 55.3 | 1694 | 927 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2180 calls/s, 64 in flight, 0 link retries) |
| iris_onnx | PASS | met | 67.1 | 1582 | 798 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2190 calls/s, 64 in flight, 0 link retries) |
| iris_sklearn | PASS | met | 60.0 | 1782 | 863 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2149 calls/s, 64 in flight, 0 link retries) |
| iris_tflite | PASS | met | 62.2 | 1747 | 836 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2227 calls/s, 64 in flight, 0 link retries) |
| ocr8_cnn | PASS | met | 52.1 | 2892 | 3467 | 14 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (363 calls/s, 16 in flight, 0 link retries) |
| ocr8_jax | PASS | met | 53.6 | 2968 | 3330 | 16 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (317 calls/s, 16 in flight, 0 link retries) |
| ocr8_cnn4 | PASS | met | 52.4 | 3889 | 3954 | 16 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (340 calls/s, 16 in flight, 0 link retries) |
| seq_lstm | PASS | met | 55.6 | 2447 | 1849 | 8 | 6 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1224 calls/s, 64 in flight, 0 link retries) |
| tiny_transformer | PASS | met | 56.8 | 4899 | 2932 | 4 | 26 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (892 calls/s, 64 in flight, 0 link retries) |
| ml_nonlinear | PASS | met | 61.8 | 1796 | 865 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1870 calls/s, 64 in flight, 0 link retries) |
| ml_softmax | PASS | met | 55.2 | 3363 | 951 | 3 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1719 calls/s, 64 in flight, 0 link retries) |
| ml_layernorm | PASS | met | 53.7 | 2405 | 1142 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1905 calls/s, 64 in flight, 0 link retries) |
| ml_int4_sigmoid | PASS | met | 58.4 | 1727 | 796 | 15 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1773 calls/s, 64 in flight, 0 link retries) |
| iris_forest | PASS | met | 93.7 | 573 | 347 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1663 calls/s, 64 in flight, 0 link retries) |
