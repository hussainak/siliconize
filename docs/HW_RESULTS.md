# Hardware regression results

**Verified on hardware: the project's hardware regression ran on a Mojo V3 board (Spartan-6 XC6SLX9, 50 MHz).**
Other boards are supported and pass simulation, but have not been run on hardware by the project (see
[BOARDS.md](BOARDS.md)). Results for other boards are welcome as contributions.

Each design: RTL + board-level simulation, ISE build, ISE timing, then loaded into FPGA RAM and
checked against the Python golden vectors over USB. Run by `scripts/hw_regress.py` (it needs Xilinx ISE 14.7
and the board). Last full run: 2026-12-02 (commit `3f752af`, after M14.11–M14.14 and the logical-shift emission rule).

Link retries: how often the CRC-checked UART link had to re-send (0 = no link fault seen; `?` = the
design uses the pins directly and has no framed link). Resources as ISE reports them.

All 63 designs pass on link protocol 4 (CRC-16), including the model layers since 0.2.0: LSTM (`seq_lstm`), GELU
(`ml_nonlinear`), Softmax (`ml_softmax`), LayerNorm (`ml_layernorm`), int4 weights with a sigmoid table (`ml_int4_sigmoid`)
and a tiny transformer (`tiny_transformer`: token embedding, attention, LayerNorm, GELU MLP and residuals, added
2026-12-01 and run with `seq_lstm` against the same commit). `float_axpy` (Float32 `a * x + y`, IEEE-754 bit-exact, M14) was added and run on 2026-12-01. `float_newton` (Float32 Newton square root in a `while` loop, M14.6) likewise. `float_moving_average` (a Float32 stream whose update takes several cycles per element, M14.10) and `ml_float16`
(float16 inference folded into loops, M14.9) were added and run on 2026-12-02. `float_newton` and `ml_float16` were rerun after M14.8
(float units shared inside loops): 3,363 -> 2,678 and 2,168 -> 1,680 LUTs.

| Design | Result | Timing met | Fmax (MHz) | LUTs | FFs | DSP/mult | BRAM | Build | Link retries | Board (vs Python) |
|---|---|---|---|---|---|---|---|---|---|---|
| add | PASS | met | 136.0 | 438 | 250 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (1907 calls/s, 64 in flight, 0 link retries) |
| neuron | PASS | met | 110.9 | 482 | 302 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1844 calls/s, 64 in flight, 0 link retries) |
| fixed_neuron | PASS | met | 88.1 | 588 | 339 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1727 calls/s, 64 in flight, 0 link retries) |
| neuron_array | PASS | met | 111.3 | 478 | 302 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1846 calls/s, 64 in flight, 0 link retries) |
| gcd | PASS | met | 124.8 | 475 | 259 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2141 calls/s, 64 in flight, 0 link retries) |
| float_axpy | PASS | met | 63.2 | 1873 | 1100 | 4 | 2 | built | 0 | PASS: 1506/1506 results from the FPGA matched Python (1450 calls/s, 64 in flight, 0 link retries) |
| float_newton | PASS | met | 59.7 | 2703 | 1494 | 4 | 2 | built | 0 | PASS: 1041/1041 results from the FPGA matched Python (1809 calls/s, 64 in flight, 0 link retries) |
| float_moving_average | PASS | met | 80.4 | 2433 | 1433 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1002 elements in, 1002 out, 1207 elements/s, chunks of 64, 0 link retries) |
| ml_float16 | PASS | met | 76.9 | 1693 | 1112 | 1 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1677 calls/s, 64 in flight, 0 link retries) |
| rom_big | PASS | met | 134.5 | 434 | 242 | 0 | 2 | built | 0 | PASS: 64/64 results from the FPGA matched Python (636 calls/s, 64 in flight, 0 link retries) |
| sort4 | PASS | met | 123.1 | 451 | 258 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (1919 calls/s, 64 in flight, 0 link retries) |
| wraps | PASS | met | 110.9 | 422 | 239 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2142 calls/s, 64 in flight, 0 link retries) |
| div_var_50mhz | PASS | met | 61.9 | 577 | 307 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2053 calls/s, 64 in flight, 0 link retries) |
| div_wide_50mhz | PASS | met | 65.0 | 1199 | 518 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (2042 calls/s, 64 in flight, 0 link retries) |
| mlp_shared | PASS | met | 56.0 | 1880 | 1175 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1958 calls/s, 64 in flight, 0 link retries) |
| mlp_fit | PASS | met | 60.2 | 1718 | 1154 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1765 calls/s, 64 in flight, 0 link retries) |
| gcd_lanes | PASS | met | 122.2 | 633 | 384 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2153 calls/s, 64 in flight, 0 link retries) |
| ratios_1div | PASS | met | 82.0 | 518 | 386 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1882 calls/s, 64 in flight, 0 link retries) |
| fir | PASS | met | 96.3 | 481 | 348 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 1003 out, 1332 elements/s, chunks of 64, 0 link retries) |
| rle | PASS | met | 132.2 | 445 | 259 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 691 out, 1444 elements/s, chunks of 64, 0 link retries) |
| sobel | PASS | met | 116.2 | 739 | 542 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 787 out, 1427 elements/s, chunks of 64, 0 link retries) |
| rle_decode | PASS | met | 137.1 | 481 | 256 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1004 elements in, 3811 out, 963 elements/s, chunks of 64, 0 link retries) |
| uart_tx | PASS | met | 98.4 | 553 | 266 | 0 | 2 | built | 0 | PASS: 10/10 streams from the FPGA matched Python (1048 elements in, 41920 out, 242 elements/s, chunks of 64, 0 link retries) |
| uart_rx | PASS | met | 132.9 | 430 | 246 | 0 | 2 | built | 0 | PASS: 12/12 streams from the FPGA matched Python (3333 elements in, 76 out, 1891 elements/s, chunks of 64, 0 link retries) |
| i2c_write | PASS | met | 84.8 | 844 | 328 | 0 | 2 | built | 0 | PASS: 10/10 streams from the FPGA matched Python (1019 elements in, 79482 out, 137 elements/s, chunks of 64, 0 link retries) |
| i2c_decode | PASS | met | 134.2 | 418 | 245 | 0 | 2 | built | 0 | PASS: 11/11 streams from the FPGA matched Python (3550 elements in, 62 out, 1963 elements/s, chunks of 64, 0 link retries) |
| uart_echo | PASS | met | 165.8 | 109 | 71 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| i2c_probe | PASS | met | 135.9 | 285 | 165 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_echo | PASS | met | 188.1 | 173 | 109 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_probe | PASS | met | 128.4 | 353 | 222 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| aes128 | PASS | met | 106.2 | 1239 | 894 | 0 | 12 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (653 calls/s, 32 in flight, 0 link retries) |
| sha256 | PASS | met | 88.8 | 2333 | 2749 | 0 | 3 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (280 calls/s, 16 in flight, 0 link retries) |
| riscv | PASS | met | 59.5 | 3489 | 2483 | 0 | 2 | built | 0 | PASS: 4096/4096 results from the FPGA matched Python (962 calls/s, 32 in flight, 0 link retries) |
| matmul4_fit | PASS | met | 67.0 | 1410 | 1303 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (528 calls/s, 32 in flight, 0 link retries) |
| matmul8_loop | PASS | met | 54.9 | 3652 | 5798 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (137 calls/s, 8 in flight, 0 link retries) |
| systolic2 | PASS | met | 107.6 | 589 | 509 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1450 calls/s, 64 in flight, 0 link retries) |
| systolic4 | PASS | met | 76.7 | 1391 | 1489 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (526 calls/s, 32 in flight, 0 link retries) |
| bitonic16 | PASS | met | 52.0 | 3539 | 1271 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (546 calls/s, 32 in flight, 0 link retries) |
| bitonic32_loop | PASS | met | 58.4 | 3521 | 3135 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (288 calls/s, 16 in flight, 0 link retries) |
| fft32_loop | PASS | met | 51.5 | 3893 | 4498 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (190 calls/s, 16 in flight, 0 link retries) |
| fft64_loop | PASS | met | 51.6 | 5587 | 7196 | 4 | 4 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (95 calls/s, 8 in flight, 0 link retries) |
| mul_booth_s | PASS | met | 100.9 | 1005 | 497 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (1925 calls/s, 64 in flight, 0 link retries) |
| mul_wallace_u | PASS | met | 112.9 | 858 | 556 | 0 | 2 | built | 0 | PASS: 1025/1025 results from the FPGA matched Python (2029 calls/s, 64 in flight, 0 link retries) |
| mul_shiftadd_s | PASS | met | 126.9 | 688 | 384 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (1885 calls/s, 64 in flight, 0 link retries) |
| numpy_matvec | PASS | met | 125.4 | 625 | 334 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1946 calls/s, 64 in flight, 0 link retries) |
| numpy_dot_wrapping | PASS | met | 85.8 | 397 | 272 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1602 calls/s, 64 in flight, 0 link retries) |
| numpy_saturate | PASS | met | 112.2 | 735 | 382 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1675 calls/s, 64 in flight, 0 link retries) |
| iris_torch | PASS | met | 66.3 | 1578 | 798 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2188 calls/s, 64 in flight, 0 link retries) |
| iris_keras | PASS | met | 59.6 | 1912 | 839 | 5 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2123 calls/s, 64 in flight, 0 link retries) |
| iris_jax | PASS | met | 56.7 | 1701 | 927 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2122 calls/s, 64 in flight, 0 link retries) |
| iris_onnx | PASS | met | 67.0 | 1572 | 798 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2138 calls/s, 64 in flight, 0 link retries) |
| iris_sklearn | PASS | met | 57.0 | 1774 | 863 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2143 calls/s, 64 in flight, 0 link retries) |
| iris_tflite | PASS | met | 62.3 | 1752 | 836 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2156 calls/s, 64 in flight, 0 link retries) |
| ocr8_cnn | PASS | met | 52.4 | 2918 | 3467 | 14 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (343 calls/s, 16 in flight, 0 link retries) |
| ocr8_jax | PASS | met | 51.9 | 2969 | 3330 | 16 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (362 calls/s, 16 in flight, 0 link retries) |
| ocr8_cnn4 | PASS | met | 51.4 | 3853 | 3954 | 16 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (378 calls/s, 16 in flight, 0 link retries) |
| seq_lstm | PASS | met | 57.3 | 2448 | 1849 | 8 | 6 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1275 calls/s, 64 in flight, 0 link retries) |
| tiny_transformer | PASS | met | 53.7 | 4906 | 2932 | 4 | 26 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (887 calls/s, 64 in flight, 0 link retries) |
| ml_nonlinear | PASS | met | 60.2 | 1799 | 865 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2169 calls/s, 64 in flight, 0 link retries) |
| ml_softmax | PASS | met | 52.0 | 3370 | 951 | 3 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1902 calls/s, 64 in flight, 0 link retries) |
| ml_layernorm | PASS | met | 54.8 | 2401 | 1142 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2166 calls/s, 64 in flight, 0 link retries) |
| ml_int4_sigmoid | PASS | met | 56.0 | 1723 | 796 | 15 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2145 calls/s, 64 in flight, 0 link retries) |
| iris_forest | PASS | met | 93.6 | 570 | 347 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1955 calls/s, 64 in flight, 0 link retries) |
