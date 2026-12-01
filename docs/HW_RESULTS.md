# Hardware regression results

**Verified on hardware: the project's hardware regression ran on a Mojo V3 board (Spartan-6 XC6SLX9, 50 MHz).**
Other boards are supported and pass simulation, but have not been run on hardware by the project (see
[BOARDS.md](BOARDS.md)). Results for other boards are welcome as contributions.

Each design: RTL + board-level simulation, ISE build, ISE timing, then loaded into FPGA RAM and
checked against the Python golden vectors over USB. Run by `scripts/hw_regress.py` (it needs Xilinx ISE 14.7
and the board). Last full run: 2026-12-01.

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
| add | PASS | met | 136.0 | 438 | 250 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (1915 calls/s, 64 in flight, 0 link retries) |
| neuron | PASS | met | 110.9 | 482 | 302 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1731 calls/s, 64 in flight, 0 link retries) |
| fixed_neuron | PASS | met | 87.5 | 589 | 339 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1729 calls/s, 64 in flight, 0 link retries) |
| neuron_array | PASS | met | 111.3 | 478 | 302 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1804 calls/s, 64 in flight, 0 link retries) |
| gcd | PASS | met | 124.8 | 475 | 259 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2131 calls/s, 64 in flight, 0 link retries) |
| float_axpy | PASS | met | 63.4 | 1876 | 1100 | 4 | 2 | built | 0 | PASS: 1506/1506 results from the FPGA matched Python (1530 calls/s, 64 in flight, 0 link retries) |
| float_newton | PASS | met | 58.1 | 2678 | 1494 | 4 | 2 | built | 0 | PASS: 1041/1041 results from the FPGA matched Python (1759 calls/s, 64 in flight, 0 link retries) |
| float_moving_average | PASS | met | 75.9 | 2437 | 1433 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1002 elements in, 1002 out, 1206 elements/s, chunks of 64, 0 link retries) |
| ml_float16 | PASS | met | 75.2 | 1680 | 1114 | 1 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1667 calls/s, 64 in flight, 0 link retries) |
| rom_big | PASS | met | 134.5 | 434 | 242 | 0 | 2 | built | 0 | PASS: 64/64 results from the FPGA matched Python (638 calls/s, 64 in flight, 0 link retries) |
| sort4 | PASS | met | 123.1 | 451 | 258 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (1907 calls/s, 64 in flight, 0 link retries) |
| wraps | PASS | met | 110.9 | 422 | 239 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2099 calls/s, 64 in flight, 0 link retries) |
| div_var_50mhz | PASS | met | 61.9 | 577 | 307 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2039 calls/s, 64 in flight, 0 link retries) |
| div_wide_50mhz | PASS | met | 65.0 | 1199 | 518 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (1593 calls/s, 64 in flight, 0 link retries) |
| mlp_shared | PASS | met | 56.0 | 1880 | 1175 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1873 calls/s, 64 in flight, 0 link retries) |
| mlp_fit | PASS | met | 60.2 | 1718 | 1154 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1967 calls/s, 64 in flight, 0 link retries) |
| gcd_lanes | PASS | met | 122.2 | 633 | 384 | 0 | 2 | built | 0 | PASS: 65536/65536 results from the FPGA matched Python (2117 calls/s, 64 in flight, 0 link retries) |
| ratios_1div | PASS | met | 82.0 | 518 | 386 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1815 calls/s, 64 in flight, 0 link retries) |
| fir | PASS | met | 96.3 | 481 | 348 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 1003 out, 1330 elements/s, chunks of 64, 0 link retries) |
| rle | PASS | met | 132.2 | 445 | 259 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 691 out, 1448 elements/s, chunks of 64, 0 link retries) |
| sobel | PASS | met | 116.2 | 739 | 542 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 787 out, 1435 elements/s, chunks of 64, 0 link retries) |
| rle_decode | PASS | met | 137.1 | 481 | 256 | 0 | 2 | built | 0 | PASS: 6/6 streams from the FPGA matched Python (1004 elements in, 3811 out, 968 elements/s, chunks of 64, 0 link retries) |
| uart_tx | PASS | met | 106.8 | 547 | 266 | 0 | 2 | built | 0 | PASS: 10/10 streams from the FPGA matched Python (1048 elements in, 41920 out, 242 elements/s, chunks of 64, 0 link retries) |
| uart_rx | PASS | met | 141.7 | 406 | 244 | 0 | 2 | built | 0 | PASS: 12/12 streams from the FPGA matched Python (3333 elements in, 76 out, 1893 elements/s, chunks of 64, 0 link retries) |
| i2c_write | PASS | met | 83.4 | 800 | 326 | 0 | 2 | built | 0 | PASS: 10/10 streams from the FPGA matched Python (1019 elements in, 79482 out, 137 elements/s, chunks of 64, 0 link retries) |
| i2c_decode | PASS | met | 134.2 | 418 | 245 | 0 | 2 | built | 0 | PASS: 11/11 streams from the FPGA matched Python (3550 elements in, 62 out, 1976 elements/s, chunks of 64, 0 link retries) |
| uart_echo | PASS | met | 165.8 | 109 | 71 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| i2c_probe | PASS | met | 135.9 | 285 | 165 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_echo | PASS¹ | met | 188.1 | 173 | 109 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_probe | PASS | met | 128.4 | 353 | 222 | 0 | 0 | built | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| aes128 | PASS | met | 106.2 | 1239 | 894 | 0 | 12 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (646 calls/s, 32 in flight, 0 link retries) |
| sha256 | PASS | met | 84.7 | 2290 | 2749 | 0 | 3 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (292 calls/s, 16 in flight, 0 link retries) |
| riscv | PASS | met | 67.7 | 3508 | 2486 | 0 | 2 | built | 0 | PASS: 4096/4096 results from the FPGA matched Python (955 calls/s, 32 in flight, 0 link retries) |
| matmul4_fit | PASS | met | 67.0 | 1410 | 1303 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (517 calls/s, 32 in flight, 0 link retries) |
| matmul8_loop | PASS | met | 54.9 | 3652 | 5798 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (137 calls/s, 8 in flight, 0 link retries) |
| systolic2 | PASS | met | 107.6 | 589 | 509 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1492 calls/s, 64 in flight, 0 link retries) |
| systolic4 | PASS | met | 76.7 | 1391 | 1489 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (509 calls/s, 32 in flight, 0 link retries) |
| bitonic16 | PASS | met | 52.0 | 3539 | 1271 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (545 calls/s, 32 in flight, 0 link retries) |
| bitonic32_loop | PASS | met | 58.4 | 3521 | 3135 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (282 calls/s, 16 in flight, 0 link retries) |
| fft32_loop | PASS | met | 51.5 | 3893 | 4498 | 16 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (189 calls/s, 16 in flight, 0 link retries) |
| fft64_loop | PASS | met | 51.6 | 5587 | 7196 | 4 | 4 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (96 calls/s, 8 in flight, 0 link retries) |
| mul_booth_s | PASS | met | 100.9 | 1005 | 497 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (1834 calls/s, 64 in flight, 0 link retries) |
| mul_wallace_u | PASS | met | 118.8 | 865 | 556 | 0 | 2 | built | 0 | PASS: 1025/1025 results from the FPGA matched Python (1849 calls/s, 64 in flight, 0 link retries) |
| mul_shiftadd_s | PASS | met | 126.2 | 669 | 383 | 0 | 2 | built | 0 | PASS: 1081/1081 results from the FPGA matched Python (1922 calls/s, 64 in flight, 0 link retries) |
| numpy_matvec | PASS | met | 125.4 | 625 | 334 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1808 calls/s, 64 in flight, 0 link retries) |
| numpy_dot_wrapping | PASS | met | 85.8 | 397 | 272 | 4 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1605 calls/s, 64 in flight, 0 link retries) |
| numpy_saturate | PASS | met | 112.2 | 735 | 382 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1566 calls/s, 64 in flight, 0 link retries) |
| iris_torch | PASS | met | 66.3 | 1578 | 798 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2068 calls/s, 64 in flight, 0 link retries) |
| iris_keras | PASS | met | 59.6 | 1912 | 839 | 5 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2095 calls/s, 64 in flight, 0 link retries) |
| iris_jax | PASS | met | 56.7 | 1701 | 927 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2130 calls/s, 64 in flight, 0 link retries) |
| iris_onnx | PASS | met | 67.0 | 1572 | 798 | 8 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2063 calls/s, 64 in flight, 0 link retries) |
| iris_sklearn | PASS | met | 57.0 | 1774 | 863 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1994 calls/s, 64 in flight, 0 link retries) |
| iris_tflite | PASS | met | 62.3 | 1752 | 836 | 6 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2102 calls/s, 64 in flight, 0 link retries) |
| ocr8_cnn | PASS | met | 52.4 | 2918 | 3467 | 14 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (344 calls/s, 16 in flight, 0 link retries) |
| ocr8_jax | PASS | met | 51.9 | 2969 | 3330 | 16 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (357 calls/s, 16 in flight, 0 link retries) |
| ocr8_cnn4 | PASS | met | 51.5 | 3818 | 3952 | 16 | 5 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (385 calls/s, 16 in flight, 0 link retries) |
| seq_lstm | PASS | met | 57.3 | 2448 | 1849 | 8 | 6 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (1292 calls/s, 64 in flight, 0 link retries) |
| tiny_transformer | PASS | met | 56.6 | 4900 | 2933 | 4 | 26 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (889 calls/s, 64 in flight, 0 link retries) |
| ml_nonlinear | PASS | met | 60.2 | 1799 | 865 | 8 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2201 calls/s, 64 in flight, 0 link retries) |
| ml_softmax | PASS | met | 53.8 | 3389 | 951 | 3 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2107 calls/s, 64 in flight, 0 link retries) |
| ml_layernorm | PASS | met | 55.2 | 2405 | 1142 | 8 | 2 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2158 calls/s, 64 in flight, 0 link retries) |
| ml_int4_sigmoid | PASS | met | 56.0 | 1723 | 796 | 15 | 5 | cached | 0 | PASS: 1512/1512 results from the FPGA matched Python (2174 calls/s, 64 in flight, 0 link retries) |
| iris_forest | PASS | met | 93.6 | 570 | 347 | 0 | 2 | built | 0 | PASS: 1512/1512 results from the FPGA matched Python (2051 calls/s, 64 in flight, 0 link retries) |

¹ In the full run (`scripts/hw_regress.py --jobs 4`) `concurrent_echo` failed before its check: the previous design,
`i2c_probe`, drives the serial line, and a stray byte from it arrived in place of the bootloader's acknowledgement. The
loader now reboots and repeats the documented load sequence in that case, as it already did when no answer came; the
row is the re-run (`i2c_probe`, `concurrent_echo`, `concurrent_probe` in that order: all PASS).
