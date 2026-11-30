# Hardware regression results

**Verified on hardware: the project's hardware regression ran on a Mojo V3 board (Spartan-6 XC6SLX9, 50 MHz).**
Other boards are supported and pass simulation, but have not been run on hardware by the project (see
[BOARDS.md](BOARDS.md)). Results for other boards are welcome as contributions.

Each design: RTL + board-level simulation, ISE build, ISE timing, then loaded into FPGA RAM and
checked against the Python golden vectors over USB. Run by `scripts/hw_regress.py` (it needs Xilinx ISE 14.7
and the board, and writes this file). Last full run: 2026-11-30.

Link retries: how often the CRC-checked UART link had to re-send (0 = no link fault seen; `?` = the
design uses the pins directly and has no framed link).

All 53 designs passed in one full run (`scripts/hw_regress.py --jobs 3`) on link protocol 4 (CRC-16).

| Design | Result | ISE timing | LUTs | Slices (of 1,430) | DSP48A1 | Link retries | Board (vs Python) |
|---|---|---|---|---|---|---|---|
| add | PASS | met | 434 | 148 | 0 | 0 | PASS: 65536/65536 results from the FPGA matched Python (1910 calls/s, 64 in flight, 0 link retries) |
| neuron | PASS | met | 478 | 160 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1703 calls/s, 64 in flight, 0 link retries) |
| fixed_neuron | PASS | met | 589 | 197 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1706 calls/s, 64 in flight, 0 link retries) |
| neuron_array | PASS | met | 466 | 154 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1766 calls/s, 64 in flight, 0 link retries) |
| gcd | PASS | met | 479 | 165 | 0 | 0 | PASS: 65536/65536 results from the FPGA matched Python (2117 calls/s, 64 in flight, 0 link retries) |
| rom_big | PASS | met | 429 | 141 | 0 | 0 | PASS: 64/64 results from the FPGA matched Python (636 calls/s, 64 in flight, 0 link retries) |
| sort4 | PASS | met | 450 | 152 | 0 | 0 | PASS: 65536/65536 results from the FPGA matched Python (1904 calls/s, 64 in flight, 0 link retries) |
| wraps | PASS | met | 425 | 145 | 0 | 0 | PASS: 65536/65536 results from the FPGA matched Python (2118 calls/s, 64 in flight, 0 link retries) |
| div_var_50mhz | PASS | met | 570 | 190 | 0 | 0 | PASS: 65536/65536 results from the FPGA matched Python (2008 calls/s, 64 in flight, 0 link retries) |
| div_wide_50mhz | PASS | met | 1,200 | 397 | 0 | 0 | PASS: 1081/1081 results from the FPGA matched Python (1985 calls/s, 64 in flight, 0 link retries) |
| mlp_shared | PASS | met | 1,878 | 591 | 4 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1884 calls/s, 64 in flight, 0 link retries) |
| mlp_fit | PASS | met | 1,726 | 540 | 16 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1888 calls/s, 64 in flight, 0 link retries) |
| gcd_lanes | PASS | met | 655 | 218 | 0 | 0 | PASS: 65536/65536 results from the FPGA matched Python (2099 calls/s, 64 in flight, 0 link retries) |
| ratios_1div | PASS | met | 512 | 179 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1821 calls/s, 64 in flight, 0 link retries) |
| fir | PASS | met | 484 | 154 | 0 | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 1003 out, 1336 elements/s, chunks of 64, 0 link retries) |
| rle | PASS | met | 458 | 151 | 0 | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 691 out, 1447 elements/s, chunks of 64, 0 link retries) |
| sobel | PASS | met | 743 | 223 | 0 | 0 | PASS: 6/6 streams from the FPGA matched Python (1003 elements in, 787 out, 1434 elements/s, chunks of 64, 0 link retries) |
| rle_decode | PASS | met | 473 | 149 | 0 | 0 | PASS: 6/6 streams from the FPGA matched Python (1004 elements in, 3811 out, 1027 elements/s, chunks of 64, 0 link retries) |
| uart_tx | PASS | met | 553 | 177 | 0 | 0 | PASS: 10/10 streams from the FPGA matched Python (1048 elements in, 41920 out, 241 elements/s, chunks of 64, 0 link retries) |
| uart_rx | PASS | met | 413 | 139 | 0 | 0 | PASS: 12/12 streams from the FPGA matched Python (3333 elements in, 76 out, 1877 elements/s, chunks of 64, 0 link retries) |
| i2c_write | PASS | met | 797 | 261 | 0 | 0 | PASS: 10/10 streams from the FPGA matched Python (1019 elements in, 79482 out, 137 elements/s, chunks of 64, 0 link retries) |
| i2c_decode | PASS | met | 394 | 142 | 0 | 0 | PASS: 11/11 streams from the FPGA matched Python (3550 elements in, 62 out, 1963 elements/s, chunks of 64, 0 link retries) |
| uart_echo | PASS | met | 109 | 38 | 0 | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| i2c_probe | PASS | met | 285 | 89 | 0 | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_echo | PASS | met | 173 | 56 | 0 | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| concurrent_probe | PASS | met | 353 | 113 | 0 | ? | PASS: 10/10 serial exchanges with the FPGA matched the Python model (500000 baud) |
| aes128 | PASS | met | 1,241 | 441 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (623 calls/s, 32 in flight, 0 link retries) |
| sha256 | PASS | met | 2,379 | 838 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (276 calls/s, 16 in flight, 0 link retries) |
| riscv | PASS | met | 3,530 | 983 | 0 | 0 | PASS: 4096/4096 results from the FPGA matched Python (949 calls/s, 32 in flight, 0 link retries) |
| matmul4_fit | PASS | met | 1,378 | 501 | 16 | 0 | PASS: 1512/1512 results from the FPGA matched Python (512 calls/s, 32 in flight, 0 link retries) |
| matmul8_loop | PASS | met | 3,742 | 1,363 | 16 | 0 | PASS: 1512/1512 results from the FPGA matched Python (133 calls/s, 8 in flight, 0 link retries) |
| systolic2 | PASS | met | 581 | 185 | 4 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1602 calls/s, 64 in flight, 0 link retries) |
| systolic4 | PASS | met | 1,400 | 581 | 16 | 0 | PASS: 1512/1512 results from the FPGA matched Python (509 calls/s, 32 in flight, 0 link retries) |
| bitonic16 | PASS | met | 3,542 | 1,073 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (540 calls/s, 32 in flight, 0 link retries) |
| bitonic32_loop | PASS | met | 3,425 | 1,159 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (286 calls/s, 16 in flight, 0 link retries) |
| fft32_loop | PASS | met | 3,875 | 1,266 | 16 | 0 | PASS: 1512/1512 results from the FPGA matched Python (188 calls/s, 16 in flight, 0 link retries) |
| fft64_loop | PASS | met | 5,561 | 1,430 | 4 | 0 | PASS: 1512/1512 results from the FPGA matched Python (97 calls/s, 8 in flight, 0 link retries) |
| mul_booth_s | PASS | met | 951 | 293 | 0 | 0 | PASS: 1081/1081 results from the FPGA matched Python (1723 calls/s, 64 in flight, 0 link retries) |
| mul_wallace_u | PASS | met | 894 | 305 | 0 | 0 | PASS: 1025/1025 results from the FPGA matched Python (2054 calls/s, 64 in flight, 0 link retries) |
| mul_shiftadd_s | PASS | met | 582 | 191 | 0 | 0 | PASS: 1081/1081 results from the FPGA matched Python (1796 calls/s, 64 in flight, 0 link retries) |
| numpy_matvec | PASS | met | 622 | 228 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1871 calls/s, 64 in flight, 0 link retries) |
| numpy_dot_wrapping | PASS | met | 397 | 127 | 4 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1575 calls/s, 64 in flight, 0 link retries) |
| numpy_saturate | PASS | met | 739 | 237 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1552 calls/s, 64 in flight, 0 link retries) |
| iris_torch | PASS | met | 1,576 | 533 | 8 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1916 calls/s, 64 in flight, 0 link retries) |
| iris_keras | PASS | met | 1,924 | 626 | 5 | 0 | PASS: 1512/1512 results from the FPGA matched Python (2092 calls/s, 64 in flight, 0 link retries) |
| iris_jax | PASS | met | 1,687 | 601 | 6 | 0 | PASS: 1512/1512 results from the FPGA matched Python (2128 calls/s, 64 in flight, 0 link retries) |
| iris_onnx | PASS | met | 1,579 | 542 | 8 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1939 calls/s, 64 in flight, 0 link retries) |
| iris_sklearn | PASS | met | 1,776 | 617 | 6 | 0 | PASS: 1512/1512 results from the FPGA matched Python (2010 calls/s, 64 in flight, 0 link retries) |
| iris_tflite | PASS | met | 1,752 | 584 | 6 | 0 | PASS: 1512/1512 results from the FPGA matched Python (2077 calls/s, 64 in flight, 0 link retries) |
| ocr8_cnn | PASS | met | 2,931 | 1,051 | 14 | 0 | PASS: 1512/1512 results from the FPGA matched Python (325 calls/s, 16 in flight, 0 link retries) |
| ocr8_jax | PASS | met | 2,935 | 1,071 | 16 | 0 | PASS: 1512/1512 results from the FPGA matched Python (325 calls/s, 16 in flight, 0 link retries) |
| ocr8_cnn4 | PASS | met | 3,885 | 1,279 | 16 | 0 | PASS: 1512/1512 results from the FPGA matched Python (378 calls/s, 16 in flight, 0 link retries) |
| iris_forest | PASS | met | 567 | 190 | 0 | 0 | PASS: 1512/1512 results from the FPGA matched Python (1936 calls/s, 64 in flight, 0 link retries) |
