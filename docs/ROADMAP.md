# Roadmap

siliconize is early software (version 0.11). This page lists what is known to be missing and what
would make the project more useful. It is a list of intentions, not a promise of dates.

## Model import: what 0.2 and 0.3 delivered and what is next

Version 0.2.0 reads graph models: residual blocks, attention (PyTorch, ONNX), embeddings, LSTM and GRU, lookup-table
activations, Softmax, LayerNorm, RMSNorm, BatchNorm folding, transposed convolution, upsampling and `int4` weights. The weight
layout is chosen from the device (block RAM ROMs when the unrolled model would not fit), and weights can stream from SDR SDRAM.
Python, IR and RTL simulation agree bit for bit on all of these, and the LSTM, activation, Softmax, LayerNorm and `int4`
designs pass on a board ([HW_RESULTS.md](HW_RESULTS.md)). Version 0.3.0 fits the tiny transformer example on a
Spartan-6 XC6SLX9 (4,900 of 5,720 LUTs, every result matching Python on the board) by keeping tensors in RAM and running
element-wise, norm and Softmax stages as loops. Next:

* **Larger transformers.** Faster inference by sharing fewer stages on bigger devices, and models whose activations
  exceed on-chip RAM.
* **Floating point, next.** The float transformer block is 7.7k LUTs now (27k before M16.8; the Mojo V3's XC6SLX9 has 5.7k, a
  mid-size ECP5 has room). The rest is the lowered divisions (about 300 LUTs of unpacking, normalising and rounding at every
  division site: six in the block) and the operand multiplexers of the shared units (a unit takes its operands from every loop
  that uses it); sharing the registers of loops with the same body, and a division split into shared units, would shrink it
  further. The float layer cost model (`FLOAT_COST`) is refitted to measured designs (M16.19, docs/ML.md "Float layout cost model").
* **Open-flow timing (done).** The iCE40 and ECP5 delay models are calibrated against nextpnr ([TIMING.md](TIMING.md) 2a); the iCE40 DSP delays remain estimates.
* **SDRAM on silicon.** The SDR SDRAM weight streaming (ULX3S, MAX1000) is verified in simulation only.
* **DDR3 and PSRAM controllers**, for boards that have no SDR SDRAM.
* **Other layers:** done: depthwise, grouped and dilated convolutions, bidirectional LSTM/GRU, `GroupNorm`, attention in Keras, TFLite and JAX.

## Compiler: modulo scheduling limits

Loops are software-pipelined automatically (see [TIMING.md](TIMING.md), section 7): iteration *k+1*
starts II cycles after iteration *k*, where II follows from the loop's recurrences and the shared
resources. Two limits remain:

* **Overlapping whole calls.** A design does not yet accept a new input before the previous result
  is done. Overlap exists as lanes (N copies of the loop); the compiler now chooses N itself from the link and the
  device (docs/REFERENCE.md, "lanes"). A single FSM that accepts a new input every II cycles is still open.
* **A late `break`.** Speculative iterations past a `break` whose condition is known late are not
  started, so such loops are not pipelined.

## Tooling: VS Code extension

[Siliconize Studio](https://marketplace.visualstudio.com/items?itemName=hussainak.siliconize-studio) shows size
and speed next to the code, where each line went, the verification status and a "load onto the board" button.
It is a thin client: all analysis stays in the Python package and is available as JSON
([SERVICE_PROTOCOL.md](SERVICE_PROTOCOL.md)). Its design document is [VSCODE_EXTENSION.md](VSCODE_EXTENSION.md).

## Boards and vendor flows

* **More boards verified on hardware.** The project's hardware regression has run on one Spartan-6
  board ([HW_RESULTS.md](HW_RESULTS.md)). The iCEBreaker, ULX3S and Tang Nano 9K flows run to a bitstream in the test suite
  but have not been loaded onto a board by the project. The Quartus flow (MAX1000) is run with Quartus Prime Lite in the vendor tier of the tests (build, timing and netlist
  simulation) but not on a board. The Vivado flow (Arty A7, Basys 3) is run the same way with Vivado 2026.1 (Artix-7 only).
  The Radiant, Diamond,
  Gowin EDA and Libero scripts are generated and syntax-checked but have never been run with the
  vendor tools. Results from real boards are welcome ([CONTRIBUTING.md](../CONTRIBUTING.md)).
* **More boards.** Boards are data ([BOARDS.md](BOARDS.md), "How to add a board"); a new board is a
  single entry with its pins and a cited source.
* **A real device on the pins.** Cycle-level designs (UART, I2C) have been checked against a simulated
  target. Running the I2C master against a real I2C part is open.

## Link and host

* The CRC-16 link protocol lets about 1 in 65536 damaged frames through (see [BOARDS.md](BOARDS.md)).
  A stronger check or a different transport (for example JTAG or Ethernet) is possible if a use case needs it.

## Language and verification

* **Formal equivalence for loops and for the hardest datapaths.** `--prove` proves the IR equal to the generated
  Verilog for every input of combinational and pipelined designs (Yosys SAT). Multi-cycle designs (loops, shared
  units) are still checked by simulation only, and the solver times out on a multiplier split into partial
  products, wide run-time dividers and large constant-multiplier networks. Beyond exhaustive vectors up to 2^16 input
  values, those designs rely on corner cases plus random vectors, and the netlist and board checks.
* **Weights loadable at run time** for layers other than Dense: Dense models have it (`runtime_weights=True`, BOARDS.md
  "Weights loaded at run time"); convolutions, recurrent layers, lanes and streams are open.
