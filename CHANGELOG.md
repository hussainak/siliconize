# Changelog

All notable changes to siliconize are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The VS Code extension (Siliconize Studio) is versioned separately.

## [0.2.0] - 2026-12-01

This release extends model import from layer chains to graphs: residual blocks, attention, recurrent layers and
embeddings. Everything below was checked in the project's verification chain (Python, IR, RTL simulation, vendor
netlist simulation) and, where marked, on a Mojo V3 board: the hardware regression passes 58 of 58 designs.

### Added

* Lookup-table activations: GELU (both forms), sigmoid, tanh, SiLU / Swish, HardSigmoid, HardSwish, LeakyReLU, ELU, ReLU6 /
  Hardtanh, clamp and exp, from PyTorch, Keras, JAX, ONNX and TFLite where the framework has the operation.
* Softmax (any axis, with an exact mask), LayerNorm and RMSNorm (every row of a vector or a sequence), integer-only.
  BatchNorm is folded into the preceding Dense or Conv layer and costs no hardware.
* Graph models (a tensor may feed several layers): residual Add and Mul, MatMul of two activations, Transpose, Reshape,
  Concat, Split and Slice, and Gather as an embedding table (the model then takes token ids).
* Attention: PyTorch `nn.MultiheadAttention`, `scaled_dot_product_attention` and hand-written attention, the same
  modules exported to ONNX, and the ONNX `Attention` operator, with causal and padding masks.
* LSTM and GRU (PyTorch, Keras, ONNX), transposed convolution (ConvTranspose 1-D / 2-D) and upsampling (nearest, bilinear).
* 4-bit weights: `weight_bits=4`.
* Automatic weight layout from the target device: a layer's weights move to block RAM ROMs when the unrolled model would not
  fit the device's LUTs. No per-design setting; `device=` or `--board` names the target.
* Weight streaming from SDR SDRAM for boards with a controller (ULX3S, MAX1000), chosen automatically when the weights
  exceed half of the device's RAM. **Simulation only: never run on silicon.**
* Examples: a sequence classifier with an LSTM (`examples/ml/train_seq_lstm.py`) and a tiny transformer
  (`examples/ml/train_tiny_transformer.py`).

### Fixed

* The Mojo loader reboots the board and retries when a stray byte from the running design arrives in place of the
  bootloader's answer.
* A crash in the pipeline-register minimiser.
* A race on the shared ISE UNISIM cache when several builds ran at once.
* Board-simulation tests accept either simulator (Verilator or Icarus).

### Known limits

* Transformers import and simulate bit-exactly (Python = IR = RTL), but they do not fit small FPGAs yet: the tiny
  transformer of the example needs about 67,000 LUTs on a Spartan-6 with 5,720. See [docs/ML.md](docs/ML.md), "Transformer
  capacity", and [docs/ROADMAP.md](docs/ROADMAP.md).
* Keras `MultiHeadAttention` and the TFLite / JAX attention patterns are not recognised.
* SDRAM weight streaming has not run on hardware. The GRU and the resampling layers were not run on a board.
* int4 weights were not run through the ISE netlist simulation or on a board.

## [0.1.1] - 2026-11-30

### Fixed

* An f-string in `tools.py` that did not parse on Python 3.10 and 3.11.
* CI installs the place-and-route tools, and the tests that need them skip when they are missing.

## [0.1.0] - 2026-11-30

First public release.

* Python to Verilog-2001 compiler for integer functions, with range analysis that infers bit widths, and automatic
  pipelining to a target clock.
* Multi-cycle designs (loops with modulo scheduling, shared multipliers and dividers), fixed point, NumPy types, lists in RAM,
  streams with valid/ready back-pressure, and cycle-level designs on pins (UART, I2C).
* Verification chain: Python, IR, RTL simulation (Verilator, Icarus), vendor netlist simulation, real board.
* Boards as data, generated build flows for iCE40, ECP5, Gowin, Xilinx, Intel, Microchip and Lattice families, and a
  CRC-checked USB-serial link with a host runner.
* Model import: PyTorch, Keras, TensorFlow Lite, JAX, ONNX and scikit-learn dense, convolution and pooling networks, and tree
  ensembles, quantized to `int8`.
* VS Code extension support through a JSON service (`siliconize serve`).

[0.2.0]: https://github.com/hussainak/siliconize/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/hussainak/siliconize/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/hussainak/siliconize/releases/tag/v0.1.0
