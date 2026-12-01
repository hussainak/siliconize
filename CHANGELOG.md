# Changelog

All notable changes to siliconize are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The VS Code extension (Siliconize Studio) is versioned separately.

## [0.4.0] - 2026-12-01

Floating point. Programs can use IEEE-754 binary floating point in any format, bit-exact against Python. `a * x + y` in
Float32 runs on a Spartan-6 board (Mojo V3): 1,876 LUTs, 4 DSP blocks, 63.4 MHz, 1506 of 1506 results equal to Python.

### Added

* Types `Float16`, `BFloat16`, `Float32`, `Float64`, `Float8E5M2` and any `Float[E, M]`, and `np.float16` / `np.float32` /
  `np.float64` annotations. Every operation rounds to nearest, ties to even, with subnormals, infinities and one
  canonical quiet NaN; the Python function stays the golden model (float values in Python round each operation to the
  declared format).
* Operators `+ - * /`, unary `-`, `abs`, comparisons, `min`, `max`, conversions between formats and to and from
  integers (`Float32(n)`, `SInt[16](x)`: truncation toward zero, NaN gives 0, saturating). Python int and float literals
  adopt the format of the float they meet; mixing formats promotes to the format that holds both, or asks for an explicit
  conversion.
* The arithmetic is written in the compiler's own Python subset (`siliconize/softfloat.py`), so float designs are
  pipelined to the board clock and verified like any other design. It is checked against an exact rational model (every
  input pair of the 8-bit formats) and NumPy. See [docs/FLOAT.md](docs/FLOAT.md).
* Board link, `siliconize.host --call` and the Device API take and print floats for float ports.
* Example: `examples/float_axpy.py` (`a * x + y` in Float32), in the hardware regression.

### Known limits

* No square root yet; no arrays of floats (`Array[Float32, n]`, `NDArray[np.float32, ...]`); floats are refused in
  `while` loops, stream and cycle-level designs.
* Yosys (YoWASP 0.71) crashes synthesizing a Float32 divider for iCE40; Spartan-6 and ECP5 synthesize it.

## [0.3.0] - 2026-12-01

Transformers now fit small FPGAs. The tiny transformer example (token embedding, attention, LayerNorm, GELU MLP,
residuals) runs on a Mojo V3 board (Spartan-6 XC6SLX9): 4,900 of 5,720 LUTs, 50 MHz met, 1512 of 1512 results equal to
Python. The hardware regression passes 59 of 59 designs.

### Added

* Tensors in RAM: a loop's output tensor is kept in block RAM and read by later loops; permutations (Transpose, Slice)
  become address tables instead of copies.
* Element-wise stages (tables, Add, Mul, requantization) as loops, and LayerNorm and Softmax one element per iteration,
  chosen automatically from the device's resources.
* `siliconize.ml.layout.board_device()`: the device of a board, from its part number. The ML examples take `--board`
  and generate the model for that board's device; nothing in them names a device.
* The package page and the README link the VS Code extension,
  [Siliconize Studio](https://marketplace.visualstudio.com/items?itemName=hussainak.siliconize-studio), and its source,
  [hussainak/siliconize-studio](https://github.com/hussainak/siliconize-studio).

### Changed

* Smaller hardware for every program: loop-carried lists of 256 bits or more that are only updated by indexed stores
  go to RAM; registers that hold or are assigned bounded values get the width of those values; ML accumulators are
  wrapped to their proven width.
* The fit estimate counts constant ROM bits (which the Xilinx flow puts in block RAM), refitted on 43 ISE builds and
  still never below ISE on any of them.

### Known limits

* Keras `MultiHeadAttention` and the TFLite / JAX attention patterns are not recognised.
* SDRAM weight streaming has not run on hardware. The GRU and the resampling layers were not run on a board.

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
