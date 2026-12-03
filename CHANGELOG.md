# Changelog

All notable changes to siliconize are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The VS Code extension (Siliconize Studio) is versioned separately.

## [0.9.0] - 2026-12-03

### Added

* **Bundled designs (M15.1).** A program with several `@siliconize.hardware` functions (also in several modules) becomes
  ONE board design: one core per function and a `bundle` module that routes each call by a function select in the call
  frame and returns the results in call order (`siliconize/bundle.py`). One design hash covers the bundle; the identity
  record lists the functions with the design hash each has compiled alone, so a host can tell that a board holds a bundle
  containing a given function. Link protocol 5 (wrapper 5.1): the call and result frames of a single-function design are
  unchanged, only the identity record gained a function count (0). `siliconize FILE --bundle --board B` builds and checks
  a bundle (lint, RTL and board simulation with all functions' calls interleaved, netlist simulation, fit of the whole
  design, `--build`); `hw_regress` has a two-function bundle (`bundle_add_gcd`) built with `--board` alone. Stream designs
  and designs on pins are refused in a bundle, by name, with the reason.
* **`python -m siliconize run [--board B] [--port P] FILE [ARGS]` (M15.2).** Runs a whole program as `__main__` (stdin and
  stdout untouched, `input()` works, the program's exit status) with its `@siliconize.hardware` functions on the FPGA: at the
  first call of any, every hardware function registered so far is compiled, verified (fit, lint, Python = IR = RTL simulation
  = board simulation, the vendor netlist when ISE exists), built and loaded into the FPGA's RAM as one design, cached by
  content in `.siliconize/build/<key>` next to the program; a board that already holds the design is not loaded again; a
  function registered later triggers a rebuild with a notice. Progress goes to stderr as `siliconize:` lines. Anything
  that makes the board impossible is a printed reason and the functions run as plain Python; a verification mismatch stops
  the program. `@siliconize.hardware` can be used bare (`@siliconize.hardware`, `@siliconize.hardware()`); the board
  comes from `board=`, `run --board` or `SILICONIZE_BOARD`, the port from `port=`, `run --port` (`sim`: the simulated
  board), `SILICONIZE_PORT` or the search by USB ids; with no board the function runs as plain Python.
* **`infer_signature` (M15.3):** the edits add the bare `@siliconize.hardware` decorator (and `import siliconize` when the
  module lacks it); refusals name the real reason, found before compiling (a parameter or result that is text, bytes, a
  dictionary, a set or a class; `input()`, `print()`, `open()` and other I/O; no parameters at all), and every refusal
  carries `rules`, what a function needs to run on the FPGA. Protocol 1 and the method are unchanged
  (docs/SERVICE_PROTOCOL.md).

* `siliconize run --bitstream BIN` loads a bitstream built elsewhere instead of building one (no vendor tools needed on
  that computer); the board must then report the program's design.
* The service's `boards` gives each board's `runNeeds` / `loadNeeds`: the doctor features a program needs to run on it
  (`siliconize.doctor.board_needs`).

### Fixed

* `infer_signature` no longer refuses a function whose parameters still need a range because of the placeholder type
  it compiles with: `gcd`'s `a % b` under `while b != 0` was refused as a possible division by zero before the ranges
  were asked. The questions come first; the answers are compiled again and a real problem is reported then.
* `siliconize run` says "on the simulated board" for `--port sim`, says when the board already holds the design, and
  runs the vendor netlist simulation only for boards built with ISE.

### Changed

* Link protocol 5 (wrapper 5.1): every design's identity record carries a function count (0 for a single function), so
  bitstreams built by earlier versions must be rebuilt (the host refuses them with that message, as before).

## [0.8.0] - 2026-12-02

Float models with normalisation, Softmax and transformer blocks, a faster float adder, and Siliconize Studio's
"Enable for FPGA" (types written into a plain Python function). On a Spartan-6 board (Mojo V3) all 64 reference
designs pass, bit-exact against Python, including a float16 model with LayerNorm and a Softmax output.

### Added

* `siliconize.annotate` and the service method `infer_signature`: hardware type annotations for a plain Python function
  as text edits (the editor's "Enable for FPGA"). Each `int` / unannotated / `float` / `list` parameter is decided in the
  compiler's own order (range asserts, then the program's own calls, then a range or type the caller supplies); floats
  get `Float32` (or the format the caller picks), fixed-length lists `Array[T, n]`; the return type is what range analysis
  gives for those types; the function is compiled with the edits before they are returned, and one that cannot become
  hardware is refused with the compiler's reason and line. The program is run only for its calls, in a child process with
  no standard input, its output discarded and a 10 second limit (`api.observe_calls` has an `on_call` hook for this).
  Protocol 1 is unchanged (docs/SERVICE_PROTOCOL.md).
* Float LayerNorm, RMSNorm and Softmax as hardware loops (`weight_format=`): one element per iteration with one shared float
  unit per operation kind, chosen by the layout rule when the unrolled model does not fit the device (no flag). The float16
  Dense-LayerNorm-ReLU-Dense-Softmax test model goes from 44,115 LUTs (unrolled) to 4,735 LUTs and 7 DSP blocks (5,456 in the
  whole Mojo board flow) and fits the XC6SLX9; the arithmetic order, and so the results, are unchanged (Python = IR = RTL).

* Float inference (`weight_format=`) does transformer blocks: Dense per row of a sequence, MatMul of two activations, Transpose /
  Slice / Concat, GELU (tanh form, defined with softfloat `exp`) and residual Add, besides LayerNorm and Softmax. Unrolled and as hardware loops, priced by `layout.choose_layout`; one fixed rounding order shared by
  `FloatModel.forward` and the hardware. The erf-form GELU, Mul and Gather are refused by name. int8 output is unchanged;
  `examples/ml/train_tiny_transformer.py --weight-format float16` builds the float16 tiny transformer (26.7k LUTs on Spartan-6,
  it does not fit the XC6SLX9).

### Changed

* The float adder (`add` and `sub`, every format) is a near / far path design with a much shorter longest path: the two
  operands are unpacked at once, a far path normalises by a three-way select instead of a leading-zero count and a barrel
  shifter, a near path (cancellation) counts leading zeros with a tree, and both round with one addition. Results are
  bit for bit those of the previous adder (exhaustive on the 8-bit formats, random and special pairs on Float16, BFloat16 and
  Float32). A Float32 running sum in a `Stream` takes 3 cycles per element instead of 7, the exponential moving average 11
  instead of 19, Float16 `acc + x * 0.5` 3 instead of 6; the Float32 adder is 554 instead of 670 LUTs on Spartan-6 (95 -> 39 ns
  estimated path), 5 to 15% more LUT4 on iCE40 and ECP5. The Verilog of every float design that adds changes; integer designs
  are byte-identical. The Python reference of `add` (`softfloat.python_op`) is about three times slower per call.

### Fixed

* Verilator in a folder whose path contains a space (a virtual environment under macOS's `~/Library/Application
  Support`, or `~/My Projects/venv`) failed with an obscure `Can't exec ".../Application"` error from its driver
  script. siliconize now says what is wrong and how to fix it (a path without spaces, or Icarus Verilog). Siliconize
  Studio 0.1.5 keeps its private environment on such a path for the same reason.
* iCE40 board builds (`--build`, `build_icestorm.sh`, the placement preview) survive the YoWASP Yosys abc9 stack overflow
  on very long carry chains: the synthesis is repeated without abc9 (`-noabc` and a classic `abc -lut 4`, so nextpnr
  gets LUTs). The generated build script does the retry itself; scripts of other flows are unchanged. The earlier plain
  `-noabc` retry left gates nextpnr cannot place.

* Verilog: the slice of a variable shift amount is no wider than the amount's wire (Verilator lint warned SELRANGE when the
  range analysis had narrowed the amount after the shift's bound was recorded).

## [0.7.0] - 2026-12-02

Float units sized to the device, faster recurrent float streams, float LayerNorm / RMSNorm / Softmax and `exp`. On a
Spartan-6 board (Mojo V3) all 63 reference designs pass, bit-exact against Python.

### Added

* Float units and the device budget: the DSP blocks inside shared float units (a Float32 multiplier unit is 4 on a
  Spartan-6) are counted in the device's DSP budget (`fit`), and the integer multipliers share what is left; the
  compile report says how many the units use. A class whose blocks do not fit is lowered to the shared integer
  multipliers.
* A second (or further) unit of a float class when the loop is bound by it and the device has room: the compiler tries one
  more unit per class and keeps those that improve the loop iteration's cycles x the units' estimated LUTs, within half
  of the device's LUTs and the DSP blocks left. No flag; without a device there is one unit per class. A loop iteration of
  16 independent Float32 additions goes from 16 to 8 cycles with two adders (127.8 -> 75.4 cycles per call).
  Designs that do not gain stay byte-identical, except that a design whose float units hold DSP blocks gets one more
  line in its schedule report.
* Float inference (`weight_format=`) does LayerNorm, RMSNorm and Softmax (last axis, optional mask; a final Softmax leaves the
  class to its scores). Fixed rounding order, bit-exact NumPy reference (`FloatModel.forward`), unrolled units counted by
  `choose_layout`. int8 output is unchanged.
* `siliconize.exp(x)`: the float exponential of any `Float[E, M]` (softfloat op `exp`), within 0.52 ulp of the exact value, the
  same integer algorithm in Python and hardware (docs/FLOAT.md).

### Changed

* Stream designs with a recurrence longer than the clock: the work that does not read the registers (e.g. the product
  `w * x` in `acc = acc + w * x`) now runs in a front pipeline at one element per cycle, found from the registers' cone in
  the graph, so the initiation interval is the latency of the state-dependent part only. Float16 `acc + x * 0.5`: 10 -> 6
  cycles per element. Designs with nothing to hoist (the Float32 running sum and moving average) and all other streams
  are byte-identical.

### Fixed

* Yosys synthesis for iCE40 no longer fails on very long combinational carry paths (a Float32 divider): YoWASP Yosys
  0.71 overflows its stack in the abc9 pass, so a crashed `synth_ice40` run is repeated with `-noabc`.
* Verilog emission: a right shift of an unsigned wire is written as the logical shift `x >> k` instead of
  `$signed({1'b0, x}) >>> k` (the same value). Verilator 5.49 evaluated the signed form wrongly when a 32-bit product above
  2**31 was shifted and the result summed (Icarus was right). Generated Verilog of designs with unsigned right shifts changes
  textually (38 of the snapshot designs), not in meaning.

## [0.6.0] - 2026-12-02

Smaller and faster floating point. On a Spartan-6 board (Mojo V3), every result equals Python: a float16 neural network
folded into loops in 1,680 LUTs (it needed 48,204 unrolled), a Float32 Newton square root in 2,678 LUTs (was 3,363) and a
Float32 moving-average stream at 76 MHz.

### Added

* Stream designs with a loop-carried update longer than the clock (a float running sum, a moving average) meet the
  board clock: the stream takes `k` cycles per element (initiation interval `k`, from the timing model and the clock;
  the update and the yields are one pipelined datapath, `in_ready` is low while an element is inside), instead of a
  timing warning. Float32 running sum 7 cycles per element at 50 MHz, Float32 exponential moving average 19. Streams whose
  update fits the clock are byte-identical.
* `np.sqrt` on `np.float16/32/64` scalars and `NDArray`s (correctly rounded, NaN for a negative input).
* Folded float inference (M14.9): a model imported with `weight_format="float16" | "bfloat16" | "float32"` now follows
  the same layout rule as int8 (`ml.layout.choose_layout`, from the device's LUTs and block RAM): a Dense or Conv layer that
  would not fit unrolled becomes a hardware loop doing one float multiply-add per iteration with its weights as float bit
  patterns in a ROM (`folded._fconv`), pooling becomes a loop too (`folded._fpool`), ReLU is fused into the layer's loop.
  Same golden arithmetic (left-to-right accumulation, a rounding after every product and sum). The Iris 4-8-3 MLP in
  float16 takes 2,231 LUTs on the Mojo V3 flow (was 48,204 unrolled) and the digits CNN 3,794 LUTs (was at least 0.67 M):
  it fits the XC6SLX9 (5,720 LUTs). A model that does not fit even as loops is reported (`ModelDoesNotFit`), never moved
  to another format. int8 output is unchanged (byte-identical generated modules).
### Changed

* Shared float units in loops (M14.8): in a `while`-loop design with a clock (the board's by default), the float
  operations of one kind and format that do not fit one clock cycle run on one shared unit instead of one copy of the
  soft-float logic each: the operation pipelined for the clock (a new operation every cycle), its operands multiplexed
  by the FSM state, like a shared multiplier. A subtraction runs on the adder, `a > b` on the `<` unit; divisions stay on
  the scheduler's iterative divider, and operations that fit one phase or occur once stay plain logic. No per-design
  option. Float32 Newton square root (`examples/float_newton.py`): 4303 -> 3282 LUTs on Spartan-6 (Yosys, bare design), 6578
  -> 5387 on iCE40, 3678 -> 2829 on ECP5, +3% cycles per call; the other float loops lose 38 to 67% of their LUTs for 9 to
  33% more cycles (docs/FLOAT.md, "Floats in loops: shared units"). Combinational, pipelined, stream and integer designs
  compile to the same Verilog as before; `scripts/float_loop_cost.py` measures a design through the board flow.
* `multipliers=` / `dividers=` bound the integer units; a float multiplier on a float unit is not one of them.

## [0.5.0] - 2026-12-01

Floating point everywhere: square root, the ML float8 format, arrays, loops, streams and opt-in float inference for
imported models. On a Spartan-6 board (Mojo V3), a Float32 Newton square root in a `while` loop matches Python on
1041 of 1041 inputs (3,363 LUTs, 56 MHz).

### Added

* Arrays of floats: `Array[Float32, n]` (any `Float[E, M]`) and `NDArray[np.float16 / np.float32 / np.float64, shape]` as
  inputs, results and locals; float lists with constant and run-time indices; elementwise `+ - * /`, `-`, `abs`,
  comparisons, broadcasting, in-place operators, `.astype`, `np.zeros` / `np.array` with a float dtype and module-level
  float arrays; `sum`, `min`, `max` over the elements. Bit-exact against Python and NumPy; Python's `sum` adds left to
  right with a rounding after every addition. `np.sum`, `np.dot`, `@` on float arrays are refused (NumPy's pairwise and
  BLAS summation order cannot be reproduced). One float port per element in the layout, host and Device API.
* Float inference for imported models (M14.7): `weight_format="float16" | "bfloat16" | "float32"` on every import function
  (`from_torch`, `from_onnx`, `from_keras`, `from_jax`, `from_sklearn`, `from_tflite`, `from_graph`) keeps weights and
  activations in that IEEE format instead of int8 quantization. Opt-in only (int8 stays the default, its output is
  byte-identical) and exclusive with `weight_bits=`. Dense, Conv, MaxPool, AvgPool, ReLU, Flatten and Add; other layers are
  refused with the layer named. The generated module is an ordinary program over `Float16` / `BFloat16` / `Float32`
  ports (Python = IR = RTL), with a NumPy reference (`FloatModel.forward`) and an accuracy report of float32, int8 and the
  chosen format. See docs/ML.md "Float inference".
* Square root of floats, correctly rounded (nearest, ties to even) in every format: `x ** 0.5` and `math.sqrt(x)`.
  `sqrt(-0) = -0`, `sqrt(+inf) = +inf`, a negative number and NaN give the canonical NaN. A digit-recurrence circuit;
  checked against the exact rational model (exhaustive for formats up to 16 bits) and NumPy.
* `Float8E4M3FN`, the OCP 8-bit float of machine learning (no infinities, a single NaN pattern, largest value 448; results
  beyond the range are NaN, as in `ml_dtypes.float8_e4m3fn`), with all float operations and conversions, checked
  exhaustively for every input pair.
* Floating point in `while` loops and data-dependent loops: loop-carried float registers, float loop conditions,
  Newton iterations and float accumulators with a data-dependent trip count. The loop body is lowered to integer
  logic and cut into phases for the clock; the float multiplications and divisions share the scheduler's multiplier
  and divider units.
* `Stream[Float32]` (any float format) designs: float elements in and out, float registers, golden streams from the
  Python generator, board-level UART simulation. Float operations on the yields are pipelined like any datapath;
  a loop-carried float register update is one clock cycle and gets the existing timing warning.
* Floats as arithmetic inside cycle-level designs (the register update is one cycle: the timing note says when a float
  operation does not fit it).
* Float lists and `Array[Float32, n]` values carried by `while` loops (as registers: no block RAM for floats).
* `a and b` in a loop condition now narrows both operands inside the body (`while n < 20 and err > tol:` bounds `n`).

### Changed

* The compile errors "floating point is not supported in multi-cycle / stream and cycle-level designs" are gone.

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
  `while` loops, stream and cycle-level designs (0.4.0 only).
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
