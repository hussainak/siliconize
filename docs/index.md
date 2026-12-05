# siliconize documentation

New here? The [README](../README.md) shows the whole flow in a few minutes: a trained model to an FPGA, then a
plain Python function, then a blinking LED. This page is the path from there, in the order most people need
it. Each step names the one page to read first.

## 1. A model on an FPGA

| Page | Contents |
|---|---|
| [MODEL_IMPORT.md](MODEL_IMPORT.md) | **Start here.** Step by step for every input: ONNX, PyTorch (`nn.Module`, `.pt2`, `.safetensors`), Keras, TFLite, JAX, scikit-learn, XGBoost and LightGBM; supported layers, calibration, reading the accuracy report, resources, troubleshooting |
| [ML.md](ML.md) | how it works inside: the integer model, the quantization math, convolution layout, trees, measured results |
| [../examples/ml](../examples/README.md#trained-models-ml) | a training script and the generated module for each framework |

## 2. Python functions

| Page | Contents |
|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | **Start here.** Install, a model file, a first function, simulate, board, the Device API, your tests on every target |
| [FLOAT.md](FLOAT.md) | floating point (`Float32` and other formats): the arithmetic, its cost and how it is verified |
| [WHAT_BECOMES_HARDWARE.md](WHAT_BECOMES_HARDWARE.md) | which parts of a Python file become hardware, and the rules for the top function |
| [REFERENCE.md](REFERENCE.md) | the supported Python subset, [multi-cycle designs](REFERENCE.md#multi-cycle-designs), [lists in RAM](REFERENCE.md#lists-in-ram), [fixed point](REFERENCE.md#fixed-point), [NumPy types](REFERENCE.md#using-numpy-types), command-line switches |
| [../examples/README.md](../examples/README.md) | every example and the command to run it |
| [../benchmarks](../benchmarks) | larger designs in plain Python (RISC-V CPU, AES-128, SHA-256, FFT, matrix multiply, ...), each with its own README |

## 3. Streams, pins and protocols

| Page | Contents |
|---|---|
| [REFERENCE.md: Streams](REFERENCE.md#streams) | generators over `Stream[T]`: state across inputs, valid/ready back-pressure (FIR, run-length encoding, Sobel) |
| [REFERENCE.md: Cycle-level designs and pins](REFERENCE.md#cycle-level-designs-and-pins) | generators where each `yield` is a clock cycle and the parameters are pins: blinky, UART, I2C |
| [REFERENCE.md: The handshake](REFERENCE.md#the-handshake) | the ports of every generated module, for use in your own Verilog |
| [BOARDS.md: pins on a board](BOARDS.md#cycle-level-designs-on-a-boards-pins) | how pin names map to a board's pins |

## 4. Verification and timing

| Page | Contents |
|---|---|
| [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | **Start here.** The compiler pipeline and the verification chain, with diagrams and a worked example |
| [TIMING.md](TIMING.md) | delay model, automatic pipelining, resource sharing, modulo scheduling, vendor timing reports |
| [PORTABILITY.md](PORTABILITY.md) | the portable Verilog-2001 rules, and which tools and device families were checked |
| [REFERENCE.md: Testing on every target](REFERENCE.md#testing-your-design-on-every-target) | the pytest plugin: the same tests on Python, IR, RTL simulation and a board |

## 5. Boards

| Page | Contents |
|---|---|
| [BOARDS.md](BOARDS.md) | **Start here.** Supported boards and how far each was tested, build flows, the host link protocol, [running the regression on your board](BOARDS.md#running-the-hardware-regression-on-your-board), [adding a board](BOARDS.md#how-to-add-a-board) |
| [HW_RESULTS.md](HW_RESULTS.md) | results of the hardware regression (designs run on a real board) |

## 6. Editor

| Page | Contents |
|---|---|
| [Siliconize Studio](https://marketplace.visualstudio.com/items?itemName=hussainak.siliconize-studio) | the VS Code extension (`hussainak.siliconize-studio`): compile from the editor, hardware views, model import, load a board |
| [SERVICE_PROTOCOL.md](SERVICE_PROTOCOL.md) | the editor service it talks to (`siliconize serve`, `siliconize doctor`): methods, JSON shapes, errors |
| [VSCODE_EXTENSION.md](VSCODE_EXTENSION.md) | the design document of the extension |

## 7. Reference and project

| Page | Contents |
|---|---|
| [REFERENCE.md](REFERENCE.md) | language and command-line reference |
| [ROADMAP.md](ROADMAP.md) | open items and future work |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | setup, tests, code principles, DCO sign-off |
| [../DISCLAIMER.md](../DISCLAIMER.md) | no warranty, hardware risk, trademarks, third-party tools |
| [../LICENSE](../LICENSE), [../NOTICE](../NOTICE) | Apache License 2.0 |

## Diagrams

The two overview pictures are [images/pipeline.svg](images/pipeline.svg) and
[images/verification_chain.svg](images/verification_chain.svg) (they adapt to light and dark themes). The
PNG files in [images/](images) are the same pictures and the editor screenshots, rendered for the README.
