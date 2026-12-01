# Roadmap

siliconize is early software (version 0.7). This page lists what is known to be missing and what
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
* **Floating point, next.** Float LayerNorm / RMSNorm / Softmax as loops (today they are unrolled, so a float Softmax
  model needs a larger device than the XC6SLX9); a per-row float Dense for full float transformer blocks; the float
  adder restructured so a running sum's recurrence is shorter (a Float32 accumulation stream takes 7 cycles per element).
* **SDRAM on silicon.** The SDR SDRAM weight streaming (ULX3S, MAX1000) is verified in simulation only.
* **Keras `MultiHeadAttention`** and the TFLite and JAX attention patterns.
* **DDR3 and PSRAM controllers**, for boards that have no SDR SDRAM.
* **Other layers:** depthwise, grouped and dilated convolutions, bidirectional recurrent layers, `GroupNorm`.

## Compiler: modulo scheduling limits

Loops are software-pipelined automatically (see [TIMING.md](TIMING.md), section 7): iteration *k+1*
starts II cycles after iteration *k*, where II follows from the loop's recurrences and the shared
resources. Three limits remain:

* **Overlapping whole calls.** A design does not yet accept a new input before the previous result
  is done. Today only `--lanes N` (N copies of the loop) gives overlapping calls.
* **RAM address analysis.** A write and a read of one RAM in consecutive iterations are always
  ordered, because the compiler does not prove that their addresses differ. Read-modify-write loops
  such as a histogram therefore keep a larger II than necessary.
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
  but have not been loaded onto a board by the project. The Vivado, Quartus, Radiant, Diamond,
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

* **Formal equivalence** between the IR and the generated Verilog for designs too large to simulate
  exhaustively (today: exhaustive vectors up to 2^16 input values, otherwise corner cases plus
  random vectors, plus netlist and board checks).
* **Weights loadable at run time** for imported models, so one bitstream could serve any weights of the same
  network shape (today weights are compile-time constants or a fixed SDRAM image).
