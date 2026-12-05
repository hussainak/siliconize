# siliconize

**Turn a trained model or a plain Python function into verified, portable Verilog for any FPGA.**

* **Trained model or Python function in, verified hardware out.** The integer Python that describes your
  design is the specification *and* the test oracle: the generated Verilog is checked against it in RTL
  simulation, on the synthesized netlist, and on a real board.
* **Run your whole program with the FPGA.** Mark functions with `@siliconize.hardware`, run
  `python -m siliconize run --board <board> program.py`: the program runs as usual and those functions are built,
  verified, loaded and called on the board ([how](#run-a-whole-program-with-the-fpga)).
* **Zero dependencies to compile.** The compiler is pure Python (3.10+). Simulation, lint, synthesis and
  place-and-route use open-source tools that `pip` installs.
* **Any FPGA.** The output is plain Verilog-2001: no vendor primitives, no SystemVerilog. `--board` adds the
  USB-serial bridge, pin constraints and build scripts for your board.
* **A VS Code extension.** [Siliconize Studio](https://marketplace.visualstudio.com/items?itemName=hussainak.siliconize-studio)
  compiles from the editor, shows the generated hardware as a schematic, and loads a board once every check has
  passed. Install it from the Marketplace (`hussainak.siliconize-studio`); its source is
  [hussainak/siliconize-studio](https://github.com/hussainak/siliconize-studio).

Contents: [Put a trained model on an FPGA](#put-a-trained-model-on-an-fpga) |
[Or start from plain Python](#or-start-from-plain-python) |
[Run a whole program with the FPGA](#run-a-whole-program-with-the-fpga) |
[See the hardware in VS Code](#see-the-hardware-in-vs-code) | [How it works](#how-it-works) |
[Install](#install) | [Boards](#boards) | [Documentation](#documentation)

## Put a trained model on an FPGA

You bring a trained model and a sample of input rows. siliconize quantizes the model to `int8`, tells you what
that cost in accuracy, and writes the network as a readable Python module of integer arithmetic. That module
compiles to Verilog like any other siliconize design.

```console
$ pip install "siliconize[tools,numpy]" torch
```

CPU-only PyTorch is enough (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

### 1. Import and quantize

`model_to_fpga.py` trains a small classifier (Iris: 4 features, 3 classes) and imports it. Only steps 2 to 4
are siliconize:

```python
import torch
import siliconize.ml as ml
from siliconize.ml.datasets import iris_split, standardization

# 1. Train a model the usual way.
x_train, y_train, x_test, y_test = iris_split()          # bundled data set
mean, std = standardization(x_train)
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
xs, ys = torch.tensor((x_train - mean) / std, dtype=torch.float32), torch.tensor(y_train)
for _ in range(500):
    opt.zero_grad()
    torch.nn.functional.cross_entropy(model(xs), ys).backward()
    opt.step()
model.eval()

# 2. Import and quantize to int8. calib_x is a sample of raw input rows.
qm = ml.from_torch(model, calib_x=x_train, normalize=(mean, std))

# 3. Measure what quantization cost: float model vs int8 model on held-out rows.
with torch.no_grad():
    float_logits = model(torch.tensor((x_test - mean) / std, dtype=torch.float32)).numpy()
report = ml.agreement_report({"test": ml.evaluate(qm, x_test, y_test, float_logits)}, "PyTorch float vs int8")
print(report)

# 4. Write the hardware as a plain Python module (integer arithmetic only).
qm.write("iris_fpga.py", top_name="iris", report=report, examples=(x_test, y_test),
         class_names=["setosa", "versicolor", "virginica"])
```

```console
$ python model_to_fpga.py
Accuracy (PyTorch float vs int8):
    split       n   float    int8   agree
    test       30   0.933   0.933   1.000
```

`agree` is the share of rows where the float model and the `int8` model pick the same class. Have a model
file instead? Replace step 2 with `ml.from_onnx("model.onnx", calib_x=x_train)`; see the
[formats](#supported-model-formats) below.

int8 is the default. To keep floating point instead, pass `weight_format="float16"` (or `"bfloat16"`, `"float32"`)
to `ml.from_torch` and the other importers. Every layer then computes in that format, Dense, Conv, pooling,
LayerNorm, RMSNorm and Softmax included, bit-exact against the generated Python, with layers folded into loops when
the unrolled model would not fit the device. See [float inference](https://github.com/hussainak/siliconize/blob/main/docs/ML.md#float-inference-weight_format).

The generated `iris_fpga.py` needs no ML framework. Its top function is what the FPGA will compute, and it
runs as Python:

```python
def iris(x: Array[SInt[8], 4]) -> tuple[Array[SInt[16], 3], UInt[2]]:
    h0 = _requantize(_dense(x, L0_WEIGHTS, L0_BIASES), L0_MULTIPLIERS, L0_SHIFTS, 0, 127)   # ReLU + clamp to int8
    logits = _dense(h0, L1_WEIGHTS, L1_BIASES)
    return logits, _argmax(logits)
```

### 2. Compile and verify

List the boards with `python -m siliconize --list-boards` and name yours. This run used the iCEBreaker
(output trimmed where marked `...`):

```console
$ python -m siliconize iris_fpga.py --board icebreaker
siliconize: compiled iris_fpga.py:iris(x_0: SInt[8], ..., x_3: SInt[8]) -> result_0_0: SInt[16], ..., result_1: UInt[2]  [262 operations]
  build/iris.v                       design (`iris` top level, `iris_pipe` pipelined datapath)
  build/tb_iris.v                    self-checking testbench
  build/iris_vectors.hex             1512 golden vectors from Python (1512 corner + random)
  timing: pipelined for 12 MHz (ice40): latency 2 cycle(s), 2 stage(s), +96 register bits, estimated Fmax 13.4 MHz
  ...
  build/iris_icebreaker.v            1BitSquared iCEBreaker top level `siliconize_top` (UART bridge, 115200 baud)
  build/build_icestorm.sh            icestorm build (icebreaker.pcf)
  ...
  build/iris_board.json              host layout (design hash f28bd315122b019b)
  note: siliconize has not been run on a real 1BitSquared iCEBreaker yet (pins from ...)
lint: clean (verilator -Wall)
simulation (verilator): PASS: all 1512 vectors matched the Python model
board simulation (verilator, UART at 115200 baud): PASS: all 256 UART transactions matched the Python model (248 pipelined, up to 8 in flight)
netlist simulation (Yosys synth for ice40up + its cell models): PASS: all 1512 vectors matched the Python model
  cells: 2207 SB_LUT4, 821 SB_CARRY, 72 SB_DFFE, 42 SB_DFFESS, 10 SB_DFFESR, 8 SB_MAC16
  simulator: iverilog
```

One command wrote the Verilog, the board wrapper and the build scripts, then checked all of it against the
Python module: lint, RTL simulation, the whole board design through its UART, and the synthesized netlist.
The clock came from the board, and the compiler pipelined the design to meet it.

### 3. Build, load, run

`--build` runs the board's tested flow to a bitstream. For iCE40, ECP5 and Gowin that is the open-source
flow from `pip install "siliconize[place]"`; for other families, run the generated vendor build script.

```console
$ python -m siliconize iris_fpga.py --board icebreaker --build
...
build (icestorm): icestorm: siliconize_top.bin; timing met; Fmax 13.5 MHz (target 12 MHz); ICESTORM_LC 3121/5280, ICESTORM_RAM 2/30, SB_IO 5/39, SB_GB 4/8, ICESTORM_DSP 8/8
```

Load the bitstream with your board's programmer, then let the host run every golden vector on the chip and
compare each result with Python. `--port sim` runs the same thing on the simulated board, so you can try it
without hardware:

```console
$ python -m siliconize.host build/iris_board.json --port sim --source iris_fpga.py    # a real board: --port <port>
board holds `iris` (design hash f28bd315122b019b, protocol 5, 4/7 bytes, FIFO 8, status: ok, 0 CRC error(s) so far): matches the layout
PASS: 1512/1512 results from the FPGA matched Python (297 calls/s, 8 in flight, 0 link retries)
```

From your own program, the Device API gives one interface to every target:

```python
import siliconize.device
from iris_fpga import CLASS_NAMES, quantize_input

with siliconize.device.open("iris_fpga.py", target="sim") as dev:    # python | ir | sim | fpga
    result = dev.iris(*quantize_input([6.1, 2.9, 4.7, 1.4]))         # float features -> four int8 inputs
    print(result, "->", CLASS_NAMES[result[-1]])
```

```text
(-2287, 3169, -1038, 1) -> versicolor
```

`target="sim"` is the generated Verilog in simulation. For a board, use `target="fpga", port="<port>"`; the
call is refused if the board holds a different design than the source.

### Supported model formats

| You have | Call | Guide |
|---|---|---|
| ONNX file (`.onnx`), float or QDQ-quantized | `ml.from_onnx("model.onnx", calib_x)` | [ONNX](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md#onnx) |
| PyTorch `nn.Module`, `torch.export` program (`.pt2`), or weights (`.safetensors`, `.pt`) for a module you build | `ml.from_torch(model, calib_x)` | [PyTorch](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md#pytorch) |
| Keras `Sequential`, `.keras` or `.h5` file | `ml.from_keras(model, calib_x)` | [Keras](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md#keras) |
| TensorFlow Lite file (`.tflite`), float or int8 | `ml.from_tflite("model.tflite", calib_x)` | [TensorFlow Lite](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md#tensorflow-lite) |
| JAX function `fn(params, x)` | `ml.from_jax(fn, params, calib_x)` | [JAX](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md#jax) |
| scikit-learn MLP, linear model or scaler pipeline | `ml.from_sklearn(estimator, calib_x)` | [scikit-learn](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md#scikit-learn-linear-models-mlps-pipelines) |
| Decision tree, random forest, gradient boosting (scikit-learn, XGBoost, LightGBM) | `ml.from_trees(model, calib_x)` | [Trees](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md#decision-trees-and-ensembles-scikit-learn-xgboost-lightgbm) |

Supported layers: dense, convolution (1-D and 2-D; depthwise, grouped and dilated) and transposed convolution, upsampling, max and average
pooling, LSTM and GRU (also bidirectional), lookup-table activations (GELU, sigmoid, tanh, SiLU, HardSwish, LeakyReLU, ELU, ReLU6, exp),
Softmax, LayerNorm, RMSNorm, GroupNorm and InstanceNorm, BatchNorm (folded), residual connections, Add / Mul / MatMul of activations,
Transpose / Reshape / Concat / Split / Slice, token embeddings and attention (PyTorch, ONNX, Keras, TFLite, JAX), plus tree ensembles.
Weights can be `int8` or `int4`. A layer outside this list is refused with an error that names it; nothing is
approximated silently. The tiny transformer example (embedding, attention,
LayerNorm, GELU MLP) runs on a Spartan-6 XC6SLX9 board in 4,900 of its 5,720 LUTs, with every result matching Python. The full guide, with quantization, resource use and troubleshooting, is
[docs/MODEL_IMPORT.md](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md).

A small convolutional network for handwritten digits, as hardware grouped by the Python line each block came
from, with its accuracy next to the verification results:

![A CNN as hardware in the Siliconize Studio hardware view](https://raw.githubusercontent.com/hussainak/siliconize/main/docs/images/studio_model_cnn.png)

## Or start from plain Python

Any type-annotated Python function is a design. This is
[`examples/add.py`](https://github.com/hussainak/siliconize/blob/main/examples/add.py):

```python
from siliconize import UInt

def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b
```

```console
$ python -m siliconize examples/add.py --sim --lint
siliconize: compiled examples/add.py:add(a: UInt[8], b: UInt[8]) -> result: UInt[9]  [1 operations]
  build/add.v                        design (`add` top level, `add_comb` datapath)
  build/tb_add.v                     self-checking testbench
  build/add_vectors.hex              65536 golden vectors from Python (exhaustive: every possible input)
  timing: latency 1 cycle, estimated Fmax 381.0 MHz (spartan6 model, 2.6 ns)
lint: clean (verilator -Wall)
simulation (verilator): PASS: all 65536 vectors matched the Python model
```

The expected values in the testbench come from calling your function, here for every possible input. Bit
widths inside the function come from range analysis, so nothing overflows where Python would not. The
language goes well beyond adders:

| Python | Hardware |
|---|---|
| Integer arithmetic with Python's exact semantics, `if`, `for`, helpers, lists, tables | combinational logic, pipelined to the clock |
| `while` loops and data-dependent loops | multi-cycle state machines with shared multipliers and RAM |
| Generators over `Stream[T]` | streaming designs with valid/ready back-pressure |
| Generators where each `yield` is a clock cycle | cycle-level designs on pins (UART, I2C) |
| `SFixed` / `UFixed`, NumPy integer types | fixed point; NumPy's exact wrap-around |
| `Float16`, `BFloat16`, `Float32`, `Float64`, `Float8E4M3FN`, any `Float[E, M]`, `np.float16/32/64`, arrays of them | IEEE-754 floating point, bit-exact (round to nearest even, subnormals, infinities, NaN) incl. square root, in loops and streams, pipelined to the clock |

### Run a whole program with the FPGA

Mark the functions that should be hardware with `@siliconize.hardware` and run the program with `siliconize run`.
Everything else (input, printing, the loop) stays ordinary Python. This is
[`examples/calculator.py`](https://github.com/hussainak/siliconize/blob/main/examples/calculator.py), shortened:

```python
import siliconize
from siliconize import UInt

@siliconize.hardware
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b

@siliconize.hardware
def gcd(a: UInt[8], b: UInt[8]) -> UInt[8]:
    while b != 0:
        a, b = b, a % b
    return a

def main():
    while (line := input("Two numbers from 0 to 255 (q quits): ")) != "q":
        a, b = map(int, line.split())
        print(f"  {a} + {b} = {add(a, b)}    gcd({a}, {b}) = {gcd(a, b)}")

if __name__ == "__main__":
    main()
```

```console
$ python -m siliconize run --board <your-board> examples/calculator.py
Two numbers from 0 to 255 (q quits): 12 18
siliconize: compiling add, gcd for <your-board>
siliconize: verifying add, gcd: Python = IR = RTL simulation = board simulation = vendor netlist simulation
siliconize: building with <the board's toolchain> (cached by content; the first build takes minutes)
siliconize: loading into the RAM of the FPGA on <port>
siliconize: on the FPGA: add, gcd
  12 + 18 = 30    gcd(12, 18) = 6
Two numbers from 0 to 255 (q quits): 200 100
  200 + 100 = 300    gcd(200, 100) = 100
```

At the first call of a hardware function, every hardware function of the program goes into one design, which is
checked against your Python, built, and loaded into the FPGA's RAM (never its flash). From then on each call goes over
USB to the board and the result comes back. The build is cached, so an unchanged program starts in a second next time.
`--port sim` runs the same flow on a simulated board. The "vendor netlist simulation" step in the log appears only for boards built with ISE; for other boards it is not run and the line is left out. Without a board the functions run as plain Python, with a
one-line notice; if the hardware ever disagreed with Python, the program would stop with the mismatch.

In VS Code, [Siliconize Studio](#see-the-hardware-in-vs-code) does all of this from the editor: **Enable for FPGA**
adds the types and the decorator to a plain function, and **Run on FPGA** runs the program:

![VS Code: the calculator program with its two hardware functions, and the terminal of Run on FPGA showing the build, the load and the answers computed by the board](https://raw.githubusercontent.com/hussainak/siliconize/main/docs/images/run_program_terminal.png)

`@siliconize.hardware(board=..., port=...)` also works in a program started with plain `python`; `add.python(...)`
is always the original function, and `add.call_many([...])` batches calls on the link (next section).

### Many calls: use `call_many`

A call is one round trip over USB, so a Python loop of single calls waits for the board once per call. For many calls,
hand the whole list to `call_many`: the calls go out back to back, many in flight at once, and the results come back
in order. It works for every hardware function of a `siliconize run` program, and gives the same results.

```python
results = [add(a, b) for a, b in pairs]      # one round trip per call: slow
results = add.call_many(pairs)               # the same results, batched and pipelined on the link
squares = square.call_many(range(100))       # a function of one argument takes plain values
```

`scripts/call_rate.py` measures both ways on a board that holds a design. On the simulated board
(`--port sim`) the numbers only show that it works; the real figures come from the board.

A loop design (a `while` loop) takes one call at a time. When the link could feed it more calls than one copy
finishes, the compiler builds several copies (lanes) and chooses their number itself: the calls per second the link
carries against the cycles one call takes at the board's clock, as many copies as the device has room for. Most loop
designs finish far faster than the link can feed them and keep one. `--no-auto-lanes` (or `SILICONIZE_AUTO_LANES=0`)
asks for one copy, and `@siliconize.schedule(lanes=N)` or `--lanes N` for exactly N.

### Hello world on the pins: blinky

[`examples/blinky.py`](https://github.com/hussainak/siliconize/blob/main/examples/blinky.py) blinks an LED at
1 Hz on any board. The pin named `led` is wired to the board's first LED, and `clock_hz()` is the board's
clock:

```python
from siliconize import Out, UInt, clock_hz

BLINK_HZ = 1          # on and off once per second

def blinky(led: Out[UInt[1]]):
    half_period = clock_hz() // (2 * BLINK_HZ)
    n = 0
    while True:
        yield                              # one clock cycle
        n += 1
        if n == half_period:
            n = 0
            led.value = 1 - led.value
```

```console
$ python -m siliconize examples/blinky.py --board icebreaker --build
siliconize: compiled examples/blinky.py:blinky(led: Out[UInt[1], 0]) -> cycle-level design, clock 12 MHz
  build/blinky.v                     design (`blinky` pin top level, `blinky_core_next_comb` register update)
  ...
  build/blinky_icebreaker.v          1BitSquared iCEBreaker top level `siliconize_top` (the design's pins)
    pin led            out 1 bit(s) on 11 (LED_N[0])
  ...
build (icestorm): icestorm: siliconize_top.bin; timing met; Fmax 43.0 MHz (target 12 MHz); ICESTORM_LC 61/5280, SB_IO 5/39, SB_GB 1/8
```

`--build` used the open-source iCE40 flow from the `place` extra. Without `--build`, the same command simulates the design cycle by cycle against the Python generator
(`PASS: all 1000 cycles matched the Python model`).

## See the hardware in VS Code

[Siliconize Studio](https://marketplace.visualstudio.com/items?itemName=hussainak.siliconize-studio)
(`hussainak.siliconize-studio`, source: [hussainak/siliconize-studio](https://github.com/hussainak/siliconize-studio))
is a VS Code extension on top of this package: compile from a CodeLens, read size and speed next to the code, open
the hardware view, import a model file, and load a board once every check has passed. Install it from the VS Code
Extensions view (search "Siliconize Studio") or with `code --install-extension hussainak.siliconize-studio`.

| | |
|---|---|
| ![Schematic of gcd grouped by Python line, critical path in red](https://raw.githubusercontent.com/hussainak/siliconize/main/docs/images/studio_schematic_gcd.png) **Schematic**: cells grouped by the Python line they came from, critical path in red | ![Dataflow view and schedule of an 8-element dot product](https://raw.githubusercontent.com/hussainak/siliconize/main/docs/images/studio_dataflow_dot8.png) **Dataflow / FSM**: the schedule of a loop, cycle by cycle |
| ![Device grid of an iCE40 UP5K with the placed design](https://raw.githubusercontent.com/hussainak/siliconize/main/docs/images/studio_device_gcd.png) **Device**: where the design was placed, utilization and timing | ![One layer of a CNN opened in the schematic view](https://raw.githubusercontent.com/hussainak/siliconize/main/docs/images/studio_model_cnn_layer.png) **Models**: one convolution layer opened, with the model's accuracy |

## How it works

![The compiler pipeline: Python source, AST front end, dataflow IR, range analysis, schedule, Verilog-2001, then lint, RTL simulation, netlist simulation and board](https://raw.githubusercontent.com/hussainak/siliconize/main/docs/images/pipeline.png)

The function is read as an AST, turned into a dataflow graph, and every value gets its exact range, which
fixes its bit width. The scheduler pipelines the graph to the clock or turns loops into state machines, and
the back end writes Verilog-2001 with a testbench.

![The verification chain: Python function = IR = RTL simulation = netlist simulation = real FPGA](https://raw.githubusercontent.com/hussainak/siliconize/main/docs/images/verification_chain.png)

Every stage must return what the Python function returns for the same inputs. For a model there is one more
step in front, the only one that is not exact, and it is measured: the float model against the `int8` module
(the accuracy table above). More in
[docs/HOW_IT_WORKS.md](https://github.com/hussainak/siliconize/blob/main/docs/HOW_IT_WORKS.md).

### Verified on hardware

The project's hardware regression ran on a Mojo V3 board (Spartan-6): 76 of 77 designs (the 77th, `ml_groupnorm`, is refused by the fit check: it does not fit the XC6SLX9), including more than a dozen
model designs (an LSTM, convolutions, lookup-table activations, Softmax, LayerNorm, `int4` weights), were built, loaded and checked against the Python golden vectors over USB
([results](https://github.com/hussainak/siliconize/blob/main/docs/HW_RESULTS.md)). The other boards are
generated and pass the board-level simulation, but have **not** been run on hardware by the project. Results
for your board are welcome:
[how to run the regression](https://github.com/hussainak/siliconize/blob/main/docs/BOARDS.md#running-the-hardware-regression-on-your-board).

## Install

```console
$ pip install "siliconize[tools]"          # compiler + Verilator + Yosys + pyserial
```

`pip install siliconize` alone is enough to generate Verilog. The extras add the tools for checking and
building; `python -m siliconize doctor` lists what is installed and what each feature needs.

| Extra | Adds | For |
|---|---|---|
| `tools` | Verilator, Yosys, pyserial | lint, simulation, synthesis, netlist simulation, the board host |
| `place` | Yosys, nextpnr (iCE40, ECP5, Gowin), Apicula | `--build`: open-source bitstreams |
| `boards` | pyserial, openFPGALoader | talking to a board and loading it |
| `all` | `sim`, `synth`, `place`, `boards` | everything open-source |
| `numpy` | NumPy 2 | NumPy types in designs; needed by `siliconize.ml` |
| `ml` | PyTorch, TensorFlow, JAX, ONNX, scikit-learn, XGBoost, LightGBM | every model front end at once (or install only your framework) |

Vendor tools (Vivado, Quartus, ISE, Radiant, Diamond, Gowin EDA, Libero) are optional and used when found.
To work on siliconize itself, see
[CONTRIBUTING.md](https://github.com/hussainak/siliconize/blob/main/CONTRIBUTING.md).

## Boards

```console
$ python -m siliconize --list-boards
arty_a7_35   Digilent Arty A7-35T - xc7a35ticsg324-1L, 100 MHz, 115200 baud via FTDI FT2232HQ; flows: vivado; not run on real hardware yet
basys3       Digilent Basys 3 - xc7a35tcpg236-1, 100 MHz, 115200 baud via FTDI FT2232HQ; flows: vivado; not run on real hardware yet
icebreaker   1BitSquared iCEBreaker - iCE40UP5K-SG48, 12 MHz, 115200 baud via FTDI FT2232H (channel B); flows: icestorm, radiant (untested); not run on real hardware yet
...
```

Ten boards across iCE40, ECP5, Gowin, Artix-7, MAX 10 and Spartan-6 are built in. A board is a short
description (device, clock, pins, flows), so
[adding yours](https://github.com/hussainak/siliconize/blob/main/docs/BOARDS.md#how-to-add-a-board) is a
small change. Without a board, the design is still plain Verilog-2001 with a valid/ready handshake that you
can instantiate anywhere; synthesized netlists are simulated for 18 device families
([portability](https://github.com/hussainak/siliconize/blob/main/docs/PORTABILITY.md)).

## Documentation

| Step | Read |
|---|---|
| 1. A model on an FPGA | [Model import guide](https://github.com/hussainak/siliconize/blob/main/docs/MODEL_IMPORT.md), [quantization and results](https://github.com/hussainak/siliconize/blob/main/docs/ML.md) |
| 2. Python functions | [Getting started](https://github.com/hussainak/siliconize/blob/main/docs/GETTING_STARTED.md), [what becomes hardware](https://github.com/hussainak/siliconize/blob/main/docs/WHAT_BECOMES_HARDWARE.md), [language reference](https://github.com/hussainak/siliconize/blob/main/docs/REFERENCE.md), [floating point](https://github.com/hussainak/siliconize/blob/main/docs/FLOAT.md) |
| 3. Streams, pins, protocols | [Reference: streams](https://github.com/hussainak/siliconize/blob/main/docs/REFERENCE.md#streams), [cycle-level designs and pins](https://github.com/hussainak/siliconize/blob/main/docs/REFERENCE.md#cycle-level-designs-and-pins) |
| 4. Verification and timing | [How it works](https://github.com/hussainak/siliconize/blob/main/docs/HOW_IT_WORKS.md), [timing](https://github.com/hussainak/siliconize/blob/main/docs/TIMING.md), [portability](https://github.com/hussainak/siliconize/blob/main/docs/PORTABILITY.md) |
| 5. Boards | [Boards and build flows](https://github.com/hussainak/siliconize/blob/main/docs/BOARDS.md), [hardware results](https://github.com/hussainak/siliconize/blob/main/docs/HW_RESULTS.md) |
| 6. Editor | [Siliconize Studio](https://marketplace.visualstudio.com/items?itemName=hussainak.siliconize-studio), [service protocol](https://github.com/hussainak/siliconize/blob/main/docs/SERVICE_PROTOCOL.md) |
| 7. Everything else | [Documentation index](https://github.com/hussainak/siliconize/blob/main/docs/index.md), [examples](https://github.com/hussainak/siliconize/blob/main/examples/README.md), [roadmap](https://github.com/hussainak/siliconize/blob/main/docs/ROADMAP.md) |

## Status and license

Early software; see the [changelog](https://github.com/hussainak/siliconize/blob/main/CHANGELOG.md). Read the
[DISCLAIMER](https://github.com/hussainak/siliconize/blob/main/DISCLAIMER.md) before loading anything onto
hardware: there is no warranty, and a wrong bitstream or pin assignment can damage a board.

Apache License 2.0, see [LICENSE](https://github.com/hussainak/siliconize/blob/main/LICENSE) and
[NOTICE](https://github.com/hussainak/siliconize/blob/main/NOTICE). Contributions are welcome under a
Developer Certificate of Origin sign-off
([CONTRIBUTING.md](https://github.com/hussainak/siliconize/blob/main/CONTRIBUTING.md)).
Copyright 2026 Hussain Khan and contributors.
