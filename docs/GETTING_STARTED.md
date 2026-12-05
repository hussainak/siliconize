# Getting started

This page takes you from an empty directory to verified hardware: first a trained model, then a plain
Python function, then a board, and finally calling the FPGA from Python. It follows the order of the
[README](../README.md) and goes one step deeper. Every command here was run as shown; output is abridged
where noted.

## 1. Install

siliconize needs Python 3.10 or newer. The compiler itself has no dependencies; the extras add the
open-source tools used for checking.

```console
$ python3 -m venv .venv && . .venv/bin/activate
$ pip install "siliconize[tools]"  # compiler + Verilator + Yosys (yowasp) + pyserial
```

The examples on this page are files of the repository. To run them, work in a checkout instead:

```console
$ git clone https://github.com/hussainak/siliconize && cd siliconize
$ python3 -m venv .venv && . .venv/bin/activate
$ pip install -e '.[tools]'
```

| Extra | Adds | Needed for |
|---|---|---|
| `tools` | `verilator`, `yowasp-yosys`, `pyserial` | `--sim`, `--lint`, `--synth`, `--netlist yosys-*`, `--board` checks, the host |
| `place` | `yowasp-yosys`, nextpnr for iCE40, ECP5 and Gowin, `apycula` | `--build` with the open-source flows |
| `boards` | `pyserial`, `openfpgaloader` | the host link and loading a bitstream |
| `all` | `sim`, `synth`, `place`, `boards` (the split form of the above, used by the editor extension) | every open-source feature |
| `numpy` | NumPy 2 | NumPy types in your program ([REFERENCE.md](REFERENCE.md)) |
| `ml` | PyTorch, TensorFlow, JAX, ONNX, scikit-learn, XGBoost, LightGBM | every model front end ([MODEL_IMPORT.md](MODEL_IMPORT.md)); or install only the framework you use, plus `numpy` |
| `bench` | `pycryptodome` | the AES benchmark test |
| `dev` | `pytest`, `pytest-xdist`, `pytest-split`, `pytest-testmon`, the tools, NumPy, `pycryptodome` | the test suite ([CONTRIBUTING.md](../CONTRIBUTING.md)) |

If `iverilog` (Icarus Verilog) is on your `PATH` it is used for simulation; otherwise Verilator is.
Verilator from pip cannot run from a folder whose path contains a space (its driver script splits the path), so
create the virtual environment under a path without spaces (`~/venvs/fpga`, not `~/My Projects/venv`); siliconize
says so when it finds Verilator in such a folder.
Vendor tools (Xilinx ISE, Vivado, Quartus, ...) are optional and are not installed by pip; see [BOARDS.md](BOARDS.md).

The command line is `python -m siliconize` (and `siliconize` once the package is installed).
`python -m siliconize doctor` lists the tools it found and what each feature needs.

## 2. A trained model

`siliconize.ml` quantizes a trained model to `int8` and writes it as a Python module of integer arithmetic.
The README does this for a PyTorch model object; here the input is a model *file*,
[`examples/ml/iris.onnx`](../examples/ml/iris.onnx) (Iris: 4 features, 3 classes). It needs
`pip install numpy onnx onnxruntime`.

```python
import onnxruntime as ort

import siliconize.ml as ml
from siliconize.ml.datasets import iris_split

x_train, y_train, x_test, y_test = iris_split()                 # the bundled Iris data, raw features

# Import and quantize. The file takes raw features (its standardization is part of the graph).
qm = ml.from_onnx("examples/ml/iris.onnx", calib_x=x_train)

# Compare the int8 model with the file's own float outputs on held-out rows.
session = ort.InferenceSession("examples/ml/iris.onnx", providers=["CPUExecutionProvider"])
float_logits = session.run(None, {"features": x_test.astype("float32")})[0]
report = ml.agreement_report({"test": ml.evaluate(qm, x_test, y_test, float_logits)}, "ONNX float vs int8")
print(report)

qm.write("build/iris_onnx_fpga.py", top_name="iris_onnx", report=report, examples=(x_test, y_test))
```

```text
Accuracy (ONNX float vs int8):
    split       n   float    int8   agree
    test       30   0.933   0.933   1.000
```

`calib_x` is a sample of the rows the hardware will receive; it fixes the integer scales. `agree` is the
share of rows where the float model and the `int8` model pick the same class. The generated module is an
ordinary siliconize design, so everything in the rest of this page applies to it:

```console
$ python -m siliconize build/iris_onnx_fpga.py --sim --lint -o build/iris_onnx
siliconize: compiled build/iris_onnx_fpga.py:iris_onnx(x_0: SInt[8], ..., x_3: SInt[8]) -> result_0_0: SInt[16], ..., result_1: UInt[2]  [262 operations]
  build/iris_onnx/iris_onnx.v        design (`iris_onnx` top level, `iris_onnx_comb` datapath)
  build/iris_onnx/tb_iris_onnx.v     self-checking testbench
  build/iris_onnx/iris_onnx_vectors.hex 1512 golden vectors from Python (1512 corner + random)
  timing: latency 1 cycle, estimated Fmax 20.7 MHz (spartan6 model, 48.3 ns)
lint: clean (verilator -Wall)
simulation (verilator): PASS: all 1512 vectors matched the Python model
```

(The long first line is shortened.) Every other format (PyTorch, Keras, TFLite, JAX, scikit-learn, tree
ensembles), the supported layers, quantization and resource use are in [MODEL_IMPORT.md](MODEL_IMPORT.md).

## 3. A Python function

A design is an ordinary, type-annotated Python function ([`examples/add.py`](../examples/add.py)):

```python
from siliconize import UInt

def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b

if __name__ == "__main__":
    print(f"add(200, 100) = {add(200, 100)}")
```

It still runs as Python (`python examples/add.py` prints `add(200, 100) = 300`). The annotations
`UInt[N]` and `SInt[N]` declare the width of ports; everything inside is inferred. Which parts of a
file become hardware is explained in [WHAT_BECOMES_HARDWARE.md](WHAT_BECOMES_HARDWARE.md).

## 4. Compile and simulate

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

`build/add.v` is the portable Verilog; `build/add_vectors.hex` holds the expected results, produced by
calling your Python function; `build/tb_add.v` compares the simulated design with them. With 16 input
bits the check is exhaustive; larger input spaces get corner cases plus random vectors.

Useful switches (all in `--help`): `--dump-ir` prints the optimized dataflow graph with the proven
range of every value; `--synth ice40|ecp5|gowin|spartan6|xilinx7` reports resources with Yosys;
`--netlist yosys-<family>` simulates the *synthesized netlist* against the same vectors; `--portability`
parses the Verilog with every available front end.

## 5. Put it on a board

```console
$ python -m siliconize --list-boards
$ python -m siliconize examples/add.py --board <your-board>
```

With `--board`, siliconize also writes the board top level (a UART bridge to the board's USB-serial
port), the pin constraints and the build scripts for the board's flows, then checks the whole board
design: lint, RTL simulation, a board-level UART simulation and the simulation of the synthesized
netlist for the board's FPGA family. The clock comes from the board, and the compiler pipelines the
design to it. Real runs on the iCEBreaker, for a model and for a blinking LED, are shown in the
[README](../README.md).

Next steps, in order:

1. **Build a bitstream.** `--build` runs the board's flow for the open-source toolchains (iCE40, ECP5,
   Gowin; install the `place` extra). For flows that need a vendor tool (Vivado, Quartus, ISE, ...), run the generated build script
   in the output directory. Scripts for vendor tools that were never run are marked `UNTESTED` in their
   first line ([BOARDS.md](BOARDS.md)).
2. **Load it** with your board's programmer (`iceprog`, `openFPGALoader`, the vendor tool).
3. **Check it on the chip.** The host identifies the design the board holds (a hash baked into the
   bitstream), then calls it with the golden vectors and compares every result with Python:

   ```console
   $ python -m siliconize.host build/add_board.json --port <port>               # all golden vectors
   $ python -m siliconize.host build/add_board.json --port <port> --call 200 100
   ```

   Every frame has a CRC-16; the summary ends with a count of link retries. Without hardware you can try
   the same commands on a simulated board: `--port sim --source examples/add.py`.

Read the [DISCLAIMER](../DISCLAIMER.md) before programming a board.

## 6. Call the FPGA from Python: the Device API

`siliconize.device.open` gives one interface to every target, so the same code runs on the Python
function, the IR, the RTL simulation or a real board:

```python
import siliconize.device

with siliconize.device.open("examples/add.py", target="sim") as dev:   # python | ir | sim | fpga
    assert dev.add(200, 100) == 300                # one call
    assert dev.call_many([(1, 2), (3, 4)]) == [3, 7]   # batched and pipelined on sim and fpga
```

For a board, use `target="fpga"` with `port="<port>"` (or `port="sim"` for the simulated board design); the
design must be loaded first, and the Device API refuses a board whose design hash does not match the
source.

### Run a whole program with the board

The simplest way to use the FPGA from Python: mark the functions that should be hardware and run the program with
`siliconize run`.

```python
import siliconize
from siliconize import UInt

@siliconize.hardware
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b

if __name__ == "__main__":
    a = int(input("a = "))
    b = int(input("b = "))
    print("sum:", add(a, b))      # computed by the FPGA
```

```console
$ python -m siliconize run --board <your-board> program.py              # a real board, found by its USB id
$ python -m siliconize run --board <your-board> --port sim program.py   # the simulated board
```

At the first call of a hardware function, every `@siliconize.hardware` function of the program (from all its modules)
is compiled into one design, verified against the Python functions (IR, RTL simulation, the board-level simulation
and, where the vendor tools are installed, the vendor netlist), built, and loaded into the FPGA's RAM. Progress lines
start with `siliconize:` on standard error. Every later call goes to the board; the rest of the program, including
`input()` and `print()`, runs as usual. Results are cached in `.siliconize/` next to the program, so the next run of
an unchanged program skips the build, and the load too when the board still holds the design. If something is not
possible (no board found, a tool missing, the design does not fit), the reason is printed once and the functions run
as plain Python; a verification mismatch stops the program.

`--bitstream BIN` loads a bitstream built elsewhere instead of building one, for a computer without the board's
build tools (Xilinx ISE for Spartan-6 boards, for example; Lattice and Gowin boards build with open-source tools that
`pip install "siliconize[place]"` installs). The board must then report this program's design, so a file built for
another program is refused.

The board comes from `--board` (or the environment variable `SILICONIZE_BOARD`), the port from `--port`
(`SILICONIZE_PORT`) or the board's USB id; nothing about the board is written in the source. In VS Code, Siliconize
Studio's **Enable for FPGA** adds the types and the decorator to a plain function, and **Run on FPGA** runs this
command for the board selected in the status bar.

What a hardware function can be: it returns a result and takes parameters (or none: then every call computes the same answer, which is still useful for a function that works for many cycles); parameters and result are numbers
(integers, `bool`, floats, fixed point, fixed-size lists of them); no strings, `input()`, `print()`, files, time or
random inside it; loops are bounded or driven by the numbers. Keep the program's input and output in ordinary
functions that call the hardware ones.

#### Many calls: use `call_many`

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

### The `@siliconize.hardware` decorator

Without `siliconize run`, the decorator names the board itself:

```python
import siliconize
from siliconize import UInt

@siliconize.hardware(board="<your-board>")       # port=None, bitstream=None are the defaults
def add(a: UInt[8], b: UInt[8]) -> UInt[9]:
    return a + b

if __name__ == "__main__":
    add(200, 100)                  # 300, computed on the FPGA
    add.call_many([(1, 2), (3, 4)])   # [3, 7]: batched and pipelined on the link
    add.python(200, 100)           # the original function, always plain Python
    add.device                     # the open Device, or None
```

The calls belong under `if __name__ == "__main__":` (or in another file), because siliconize imports the
file to compile the function.

Nothing is opened until the first call. Then siliconize looks for the board: the `port=` you gave (`"sim"`: the
simulated board), else the serial ports whose USB vendor and product id are the board's (needs `pyserial`; a board
without known ids needs `port=`). The board must report the design hash of exactly this function, as with the
Device API. If it cannot (no port found, the board holds another design, a tool is missing, the port cannot be
used), the plain Python function runs instead and one line on stderr says why, once per function. A fault on a
working link is raised, never hidden. `bitstream=` is loaded into the FPGA's RAM before the check; the flash is
never written. A generator over `Stream[T]` is called with the whole stream and returns the list of outputs.

### Your tests on every target

The pytest plugin gives the same tests a `siliconize_device` fixture ([`examples/test_add.py`](../examples/test_add.py)):

```console
$ pytest examples/test_add.py                                  # the Python function itself
$ pytest examples/test_add.py --siliconize-target ir           # the compiler's dataflow graph
$ pytest examples/test_add.py --siliconize-target sim          # the generated Verilog (Verilator)
$ pytest examples/test_add.py --siliconize-target fpga --siliconize-port <port>
```

Test results are real evidence: the same assertions held on Python, the IR and the RTL simulation.

## 7. Where to go next

The [documentation index](index.md) is a learning path in this order:

* [MODEL_IMPORT.md](MODEL_IMPORT.md) and [ML.md](ML.md): trained models to hardware.
* [REFERENCE.md](REFERENCE.md): the supported Python, loops, lists in RAM, streams, pins, fixed point, NumPy, timing switches.
* [HOW_IT_WORKS.md](HOW_IT_WORKS.md): the pipeline and the verification chain.
* [TIMING.md](TIMING.md): `--clock`, pipelining, sharing, vendor timing reports.
* [BOARDS.md](BOARDS.md): boards, build flows, adding your own.
* [examples/README.md](../examples/README.md): every example with its command.
