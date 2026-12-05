# How siliconize works

siliconize is a **compiler**. It reads your Python source and *generates* Verilog for it, much as a
C compiler generates machine code. There is no C step, nothing runs Python on the FPGA, and no
Verilog is written by hand for your design.

![Pipeline: Python source, AST frontend, dataflow IR, range analysis, schedule, Verilog, then lint, RTL simulation, netlist simulation and board](images/pipeline.svg)

```mermaid
flowchart LR
    A["Python function<br/>(plain Python, runs as Python)"] --> B["AST frontend<br/>unroll, inline, SSA"]
    B --> C["Dataflow IR"]
    C --> D["Range analysis<br/>exact widths"]
    D --> E["Optimise<br/>fold, CSE, simplify"]
    E --> F["Schedule<br/>pipeline, share, FSM"]
    F --> G["Verilog-2001<br/>+ testbench + vectors"]
    G --> H["Board wrapper<br/>UART bridge, pins, scripts"]
    H --> I["Vendor / open-source tools<br/>bitstream"]
```

## The stages

| # | Stage | What happens | Where |
|---|---|---|---|
| 1 | **Parse** | Python's own `ast` module reads the source. The function is **not run** for this. | `siliconize/frontend.py` |
| 2 | **Lower** | Every `+`, `*`, comparison, `if`/`else`, loop iteration and call becomes a node in a dataflow graph (SSA: each value is computed exactly once). Fixed-count loops are unrolled, helpers are inlined, branches become multiplexers. | `frontend.py`, `fixed_lower.py`, `np_lower.py` |
| 3 | **Analyse and optimise** | Range analysis computes the exact `[min, max]` of every value, which gives exact bit widths and removes overflow. Constant folding, common-subexpression sharing, algebraic simplification and dead-code removal follow. | `ir.py` |
| 4 | **Schedule** | Pure datapaths are cut into pipeline stages to meet the clock (`--clock`, default from the board). Loops with data-dependent trip counts become FSMs, scheduled to the clock; multipliers and dividers are shared to fit the device; loops are software-pipelined. | `pipeline.py`, `timing.py`, `sequential.py`, `scheduling.py`, `memory.py` |
| 5 | **Emit** | Each node is translated mechanically into a Verilog wire or register, in the portable Verilog-2001 subset ([PORTABILITY.md](PORTABILITY.md)). A testbench and golden vectors (computed by running your Python) are written next to it. | `verilog.py`, `testbench.py` |
| 6 | **Wrap for a board** | With `--board`: a UART bridge with FIFOs, pin constraints, and build scripts for the board's flows. The design is checked with the open-source tools. | `boards/`, `vendors/flows.py` |
| 7 | **Vendor tools** | Yosys + nextpnr, Xilinx ISE, Vivado, Quartus and others produce a bitstream (optional; run only on request). | `vendors/` |

## The verification chain

Python is the specification and the test oracle. Each stage below must reproduce what the Python
function returns, for the same inputs:

![Python equals IR equals RTL equals netlist equals board](images/verification_chain.svg)

```mermaid
flowchart LR
    P["Python function<br/>(golden model)"] ---|"=" tests| IR["IR reference interpreter"]
    IR ---|"= golden vectors"| RTL["RTL simulation<br/>Verilator / Icarus"]
    RTL ---|"= same vectors"| NET["Netlist simulation<br/>Yosys / vendor tool"]
    NET ---|"= over USB, CRC-checked"| BRD["Real FPGA"]
```

| Link in the chain | Check | Switch |
|---|---|---|
| Python = IR | the IR's reference interpreter (`Graph.interpret`) is compared with the function; your own tests can run on it | `--siliconize-target ir` (pytest), `Device(target="ir")` |
| IR = RTL | the generated testbench runs in Verilator or Icarus against the golden vectors; the design is also linted; for combinational and pipelined designs `--prove` proves it for every input | `--sim`, `--lint`, `--prove` |
| RTL = board-level RTL | the whole board design (UART bridge, FIFOs, protocol) is simulated against the Python model, with random gaps and output stalls | `--board` (default) |
| RTL = netlist | the design is synthesized (Yosys for 18 device families, or Xilinx XST) and the **synthesized netlist** is simulated with the family's cell models against the same vectors | `--netlist`, or `--board` (default for the board's family) |
| netlist = FPGA | the bitstream is loaded and the host calls the design on the real chip, comparing with Python. The board identifies the design it holds; every frame carries a CRC-16. | `python -m siliconize.host` |

### Formal proof (`--prove`)

Simulation cannot enumerate a 32-bit input space. For those designs `--prove` closes the IR = RTL link with a proof
(`siliconize/formal.py`, open-source Yosys and its SAT solver).

*What is proved equal to what.* Python = IR stays a simulation check (the golden model is your function). The
proof is IR = generated Verilog, for every input. The IR is written a second time as a plain combinational
module (`reference_verilog`: one signed wire per node, exact widths, `/` and `%` with the floor correction spelled out,
no scheduling, pipelining, constant-multiplier networks or sharing). It is a separate, small emitter, not the
optimising backend. A miter then compares the generated top level (reset low, `out_ready` high) with that reference
applied to the inputs accepted L cycles earlier (L = 1 for a combinational design, the pipeline depth otherwise),
whenever `out_valid` is 1.

*How.* A pipeline is feed-forward. Yosys flattens the miter, the tool checks on the netlist that every path from an
input to the comparison crosses exactly L plain flip-flops, then replaces each flip-flop by a wire. The check and
the replacement together say that the result at cycle t depends only on the inputs of cycle t - L, and
equals the same logic without registers. The solver sees one combinational problem, after Yosys has merged the cells
that the design and the reference share (so one multiplier on both sides costs nothing).

| Design | `--prove` says |
|---|---|
| combinational or pipelined dataflow | `proved`: for every input (any input pattern over time), the result after L cycles equals the reference |
| loops, FSMs, shared units, streams, cycle-level | `unsupported` (simulation, netlist and board checks apply; unbounded termination is not proved) |
| a mismatch | `counterexample`, with the inputs |
| solver over 120 s, or a pipeline structure that is not L plain stages | `not proved` (never a pass) |

*Not covered.* Reset and the back-pressure rule (a result stays until `out_ready`): simulation checks them.
The proof does not extend to the vendor netlist or the board (their checks stay). The solver is slow where the two
sides compute the same product in different ways (a 32 x 32 multiplier split into partial products, 24 / 12-bit
run-time dividers, the Iris MLP): those designs end as `not proved`.

The compile report ends with a `verification:` line: simulation exhaustive or random, and the proof
proved, not proved or not run.

Test vectors are **exhaustive** when the input space has at most 2^16 values, otherwise corner cases
plus random vectors. The netlist step exists because vendor synthesis can be wrong even for valid
Verilog: it caught a real miscompilation in Xilinx XST (see [PORTABILITY.md](PORTABILITY.md)). A flow that was
not run is reported as not run, never as passed. What was run on real hardware is in
[HW_RESULTS.md](HW_RESULTS.md).

## A concrete example

```python
def neuron(x0: SInt[8], x1: SInt[8], x2: SInt[8], x3: SInt[8]) -> UInt[11]:
    acc = 10 + 3 * x0 - 2 * x1 + 5 * x2 + x3
    return acc if acc > 0 else 0
```

Step 2–3 produce (excerpt of `--dump-ir`):

```
n14 = mul(n4, n0)  : SInt[10] in [-384, 381]      # 3 * x0
n15 = add(n12, n14): SInt[10] in [-374, 391]      # 10 + 3 * x0
...
n21 = gt(n20, n10) : UInt[1]                       # acc > 0
n22 = mux(n21, n20, n10) : UInt[11] in [0, 1409]  # ReLU, proven non-negative
```

and step 4 turns each node into one line of Verilog:

```verilog
wire signed [9:0] n14 = 3'sh3 * x0;     // SInt[10] in [-384, 381]
wire signed [9:0] acc = 5'sha + n14;    // SInt[10] in [-374, 391]
...
wire [10:0] result_0_w = n21 ? acc_3 : 2'sh0;
```

The FPGA then *is* this circuit: four multipliers and an adder tree working in parallel, which
produce one result per clock cycle.

Every node also remembers the Python lines it implements, and the Verilog line that implements it
ends with them (`... // neuron.py:2`). One node can stand for several lines: the common-subexpression
elimination shares one adder between two statements, an inlined helper's nodes carry the helper's
line and the line of the call, an unrolled loop's nodes the loop body's line. Consecutive lines print
as a range (`f.py:3-5`). The same information as data, for tools: `siliconize.srcmap.mapped(...)`,
`srcmap.design_map(...)` (the file the command line writes) and `siliconize.compile(fn).source_map()`
return (Verilog line, net or register name, `((file, line), ...)`) for every annotated line.
Only file names appear, never directories.

## What is generated, and what is fixed infrastructure

| Generated from your program (different for every design) | Fixed, hand-written infrastructure (the same for every design) |
|---|---|
| The datapath module `<name>_comb` | The registered top-level handshake (`clk, rst, in_valid, in_ready, out_valid, out_ready`, plus `in_end`/`out_end` for streams) |
| FSMs for hardware loops | The board's USB-serial (UART) bridge with its FIFOs |
| Stream designs: registers, the yield datapath `<name>_yield`, the register update `<name>_next_comb` | The yield serializer (one output per cycle, in program order) |
| Bit widths, constants, lookup tables | Pin constraints and build scripts per board |
| Testbench vectors (from running your Python) | The testbench template |

## Where Python actually runs

Python runs only on your PC, never on the FPGA, in two places:

1. **At compile time.** siliconize imports your module so it can read the type annotations and the
   module-level constants (weights, tables). These are baked into the hardware, except the lists named in
   `RUNTIME_TABLES`, which the board loads over the link (docs/REFERENCE.md, "Tables loaded at run time").
2. **During verification.** Your function is called as an ordinary Python function on many
   inputs. Its answers are the *golden model*. The generated hardware must reproduce them
   exactly in RTL simulation, in the vendor's synthesized netlist, and on the real board.

## Models from PyTorch, TensorFlow/Keras, JAX, ONNX and scikit-learn

Imported models add **one step at the front** (see [ML.md](ML.md) and [MODEL_IMPORT.md](MODEL_IMPORT.md)):

```
trained model ──trace──▶ jaxpr / torch.export graph / Keras layers
              ──quantize (int8 / fixed point)──▶ readable siliconize Python module (weights as constants)
              ──the same compiler as above──▶ Verilog
```

For example, JAX's `jax.nn.relu` traces to `max(x, 0)` inside `pjit`/`custom_jvp` wrappers. The
importer looks inside the wrappers, recognises the pattern, and turns ReLU into the lower bound
of the int8 clamp that requantization already performs. In hardware it costs nothing extra.
Other element-wise activations (sigmoid, tanh, GELU) on int8 values become 256-entry lookup
tables computed from the float function, so they match the quantized reference exactly.

**Design choice:** weights are compile-time constants, or a fixed SDR SDRAM image on boards with SDRAM (see BOARDS.md and ML.md, "Weights in external memory"). That is the
fastest and smallest hardware, but changing weights means recompiling. An option to keep
weights in on-chip RAM, loaded over USB at run time, would let one bitstream serve any weights
of the same network shape.
