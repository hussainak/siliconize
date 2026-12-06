# Language and CLI reference

The full guide to the supported Python subset, the command-line switches and the design styles. New here? Start with
[GETTING_STARTED.md](GETTING_STARTED.md); the pipeline is explained in [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

Contents: [The command line](#the-command-line) | [The guarantee](#the-guarantee-hardware--python) |
[Supported Python](#supported-python) | [Multi-cycle designs](#multi-cycle-designs) | [Streams](#streams) |
[Cycle-level designs and pins](#cycle-level-designs-and-pins) | [Fixed point](#fixed-point) |
[Floating point](#floating-point) |
[The handshake](#the-handshake) | [NumPy types](#using-numpy-types) |
[Models](#models-from-pytorch-keras-jax-and-onnx) | [Testing](#testing-your-design-on-every-target) |
[Waveforms](#waveforms-vcd) | [Running on a board](#running-on-a-board) | [Meeting timing](#meeting-timing) |
[Layout](#layout)

## The command line

```console
$ python -m siliconize --list-boards                  # the known boards and their flows
$ python -m siliconize design.py --sim --lint         # generate, then run the checks you name
$ python -m siliconize design.py --board <your-board> # generate the board design too, and check all of it
```

Real runs with their output are in the [README](../README.md) and [GETTING_STARTED.md](GETTING_STARTED.md).

### Run a whole program with its hardware functions on the board

```console
$ python -m siliconize run --board mojo_v3 program.py [ARGS]     # or SILICONIZE_BOARD=mojo_v3; --port sim: simulated board
```

`program.py` runs as `__main__` (`sys.argv = [program.py, *ARGS]`, its folder on `sys.path`, standard input and output
untouched, so `input()` works) and its exit status is the program's. Its functions marked `@siliconize.hardware` (bare,
`@siliconize.hardware()`, or with `board=` / `port=`) are collected as the program imports them. At the first call of any
of them, every hardware function registered so far is compiled for the board, verified, built and loaded into the
FPGA's RAM (never the flash) as one board design (several: [BOARDS.md](BOARDS.md) "Bundles"; one: the ordinary design),
and every call goes to the board from then on:

```text
siliconize: compiling add, gcd for mojo_v3
siliconize: verifying add, gcd: Python = IR = RTL simulation = board simulation
siliconize: building with ise (cached by content; the first build takes minutes)
siliconize: loading into the RAM of the FPGA on /dev/ttyACM0
siliconize: on the FPGA: add, gcd
```

* **Checks** are those of "Prepare for FPGA": the fit against the device, lint, Python = IR, Python = RTL simulation
  (every function, calls interleaved), the board-level simulation, and the vendor netlist simulation when the
  toolchain (Xilinx ISE) exists. A **mismatch stops the program** with the error (exit status 1): hardware that disagrees
  with Python never answers silently. Anything else that makes the board impossible (a tool is missing, the design does
  not fit, no board is found, a function the compiler refuses, a design on pins)
  prints its reason once on standard error and that function runs as plain Python.
* **Caching.** Everything is kept by content in `.siliconize/build/<key>` next to the program (the key covers the
  generated design, the board and the siliconize version; the vendor builds are cached by the hash of their inputs in
  `.siliconize/flows`). An unchanged program is not verified or built again, and when the board already identifies as
  that design (its hash) it is not loaded again.
* **Board and port**: `board=` / `port=` of the decorator, else `--board` / `--port`, else `SILICONIZE_BOARD` /
  `SILICONIZE_PORT`; the port is otherwise found by the board's USB ids. With no board at all the functions run as plain
  Python (`no board chosen: ...`).
* A function registered after the design was built (a lazy import) triggers a rebuild that includes it, with a notice.
  While the program runs, siliconize compiles its functions from the program's definitions only (imports, functions,
  classes and plain assignments), so compiling never runs the program's own top-level code a second time.
* Unannotated parameters take the default width with the usual warning here: `run` never runs the program to observe its
  calls (annotate the parameters, or use Enable for FPGA).

With `--board`, the command generates the design and the board wrapper (UART
bridge, constraints, build scripts), then checks it with the open-source tools: the lint, the RTL
simulation against the Python vectors, the board-level UART simulation and the simulation of the
Yosys-synthesized netlist for the board's FPGA family (`--quick` leaves out that last, slower step). A
board with no Yosys netlist model says so (`SKIPPED`) instead of dropping the step silently. Building a
bitstream is separate and runs only when asked (`--build`, with the board's flow: Yosys + nextpnr for iCE40,
ECP5 and Gowin; a vendor tool such as Vivado, Quartus or Xilinx ISE where the family needs one; Xilinx ISE,
Intel Quartus and AMD Vivado also have `--netlist ise|quartus|vivado` and `--timing ise|quartus|vivado`). The other action switches (`--sim`, `--lint`, `--netlist`, `--portability`,
`--synth`) run just what you name. Without `--board` only the generation runs, plus the actions you ask for.

Other switches:

* `-o DIR` / `--out DIR`: where the generated files go (default `build/`).
* `--simulator {auto,iverilog,verilator}`: the RTL simulator for `--sim` (`auto` takes what is installed).
* `--toolchain NAME` (with `--board`, repeatable): generate only these of the board's build flows.
* `--bundle` (with `--board`): build every `@siliconize.hardware` function of the file as one board design, as
  `siliconize run` does ([BOARDS.md](BOARDS.md) "Bundles").
* `--leds` (with `--board`): show the low bits of each result on the board's LEDs.
* `--version`: print the siliconize version.

**Advanced overrides.** Everything is inferred from the program and the board: widths from range analysis,
the clock from the board, the multiplier budget from the device's DSP blocks, the FIFO depth from the
frame sizes. The switches under "advanced overrides" in `--help` (`--clock`, `--lanes`,
`--max-multipliers`, `--max-dividers`, `--vectors`, `--seed`, `--example-args`, `--examples`,
`--example-margin`) change an inferred value; none is ever required.

`--prove` adds a formal proof, with the Yosys SAT solver, that the generated Verilog equals the IR for every input
(combinational and pipelined designs; loops and streams report `unsupported`, a solver timeout of 120 s reports
`not proved`, a mismatch prints the inputs). The report ends with a `verification:` line that says whether the
simulation was exhaustive or random and whether the proof ran. What the proof covers is in
[HOW_IT_WORKS.md](HOW_IT_WORKS.md#formal-proof---prove).

The generated datapath for `add(a: UInt[8], b: UInt[8]) -> UInt[9]` is what you would write by hand:

```verilog
wire [8:0] result_w = $signed({1'b0, a}) + $signed({1'b0, b});  // UInt[9] in [0, 510]
```

Which boards were run on real hardware is in [BOARDS.md](BOARDS.md) and [HW_RESULTS.md](HW_RESULTS.md); the
setup for running the test suite is in [CONTRIBUTING.md](../CONTRIBUTING.md).

## The guarantee: hardware == Python

* **Exact bit widths.** Every value carries an integer range; widths are derived from it, so
  intermediate results never overflow where Python would not. `UInt[8] - UInt[8]` is a 9-bit
  signed value; `x if x > 0 else 0` (ReLU) is proven non-negative and drops its sign bit.
* **Python is the golden model.** Expected outputs come from calling your function. When the
  input space is ≤ 2¹⁶ the test is *exhaustive*; otherwise corner cases + random vectors. `--prove` proves the
  generated Verilog equal to the IR for every input (combinational and pipelined designs).
* **No silent truncation.** If the declared return type is narrower than the computed range you
  get a warning (`--strict` makes it an error). Type annotations on local variables never change
  values (just as in Python); wrap explicitly with `UInt[4](x)`, which also works in Python.

## Supported Python

Integer `+ - * & | ^ ~`, comparisons (including chains), `and`/`or`/`not` with exact Python
semantics, `x if c else y`, local variables, `if`/`elif`/`else` with early `return`, `for` loops
over `range`/constant lists/`enumerate`/`zip` (unrolled), module-level constants and weight
tables, calls to helper functions (inlined; a helper that changes a list argument in place, e.g. a
`swap(xs, i, j)` called as a statement, changes the caller's list exactly as in Python, see below),
`abs`/`min`/`max`/`len`/`sum`/`divmod`/`list`/`tuple`,
and multiple return values (one output port each). Unsupported constructs produce an error
pointing at the source line.

* **Shifts** `a << b`, `a >> b` by constants or run-time amounts. A run-time amount must be
  provably non-negative (Python raises `ValueError` otherwise), and a left shift may not grow past
  1024 bits — bound the amount with a guard or `min(...)`.
* **`//` and `%`** with Python's floor semantics for negative values: by any constant (powers of
  two become shifts/masks, others an exact multiply-by-reciprocal, no divider), or by a run-time
  divisor (a combinational array divider plus the sign correction). A divisor that can be zero is
  a compile error unless the code guards it: `a // b if b != 0 else 0`, `if b == 0: return 0`,
  `b != 0 and a // b > 2` all work.
* **`*` by a compile-time constant** (a literal, a module constant, a weight table entry), done by
  the compiler, never by hand-written shifts. The constant is written in canonical signed digits
  and `x * k` becomes shifts and adders (LUTs, exact ranges, no DSP block) when that needs at most
  3 adders and the adder tree is no slower than one DSP multiplier (`timing.const_mul_in_fabric`,
  with the device model's delays); `x * 2**n` is a shift (wiring), and a constant with more
  digits stays a `*`, which the tools put in a DSP block. Both forms are exact for every operand.
  Shift-add products are ordinary adders to the scheduler and pipeliner, so `--clock` sees their
  depth, and they do not count against a `@share(multipliers=)` multiplier budget.
* **`**`** with a constant exponent ≥ 0 (square-and-multiply, exact widths), and `2 ** n`.
* **Indexing with run-time values** `xs[i]` on local lists/tuples and constant tables (nested
  lists too): a mux / `case` ROM. Negative indexes wrap as in Python; an index that may be out of
  range is a compile error unless it is guarded or clamped (`T[i] if i < len(T) else 0`,
  `T[min(i, 4)]`, `T[i % 8]`).
* **List updates** `xs[i] = v`, `xs[i] += v`, `m[i][j] = v`, `.append`, `+=`, `*=`, `[0] * n`,
  and **slices** with constant bounds (`xs[1:3]`, `xs[::-1]`). Lists are modelled as values, so a
  list may only be modified when no other name refers to the same list object (another variable,
  an enclosing list, a loop over it, the caller's argument or a module-level constant); otherwise
  Python's aliasing would be visible and the compiler asks for a copy (`list(xs)`).

The *path conditions* behind the guards are understood in `if`/`else` bodies (and after an early
`return`), the arms of `x if c else y` and the later operands of `and`/`or`: comparisons of the
operand with constants, `not`, chains (`0 <= i < 8`) and combinations with `and`/`or`.

* **Hardware loops** (multi-cycle, see below): `while` loops, `for i in range(n)` with
  data-dependent bounds, and `for ... in range(...)` loops that use `break`, `continue` or
  `return`, at the top level of the compiled function, or at the top level of a helper that the
  compiled function (or another such helper) calls as a whole statement: `f(...)`, `y = f(...)` or
  `return f(...)`. Such a helper may only `return` as its last statement. Several loops in sequence,
  `if`/`else`, helper calls and constant-bound (unrolled) inner loops inside them all work. A helper
  with a hardware loop anywhere else (inside `if`, another loop, or a larger expression) is an error.
* **Helpers that modify a list argument** (element store, `.append`, `+=`): Python passes the list
  by reference, so the caller sees the change; siliconize writes the modified list back to every caller
  variable that refers to the same list object (including an alias, or an element of another list).
  It must be a whole statement (`f(xs)`, `y = f(xs)`, `return f(xs)`), because in a larger
  expression the other operands would have to see the modified list. Refused with an error: a call
  inside a larger expression, a list that is modified while a `for` loop iterates over it (or held
  twice by that loop's caller), one list passed twice, a module-level constant or tuple, and a list
  that is one of several lists chosen by an `if`/`else`.
* **Arrays**: `x: Array[SInt[8], 4]` as a parameter, and `-> Array[UInt[12], 2]` (also inside
  `tuple[...]`) as a result. In Python they are plain lists; in hardware every element is its
  own port, `x_0` .. `x_3` (`result_0`, ...; `result_<i>_<j>` inside a tuple), element 0 first.
  Separate ports keep each element's signedness, are plain Verilog-2001 (which has no array
  ports), and pack into board frames like any other argument (element 0 in the lower bits).

* **NumPy** integer scalars and fixed-shape arrays (`np.int8`, `NDArray[np.int8, (4, 4)]`) with
  NumPy's exact semantics; see [Using NumPy types](#using-numpy-types).

See [examples/neuron.py](../examples/neuron.py) for a quantized 4-input, 2-neuron ReLU layer
([examples/neuron_array.py](../examples/neuron_array.py) is the same layer with array ports).

## Multi-cycle designs

A function with a hardware loop compiles to a finite-state machine instead of a pure datapath
([examples/gcd.py](../examples/gcd.py)):

```python
def gcd(a: UInt[8], b: UInt[8]) -> UInt[8]:
    if a == 0:
        a = b
    if b == 0:
        b = a
    while a != b:
        if a > b:
            a -= b
        else:
            b -= a
    return a
```

* **One loop iteration per clock cycle.** The loop condition and body become one block of
  combinational logic; variables the loop assigns become registers. Code before and after
  loops is combinational logic that loads and reads those registers.
* **Handshake.** The same top-level contract as every design: `in_ready` is low while busy,
  `out_valid` rises with each result and stays up (result held) until `out_ready` takes it.
  Latency is data-dependent: 1 cycle to accept the input, then one per iteration plus one to leave each loop (`gcd(12, 8)` takes 4 cycles,
  `gcd(255, 1)` 256). `--dump-ir` and the CLI summary show the registers and latency.
* **Register widths are proven, never guessed.** Python integers never overflow, so each
  loop-carried register needs a width that holds its value in *every* iteration. The compiler
  iterates its range analysis to a fixed point. It assumes the loop condition inside the body
  (`while x:` gives `x >= 1`), refines `a - b` under `a > b`, and widens and narrows bounds
  such as `while i < n: i += 1`. For bounded loops (`for ... in range(...)`) it uses the trip
  count: `count += 1` in `for _ in range(16)` is 5 bits. If no bound can be proven, compilation
  stops and asks for an explicit width, `x = UInt[16](3 * x + 1)`, which wraps identically in
  Python, or a bounded loop, `for _ in range(N): ... break`.
* **Termination.** Python loops can run forever; the hardware then does too, for the same
  inputs. The compiler proves a latency bound (trip counts, or the size of the loop's state
  space: a deterministic loop that repeats a state never finishes), and the testbench
  watchdog fails if a result takes longer than that bound.

### Scheduling: faster clocks, more throughput, fewer multipliers

By default every loop iteration is one clock cycle and every operation gets its own hardware.
Three opt-in scheduling modes trade cycles for clock speed, area for throughput, or throughput for
area. They never change what is computed (the Python stays the golden model) and keep the same
top-level handshake, with results in input order:

```python
from siliconize import SInt, UInt, Array, schedule, share

@share(multipliers=4)            # at most 4 multipliers (a no-op in Python)
def mlp(x: Array[SInt[8], 4]) -> Array[SInt[20], 3]: ...

@schedule(clock=100, lanes=4)    # 100 MHz target, 4 FSM copies working on consecutive inputs
def gcd(a: UInt[8], b: UInt[8]) -> UInt[8]: ...
```

```console
$ python -m siliconize tests/sched_programs.py --top mlp --max-multipliers 4      # with --board: the device's DSP blocks
  latency 14..14 cycles (mean 14.0 over 1512 vectors), proven bound 14
  throughput: one result per 14.00 cycles with back-to-back inputs (initiation interval, ...)
  schedule: shared 4 mul
    accept/entry block: 14 cycle(s); est. path 33.2 ns -> 10.7/... ns per phase
  4 shared multiplier unit(s) for 56 operation(s) (was 56 multipliers)
```

* **`clock=` / `--clock MHZ`: multi-cycle loop bodies.** The delay model in `siliconize/timing.py`
  estimates every operation. A loop body (or the code before a loop) that does not fit one period
  is split into *phases*, one cycle each; values that cross a phase boundary are held in phase
  registers. The iteration part (condition and next values) is scheduled first, so an iteration
  takes `D + 1` cycles and code that only runs when the loop is left gets extra phases at the
  end. An operation that alone is longer than the period becomes a **multi-cycle unit**: a
  run-time `//`/`%` an iterative restoring divider (k quotient bits per cycle, the floor
  correction optionally in a cycle of its own), a wide multiply a chunked multiplier (one
  operand cut into chunks, multiply and accumulate overlapped). The unit takes its operands in
  its first cycle (the model counts the select levels of the operand multiplexer there; if that cycle with the
  multiplier would exceed the period, a multiplier gets one more cycle that only registers the operands) and is
  reserved for its L cycles; k, L and the chunk size come from the delay
  model. The budget per cycle keeps the same 10% margin as the datapath pipeliner, and inputs
  arrive late by the board wrapper's FIFO read. For a purely combinational design `--clock` is
  left to the datapath pipeliner.
* **Pipelined loops (automatic).** A loop body that takes several cycles also overlaps iterations: the next one
  starts II cycles later, with II set by the loop's recurrences (accumulators, counters, the exit test, RAM
  read/write order) and the unit budget, whenever that shortens the loop (`dot` at 100 MHz: 2 -> 1 cycle per
  element). The summary shows `pipelined: L cycles each, S in flight`; rules in docs/TIMING.md section 7.
* **No silent timing failures.** Whenever `--clock` is given and the compiler's own estimate for
  a phase (scheduler) or stage (pipeliner) still exceeds the period, for example a single DSP
  multiply at 200 MHz, it prints `warning: timing: ...`, and `--strict` makes that an error.
* **`multipliers=` / `dividers=` / `--max-multipliers` / `--max-dividers` (and, with `--board`, the board's device):
  resource sharing.** List scheduling over the dataflow graph puts at most M multiplications
  (divisions) in each phase and binds them to M shared units whose operands are multiplexed by
  the FSM state. A combinational design with more multiplications than the budget becomes a
  multi-cycle FSM (`in_ready` low while busy). Units are shared across loops and states too.
  With `--board` the budget is the device's DSP blocks (16 DSP48A1 on the XC6SLX9) unless you give one.
  With `--board` the build also estimates the LUTs of the whole board design (wrapper included; `siliconize/fit.py`,
  calibrated on 42 ISE map runs for Spartan-6 and 75 Vivado syntheses for the Arty A7's Artix-7) and refuses a design the device cannot hold instead of letting the vendor tool fail. For a MAX 10
  board (MAX1000) the judge is Quartus' own synthesis (the Fitter where the synthesis is up to 20% over the device), or, where Quartus is
  not installed, a Yosys count calibrated against it over every hw_regress design (docs/ML.md, "The fit judge").
  Multiplications by constants count only when they stay a DSP `*` (see the language list: the
  shift-add ones are adders); `x ** k` and division by a constant (an internal
  multiply-by-reciprocal) are not shared.
* **`lanes=` / `--lanes N`: throughput.** N copies of the FSM (`<name>_core`) behind a
  round-robin dispatcher and an in-order collector: input *i* goes to lane *i mod N* and results
  are collected in the same order, so they always leave in input order. A lane takes a new input
  once its result has been collected. Up to N times the throughput, one more cycle of latency.
  **With `--board` and no `lanes`, the compiler chooses N** (`--no-auto-lanes`, or `SILICONIZE_AUTO_LANES=0` for
  `siliconize run`, means one lane; an explicit `lanes=` always wins). The rule: the link carries
  `baud / 10 / frame bytes` calls per second (the frame is the payload, a tag byte and a 2-byte CRC), one lane
  finishes `clock / cycles per call`, and N is the first count whose copies keep up with the link. The cycles per call
  are the mean of the cycle model over 16 random inputs (the proven bound is no estimate: `gcd`'s is 65 538 cycles,
  its mean 22). The DSP blocks of the device are divided among the copies, and Yosys must find that the whole board
  design still fits (otherwise N goes down; without Yosys the design keeps one lane). On the UART boards one lane
  already outpaces the link unless a call takes thousands of cycles, so most designs get 1.

The schedule has a cycle-accurate model (`graph.run(*args)` → `(result, cycles)`,
`graph.stream(inputs)` → accept and result cycle of every input with back-to-back inputs) that
checks every register against its proven range; the tests compare it with Verilator cycle by
cycle. The CLI prints latency, the initiation interval (cycles per result with back-to-back
inputs), cycles per iteration, the estimated critical path per phase and the shared units.
`--dump-ir` shows the full schedule.

Measured on the reference board (Spartan-6 XC6SLX9) (yosys `synth_xilinx -family xc6s`, see `tests/test_schedule.py`): the
4→8→3 int8 MLP in `tests/sched_programs.py` needs 52 DSP48A1 combinationally (the XC6SLX9 has 16);
with `--board <spartan6-board>` (the device's 16) 16 (4 cycles per result), with `multipliers=4` 4 (14 cycles), with
`multipliers=1` 1 (55 cycles). Lanes give N times the throughput for fixed-latency designs
(`isqrt`, the shared MLP); for `gcd`, whose latency varies from 2 to 256 cycles, lanes wait for each
other's results: on random inputs 4 lanes give 2.4 times and 8 lanes 3.7 times the results per cycle.

Xilinx ISE 14.7 place and route of the whole reference-board design (minimum period from `trce`):

| design | default | scheduled |
|---|---|---|
| `horner` (24×8 multiply in the loop body) | 11.5 ns | `--clock 100`: 8.6 ns, 2 cycles per iteration |
| `isqrt` | 10.3 ns | `--clock 150`: 7.3 ns, 3 cycles per iteration |
| int8 MLP (measured when int8 constant weights were still DSP multipliers; the compiler now makes them adders, and tests/sched_programs.py `mlp` uses 16-bit weights, not re-measured) | 35.5 ns (misses 50 MHz), 15 DSP + 1920 LUTs | the board's device (16 DSP): 19.2 ns, 1301 LUTs; `--max-multipliers 4`: 17.0 ns, 4 DSP, 1387 LUTs |
| `gcd` | 7.3 ns, 279 LUTs | `--lanes 4`: 8.3 ns, 500 LUTs |
| `ratios --max-dividers 1 --clock 50MHz` (register harness) | one-cycle shared divider: slack −3.55 ns (42.5 MHz) | multi-cycle divider, 3 cycles per division: slack +8.30 ns (85.5 MHz) |

A multiplication directly on the input ports (e.g. `chain`'s `a * b` before its loop) is timed
from the board wrapper's input FIFO and is not split by `--clock`.

### Lists in RAM

A list that a scheduled hardware loop carries (`xs = [0] * 64`, `xs, ys = stage(xs, ys)`) is, by default, one
register per element behind multiplexers. When it is big enough, siliconize keeps it in a RAM instead, written as the
portable pattern every tool infers a block RAM (or distributed RAM) from, with no vendor primitive
([siliconize/memory.py](../siliconize/memory.py)). The rule is general, nothing is set per design:

* **What becomes a RAM.** A one-dimensional list that the loop body writes, with at least 512 bits
  (`timing.RAM_MIN_BITS`: elements times the word width the range analysis proved; below that the registers cost
  less than the load cycles and the serialised accesses; 256 bits, `timing.RAM_MIN_BITS_STORED`, when the loop updates
  the list by at most two indexed stores, `xs[i] = v`), that nothing outside the loop reads, whose reads are
  constant indices (`xs[3]`) or run-time indices over the whole list (`xs[i]`), and whose stores are understood.
  Only `@share` / `@schedule` designs are changed (a RAM read takes a cycle, so the loop has to be scheduled); a
  design with no such list generates exactly the Verilog it did before.
* **How it works.** One read port and one write port, one access each per cycle: the scheduler places a read's
  consumers a cycle after its address and serialises accesses on the ports (`describe()` lists every RAM with its
  reads and writes per pass). `xs[i] = v` (also under `if`, also several in a row) becomes one write per store and
  updates the RAM in place after all reads of the iteration (a condition that compares with a constant, `if ph == 2:`, is
  a condition even for the element whose number is 2: the loop of a float LayerNorm or Softmax keeps one write per
  store instead of rewriting all of its elements every iteration); a list that is rewritten as a whole every iteration
  (`xs = ys`) is double-buffered: two halves, read and written alternately. Before the loop an extra state loads the
  RAM from the entry values, one element per cycle, so the first result takes `depth` cycles longer.
* **Reads after a store.** A read that follows a store to the same list in the same iteration (`xs[i] = v; w = xs[j]`)
  takes the stored value when the addresses are equal and the RAM's word otherwise: a comparison and a multiplexer per
  store (the last store whose condition holds wins, as in Python), so the statement order of the program does not decide
  whether the list is a RAM. It works for any addresses, equal, different or data-dependent.
* **What stays registers.** Small lists, lists read elsewhere, stores whose index is not a whole-list run-time
  index, reads of values derived from several elements of the list that are not such a read, and a later loop's read at a
  run-time index of the exit values of a loop that stores in its last iteration (not forwarded there). Hardware equals Python in every case; the rule only decides the cheaper implementation.

Measured on the reference board (Spartan-6 XC6SLX9) (yosys `synth_xilinx -family xc6s`): the 64-point FFT stage loop `fft64_loop`
(`benchmarks/fft`, 16 shared multipliers) went from 6490 LUTs / 7465 FFs / 16 DSP48A1 (does not fit the 5720-LUT
XC6SLX9) to 5310 LUTs / 6572 FFs / 4 DSP48A1 / 2 RAMB8, at 528 instead of 49 cycles per FFT (one value per cycle
through each RAM). That count was of the bare design: the board wrapper for its 400-byte frames adds about 1000 LUTs, and the exit of the
stage loop kept every list element read in the last iteration alive in registers (`for s in range(6): ...; if s == 5:
break` exited with a multiplexer between the new values and the carried lists). A counted loop that always breaks in its
last iteration now exits with the break's values: 192 instead of 346 phase register values (1690 instead of 3354 bits),
2894 LUTs / 4908 FFs for the bare design and 4128 / 6674 with the wrapper in yosys, ISE map of the reference-board build 4987 of 5720 LUTs, 1410 of 1430
slices, timing met at 50 MHz.

### Tables loaded at run time

A module-level list can be data that the board loads, instead of a constant of the bitstream (M16.6; the weights of
`runtime_weights=True` models, docs/ML.md, are such tables). Name the list in a module-level `RUNTIME_TABLES` dict with the
type of its words:

```python
from siliconize import SInt

COEFF = [3, -1, 4, 1, -5, 9, 2, 6]               # the Python value: what the program does, and the RAM's power-up words
RUNTIME_TABLES = {"COEFF": SInt[8]}              # every word is a signed 8-bit value, whatever it is loaded with

def dot(n: SInt[8]) -> SInt[32]:
    acc = 0
    i = 0
    for t in range(8):
        acc = SInt[32](acc + COEFF[i] * n)       # a RAM read: not a constant, so no value of COEFF is assumed
        i = max(min(i + 1, 7), 0)
    return acc
```

* The list (also passed to a helper as an argument) is read by index inside a scheduled hardware loop (a clock or a board is
  needed; a read has a cycle of latency). Elsewhere, or when it is written, iterated or sliced, it is an ordinary list. A read
  is a RAM read (`memrd`) of a RAM that the design never writes: the range analysis uses the *type* of the words, so the design is right for every
  loadable content (a sum over them is as wide as the type allows).
* The design module gains a write port `tw_valid`, `tw_mem`, `tw_addr`, `tw_data` (a table is selected by number, in the
  order `siliconize.memory.tables` lists), and the board wrapper turns a link frame with the layout's `tables.ld_bit` set into one
  write (docs/BOARDS.md, "Weights loaded at run time"): `siliconize.host.Board.load_tables({"COEFF": [...]})`. A design without
  tables has none of this (no port, no frame bit; the Verilog is unchanged). One core only: `lanes` > 1 and stream designs are refused.
* The Python function is the golden model of the words it holds. Another content is another function: run the program with the
  other list (`COEFF[:] = ...` in a test), or generate the module again (`runtime_weights=True` models), and compare with the board after loading.

## Streams

Stateful stream processing (filters, running statistics, encoders, image pipelines) is written as
an ordinary Python **generator** over a `Stream[T]` parameter:

```python
from siliconize import SFixed, Stream

COEFFS = [0.0625, 0.25, 0.375, 0.25, 0.0625]

def fir(samples: Stream[SFixed[1, 15]]) -> Stream[SFixed[2, 15]]:
    taps = [0] * len(COEFFS)
    for x in samples:                    # one element per handshake
        taps = [x] + taps[:-1]
        acc = 0
        for c, t in zip(COEFFS, taps):
            acc = acc + SFixed[1, 15](c) * t
        yield SFixed[2, 15](acc)         # one output element
```

In Python it runs on any iterable (`list(fir([0.5, 0.25]))`), and that is the golden model. In
hardware every `for x in samples` iteration consumes one input element through `in_valid` /
`in_ready`, every `yield` produces one output element through `out_valid` / `out_ready`, and the
variables carried from one element to the next (`taps`) become registers:

* **Shape.** One parameter `Stream[T]`, result `Stream[U]`, with T and U an integer or fixed-point
  type or a `tuple[...]` of them. The body is initialisation (constants), exactly one
  `for x in <stream>:` loop, and optional code after the loop. Inside the loop: `if`/`else`,
  `continue`, unrolled constant loops, helpers, lists, everything a combinational function may use.
* **Yields** may be conditional (a filter yields nothing for some elements) or several per element
  (`for i in range(7): if i < count: yield v`, a run-length decoder): the compiler lists the yield
  sites of one iteration in program order with their path conditions, and a serializer sends the
  ones that fire, one per cycle.
* **End of stream.** The input carries an end marker (`in_end = 1` on a transfer without data),
  exactly like the end of the Python iterable: the code after the loop runs (it may yield, e.g.
  the last run of a run-length encoder), the output sends its own end marker (`out_end`), and the
  registers return to their initial values for the next stream. Empty streams work; a stream that
  never ends is fine too.
* **Register widths are proven**, with the loop analysis of hardware loops plus widening to the
  constants the code compares against (`count == 255`, `col == W - 1`). A stream has no length
  bound, so a value that can grow forever (a running sum) needs an explicit wrap,
  `acc = SInt[32](acc + x)`, which wraps identically in Python; otherwise compilation stops and
  says so. Fixed-point registers take the format of the values stored in them (`taps = [0] * 5`
  above becomes five Q1.15 registers).
* **Throughput** is one element per clock cycle while an element yields at most one value and the
  consumer is ready. The yield values are a separate combinational datapath that `--clock`
  pipelines like any other design. The register update (the loop-carried dependency) cannot overlap
  itself: when its estimated delay exceeds the clock period (a float running sum, a moving average),
  the stream takes `k` cycles per element instead (an initiation interval `k`, derived from the
  timing model and the clock: the pipeliner cuts the update, computed together with the yields, into
  stages for the clock) and `in_ready` goes low while an element is inside; there is no option. An
  update that fits one cycle is unchanged (II = 1).
* **Not supported** (compile errors): `yield` before the loop, `break`/`return` inside it, other
  parameters next to the stream, hardware loops (data-dependent `while`) inside the stream loop.

Examples: [examples/fir.py](../examples/fir.py) (fixed-point FIR),
[examples/rle.py](../examples/rle.py) (run-length encoder, variable output count),
[examples/sobel.py](../examples/sobel.py) (Sobel edge magnitude on a 16-pixel-wide image streamed row
by row, with two shift-register line buffers), and more in
[tests/stream_programs.py](../tests/stream_programs.py) (running maximum, moving average, a filter,
a run-length decoder, end-of-stream statistics, an exponential moving average).

Protocol logic is stream logic too: [examples/uart.py](../examples/uart.py) (8N1 transmitter, bytes to
line samples with an oversampling constant; receiver with start-bit detection, mid-bit sampling and
a framing-error flag) and [examples/i2c.py](../examples/i2c.py) (write transaction as (SCL, SDA)
samples; a decoder with START/STOP detection). The streams are samples, one per tick; pacing them
to a baud rate and driving real pins is what the cycle-level designs below do. Tests:
[tests/test_protocols.py](../tests/test_protocols.py) (Python = IR = RTL = XST netlist, plus loopbacks).

**Test streams of your own.** Random samples almost never contain a UART frame or an I2C transaction, so a
decoder checked on them decodes next to nothing. A program can provide meaningful streams: a module-level
`STREAM_EXAMPLES = {"uart_rx": [stream, ...]}` (top function name to a list of streams; a stream is a
list of elements, an int or a tuple of ints). The compiler, the RTL and board simulations and the real
board check (`siliconize.host`) run these in addition to the generated streams, and the Python generator
gives the golden outputs as always. [examples/uart.py](../examples/uart.py) builds its frames with
`uart_tx` in Python (valid frames, a framing error, a glitch, idle, noise): the board check of `uart_rx` now decodes 76 values (was 20 from random samples) and `i2c_decode` 62 (was 4).

```console
$ python -m siliconize examples/rle.py --board <your-board>
siliconize: compiled examples/rle.py:rle(Stream[data: UInt[8]]) -> Stream[(result_0: UInt[8], result_1: UInt[8])]  [stream, ...]
  stream loop at line 18: registers value_q: UInt[8], count_q: UInt[8]
    up to 1 output(s) per element, 1 at the end of a stream (+ the end marker)
simulation (verilator): PASS: all 697 output transfers (1009 input transfers) matched the Python generator
board simulation (verilator, UART at 500000 baud): PASS: all ... output frames of ~200 streamed input frames matched the Python generator
```

Xilinx ISE 14.7 place and route of the whole reference-board design at 50 MHz (minimum period from
`trce`): `fir` 13.6 ns (391 LUTs), `rle` 7.8 ns (362), `sobel` 10.2 ns (664),
`rle_decode` 6.8 ns (331).

The Device API runs a whole stream with `dev.stream(elements)` (or `dev.rle(...)`) on every
target, and `python -m siliconize.host build/rle_board.json --port <port>` checks the golden
streams on the board (`--stream 7 7 1` runs one). On the board link every element is one frame
with the end flag after its fields; output frames carry a running tag and their own end flag.
Since outputs do not pair with inputs, the host sends at most `fifo_depth` frames and then a PING
(its answer is a barrier: the chunk is consumed and every output before it sent), and the
wrapper drives the design's `out_ready` from the output FIFO's free space, so a design that
produces more than it consumes simply waits for the UART.

## Cycle-level designs and pins

A generator whose parameters are **pins** and whose every `yield` is **one clock cycle** is a cycle-level
design ([siliconize/cycle.py](../siliconize/cycle.py)). It is for protocols and anything else that is about *when*:

```python
from siliconize import In, Out, OpenDrain, UInt, clock_hz

BAUD = 500_000                                  # the program's only input

def send_byte(tx, byte):                        # a helper generator: `yield from` inlines it
    bit_clks = (clock_hz() + BAUD // 2) // BAUD # cycles per bit, from the board's clock (50 MHz by default)
    frame = 512 + 2 * byte                      # stop bit, 8 data bits, start bit
    for i in range(10):
        tx.value = (frame >> i) & 1             # drive the pin (visible from the next cycle)
        for t in range(bit_clks):
            yield                               # one clock cycle

def uart_tx(send: In[UInt[1]], data: In[UInt[8]], tx: Out[UInt[1], 1], busy: Out[UInt[1]]):
    while True:
        yield
        if send.value == 1:
            busy.value = 1
            yield from send_byte(tx, data.value)
            busy.value = 0
```

* **Pins.** `In[T]` / `In[T, init]`: an input, read as `p.value`; every input goes through a two-flip-flop
  synchroniser (so it is the pin's level of two cycles ago, `init` before that), written in the Python model too.
  `Out[T]` / `Out[T, init]`: a registered output; `p.value = v` is visible from the *next* cycle, so outputs never
  depend combinationally on inputs. `OpenDrain` (one bit): `p.value = 0` pulls the line low, `p.value = 1` lets go;
  reading gives the *line* (low if anybody pulls it low). In hardware the line is tri-stated only in the board top
  level (`drive 0 or 'z`) with a pull-up constraint; the compiled design has plain `p_i` / `p_low` ports.
* **Golden model.** The function itself: `siliconize.cycle.run_cycles(fn, rows)` (or `CycleSim`, one `step` per cycle, to
  close a loop with a model of whatever is on the pins) runs it cycle-accurately. Everything below is checked against
  it, every cycle.
* **Compiled** as a state machine: one program counter, one activation flag per basic block; variables become
  registers (every variable starts at 0; leading constant assignments are compile-time constants), widths from the
  range analysis, loops with a `yield` need constant `range` bounds, and every loop iteration must wait at least one
  cycle (a loop that can spin without a `yield` is an error). It reuses the stream back end (siliconize/stream.py).
* **Pins to the board by name**, nothing per design: `uart_rx` / `uart_tx` are the board's USB-UART pins, `led` /
  `led<i>` its LEDs, `io<i>` header pin i, any other name takes the next free header pins in parameter order.
  `--board <your-board>` prints the map and writes the constraints (open-drain pins get a pull-up); see
  [BOARDS.md](BOARDS.md).

* **Concurrent processes** ([siliconize/procs.py](../siliconize/procs.py)). A function with pin parameters that does not
  `yield` but returns a list of generator calls is a design of several processes, all clocked every cycle, connected
  by `Channel(T, depth)` FIFOs whose ports (`data`, `push`, `full` / `head`, `valid`, `pop`) are given to the
  processes as pins; `yield from put(data, push, full, v)` / `v = yield from get(head, valid, pop)` wait and transfer:
  ```python
  def concurrent_echo(uart_rx: In[UInt[1], 1], uart_tx: Out[UInt[1], 1]):
      ch = Channel(UInt[8], 4)
      return [uart_receiver(uart_rx, ch.data, ch.push, ch.full), uart_sender(ch.head, ch.valid, ch.pop, uart_tx)]
  ```
  Everything between processes is registered, so Python (`run_cycles` on that function: one `next()` per process
  per cycle) and hardware agree cycle by cycle whatever the order. Each process is compiled as above; the top level
  instantiates them and the FIFOs. Example: [examples/concurrent.py](../examples/concurrent.py).

`--sim` drives pin designs with protocol traffic, not random pin values ([siliconize/stimulus.py](../siliconize/stimulus.py), no
flags): an input pin named `uart_rx` (or `rx`) gets valid UART frames at the program's `BAUD`, and open-drain pins
`scl` + `sda` get two I2C targets (0x50, 0x68: [siliconize/hdl/i2c_target_model.v](../siliconize/hdl/i2c_target_model.v)) whose
answers are recorded and replayed. The Python model stays the golden reference; the CLI prints what was driven and
what the model answered. Other inputs stay random.

Examples: [examples/uart_pins.py](../examples/uart_pins.py) (UART transmitter, receiver, echo),
[examples/i2c_pins.py](../examples/i2c_pins.py) (write master that reads the ACK, a target to test it against),
[examples/i2c_probe.py](../examples/i2c_probe.py) (UART in, I2C on the header, answer back). Tests:
[tests/test_cycle.py](../tests/test_cycle.py): Python model = IR = Verilator RTL (lint clean) = XST netlist; UART
transmitter into receiver and the I2C master against the target in Python and in RTL; the board top level in simulation.

## Fixed point

`SFixed[I, F]` / `UFixed[I, F]` (alias `Fixed = SFixed`) are binary fixed-point formats with `I`
integer bits (*including* the sign bit) and `F` fractional bits, like `ap_fixed<I+F, I>`:
`SFixed[4, 4]` covers [-8, 7.9375] in steps of 1/16. They work as annotations and as real Python
values (`siliconize.fixed.FixedPoint`, an exact binary fraction), so the program still runs as plain
Python and stays the golden model. On a port a fixed value is just its raw integer `value * 2**F`.

```python
from siliconize import SFixed, UFixed, saturate

W = SFixed[2, 6]
WEIGHTS = [0.75, -0.3, 1.2]            # plain floats, quantized below

def dot(x0: SFixed[4, 4], x1: SFixed[4, 4], x2: SFixed[4, 4]) -> UFixed[4, 4]:
    acc = 0.5
    for w, x in zip(WEIGHTS, [x0, x1, x2]):
        acc += W(w) * x                # exact: 4 + 6 = 10 fractional bits
    return saturate(acc if acc > 0 else 0, UFixed[4, 4])
```

* **Arithmetic is exact, as in the hardware.** `+`/`-` keep `max(F)` fractional bits, `*` keeps the
  sum, and the integer bits come from range analysis, so nothing rounds or overflows by accident.
  `-x`, `abs`, `min`, `max`, comparisons, `x if c else y` and `and`/`or` are exact; `x >> k` and
  `x << k` scale exactly by `2**∓k`. Ints mix in as `F = 0`. A float mixed with a fixed value is used
  *exactly* (every float is a binary fraction) and may need at most 32 fractional bits: `x * 0.25` is
  fine, `x * 0.1` raises (in Python and in the compiler) and asks you to quantize it with `W(0.1)`.
  Comparisons with any float are exact. Plain float arithmetic is not synthesizable.
* **Conversions are the only lossy step and always explicit:** `T(x, rounding=..., overflow=...)`
  rounds to `T`'s `F` bits, then wraps or saturates. The default rounding is **round to nearest,
  ties to even**: identical to Python's `round()` (so `SFixed[4, 6](v).raw == round(v * 64)`),
  unbiased when quantized values are accumulated, and only a few LUTs where you ask for it. Other
  modes: `"half_up"`, `"floor"` (drop bits, free), `"trunc"` (towards zero). The default overflow
  is `"wrap"`, like `UInt[N](x)`. Shorthands: `saturate(x, T)` and `wrap(x, T)`. Float constants are
  converted at compile time with the same rules. `T.from_raw(n)` and `x.raw` convert to and from the
  raw integer, and `int(x)` truncates towards zero, like `int()` of a float.
* **Ports.** Annotations on locals never convert. A value returned through a `SFixed`/`UFixed`
  port gets the default conversion `T(x)`, and you get a warning if that loses fractional bits or
  can wrap. Test vectors cover the full raw input range: inputs are passed to Python as
  `T.from_raw(raw)`, and outputs are compared as `T(result).raw`. `python -m siliconize.host ... --call`
  takes and prints decimals for fixed ports.

See [examples/fixed_neuron.py](../examples/fixed_neuron.py) for a fixed-point ReLU layer.

## Floating point

```python
from siliconize import Float32

def axpy(a: Float32, x: Float32, y: Float32) -> Float32:
    return a * x + y
```

**Types.** `Float[E, M]` has `E` exponent bits and `M` stored mantissa bits (IEEE-754 binary layout: sign, exponent
with bias `2**(E-1) - 1`, subnormals, infinities, NaN), `1 + E + M` bits in all. Aliases: `Float16 = Float[5, 10]`,
`BFloat16 = Float[8, 7]`, `Float32 = Float[8, 23]`, `Float64 = Float[11, 52]`, `Float8E5M2 = Float[5, 2]`. `Float8E4M3FN`
is the OCP 8-bit format of machine learning (4 exponent bits, 3 mantissa bits, bias 7) **without infinities**: the only NaN
is the pattern `S.1111.111`, the largest finite value is 448, and a result beyond the range is NaN (not saturated), as in
`ml_dtypes.float8_e4m3fn`; it is a different format from `Float[4, 3]`, which has infinities. See [FLOAT.md](FLOAT.md#float8e4m3fn).
`np.float16`, `np.float32` and `np.float64` annotations name the same formats; there the function receives NumPy
scalars (NumPy rounds every operation too, and the result is checked to equal the hardware bit for bit). Arrays of
floats are described under "Arrays of floats" below.

**Semantics (identical in Python, in the IR and in the hardware).**

* Every operation rounds to the declared format, to nearest, ties to even. Any NaN result is the canonical quiet NaN
  (sign 0, exponent all ones, mantissa MSB 1, the rest 0), so results compare bit for bit. NaN inputs are always the
  canonical NaN too (host and test vectors never send other NaN payloads).
* Comparisons are IEEE: a NaN compares false (except `!=`), `+0 == -0`. `bool(x)` is `x != 0`.
* Operators: `+ - * /`, unary `-`, `abs()`, comparisons, `min()` and `max()` (Python's: they keep the first of equal
  values, so `max(nan, 1.0)` is the NaN), `Float32(x)`-style conversions between formats, from integers and from
  float literals. `sum()` starts from the integer 0 like Python. `//`, `%`, shifts and powers other than `** 0.5` are errors.
* Square root, correctly rounded for every format: `x ** 0.5` (for `Float[E, M]` values; a negative `x` gives NaN, `-0`
  gives `-0`, `+inf` gives `+inf`) and `math.sqrt(x)` (for `Float` and `np.float*` values). `math.sqrt` returns a Python
  float in the Python function, so its result behaves like a float literal (see the branch rule below: combine it with a
  `Float` of the same format or convert it, `Float32(math.sqrt(x))`), it is refused for formats that Python's double
  precision would round twice (use `x ** 0.5`), and, as in Python, `math.sqrt` of a negative number raises `ValueError` in the
  Python function: guard it (`math.sqrt(x) if x >= 0.0 else ...`). The hardware returns NaN there. Cost: [FLOAT.md](FLOAT.md#square-root).
  `np.sqrt(x)` works on `np.float16/32/64` scalars and on `NDArray` of them (elementwise, the dtype is kept): NumPy's
  square root is correctly rounded too, and a negative input is NaN (NumPy warns, the hardware returns the canonical
  NaN, which is what the golden model compares). `np.sqrt` of integers (NumPy computes it in float64) is refused:
  convert first, `np.sqrt(x.astype(np.float32))`.
* Exponential: `from siliconize import exp`, `exp(x)` of a `Float[E, M]` value, in its own format, within 0.52 ulp of the exact
  `e**x` (not always the correctly rounded value; algorithm, accuracy and cost in [FLOAT.md](FLOAT.md#exponential)). It is
  siliconize's own function, not `math.exp` (a double-precision Python float) or `np.exp` (NumPy's algorithm differs): the
  Python function and the hardware run the same integer algorithm, so they agree bit for bit. `exp(+inf) = +inf`, `exp(-inf) = 0`,
  an overflow is `+inf` and an underflow 0, NaN gives the canonical NaN.
* `SInt[N](x)` / `UInt[N](x)` convert to an integer: truncate towards zero, NaN becomes 0, out of range and
  infinities saturate at the type's range (unlike the wrapping cast of an integer). `int(x)` is the same with
  `SInt[32]`, like the `int` annotation (not available for `np.float*`, whose Python `int()` raises on NaN).
* Integers and float literals mixed with a float adopt its format (rounded to nearest even, like NumPy's NEP 50
  weak scalars): `x * 2`, `x + 0.1`, `x * n` with `n: SInt[12]`. Hardware integers are converted by a conversion unit
  (constants at compile time).
* Two float formats promote to the one that holds every value of the other: the larger exponent and the larger mantissa
  field (`Float16 + Float32` is `Float32`; `Float8E4M3FN + Float16` is `Float16`, `Float8E4M3FN` with `Float8E5M2` has no common format). If neither dominates (`Float16` with `BFloat16`) it is a compile error that asks
  for an explicit conversion, e.g. `Float32(x)`. NumPy floats and `Float[E, M]` values do not mix, and neither do
  NumPy integers and floats (convert with `Float32(n)` / `np.float32(n)`).
* A returned value must have the format of the result port (literals and integers are converted); returning a float
  through an integer port is an error.
* A value that is a float on one branch and a literal on the other (`x if x > 0 else 0.0`) has a type that depends on the
  branch in Python. The literal must be exactly representable in the format, and the result may only be combined with
  a value of the same format that has no such ambiguity, or be converted first (`Float32(x if x > 0 else 0.0)`);
  otherwise the compiler refuses instead of letting Python and the hardware round differently.
* Floats work in `while` loops, `Stream[Float32]` designs and cycle-level designs too; see "Floats in loops, streams
  and cycle-level designs" below.

**Arrays of floats.** `Array[Float32, n]` (any `Float[E, M]`) works like an integer `Array`: one float port per element
(`a_0`, `a_1`, ...), inputs, results (also inside a tuple) and local lists (`[Float32(0)] * 8`, literals,
comprehensions), constant and run-time indices (a multiplexer over the bit patterns), `for` loops that unroll, and
`max`, `min` and `sum` over the elements. `NDArray[np.float32, shape]` (also `np.float16` and `np.float64`, any shape)
is a NumPy array: the function receives a real `np.ndarray`, and the golden model is NumPy's own arithmetic
(every element operation is correctly rounded, so NumPy and the hardware agree bit for bit). Supported on them:
elementwise `+ - * /` and unary `-`, `abs`, comparisons (an `np.bool_` array), broadcasting, Python numbers and
`np.float*` scalars as operands (a Python number adopts the array's format, as in NumPy 2), in-place `a += b`,
indexing, slicing, `.reshape`, `.T`, `.copy()`, item and slice assignment, `.astype(np.float32)` (also from an
integer array), `np.zeros(shape, dtype=np.float32)`, `np.array(list, dtype=np.float32)`, module-level float arrays as
constants (weights), `for x in a`, and the `sum`, `min`, `max` and `abs` builtins. NumPy floats and `Float[E, M]`
do not mix, and an integer array does not mix with a float array (use `.astype`).

* **Summation order.** Python's `sum(xs)` and a loop `acc += x` add left to right and round after every addition; so do
  the hardware and the golden model (`sum(a[i] * b[i] for i in range(n))` is a dot product, each product and each
  addition rounded once). NumPy's own `np.sum`, `.sum()`, `np.dot`, `np.matmul` and `@` on float arrays are **refused
  with a clear error**: NumPy adds a float array *pairwise* (in blocks of 8 elements, which differs from a loop from
  8 elements on: measured on random float32 data 9,500 of 20,000 sums of 8 differ) and its dot products use BLAS
  kernels (on random data 19% of the 3-element and 41% of the 8-element float32 dot products differ from a loop), so no fixed hardware order
  reproduces what NumPy computes; the compiler does not guess. `np.maximum`, `np.minimum`, `np.clip`, `np.where` and
  the other NumPy functions are refused too (NumPy propagates NaN there, unlike Python's `max`).
* **Lists in RAM and loops.** Lists of floats work in `for` and `while` loops of any trip count, with run-time indices
  and run-time stores, at any size (tested up to 256 elements, one list written in a `while` loop and read in a
  `for` loop with data-dependent bounds): a float is a `1 + E + M` bit word, so the rules of
  [Lists in RAM](#lists-in-ram) apply unchanged. A big enough list (512 bits, 16 `Float32`) that a scheduled loop
  writes becomes a RAM; a float list in a `--board` build is scheduled for the board clock and becomes one, in the
  plain `--sim` flow a loop is an unscheduled FSM and the list stays registers.
* **Ports.** The layout JSON has one `"float": [E, M]` entry per element; `--call` takes the elements one after another
  (`--call 1 2 3 4 0.5 0.25 2 -1`), and `dev.dot4(1.0, 2.0, ..., -1.0)` returns float values (a tuple for several
  elements). See [tests/float_array_programs.py](../tests/float_array_programs.py).

**What the hardware is.** Each operation is integer logic generated from the bit-exact algorithms in
`siliconize.softfloat`, compiled by the same front end (so the pipeliner, the timing model and the whole verification
chain apply unchanged); a float value is an opaque `1 + E + M` bit pattern and the range analysis does not reason across
float operations. The IR (`--dump-ir`) shows the float-level operations (`fop.add<Float32>`) and the number of
integer operations they lower to; the compile report lists the float operations. A 32-bit multiplier or divider is a
sizeable circuit: see [FLOAT.md](FLOAT.md) for the cost of each operation.

**Floats in loops, streams and cycle-level designs.**

* *`while` loops and data-dependent loops (FSM designs).* A float variable the loop assigns is a register holding the
  bit pattern, and it keeps the format it started with; start it from a typed value (`acc = Float32(0.0)`, not
  `acc = 0.0`: a bare Python float has no format) and keep the format inside the loop (`Float32(...)` converts). Float
  conditions work (`while x < limit:`, `while n < 20 and abs(x - y) > 0.001:`), and so do float values mixed with
  integer counters and results. The float operations are lowered to integer logic inside the loop body, and the
  scheduler cuts the body into phases that fit the clock (the board's clock by default): one iteration of a Newton
  step `(x + a / x) * 0.5` in Float32 is 36 cycles at 50 MHz. Float operations of the same kind and format that do not fit
  one clock cycle (every add, multiply, conversion, root of Float32, say) run on **one shared unit** each: the
  soft-float circuit pipelined for the clock, its operands multiplexed by the FSM state, a new operation every cycle
  (a subtraction runs on the adder, `a > b` on the `<` unit; [FLOAT.md, "Floats in loops: shared units"](FLOAT.md#floats-in-loops-shared-units)
  has the rule and the savings). A division stays lowered: its mantissa quotient is the scheduler's shared iterative
  `div` unit (`dividers=`), and its integer multiplier the shared `mul` unit (`multipliers=`, or the device's DSP blocks)
  where float multiplications are not on a unit. An operation that fits one phase (a comparison, a negation) or occurs
  once in the loop is plain logic, as an integer adder is, and its result is held in
  phase registers between phases. The proven latency bound of such a loop is the size of its state space (2^32 per
  Float32 register), so it is astronomically large and only the testbench watchdog uses it; the real latency is
  data dependent (`latency 36..736 cycles` in the report). A float loop that does not terminate in Python does not
  terminate in hardware either (`while x >= 1.0:` with `x = inf`): bound it with a counter, as the examples do.
  The loops of `siliconize.ml` float inference (Dense, MatMul, LayerNorm, Softmax, GELU, residual Add) are such loops: every
  tensor a loop stores into is a block RAM written one element per store (see "Lists in RAM" above), the float units and their
  operand multiplexers are shared by all of them, and there is one FSM. The float16 transformer block of
  [ML.md](ML.md#float-inference-weight_format) is 7,656 LUTs, 6,557 flip-flops and 13 DSP48A1 on the Spartan-6 (Yosys, the design without the
  board wrapper) where the same loops with every element of a softmax or a LayerNorm output rewritten per iteration were 27,099.
* *`Stream[Float32]` designs.* The element types and the yields are floats, the golden stream is the Python generator on
  float values, and the test streams use valid float patterns (corner values and random ones). Float operations on the
  yielded values are in the yield datapath, which `--clock` pipelines like any combinational design (a Float32
  scale-and-offset is 13 pipeline stages at 50 MHz), with back-pressure, one element per cycle. A float *loop-carried*
  register (`acc = acc + x`, an exponential moving average) is a recurrence: its update (about 35 ns for a Float16
  addition, 160 ns for the moving average) does not fit the 20 ns period of a 50 MHz board and cannot overlap itself, so
  the stream takes `k` cycles per element, `k` being the number of pipeline stages the timing model needs for the clock
  (a Float32 running sum is 3 cycles per element at 50 MHz, an exponential moving average in Float32 is 11), with
  back-pressure through the valid / ready handshake. The yields and the update share the same operations. No timing
  warning, nothing to set. Work that does not depend on a register (`x * scale + offset`) is the yield datapath of a
  stream without such a register and runs at one element per cycle; inside a recurrent stream it is part of the
  same `k` cycles.
* *Cycle-level designs.* A cycle-level design is one clock cycle per `yield`, and the pins are integers (`In[UInt[8]]`);
  floats can be used inside it as arithmetic on values (`acc = acc + Float32(sample.value)`, `UInt[16](acc)`), correct in
  simulation against the Python model. A float operation takes far longer than a 50 MHz cycle, so the compile report
  says the register update does not fit the clock period (the note that every cycle-level design gets); in practice
  only a low `clocked(...)` rate, or moving float bit patterns through pins, makes sense here: use a `while` loop or a
  stream design for float computation.

**Ports and testing.** A float port carries the bit pattern (`"float": [E, M]` in the layout JSON). The host and the
Device API take and give floats: `python -m siliconize.host LAYOUT --call 1.5 inf nan` prints decimal values, and
`dev.axpy(2.0, 1.5, 0.25)` returns a float value (`float(r)`, `str(r)`). The golden vectors have every corner (+-0,
subnormals, the minimum normal, the maximum finite value, +-inf, NaN, +-1, values around 1 and around rounding ties)
combined, then random bit patterns and random ordinary values; a format of at most 16 bits in total over all ports is
tested exhaustively. Comparison is on the bit pattern.

## The handshake

Every generated design has the same top level, valid/ready in both directions (AXI-Stream style):

```verilog
module add (input clk, input rst,                 // synchronous, active-high reset
            input in_valid, output in_ready,      // an input is taken on a clock edge where both are 1
            input [7:0] a, input [7:0] b,
            output out_valid, input out_ready,    // a result is taken on a clock edge where both are 1
            output [8:0] result);                 // held stable while out_valid waits for out_ready
```

Results come out in input order, exactly one per input. When the consumer holds `out_ready` low
the result stays on the outputs, nothing is lost or duplicated, and the design stalls and drops
`in_ready` once it cannot take more: single-cycle and pipelined designs freeze all stages with one
enable, FSMs wait in their idle state, lanes keep finished results until the in-order collector
takes them. `out_valid` never depends combinationally on `out_ready`; `in_ready` may. A consumer
that never pushes back ties `out_ready` to 1 and gets exactly the old timing (`out_valid` high for
one cycle per result); synthesis then removes the hold logic. Every generated testbench, the
Verilator co-simulation and the cycle-accurate models of the multi-cycle designs exercise random
output stalls and input gaps, and check that a waiting result never changes. Stream designs add
an end flag in each direction (see Streams).

## Using NumPy types

You can annotate with the NumPy types you already use instead of siliconize's. The function stays
ordinary NumPy code, and **the golden model is your function run with real NumPy** (scalars
are passed as `np.int8(v)`, arrays as `np.ndarray`s of the annotated dtype and shape). The
hardware computes exactly what NumPy computes, including its wrap-around.

```python
import numpy as np
from siliconize import NDArray

W = np.array([[12, -7, 3, 0], [-128, 127, 5, -9], [1, 2, 4, 8]], dtype=np.int8)
B = np.array([100, -2000, 7], dtype=np.int32)

def matvec(x: NDArray[np.int8, 4]) -> NDArray[np.int32, 3]:
    return W.astype(np.int32) @ x.astype(np.int32) + B

def requantize(x: NDArray[np.int16, 4]) -> NDArray[np.int8, 4]:
    y = (x.astype(np.int32) * np.int32(77)) >> 6
    return np.clip(y, -128, 127).astype(np.int8)
```

* **Annotations.** Scalars: `np.int8` … `np.int64`, `np.uint8` … `np.uint64`, `np.bool_` (one
  port of that width). Arrays: `NDArray[np.int8, 4]` or `NDArray[np.int8, (4, 4)]` (from
  `siliconize`), one port per element like `Array`, `x_0`, `x_1`, … in C (row-major) order. The same spellings work as return annotations, also
  inside `tuple[...]`. `int`/`bool`/`UInt[N]` parameters keep **Python** semantics (they never wrap).
* **NumPy's arithmetic, exactly.** Every operation on NumPy values produces NumPy's result dtype
  and wraps in it: `np.int8(127) + np.int8(1) == -128`, `np.int8(-128) // -1 == -128`. The result
  dtype is obtained from the installed NumPy (≥ 2.0, NEP 50 promotion): `int8 + uint8` is `int16`,
  `uint32 * int32` is `int64`, and Python ints are *weak* (`np.uint8(x) + 200` stays `uint8`). NumPy
  raises `OverflowError` when such a Python int does not fit the dtype, so the compiler requires a
  proof that it fits (a constant, or a guarded/narrow value). Integer `//` and `%` by zero give 0,
  shifts by amounts outside `[0, bits)` give 0 (or the sign for `>>`), and comparisons are exact
  (mixed signedness and Python ints included) and give `np.bool_`, whose `+` is *or* and `*` is
  *and* — all as in NumPy. Wrapping keeps the hardware at the dtype's width.
* **Arrays** (fixed shapes): element-wise `+ - * // % & | ^ << >> ~ -`, comparisons and
  broadcasting; `np.dot`/`@`/`np.matmul` for 1-D and 2-D (accumulating in NumPy's result dtype:
  `np.dot` of two int8 arrays wraps in int8, so widen with `.astype(np.int32)` first);
  `.sum()`/`np.sum` (int64 for small signed types, as in NumPy; `axis=`, `dtype=`),
  `.max()`/`.min()`/`np.max`/`np.min`, `.any()`/`.all()` (with `axis=`);
  `np.maximum`/`np.minimum`/`np.clip`/`np.where`, `abs`; indexing and slicing with constant
  bounds (`m[1, -1]`, `m[:, 0]`, `x[::-2]`) and one run-time integer index proven in range;
  `.reshape`, `.T`, `.copy()`, `.astype(...)`, `np.zeros(shape, dtype=...)`,
  `np.array(list, dtype=...)`, item and slice assignment, in-place `a += b` (NumPy's `same_kind`
  rule), `for row in m`, unpacking, `len`, and the `sum` builtin (Python's semantics: `sum(x)` adds in
  the array's dtype, `x.sum()` in int64).
  Module-level NumPy arrays and scalars are constants, like lists.
* **In hardware (`while`) loops** a NumPy integer scalar or array that the loop changes is a register of the dtype's
  width (one per array element) and wraps in the dtype every trip, as NumPy does. It must keep its dtype and shape: a
  variable that is an `np.int8` before the loop and an `np.int16` or a Python number inside it is a compile error that
  says so (convert back, `np.int8(...)`). See [tests/numpy_loop_programs.py](../tests/numpy_loop_programs.py).
* **Rejected with a compile error** (pointing at the line) whenever NumPy's result would be a float
  (`/`, int64 with uint64, float operands; NumPy float arrays are supported, see Floating point), NumPy raises (`np.bool_ - np.bool_`, a negative
  constant power, an out-of-range Python int or index), or the meaning is unclear: a value that is
  a NumPy type on one branch and another type on the other (`x if c else 0`) and then used where
  that matters (write `np.int8(0)`); a Python bool combined with `np.bool_` or used as an index
  (NumPy treats it as a mask); `np.zeros(4)`/`np.array([1, 2])` without `dtype=` (NumPy would pick
  float64/int64); modifying an array that is also reachable through another name or a view
  (slices, `.reshape`, `.T` share memory in NumPy — use `.copy()`); a NumPy float value in a hardware
  (`while`) loop; and any NumPy function or method not listed above.

NumPy is optional (`pip install 'siliconize[numpy]'`): siliconize itself never imports it. See
[examples/numpy_dot.py](../examples/numpy_dot.py) and [examples/numpy_saturate.py](../examples/numpy_saturate.py).

### Prototyping without annotations (UNPROVEN)

For a quick first look at a function with plain `int` parameters, let siliconize guess the port
widths from example calls:

```python
import siliconize

def scale(a: int, b: int):
    return a * 3 - b

design = siliconize.compile(scale, example_args=[(0, 0), (100, -20), (255, 50)], margin=1)
design.write("build/")   # scale.v, tb_scale.v, scale_vectors.hex
```

```console
$ python -m siliconize proto.py --example-args "[(0, 0), (100, -20), (255, 50)]"
warning: UNPROVEN: port widths were inferred from example inputs (prototyping mode): a: UInt[8] ...
```

Each `int` (or unannotated) parameter gets the smallest width that holds all example values plus
`margin` extra bits, and an `int`/missing return annotation gets the exact width of the result.
The hardware is still exact for every input that fits those ports, but **nothing proves that your
real inputs fit them**: you get an `UnprovenWidthWarning`, `--strict` refuses the design, and every
generated file starts with an `// UNPROVEN PORT WIDTHS` comment. Annotate the parameters for real
use.

**How a parameter's width is decided** (an `int` or unannotated parameter; each parameter separately):

1. an annotation (`UInt[8]`, `SInt[9]`, `np.int8`, `Array[...]`, ...) always wins and is proven;
2. otherwise range asserts at the top of the function body: `assert 0 <= a < 1000` gives `a: UInt[10]`,
   `assert -50 <= b <= 50` gives `b: SInt[7]`, and the notes say "a: UInt[10] from assert at line N
   (proven)" (no UNPROVEN warning). Forms: `lo <= x < hi`, `lo <= x <= hi`, `x >= lo`, `x < hi`,
   `x == c`, comparisons joined with `and`, several asserts on one parameter (intersection), bounds
   that are literals, module-level integer constants or expressions of them (`2**10 - 1`). Both sides
   must be bounded to give a width; a one-sided assert gives none (a note says so) and the parameter
   falls through to rule 3, though the range still narrows the internal values. The asserts must be
   the first statements of the body (after a docstring); any other assert is a compile error. With an
   annotation as well, the port keeps the annotated width; an assert wider than the annotation is a
   compile error at its line, a narrower one narrows the range analysis. Python still runs the
   asserts, so the golden model raises on inputs outside them and the generated hardware is only
   specified for inputs that satisfy them; test vectors are drawn inside the asserted ranges;
3. otherwise the calls of the function that your own program makes: `python -m siliconize prog.py`
   runs `prog.py` as `__main__` (output discarded) and records the arguments of every call of the
   top function, wherever they come from (the `if __name__ == "__main__":` block, other functions).
   `--examples FILE` (repeatable) additionally runs that file the same way, e.g. a script that imports
   the function and calls it; no file is run unless you name it. The width covers every observed
   argument plus `--example-margin`; the result is UNPROVEN exactly as with `--example-args`
   (the notes say "inferred from N observed calls");
4. otherwise (no call seen) the default: 32-bit signed, like `int`, with a warning naming each
   parameter and how to annotate it.

A program that fails part-way still gives the calls seen before the failure. The Python API
`siliconize.compile(fn)` never re-runs your program (it may be running already): it uses `example_args`
or the default. Array/list arguments are not inferred; annotate them (clear error otherwise).

**The editor writes these rules into the source.** Studio's *Enable for FPGA* (service method `infer_signature`,
`siliconize.annotate`) applies the same order (asserts, observed calls, then a range or type the user types) and
writes the annotations instead of keeping them as compiler inferences: ints get the smallest `UInt[n]` / `SInt[n]`,
floats seen in the calls get `Float32` (or the format the user picks: `Float16`, `BFloat16`, `Float64`), lists of one
fixed length `Array[T, n]` (different lengths are refused), and the return type is what range analysis gives for those
types. The program is run only for its calls, in a child process with no standard input, output discarded and a 10
second limit. See docs/SERVICE_PROTOCOL.md.

## Models from PyTorch, Keras, JAX and ONNX

`siliconize.ml` turns a **trained** model into an ordinary siliconize Python module with integer-only
(int8 weights and activations, int32 accumulators, requantization by multiply and shift)
arithmetic and the weights as constants. The generated function takes `x: Array[SInt[8], N]`,
returns the logits and the class, runs as plain Python (it is the golden model) and compiles like
any other design:

```python
import siliconize.ml as ml

qm = ml.from_torch(model, calib_x, normalize=(mean, std))
# or from_keras(model | "m.keras" | "m.h5", ...), from_jax(fn, params, ...), from_onnx("m.onnx", ...),
# from_tflite("m.tflite", ...), from_sklearn(estimator, ...), from_trees(model, ...)
qm.write("iris_fpga.py", top_name="iris")
```

```console
$ pip install -e '.[ml]'                 # torch, tensorflow-cpu, jax[cpu], onnx, scikit-learn, xgboost, lightgbm, ...
$ python examples/ml/train_torch.py      # also train_keras.py, train_jax.py, train_onnx.py, train_sklearn.py, train_tflite.py, train_trees.py: deterministic, seconds
$ python -m siliconize examples/ml/iris_torch_fpga.py --top iris_torch --board <your-board>
```

Supported: Dense, Conv1D/2D, transposed convolution, upsampling, pooling, LSTM/GRU, lookup-table activations, Softmax, LayerNorm/RMSNorm/BatchNorm, residual connections and attention pieces (see ML.md), and a final argmax from PyTorch
(`torch.export`, a module, a `.pt2` file, or an `nn.Module` with `.safetensors` / `.pt` weights), Keras
`Sequential` (or its `.keras` / `.h5` file), TFLite (`.tflite`, int8 too), ONNX files (float or QDQ),
`jax.make_jaxpr` (dense, `lax.conv_general_dilated`, `reduce_window` pooling) and scikit-learn (MLPs, linear models, scaler
pipelines). Decision trees, random forests, gradient boosting, XGBoost and LightGBM go through `ml.from_trees` (also reached by
`from_sklearn`): nested if/else per tree with exact integer thresholds. Convolutions become one
hardware loop per layer with shared multipliers (`examples/ml/ocr8_cnn_fpga.py`: 8x8 digits, about 3.5k LUTs, 50 MHz met, docs/ML.md). Anything else raises
`UnsupportedLayer`. The three Iris 4 to 8 to 3 examples agree with their framework's float
model on 30/30 held-out samples (Keras: 119/120 on the training set) and use about 1.5-1.9k
LUTs and 5-8 DSP48A1 on the XC6SLX9 (the compiler turns each constant weight into shifts and adds) with ISE timing met at 50 MHz. Details, the quantization math and
the numbers are in [docs/ML.md](ML.md).

## Testing your design on every target

Write ordinary pytest tests against a *device*; the same tests then run against the Python
function, the compiler's IR, the generated Verilog in simulation, or the real FPGA:

```python
# examples/test_add.py
from siliconize.device import check_against_python

def test_add(siliconize_device):
    dev = siliconize_device("add.py")          # path relative to the test file
    assert dev.add(200, 100) == 300        # same int / tuple results as the Python function
    assert dev.call_many([(1, 2), (3, 4)]) == [3, 7]   # batched (pipelined on sim and fpga)
    check_against_python(dev)              # golden vectors from the original Python
```

```console
pytest examples/                                             # python (default)
pytest examples/ --siliconize-target ir                          # interpreted dataflow graph
pytest examples/ --siliconize-target sim                         # Verilator RTL co-simulation
pytest examples/ --siliconize-target fpga --siliconize-board <board> --siliconize-port sim   # whole board design (UART too) in Verilator
pytest examples/test_add.py --siliconize-target fpga --siliconize-board <board> \
       --siliconize-port <serial port> --siliconize-bitstream <bitstream>   # a real board
```

Outside pytest, for your own program: `@siliconize.hardware(board=...)` (see [GETTING_STARTED](GETTING_STARTED.md)), or `with siliconize.device.open("examples/add.py", target="sim") as dev: dev.add(1, 2)`.
Every target checks arguments against the annotations (`ValueError` when out of range) and
wraps results to the declared return type, exactly like the hardware. The `sim` target drives
the design only through its `in_valid`/`in_ready`/`out_valid`/`out_ready` handshake, with
`out_ready` low on a random 25% of the cycles, and simulators are
cached per design in `~/.cache/siliconize` (`SILICONIZE_CACHE_DIR` overrides). A board holds one design
at a time: repeat `--siliconize-bitstream NAME=PATH` to give each design its own bitstream. The
plugin registers itself through a `pytest11` entry point (or `-p siliconize.pytest_plugin`).

## Waveforms (VCD)

`--sim --vcd` also writes the waveforms of the testbench run to `<top>.vcd` in the output directory (with `--board`,
the board-level run to `<board top>.vcd`), for Icarus Verilog and Verilator alike; open it in GTKWave or Surfer.
The dump covers the whole run, so a failing vector is in it; the file is cut at a time step after 64 MiB (the summary
says so; `--vectors` shortens the run). The design and the generated testbench are not changed: the dump block
(`$dumpfile`, `$dumpvars`) is added to a copy of the testbench, `tb_<top>_vcd.v`. From Python:
`siliconize.compile(fn).simulate(out_dir, simulator="auto", vcd=True)` returns the result (`ok`, `summary`, `output`,
`vcd` = the file), and `siliconize.tools.simulate(..., vcd=True)` does the same for files already written.

## Running on a board

`--board` wraps the design in a UART bridge to the board's USB-serial port and writes the build scripts;
`python -m siliconize.host build/add_board.json --port <port>` then checks the loaded design against the
Python golden vectors, after the board has identified which design it holds. The boards, their flows
and how far each was tested, the steps of the board verified on hardware (ISE build, loader, serial link), the link protocol
and how to add a board are in [BOARDS.md](BOARDS.md).

## Meeting timing

By default every design is one combinational block between its input ports and its output
registers (latency 1). Deep logic, such as a run-time division or a small neural network, can be
far slower than the board's clock. The compiler prints an estimate, and with `--clock` it
**pipelines** the design:

(Output for a Spartan-6 board at 50 MHz; the estimates follow the device family of the board you name.)

```console
$ python -m siliconize tests/programs.py --top div_wide --board <spartan6-board>
  timing: latency 1 cycle, estimated Fmax 11.2 MHz (spartan6 model, 89.4 ns)
    warning: probably too slow for 50 MHz: add --clock 50MHz to pipeline it
$ python -m siliconize tests/programs.py --top div_wide --board <spartan6-board> --clock 50MHz --timing ise
  timing: pipelined for 50 MHz (spartan6): latency 7 cycle(s), 7 stage(s), +559 register bits, estimated Fmax 62.1 MHz
    stage delays (ns): 15.0, 13.5, 13.5, 13.5, 13.5, 13.5, 10.7  (budget 16.9 ns per stage)
simulation (verilator): PASS: all 1081 vectors matched the Python model
board simulation (verilator, UART at 500 kbaud): PASS: all 256 UART transactions matched the Python model (...)
vendor timing (Xilinx ISE place & route + trce, xc6slx9-2-tqg144, design in a register harness):
  timing MET at 50.0 MHz (20.000 ns): worst slack +4.803 ns, minimum period 15.197 ns (Fmax 65.8 MHz)
```

(Unpipelined, the same design fails ISE timing on the reference board by 54.7 ns. ISE puts its real critical
path at 72.7 ns; the model's 89 ns is deliberately pessimistic for dividers.)

* `--clock 50MHz` (or `20ns`) cuts the dataflow graph into stages so that each stage's estimated
  delay, plus register overhead and a 10% margin, fits the period. Registers go only
  on wires, so the function is unchanged: results come out `latency` cycles after their input,
  in order, one per cycle, and `in_ready` stays 1 unless the consumer holds `out_ready` low:
  then every stage stalls together (one global enable). The testbench, the vendor-netlist check
  and the board wrapper all work at any latency. Without `--clock` the output is exactly as before.
* Long operations are split inside: a run-time `//` or `%` gets registers between quotient
  bits, and a multiplier wider than the DSP block (18x18 on Spartan-6) is split into DSP-sized
  partial products with an adder tree. A design that already fits gets latency 1, byte for byte
  the same Verilog as without `--clock`.
* The delay model (`siliconize/timing.py`) follows the board's device family (Spartan-6 without a board).
  Spartan-6 is calibrated against Xilinx ISE place-and-route timing, iCE40UP5K and ECP5 against Yosys + nextpnr (the
  iCE40 DSP delays are estimates) and Artix-7 against Vivado (TIMING.md 2b).
  A family with no model of its own (Gowin, MAX 10) is estimated with the Spartan-6 delays, and every report says so:
  `estimate (no calibrated model for gw1n; spartan6 delays)`.
* `--timing ise` places and routes the design with Xilinx ISE on an XC6SLX9-2 (the Spartan-6 of the reference board) and reports
  whether the clock is met and the worst slack. The board build reports its own timing:
  `python -m siliconize.vendors.ise build/ise/<board>_top.twr`.
* `--timing quartus` does the same with Intel Quartus on a 10M08 (MAX 10, speed grade 8): TimeQuest's worst slack and Fmax. Quartus
  is found through `QUARTUS_ROOTDIR` (its `quartus` folder) or `quartus_sh` on `PATH`. `--netlist quartus` simulates Quartus'
  post-synthesis netlist with Intel's cell models against the Python vectors ([BOARDS.md](BOARDS.md), "Intel Quartus").
* `--timing vivado` does the same with AMD Vivado on an XC7A35T-1L (Artix-7): the worst setup slack and Fmax of its timing summary.
  Vivado is found through `XILINX_VIVADO` (its install folder) or `vivado` on `PATH`. `--netlist vivado` simulates Vivado's
  post-synthesis (`funcsim`) netlist with AMD's UNISIM models against the Python vectors ([BOARDS.md](BOARDS.md), "AMD Vivado").

From Python: `siliconize.pipeline.pipeline(graph, clock_mhz=50).verilog()`. How the model was
calibrated, its error, and before/after results for the benchmark designs are in
[TIMING.md](TIMING.md).

## Layout

| File | Role |
|---|---|
| [siliconize/types.py](../siliconize/types.py) | `UInt[N]` / `SInt[N]` types, range → width |
| [siliconize/fixed.py](../siliconize/fixed.py) | `SFixed` / `UFixed` fixed-point formats and exact runtime values |
| [siliconize/fixed_lower.py](../siliconize/fixed_lower.py) | fixed point → integer IR (fractional-bit tracking, rounding, saturation) |
| [siliconize/np_lower.py](../siliconize/np_lower.py) | NumPy scalars and fixed-shape arrays → integer IR (NumPy's dtypes, wrap-around, broadcasting) |
| [siliconize/api.py](../siliconize/api.py) | `siliconize.compile(fn)`, prototyping mode with `example_args` (UNPROVEN widths) |
| [siliconize/frontend.py](../siliconize/frontend.py) | Python AST → dataflow IR (SSA, unrolling, inlining, if-conversion) |
| [siliconize/ir.py](../siliconize/ir.py) | IR, range analysis, constant folding, CSE, reference interpreter |
| [siliconize/verilog.py](../siliconize/verilog.py) | IR → Verilog-2001 (explicit sign handling, registered top) |
| [siliconize/sequential.py](../siliconize/sequential.py) | hardware loops → FSM: lowering, loop register ranges, cycle-accurate model, Verilog |
| [siliconize/scheduling.py](../siliconize/scheduling.py) | multi-cycle scheduling: phases to meet `--clock`, shared multipliers/dividers, lanes, RAM ports; model and Verilog |
| [siliconize/memory.py](../siliconize/memory.py) | loop-carried lists in RAM: the rule, load stage, double buffering |
| [siliconize/timing.py](../siliconize/timing.py) | delay model per device family (Spartan-6 calibrated against ISE) |
| [siliconize/pipeline.py](../siliconize/pipeline.py) | automatic pipelining to a target clock (`--clock`) |
| [siliconize/vendors/ise.py](../siliconize/vendors/ise.py) | Xilinx ISE: vendor-netlist check, place & route timing, `.twr` parser |
| [siliconize/stream.py](../siliconize/stream.py) | generators over `Stream[T]`: lowering, register ranges, yield serializer, model, testbench |
| [siliconize/cycle.py](../siliconize/cycle.py) | cycle-level generators and pins (`In`/`Out`/`OpenDrain`): Python model, state-machine rewrite, pin top level, testbench |
| [siliconize/boards/pins.py](../siliconize/boards/pins.py) | a cycle-level design on a board: pin mapping by name, board top level, constraints, serial exchanges |
| [siliconize/testbench.py](../siliconize/testbench.py) | golden vectors from Python + self-checking testbench (random input gaps and output stalls) |
| [siliconize/boards/spec.py](../siliconize/boards/spec.py) | boards as data: part, clock, ports/pins and their roles |
| [siliconize/boards/bridge.py](../siliconize/boards/bridge.py) | generic UART-bridge wrapper, board testbench, host frame layout |
| [siliconize/boards/protocol.py](../siliconize/boards/protocol.py) | link protocol 5: tagged CRC-16 frames, IDENTIFY, design hash, the functions of a bundle |
| [siliconize/boards/catalog.py](../siliconize/boards/catalog.py), [mojo_v3.py](../siliconize/boards/mojo_v3.py) | the registered boards |
| [siliconize/vendors/flows.py](../siliconize/vendors/flows.py) | constraints + build scripts for ISE, icestorm, trellis, apicula, Vivado, Quartus, Radiant, Diamond, Gowin, Libero |
| [siliconize/host.py](../siliconize/host.py) | talks to the board over USB (pipelined, credit flow control) and checks it against Python |
| [siliconize/device.py](../siliconize/device.py) | one `Device` API for the python / ir / sim / fpga targets |
| [siliconize/sim.py](../siliconize/sim.py) | Verilator co-simulation of the generated top level (cached, persistent process) |
| [siliconize/boards/board_sim.py](../siliconize/boards/board_sim.py) | a whole board design simulated behind a serial-port-like pipe (`--port sim`) |
| [siliconize/pytest_plugin.py](../siliconize/pytest_plugin.py) | `--siliconize-target`, `siliconize_device` fixture |
| [siliconize/tools.py](../siliconize/tools.py) | Verilator / Icarus / Yosys drivers |

Open items and future work: [ROADMAP.md](ROADMAP.md).
