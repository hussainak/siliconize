# What part of my Python becomes hardware?

When you compile a file, **one function becomes the hardware design: the *top function***.
Everything else in the file stays ordinary Python.

```python
from siliconize import SInt, UInt

WEIGHTS = [3, -2, 5, 1]                  # ① compile-time constant: becomes fixed values inside the hardware

def relu(x):                             # ② helper: built into the top function where it is called
    return x if x > 0 else 0

def neuron(x0: SInt[8], x1: SInt[8],     # ③ TOP FUNCTION: parameters become input ports,
           x2: SInt[8], x3: SInt[8]) -> UInt[11]:   #    the return value becomes output port(s)
    acc = 0
    for w, x in zip(WEIGHTS, (x0, x1, x2, x3)):   # ④ loop with a fixed trip count: copied out
        acc += w * x                              #    into 4 parallel multipliers + an adder tree
    return relu(acc)

if __name__ == "__main__":               # ⑤ never becomes hardware; runs only as Python
    import numpy as np
    print(neuron(1, 2, 3, 4))
```

| Part of the file | What happens to it |
|---|---|
| **Top function** (`--top`, or the only fully annotated function) | Becomes the design. Its parameters (annotated `UInt[N]`, `SInt[N]`, `SFixed[i, f]`, `Array[T, N]`, or NumPy's `np.int8` … `np.uint64`, `np.bool_`, `NDArray[np.int8, (4, 4)]`) become input ports, one per scalar or array element. Its return value (annotated the same way) becomes output port(s), one per element if it returns a tuple or an array. |
| **Helper functions it calls** | Inlined: copied into the top function at each call site. They need no annotations. Recursion is not allowed. |
| **Module-level integers, lists, tuples and NumPy integer arrays/scalars it reads** (weights, tables, sizes) | Folded in as constants at compile time. Changing them means recompiling. |
| **NumPy code on NumPy values** (`a * b`, `np.dot`, `x.sum()`, `np.clip`, `np.where`, slicing, `.reshape`, `.T`, …) | Built with **NumPy's** semantics: NumPy's result dtypes and wrap-around (`np.int8(127) + np.int8(1) == -128`), checked against your function run with real NumPy. See [REFERENCE.md](REFERENCE.md), "Using NumPy types". |
| **`for` loops with compile-time bounds** | Unrolled into parallel hardware: N iterations become N copies of the loop body. |
| **`if`/`else`, `x if c else y`, early `return`** | Both branches are built in hardware and a multiplexer selects the result. Nothing "jumps". |
| **Local variables** | Become wires. Each assignment creates a new value; nothing is stored between calls. |
| **Everything else**: `if __name__ == "__main__"`, other functions, imports, I/O, prints, NumPy code outside the top function and its helpers, training code | **Not hardware.** It runs only when you run the file as Python. |

## Rules for the top function and everything it reaches

* **Every size must be known at compile time:** list lengths, `range(...)` bounds
  and table contents. Values can change on every call; shapes
  cannot.
* **Numbers with declared types at the boundary:** integers (`UInt[N]`, `SInt[N]`, NumPy integer types), fixed
  point (`SFixed[i, f]`) and floating point (`Float32`, `Float16`, `BFloat16`, any `Float[E, M]`; see
  [REFERENCE.md, "Floating point"](REFERENCE.md#floating-point)). Inside the function you never write
  widths: siliconize computes the exact range of every intermediate value and sizes the hardware
  so it never overflows where Python would not. Python ints never wrap; NumPy integers wrap
  exactly where NumPy wraps them (fixed-width dtypes). Floats round exactly as IEEE-754 does in NumPy
  (round to nearest, ties to even). For a quick prototype, `siliconize.compile(fn, example_args=[...])` infers the widths of
  plain `int` parameters from example calls; that design is marked **UNPROVEN** everywhere.
* **No side effects.** No printing, no globals written, no I/O, no objects, no dictionaries,
  no strings.
* **One result per call.** Each call is one transaction: inputs in, outputs out. The
  generated design is pipelined, so it accepts a new call every clock cycle (50 million per
  second on a 50 MHz clock; the USB link is the real limit today). Nothing is kept
  from one call to the next; for that, write a stream function (below).
* **Anything unsupported is a compile error**, pointing at the source line. siliconize never
  quietly compiles something that would behave differently from Python.

## Stream functions: state across inputs

A **generator** whose parameter is annotated `Stream[T]` (and whose result is `Stream[U]`) is a
stream processor instead of a per-call function:

```python
from siliconize import Stream, UInt

def rle(data: Stream[UInt[8]]) -> Stream[tuple[UInt[8], UInt[8]]]:
    value = 0                           # ① initialisation: the registers' values at the start of a stream
    count = 0
    for x in data:                      # ② the stream loop: one input element per handshake
        if count == 255 or (count != 0 and x != value):
            yield value, count          # ③ each yield: one output element (here: some elements yield none)
            count = 1
        else:
            count += 1
        value = x                       # ④ variables carried to the next element become registers
    if count != 0:                      # ⑤ after the loop: runs when the input stream ends
        yield value, count
```

| Part of the generator | What happens to it |
|---|---|
| Code before the loop | Constants only: the initial values of the registers, restored after every end of stream. |
| `for x in <stream>:` | Consumes one element per `in_valid`/`in_ready` handshake. The body is combinational logic, evaluated in one clock cycle. |
| Variables the body assigns and reads again later | Registers, with widths proven over every element (a value that can grow forever needs an explicit wrap such as `SInt[32](...)`). |
| `yield v` | One output element per `out_valid`/`out_ready` handshake. Conditional yields and several yields per element are sent in program order, one per cycle. |
| Code after the loop | Runs at the end marker (`in_end`); its yields come before the output end marker (`out_end`). |

The same rules as for the top function apply inside the generator; in addition `yield` must not
come before the loop, the loop may not `break` or `return`, and the stream is the only parameter.
In Python the generator runs on any iterable and is the golden model: the compiler, the
Verilator simulation, the vendor netlist and the board must all produce the same output sequence
for the same input sequence, end of stream included.

## How "hardware == Python" is checked

The same top function is also the **reference model**. The compiler calls it in Python on
corner-case and random inputs (or on *every* input, for ≤16 input bits) and requires
identical answers from:

1. the compiler's own model of the design (IR interpreter);
2. RTL simulation of the generated Verilog;
3. simulation of the **synthesized netlist**: by default the Yosys netlist for the board's family (18 families);
   Xilinx ISE is an optional extra. This step caught a real Xilinx synthesis bug;
4. the **real FPGA**, over USB (`python -m siliconize.host`).

## Supported today

Integer arithmetic with Python's exact semantics (including `//`, `%`, shifts and `**`),
comparisons, `and`/`or`/`not`, `if`/`elif`/`else`, unrolled `for` loops, helper functions,
lists and tuples (indexing and updates by run-time values, slicing), `while` loops and
data-dependent loops (multi-cycle designs), array ports, fixed point, and NumPy integer scalars
and fixed-shape arrays with NumPy's semantics.

## Not supported yet

Trained models from PyTorch,
TensorFlow/Keras, JAX, ONNX and scikit-learn are supported through [ML.md](ML.md). Open items
are listed in [ROADMAP.md](ROADMAP.md).
