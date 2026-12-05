# The siliconize service protocol

`siliconize serve` is the process the editor extension talks to (design: [VSCODE_EXTENSION.md](VSCODE_EXTENSION.md),
section 3). This page is the contract: what the service accepts, what it answers, and what can go wrong. It
describes what is implemented; a difference from the sketch in section 3.1 of the design is listed at the end. The
extension's side of it is one module, `studio/src/protocol.ts`; the hardware view takes the results of `ir_graph`,
`schedule`, `netlist_json` and `placement` as they are (`studio/webview/src/model`).

* Transport: JSON-RPC 2.0 over stdin and stdout, each message preceded by LSP-style headers
  (`Content-Length: <bytes>\r\n\r\n`, then UTF-8 JSON). Batches (JSON arrays) are not supported.
* The service owns the real stdout. The user's program runs inside the service process (it is imported to
  compile it), so anything it prints goes to stderr, never into the protocol.
* Start it with `siliconize serve` (or `python -m siliconize serve`); options: `--cache-dir DIR`, `--workers N`.
  It exits at end of input or on the `exit` notification.
* Requests run concurrently on worker threads (default: the cores, at most 4). Responses may arrive in any order,
  matched by `id`. The user's program is executed one request at a time.
* The protocol version is `1`. A client that needs another version gets `invalidParams` from `initialize`.

## Conventions

* Lines are 1-based, columns 0-based. A **ref** is `{"file", "line", "col", "endLine", "endCol"}`; `file` is the path
  the client sent (never the service's private copy of the buffer).
* A **diagnostic** is `{"severity": "error"|"warning"|"information", "code", "message", "ref"}`. Codes:
  `compileError`, `range`, `timing`, `unproven`, `warning`, `note`. A warning that names its line
  (`line N: ...`) has a ref on that line; the others have a ref on the top function's definition.
* **Designs and `inputHash`.** `compile` returns an `inputHash`, a 32-character hex digest of everything that
  decides the design: protocol, siliconize version, the file name, its text, the text of the local modules it imports
  (next to the file), the top, and the options. Every other method that works on a design takes `inputHash`; the
  service answers `stale` for one it does not know (after the cache was cleared). Instead of `inputHash` a
  method may be given `file` (+ `text`, `top`, `options`, as for `compile`), and compiles first; a compile error
  then comes back as a `compileError` error response (with the diagnostics in `error.data`).
* `tool` in a result is `{"siliconize", "protocol", <tool>: version-or-null ...}`: the versions behind the answer.
* `cached` in a result says whether it came from the cache. Cached results are keyed by the method, its parameters
  and the tool versions, so installing a tool or a new version of one gives fresh answers.
* **Options** (the `options` of `compile`; all optional): `board` (a name from `boards`), `clock` (MHz, a number, or
  text such as `"50MHz"` or `"20ns"`), `strict` (warnings are errors), `lanes`, `multipliers`, `dividers`, `exampleArgs` (UNPROVEN prototyping: a Python literal list of example calls, `--example-args`),
  `exampleMargin` (extra bits, `--example-margin`), `examples` (a list of Python files, `--examples`; their text is part of
  the `inputHash`), `autoLanes` (boolean, default true: with a board
  and no `lanes`, the compiler picks the number of lanes of a loop design; false: one lane). The clock
  defaults to the board's, else 50 MHz is reported and the design is not pipelined for it. Unknown keys are
  `invalidParams`. Nothing here is a per-design tuning knob beyond what the command line has.
* Nothing is written into the source tree. Build products live in the cache directory
  (`<cache>/<inputHash>/build/`); the paths are in the results.

## Errors

JSON-RPC error objects: `{"code", "message", "data": {"kind", ...}}`; the client switches on `data.kind`.

| `kind` | `code` | When |
|---|---|---|
| `parseError` | -32700 | the message was not valid JSON or framing |
| `invalidRequest` | -32600 | not a request object |
| `methodNotFound` | -32601 | unknown method |
| `invalidParams` | -32602 | a missing or wrong parameter; also "compile with a board first" |
| `internalError` | -32603 | a bug; `data.traceback` has the Python traceback |
| `compileError` | -32001 | the program does not compile; `data.diagnostics`, `data.inputHash` |
| `toolMissing` | -32002 | a tool is not installed, or (with `run_board`'s `build`) no flow made a bitstream; `data.tool`, `data.feature`, `data.install` (the command or hint) |
| `stale` | -32003 | unknown `inputHash`; compile again |
| `timeout` | -32004 | reserved |
| `boardBusy` | -32005 | the serial port is in use by another request |
| `boardError` | -32006 | the board failed: wrong design on it, link fault, loader failure; `data.link` has the counters |
| `toolFailed` | -32007 | a tool ran and refused the design (`placement`: the placer found no place for a cell); the message is the tool's own; `data.tool`, `data.feature` |
| `cancelled` | -32800 | the request was cancelled |

A client reads the name from `data.kind` (the numeric code is the fallback).

`compile` itself does not use an error response for a program that does not compile: it answers
`{"ok": false, "diagnostics": [...]}` so the editor can draw the squiggle from the result.

## Lifecycle

### `initialize`

Params: `{"protocol": 1, "root": "<workspace>", "cacheDir": "...", "cacheLimitMB": 1024}` (all optional).
Result: `{"version", "protocol", "tools": {<name>: version-or-null}, "cacheDir", "methods": [...]}`. The tool names
are those of `doctor`. Nothing requires `initialize` to come first, but it is where the cache directory is set.

`shutdown` answers `null`; the `exit` notification ends the process.

### `doctor`

No params. Result: the report of `siliconize doctor --json` (see below), recomputed on every call.

## Compiling

### `compile`

Params: `{"file", "text"?, "version"?, "top"?, "options"?}`. `text` is the editor buffer (default: the file on disk;
`file` need not exist). `version` is echoed back. `top` defaults to the only fully annotated public function.

Result:

```jsonc
{"ok": true, "top": "mac", "inputHash": "…", "kind": "dataflow",     // dataflow | stream | cycle
 "cached": false, "version": 7, "tool": {"siliconize": "0.1.0", "protocol": 1, "yosys": "0.40"},
 "diagnostics": [{"severity": "warning", "code": "range", "message": "…",
                  "ref": {"file": "a.py", "line": 15, "col": 0, "endLine": 15, "endCol": 0}}],
 "summary": {"luts": 42, "dsp": 1, "ffs": 20,        // Yosys counts, synthesized as the board's build flow does
                                                     // (iCE40: `synth_ice40 -dsp`), for its family (Spartan-6 by default);
                                                     // null without Yosys
             "latencyCycles": [3, 3],                // [observed minimum, proven maximum] for loops, else [n, n]; null for cycle-level designs
             "clockMHz": 50.0, "fmaxMHz": 381.0,     // fmax: the delay model's estimate (null for loop designs)
             "timingMet": true,                      // ... and its verdict: an estimate, not a tool's report
             "family": "spartan6",                   // the delay model: the board family's (Spartan-6 without a board)
             "timingModel": "spartan6 model",        // how to describe it: "xilinx7 model, not calibrated", or, for a family
                                                     // with no model, "estimate (no calibrated model for gw1n; spartan6 delays)"
             "resourceSource": "yosys synth spartan6"},   // or the flow's command, "yosys synth_ice40 -dsp"
 "signature": {"inputs": [{"name": "a", "type": "SInt[8]"}], "outputs": [{"name": "result", "type": "SInt[17]"}]},
 "functions": [{"name": "mac", "ref": {…}}],         // every function that can be a top
 "verilog": {"design": "<abs path>.v", "testbench": "<abs path>.v", "directory": "<abs path>"}}
```

On failure: `{"ok": false, "inputHash", "top", "diagnostics": [{"severity": "error", "code": "compileError", "message",
"ref": {file, line, col, endLine, endCol}}]}` (the message names the client's file, never the service's copy). With `options.strict`, warnings become `error` diagnostics and `ok` is
false (the design is still compiled and its `inputHash` usable).

Compiling runs the front end, the scheduling, the Verilog, the testbench and the golden vectors (1000, seed 1), and
the Yosys resource count. A newer `compile` for the same `file` cancels an older one still running.

### `infer_signature`

Hardware annotations for a function that is not hardware yet (the editor's *Enable for FPGA*). Added after protocol
1 was fixed, without changing it: it only adds a method, so a client checks `methods` of `initialize` (or handles
`methodNotFound` from an older service). Nothing is written to disk; the client applies the returned edits.

Params: `{"file", "function", "text"?, "version"?, "given"?}`. `text` is the buffer (default: the file). `given`
holds the answers the service asked for (below): `{"<parameter>": "UInt[8]" | {"range": [lo, hi]} | {"format":
"Float16"}, "return": "UInt[9]" | {"range": [lo, hi]}}`; a type text must be a siliconize type (`UInt[n]`,
`SInt[n]`, `Float16`, `Array[SInt[8], 4]`, `bool`, ...), anything else is `invalidParams`.

Each `int`, unannotated, `float` or `list` parameter is decided in the compiler's own order (docs/REFERENCE.md,
"How a parameter's width is decided"): the caller's `given`, range asserts at the top of the body (proven), then
the calls the program itself makes (UNPROVEN), then nothing. The program runs as `__main__` in a child process
with no standard input (`input()` raises EOFError), its output discarded, stopped after 10 s; the calls seen before
a failure or the stop count. It is run only when some parameter needs it. The return type is what the compiler
derives by compiling the function with those parameter types (a float result gets the format of the inputs).

Result when the function can become hardware:

```jsonc
{"ok": true, "function": "add", "line": 1, "version": 3,
 "params": [{"name": "a", "annotation": null, "type": "UInt[8]" /* null: no answer yet */,
             "evidence": "assert at line 2" | "3 observed calls, values 0..200" | "no evidence: ...",
             "source": "annotation" | "given" | "assert" | "observed" | "none",
             "formats": ["Float32", "Float16", "BFloat16", "Float64"] /* the type has a float format; else null */,
             "needsInput": false}],
 "return": {"type": "UInt[9]", "evidence": "...", "source": "annotation" | "given" | "inferred" | "none", "needsInput": false},
 "complete": true,                                  // false: some needsInput is true; send `given` for each
 "signature": "def add(a: UInt[8], b: UInt[8]) -> UInt[9]:",     // null while incomplete
 "imports": ["UInt"],                               // names the edits add to `from siliconize import ...`
 "decorator": true,                                 // the edits add `@siliconize.hardware`; false: it is already there
 "edits": [{"range": {"start": {"line": 0, "character": 9}, "end": {...}}, "newText": ": UInt[8]"}],   // [] while incomplete
 "observed": {"calls": 0, "ended": "finished" | "timeout"} | null,
 "tool": {...}}
```

`edits` are LSP text edits (0-based lines, UTF-16 characters) against `text`: the annotations, the import (an
existing `from siliconize import ...` gets the names appended, else a line is added after the imports) and the
**decorator**: a bare `@siliconize.hardware` line above the function (above any other decorator; no board in the
source, the board comes from `siliconize run --board` or `SILICONIZE_BOARD`), with `import siliconize` added after the
other imports when the module does not bind the name `siliconize`. A function that already has a hardware decorator
(`@siliconize.hardware`, `@hardware(board=...)`, ...) gets neither (`"decorator": false`). Insertions at one offset are
one edit, so no client has to order edits that start at the same position. The function is compiled with
exactly the annotation edits before they are returned (the decorator and `import siliconize` do not change what compiles). The return type needs input (`needsInput`) when the
compiler cannot infer it (a function with a `while` loop): the client asks and sends `given.return`.

Result when it cannot: `{"ok": false, "function", "line", "reason", "rules": [string]}`. The `reason` is the real
one. These are checked in the source before anything is compiled: a parameter or result annotated with a type that is
not a number (`str`, `bytes`, `dict`, `set`, a class of the file, `Any`, `Optional`, ...), a call in the body that does
I/O or reaches outside (`input()`, `print()`, `open()`, `exec`/`eval`, the `sys`, `os`, `time`, `random`, `socket`, ...
modules), `global`/`nonlocal` and `async`. (A function with no parameters is hardware: its call frame carries no arguments.)
When none of them applies, the reason is the compiler's own message with its line (a
try statement, a parameter that received strings in the program's own calls, an unsupported construct, ...).

`rules` is on EVERY refusal: a short list of plain-English sentences saying what a function needs to run on the FPGA
(it takes at least one parameter; parameters and the result are numbers, bools, floats or fixed-size lists of
them; no text, dictionaries, objects, `input()`, `print()`, files, network, time or random; sizes known when the program
is compiled; loops bounded or driven by numbers; calls to functions of this kind, no recursion; divisors and indexes
safe for every input). A client shows them next to the reason (the Studio's modal). The list is the same for every
refusal and is derived from what the compiler accepts (docs/REFERENCE.md "Supported Python",
docs/WHAT_BECOMES_HARDWARE.md). A missing function is `invalidParams`.

## Analyses

All take `inputHash` (or `file` and friends) and return `inputHash`, `tool`, `cached` besides what is listed.

### `ir_graph`

The dataflow graph the compiler built. Result:

```jsonc
{"kind": "comb",                      // comb | pipeline | fsm | stream | cycle (cycle-level designs have no nodes)
 "name": "mac", "family": "spartan6",
 "nodes": [{"id": 5, "op": "mul", "args": [2, 3], "lo": -16256, "hi": 16384, "width": 16, "signed": true,
            "refs": [{"file": "a.py", "line": 13}],    // the Python lines the node came from ([] if unknown)
            "delayNs": 4.2, "unit": null,              // unit: the shared unit of a scheduled design ("mul0")
            "name": "result_w",                        // inputs, registers and named values
            "value": 3,                                // constants
            "attrs": {"k": 2}}],                       // whatever else the operation carries (shifts: k; inputs: type)
 "inputs": [{"name": "a", "node": 0, "type": "SInt[8]"}],
 "outputs": [{"name": "result", "node": 7, "type": "SInt[17]"}],
 "critical": {"nodes": [0, 5, 7], "delayNs": 7.1, "source": "delay model"}}   // null for FSM designs
```

`refs` is the compiler's `Node.src` (pairs of file base name and line) where the compiler records it, else empty.
There is no node for an output port (`outputs` names the node that drives it), and a loop register (`op: "reg"`) has
no `args`: the values it is loaded with are in the schedule (`registers`).

### `schedule`

Result for a multi-cycle design (`kind: "fsm"`):

```jsonc
{"kind": "fsm",
 "blocks": [{"id": 0, "kind": "idle", "cyclesPerIteration": 1, "phases": 1, "exitCycles": 0,
             "nodes": [4, 5], "nodeCycle": {"4": 0, "5": 0}},
            {"id": 1, "kind": "loop",               // "idle" (accept/entry) or "loop"
             "line": 21, "loopKind": "for",         // the Python loop: its line, "for" or "while"
             "maxTrips": 255,
             "registers": [{"node": 9, "carried": true,     // carried: loop-carried (else a latched loop-invariant value)
                            "init": 5, "next": 15}],        // the nodes it is loaded with on entry / after an iteration
             "cyclesPerIteration": 3,               // cycles one iteration takes
             "ii": 1,                               // only for a pipelined loop (modulo schedule): a new iteration
                                                    // starts every `ii` cycles, so iterations overlap when ii < cyclesPerIteration
             "phases": 4, "exitCycles": 1,
             "nodes": [9, 5, 6], "phaseNodes": [[5], [6]], "nodeCycle": {"9": 0, "5": 0, "6": 1}, "delaysNs": [4.1, 3.0]}],
 "units": [{"name": "mul0", "class": "mul", "multiCycle": false, "nodes": [5, 9]}],
 "nodeCycle": {"4": 0, "5": 0, "9": 1, "6": 2},   // lanes for a drawing: the phases of the blocks numbered one after
                                                  // another (per block is the phase within the block)
 "lanes": 1, "latency": {"min": 3, "max": 19}}
```

A block's `nodes` are its operations and, for a loop, its registers (inputs and constants belong to no block). A
design whose loops run one iteration per cycle (nothing was scheduled: no clock) has the same blocks with one phase
each and no `phaseNodes`/`delaysNs`.

A pipelined single-cycle design: `{"kind": "pipeline", "nodeCycle": {<node>: stage}, "stageDelaysNs": [...],
"registerBits", "latency": {min, max}}`. A plain combinational one: `{"kind": "comb", ..., "latency": {1, 1}}`.
`nodeCycle` values are 0-based.

The dataflow view is given `{"graph": <ir_graph result>, "schedule": <schedule result>, "top", "file"}`.

### `netlist_json`

Params: `{"family"?, "board"?}`. `family` is a Yosys synthesis target (`generic`, `spartan6`, `xilinx7`, `ice40`,
`ecp5`, `gowin`); default: the board's, else `spartan6`. Needs Yosys (`toolMissing`). Result:

```jsonc
{"family": "ice40", "top": "gcd",
 "yosys": {"creator": "…", "modules": {"gcd": {…}}},     // Yosys' write_json document, without the modules of the
                                                         // vendor's cell library (black boxes)
 "cells": "<resource summary>",
 "source": {                                             // the Python behind the generated Verilog
   "verilog": {"gcd.v": [[35, "a_1", [["gcd.py", 21]]],  // [Verilog line, the net or register it drives,
                         [72, "a_q", [["gcd.py", 20]]]]},//  [[Python file, line], ...]]: the compiler's source map
   "python": {"gcd.py": {
     "lines": {"19": "while a != b:", "21": "a -= b"},   // text of the lines that became hardware and of the first
                                                         // line of every scope (runs of blanks folded)
     "scopes": [{"kind": "function", "name": "gcd", "line": 14, "endLine": 24, "parent": -1, "depth": 0},
                {"kind": "while", "line": 19, "endLine": 23, "parent": 0}]}},
   "top": "gcd"},
 "timing": {"fmaxMHz": 140.8, "periodNs": 7.1,           // see "Timing" below: here always the delay model's estimate
            "clockMHz": 12.0, "met": true, "estimated": true, "source": "ice40 model"},
 "critical": {"nodes": [IR node ids], "delayNs": 7.1, "cells": null, "source": "delay model; netlist cells are not mapped"}}
```

`critical` is the longest input-to-output path through the dataflow graph. That is the clock period only of a
design that takes one cycle; a pipelined or multi-cycle design spreads it over its cycles, so the period is in
`timing`, never in `critical.delayNs`.

#### Timing

`netlist_json`, `placement` and `run_board` each carry a `timing` object (or null where there is no figure):
`fmaxMHz`, `periodNs` (1000 / fmaxMHz), `clockMHz` (the clock the design must run at; null without one), `met`,
`estimated` and `source`.

* `estimated: true` is the compiler's delay model (`netlist_json`): the slowest cycle of the design as scheduled
  (the slowest stage of a pipeline, the slowest phase of a multi-cycle schedule) in the model of the board's
  family, and `source` says which model and whether it was calibrated. It is null for cycle-level and stream
  designs and for loops that were not scheduled for a clock.
* `estimated: false` is a place-and-route tool's own report: nextpnr's figure for the placed board design
  (`placement`, `source`: `"nextpnr-ice40, placed, not routed"`), or the report of the build that made the
  bitstream (`run_board` with `build`, and `placement` from then on; `source`: `"icestorm build, placed and
  routed"`, or `"ise build, …"` from ISE's trce report).

A client shows the tool's report when there is one and the estimate otherwise, labelled as an estimate; the delay
model is deliberately pessimistic and, for the families it was not calibrated on, rough.

`source` is what groups the schematic by Python line: every cell of `yosys` carries the Verilog line it came from
(Yosys' `src` attribute, `gcd.v:35.5-35.40`), and `source.verilog` gives the Python lines of that line. It comes
from the compiler's own map (`siliconize.srcmap.design_map`), not from the comments; file names are base names (the
design's file and the modules next to it). `scopes` are the functions and loops of the file in source order:
`parent` is the index of the enclosing scope (-1: module level), `depth` (functions) the calls away from the top
function (99: not reached from it). `source` is null if the map could not be made for the file as written.

### `placement`

Params: `{"board"?, "device"?}`; the board defaults to the compile option. Needs Yosys, and nextpnr for the family.

For iCE40, ECP5 and Gowin (a board of that family, or `device`: an iCE40 name such as `up5k`, an ECP5 size such as
`25k`):

```jsonc
{"kind": "placed", "family": "ice40", "top": "gcd", "placer": "nextpnr-ice40", "scope": "board",
 "timing": {"fmaxMHz": 61.2, "periodNs": 16.34, "clockMHz": 12.0, "met": true, "estimated": false,
            "source": "nextpnr-ice40, placed, not routed"},
 "device": {"name": "up5k", "family": "ice40", "cols": 26, "rows": 32,
            "columns": [{"x": 6, "type": "ram"}, {"x": 19, "type": "ram"}],   // iCE40: the block RAM columns
            "ioRing": true,                            // iCE40, ECP5: I/O on the edge, logic elsewhere
            "tiles": [[0, 0, "io"], [1, 0, "logic"]],  // every tile as [x, y, kind] (logic, ram, dsp, io, empty): Gowin's
                                                       // from its chip database; iCE40 and ECP5 from the grid, with the
                                                       // tiles of the placed DSP and block RAM cells marked
            "source": "…"},
 "cells": [{"name": "…", "type": "ICESTORM_LC", "kind": "carry",     // lut | ff | lut+ff | carry | dsp | ram | io | global | other
                                                       // (ram: block RAM; distributed RAM is lut)
            "x": 9, "y": 3, "z": 0, "bel": "X9/Y3/lc0",
            "src": "add.v:12.5-12.30", "verilog": {"file": "add.v", "line": 12, "endLine": 12},
            "refs": [{"file": "add.py", "line": 5}]}], // the Python lines of that Verilog line ([] for a cell of
                                                       // several statements or of none)
 "utilization": {"luts": [15, 5280], "dsp": [0, 8], "bram": [0, 34],   // [used, available]
                 "raw": {"ICESTORM_LC": [15, 5280]}}}
```

`x`/`y` are nextpnr's tile coordinates; `z` is the slot in the tile. `verilog` (from Yosys' `src` attribute) points
into the generated Verilog (the design's file or the board wrapper's); `refs` leads on to Python through the
compiler's source map (the design's cells only). iCE40 and ECP5 geometry is the grid size (and the iCE40 RAM
columns), Gowin's is the full tile map from the Apycula chip database.

What is placed (`scope`):

* `"board"`: the board design, that is the design inside the board's wrapper, on the board's pins. This is what
  `run_board` builds and loads, synthesized and placed with the options of the board's build flow (the same Yosys
  command, constraints, clock and seed) but not routed. It is what a dataflow design compiled with `options.board`
  gets for that board.
* `"design"`: the design alone, without pin constraints (Gowin gets arbitrary pins): for a `device` without a board,
  and for stream and cycle-level designs. A design with more port bits than the package has pins cannot be placed
  this way.

`timing` is the placer's own figure for the placed design (see "Timing" under `netlist_json`), or the build's once
`run_board` built it. When the placer finds no place for the design (it does not fit the device) the answer is the
error `toolFailed` with the placer's message; a missing Yosys or nextpnr is `toolMissing`.

For a family with no open placer (Spartan-6, Artix-7, ...):

```jsonc
{"kind": "estimate", "label": "packed estimate from Yosys cell counts, not a placement",
 "top": "gcd", "placer": "Yosys cell counts (synth_xilinx)", "family": "spartan6", "calibrated": true,
 "device": {"name": "xc6slx9", "family": "spartan6", "cols": 29, "rows": 29, "lutsPerTile": 8, "ioRing": true},
 "columns": [{"index": 0, "luts": 358, "capacity": 358}, …],    // 16 equal columns filled from the left
 "counts": {"luts": 497, "ffs": 310, "dsp": 1},
 "utilization": {"luts": [497, 5720], "ffs": null, "dsp": [1, 16]}}   // null: the available number is not known
```

There are no cells and no coordinates: the view must label it an estimate. `device` is a drawing, not the vendor's
floor plan: a square of logic tiles that holds the device's LUTs (the design's own when the device is not known)
inside a ring of I/O. `calibrated` is true where the fit model was calibrated against a vendor tool (Spartan-6
only).

### `fit`

Needs a board (the design must have been compiled with `options.board`). Params: `{"board"?, "device"?}`. Result:
`{"device": "xc6slx9", "luts": 497, "limit": 5720, "enforced": true, "fits": true, "yosysLuts": 380, "summary"}`:
the fit model's estimate of the whole board design (siliconize.fit). `enforced` is false for uncalibrated families.
Also `"crowded"` (it fits but takes more than 90% of the LUTs, so the router may not finish: a warning, not a refusal),
`"message"` (when `fits` is false or `crowded` is true: why, in numbers, with the largest parts; else `""`) and
`"parts"` (`[[label, flipFlopBits], ...]`, the largest hardware loops of the design). The Verilog is written whether or
not the design fits; only the vendor build is refused.

## Checking

### `simulate`

Params: `{"vectors"?: 1000, "seed"?: 1, "simulator"?: "auto"|"iverilog"|"verilator"}`. Runs the generated testbench
against the Python golden vectors. Result: `{"ok", "tool", "summary", "vectors", "exhaustive", "mismatches":
[{"vector", "detail"}], "log"}` (`mismatches` and `log` only on failure; at most 20 mismatches, the tail of the
log). No simulator: `toolMissing`.

### `verify`

Params: `{"steps"?: ["ir","rtl","netlist"], "vectors", "seed", "family"?, "simulator"?, "port"?}`. Steps: `ir`
(Python = the IR interpreter), `rtl` (testbench simulation), `lint` (Verilator `-Wall`), `netlist` (Yosys
synthesis for `family`, default the board's, else `xc6s`; or the vendor tools `ise`, `quartus` and `vivado`; `yosys-<family>` is the CLI spelling of `<family>`; simulated with the family's cell models), `board`
(only with `port`: `run_board`). As each step ends the service sends a notification
`verify/step` with `{"id": <request id>, "step", "state", "detail"}`. Result:

```jsonc
{"ok": true,                // no step failed
 "allRan": false,           // some step was "notRun"
 "steps": [{"step": "rtl", "state": "pass",    // pass | fail | notRun
            "detail": "verilator, 1000 vectors: PASS: …", "vectorsRun": 1000, "durationMs": 788,
            "mismatches": [{"vector": 17, "detail": "MISMATCH #17: …"}], "log": ""}]}
```

A step whose tool is missing is `notRun` with `detail: "not run: <reason>"`, never a pass. Not returned: VCD
waveforms and the first differing cycle. (The CLI `--vcd` and `simulate(vcd=True)` write waveforms; the service does not send them.)

## Boards

### `boards`

No params. Result: a list of `{"name", "title", "vendor", "family", "part", "device" (fit device or null),
"clockHz", "baud", "flow": [toolchains], "testedFlows", "loader", "hardwareTested", "runNeeds", "loadNeeds"}`.
`runNeeds` / `loadNeeds`: the `doctor` feature ids a program needs to run on the board with a build here / with a
bitstream built elsewhere (`siliconize.doctor.board_needs`: the host link, the board's loader, the board's build flow).

### `run_board`

Params: `{"port", "board"?, "limit"?: 2000, "window"?, "build"?, "bitstream"?, "flash"?}`; the design must have been
compiled with `options.board`. **The port is always a parameter; the service never looks for one**, and the
extension asks the user first. `port: "sim"` is the simulated board (nothing is opened, built or loaded). With
`build` the board's first tested build flow that succeeds makes the bitstream (`toolMissing` with
`feature: "bitstream.<family>"` when none does; `data.log` has the flows' logs); with `bitstream` that file is
used. The board's loader (`siliconize.boards.load_bitstream`, the documented paths only) then loads it; `flash`
writes the SPI flash. Then the golden vectors run through the board, after checking its design identity. Result:

```jsonc
{"board": "mojo_v3", "port": "…", "matched": 4096, "total": 4096, "mismatches": [{"inputs": [..], "got": [..], "expected": [..]}],
 "callsPerSecond": 1980, "inFlight": 64,
 "link": {"retries": 0, "crcErrors": 0, "timeouts": 0, "outOfStep": 0, "portErrors": 0, "resyncs": 0, "boardCrcErrors": 0},
 "identity": {"top": "mac", "designHash": "13e8c7bd0b78c3d0", "matches": true},
 "timing": null}            // the build's timing report (see "Timing"), when the board design was built
```

A nonzero `link.retries` is a finding worth showing (CRC errors, timeouts and out-of-step count what was damaged
or lost). Errors: `boardBusy`, `boardError` (design mismatch, link fault, loader failure; `data.link`). Dataflow
designs are checked with the golden vectors as above; stream designs are `invalidParams`.

A cycle-level design (a program on pins, such as a blinking LED) has no vector exchange: its pins are the result.
With `build` (or `bitstream`) the service builds the design inside the board's pin-level wrapper and loads the
bitstream (RAM; the flash only with `flash`), and answers:

```jsonc
{"check": "pins", "board": "icebreaker", "port": "…", "loaded": true,
 "message": "Loaded. The design's pins are the observable result (e.g. the LED).",
 "timing": null}            // the build's timing report, as above
```

On `port: "sim"` nothing is built or loaded: `loaded` is false and `message` says so. Without `build` or `bitstream`
a real port is `invalidParams` (there would be nothing to load). The `board` step of `verify` is `notRun` for these
designs, and so is its `ir` step: a client asks for `["rtl", "netlist"]`.

The extension sends `run_board` from one place only: the *Load onto FPGA* button of the hardware view, after the
build and every verification step passed (`{"inputHash", "port", "build": true}`).

### `try_call`

The *Try it* panel: the design on a target next to what the Python function gives. Params: `{"target":
"python"|"sim"|"fpga", "args"?: [...], "random"?: N, "seed"?: 1, "port"?, "board"?}`.

* `args`: one call. The arguments in order; an array argument is a list (nested lists are spread). A value that
  does not fit its type, or a wrong number of them, is `invalidParams`.
* otherwise a batch: `random` (default 1000) of the compiler's test vectors (corner cases and random values,
  `seed`).
* `target`: `sim` is the generated Verilog in Verilator (built on the first call for a design and kept running;
  `toolMissing` without Verilator); `fpga` is the board on `port` (as `run_board`: the design must have been compiled
  for the board, `"sim"` is the simulated board; nothing is loaded); `python` is the function itself.

Result of one call: `{"python": 12, "target": 12, "match": true, "ms": 0.4, "link": null}` (a tuple result is a
list). Result of a batch: `{"matched": 1000, "total": 1000, "callsPerSecond": 54000, "mismatches": [{"inputs",
"got", "expected"}] (the first ten), "link"}`; `link` has the counters of `run_board` for the `fpga` target. Only
dataflow designs can be called.

## Model import

### `import_model`

Params: `{"path": "m.onnx", "calib": "calib.npy", "out": "m_fpga.py", "top"?, "labels"?, "board"?}` (with a `board` the layout of the Dense, norm and recurrent stages is chosen for its FPGA, else for the largest known device). Formats: `.onnx`,
`.tflite`, `.keras`, `.h5`, `.pt2`; `calib` (required) is a `.npy` or `.csv` file of example inputs. A `.safetensors`
file has no architecture: `invalidParams` (the extension refuses it before asking). A missing framework is
`toolMissing`. Result: `{"module": "<path of out>", "top": "m_fpga", "report": {"layers": ["<description>", ...],
"inputs", "agreement", "floatAccuracy"?, "intAccuracy"?}}`: `top` is the function in the module (default: the
module's name), `inputs` the number of calibration rows, `agreement` the share of them on which the float and
integer models pick the same class; the accuracies are given when `labels` (`.npy`/`.csv`) is.

## Cancellation

`{"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {"id": 42}}` (LSP's name; `$/cancel` is accepted too).
The service answers request 42 at once with `cancelled`, kills the tools the request started (each runs in its
own process group, so their children go too) and nothing else, and drops the result. Work inside the compiler
itself (Python) cannot be interrupted; it finishes in the background and its result is discarded. `run_board` is
not interrupted once the board is open. A newer `compile` for the same file cancels the older one.

## Caching

Under `<cache>/<inputHash>/`: `src/` (the buffer), `build/` (Verilog, testbench, vectors), `compile.json`,
`meta.json`, `results/` (one file per analysis, keyed by method, parameters and tool versions) and the work
directories of the tools. A restarted service finds them again, so an `inputHash` stays valid across restarts
while the directory exists. The cache is bounded (default 1 GB, `cacheLimitMB` in `initialize`); least recently
used designs are removed first.

## Doctor

`siliconize doctor` prints a table; `siliconize doctor --json` and the `doctor` method give:

```jsonc
{"siliconize": "0.1.0", "python": "3.12.1",
 "tools": [{"name": "yosys", "title": "Yosys (…)", "found": true, "version": "0.71", "path": "<abs path>",
            "how": "pip",                                      // pip | system | vendor (null when missing)
            "extra": "synth", "install": "pip install \"siliconize[synth]\""}],
 "features": [{"id": "schematic", "title": "Schematic view, resource counts, fit estimate", "ok": true,
               "needs": ["yosys"], "missing": [], "install": []},
              {"id": "simulate", "needs": ["verilator|iverilog"], …}]}   // "a|b": either one
```

Tools: verilator, iverilog, yosys, nextpnr-ice40, nextpnr-ecp5, nextpnr-gowin, icepack, ecppack, gowin_pack,
pyserial, openfpgaloader, ise, vivado, quartus, radiant, diamond, gowin, libero. Feature ids: `compile`,
`simulate`, `lint`, `schematic`, `netlistCheck`, `deviceGrid.{ice40,ecp5,gowin}`, `bitstream.{ice40,ecp5,gowin}`,
`boardLink`, `boardLoad`, `vendor.{ise,vivado,quartus,radiant,diamond,gowin,libero}`. Vendor tools are detected, never
installed. The `install` of a missing tool is a `pip install "siliconize[<extra>]"` command for the extras
`sim`, `synth`, `place`, `boards` (and `all`), or a one-line instruction.

## Differences from the sketch in the design (section 3.1)

* Cancellation is `$/cancelRequest` (LSP's), with `$/cancel` accepted as an alias.
* Error kinds have numeric JSON-RPC codes with the name in `error.data.kind`; `boardError` is new.
* A design is named by `inputHash` (or `file`), not by `top` alone; `top` may accompany `inputHash` and must match.
* `compile` returns `verilog: {design, testbench, directory}` (paths; the client reads the file) and no `map`: the
  line map is `netlist_json`'s `source`. `summary` has extra fields (`fmaxMHz`, `family`, `resourceSource`);
  `signature` gives the typed ports (the *Try it* panel's fields).
* `ir_graph` nodes carry `unit`, `name`, `value` and the graph the critical path; `netlist_json`'s `critical.cells`
  is `null` (the netlist cells are not mapped to IR nodes yet).
* `schedule` gives a loop's kind, registers and, for a pipelined loop, its initiation interval `ii`.
* `placement` returns `utilization` as `[used, available]` pairs and the device as a grid with typed columns or
  tiles; an estimate has a drawn grid, no cells.
* `fit` also returns `fits` and `summary`; it needs a board whose device the fit model knows.
* `verify` returns no waveforms (VCD is a CLI/API feature, not part of the service); it has an extra `lint` step and `allRan`; a step that did not run is `notRun`.
* There is no `load_board`: loading is `run_board` with `build` (or `bitstream`), which then runs the golden
  vectors. `try_call` takes `args` or `random`.
* `import_model` needs `calib`, reports the agreement of the integer and float models (and accuracies when labels
  are given), not per-layer accuracy, and has no `definition` parameter (weight-only files are not imported).
