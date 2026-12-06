# Design: the siliconize VS Code extension

Status: this is the design document. The extension built from it is
[Siliconize Studio](https://marketplace.visualstudio.com/items?itemName=hussainak.siliconize-studio)
(`hussainak.siliconize-studio`); where the two differ, the extension's own README is right. Its Python side is
`siliconize serve` and `siliconize doctor`, specified in [SERVICE_PROTOCOL.md](SERVICE_PROTOCOL.md) (that page is the contract; it
lists where it differs from the sketch in 3.1).
The product, the command line and the Python package are all called `siliconize`.

## 1. Goal and non-goals

**Goal.** Let a person write a Python function in VS Code and see, next to the code, what
hardware it becomes: its size, its speed, where each line went, whether the generated design
still equals the Python, and how it runs on a real board. The extension answers "what did my
line of Python cost?" without leaving the editor.

**Principles.**

* **Thin extension, one source of truth.** All compilation, analysis and verification stay in the
  Python package. The extension only starts it, asks questions and draws answers. Whatever the
  extension shows, `siliconize` on the command line can print as JSON; a CI job and the editor
  agree by construction.
* **No second model of the language.** The extension never parses Python for hardware meaning and
  never re-derives widths, delays or resource use.
* **Honest about what was run.** Every result carries its provenance (tool, version, device,
  whether it is a measurement or an estimate). A tick means the check ran and passed; a check
  that was not run is shown as not run.

**Non-goals.**

* Not a general Python language server (use Pylance for completion and type checking).
* Not a general schematic editor, waveform editor or place-and-route GUI. Everything is read-only
  except the source file.
* No cloud service; everything runs on the user's machine.
* No vendor tool is bundled. Vendor flows (Vivado, Quartus, ISE and others) are used if installed.

**Scope.** v1 (v0.1 to v0.3, section 6) covers single-file designs, the open-source flows and
the board runner. Later: multi-file projects with several tops, pin/constraint editing, partial
re-compilation while typing (v1 compiles on demand only), a web version (vscode.dev cannot
run the Python service).

## 2. Features

### 2a. Hardware view

One panel, three linked views over the same design. A tab bar switches the view; the status line
under it is shared.

![Hardware view](images/vscode/hardware_view.svg)

**User story.** "I wrote `acc + a * b`. I open the schematic, see one DSP block feeding an adder
and 20 flip-flops, click the adder, and the editor jumps to line 13. The pink wire is the
critical path, so I know which line limits the clock."

1. **Schematic.** The netlist the synthesis tool produced (Yosys `write_json` after `synth_*`),
   drawn netlistsvg-style: LUT, flip-flop, DSP, RAM and carry-adder blocks with orthogonal wires.
   Blocks and ports sit on a snap grid (16 px) so the drawing is stable between runs; ELK's
   layered layout with orthogonal edge routing does the placement. Modules can be collapsed to a
   single box, buses are drawn as one wire with a width label, and the critical path (from the
   timing estimate, section 5.6) is drawn thicker and coloured. Pan, zoom, search by net name.
2. **Dataflow / FSM.** Drawn from the compiler's own graph and schedule, not from the netlist,
   so it speaks the user's language: operations as boxes, registers as bars, the pipeline
   stages or FSM phases as lanes with their cycle numbers, hardware loops as boxed regions with
   their trip bounds, shared units (a multiplier used by three operations) as one box with the
   operations listed in it. Wires carry the value's bit width.
3. **Device grid.** The FPGA as a tile grid (logic tiles, DSP columns, RAM columns, IO ring)
   with placed cells coloured by kind, and a heat map of utilization per region.
   * iCE40, ECP5 and Gowin: the real placement from nextpnr (read from its written JSON,
     section 5.5).
   * Where no open placer exists (families built only with a vendor tool): a *packed estimate* from the
     fit model (`fit.py`: LUT, flip-flop and carry counts spread over the device's columns in
     proportion). It is labelled "estimate, not a placement" in the view header and in a hatched
     overlay, and cells are not individually clickable.

**Linking.** Every element carries a source reference: a list of `(file, line, column)` ranges.
Click an element and the editor reveals and highlights those ranges; move the cursor in the
editor and the elements that came from that line are highlighted in every open view. An element
produced by several lines (a shared multiplier) lists all of them; an element with no source
(reset logic, board wrapper) is drawn in grey with the label "generated".

### 2b. CodeLens

![CodeLens, hovers and diagnostics](images/vscode/codelens.svg)

Above every function the compiler can take (module-level functions with annotated integer
parameters, `@siliconize.schedule` and `@siliconize.share` functions, generated ML modules):

```
Compile | Simulate | View hardware | View Verilog | Prepare for FPGA   -   42 LUT | 1 DSP | 3 cycles | 50 MHz met
```

* *Compile* runs the front end and writes the build directory.
* *Simulate* compiles and runs the generated testbench against the Python vectors.
* *View hardware* opens (or reveals) the hardware view for this function.
* *View Verilog* opens the generated Verilog beside the source.
* *Prepare for FPGA* builds and verifies the design and opens the hardware view; it loads nothing. (Studio 0.3.0. *Run on FPGA* is no longer a per-function lens: it runs a whole program with `siliconize run`, from the title bar or a lens at the top of the file. Section 2h below describes the original one-click design.)
* The summary appears after the first successful compile and goes grey (stale) when the file is
  edited. Its figures: LUTs (the fit estimate), DSP blocks, latency in cycles (range for loops),
  and whether the timing estimate meets the clock (the board's clock, or 50 MHz by default).
  Clicking the summary opens the hardware view on the resource table.

**Enable for FPGA (built, Studio 0.2.0).** A function that is not hardware yet but has parameters (no types, or plain
`int` / `float` / `list`) gets one lens, *Enable for FPGA*, instead of the entries above. Clicking it sends
`infer_signature` (docs/SERVICE_PROTOCOL.md): the service decides each parameter in the compiler's own order (range
asserts at the top of the body, proven; then the calls the program itself makes, observed by running it as `__main__`
in a child process with no standard input, its output discarded and a 10 second limit; then nothing) and derives the
return type by compiling the function with those types. Studio asks only what is open: a float format (Float32 by
default; Float16, BFloat16, Float64 on request, with the note that hardware rounds in that format, unlike Python's
double) and, for a parameter with no evidence, an input box for its range (`0..255`) or a type (`Float32`). A modal
shows the signature with the evidence per parameter; *Add annotations* applies the service's edits as one
`WorkspaceEdit` (one undo step: the parameter and return annotations, and the `from siliconize import` line, merged
into an existing one), *Cancel* edits nothing. The lenses and the sidebar then show the function as hardware. A function
the compiler cannot take (`input()`, `print`, strings, `try`) is refused with the compiler's reason and its line; a
service without the method gets an *Upgrade siliconize* offer.

**User story.** "I change `range(8)` to `range(16)` and press Compile. The summary changes from
`42 LUT` to `80 LUT` and from `3 cycles` to `5 cycles`, before I open any other window."

### 2c. Diagnostics and hovers

* `CompileError` becomes an error squiggle on the exact line and column (the error already
  carries line, column and message). Compiler warnings become warning squiggles when they carry a
  line; the others (for example the UNPROVEN port widths message) attach to the function
  definition line. `--strict` is a setting that raises warnings to errors.
* **Hover** on a variable or expression: its inferred type and value range
  (`a * b : SInt[16] in [-16256, 16384]`), the bit width the hardware uses, and whether the range
  was proven or inferred from example inputs (UNPROVEN).
* **Hover on a line**: the estimated delay of the logic the line produced and its share of the
  critical path, in the family's delay model.
* A quick fix for the common warning is offered when the compiler can name it (for example wrap
  with `UInt[4](x)`, or annotate the parameter).

### 2d. Verification panel

![Verification panel](images/vscode/verification.svg)

The chain of equivalences the project promises, shown as four steps with a tick, a cross or
"not run":

`Python = IR = RTL simulation = vendor netlist simulation = board`

**User story.** "The netlist check fails for one input. The panel shows the vector (`a=-128,
b=-128`), expected and actual values, and a waveform of the RTL against the netlist with the
first differing cycle marked. I click the failing signal and land on line 13."

* Each step shows what ran (simulator, device family, number of vectors, exhaustive or random)
  and its duration; a step can be re-run alone. Steps that need tools that are not installed are
  shown as "not run: <tool> not found", never as a pass.
* On a mismatch the panel lists failing vectors (first 20), the first differing cycle, and opens
  a VCD view of both models. The VCD comes from the simulator (section 5.7).

### 2e. Board bar

![Board bar](images/vscode/board_bar.svg)

* A status-bar item shows the selected board (from `siliconize --list-boards`, which gives name,
  vendor and build flow); clicking it opens a quick pick. The board is stored in the workspace
  settings.
* *Build* runs the flow for the board (Yosys + nextpnr, or the vendor tool). *Run on board* loads the design
  (the documented loader paths only) and shows the host summary: results matched against the
  Python model, calls per second, frames in flight, link retries. A nonzero retry count is shown
  in amber with the breakdown from the link statistics (CRC error, timeout, out of step).
* Build and run are cancellable. The serial port is opened only for the duration of a run, and
  only by an explicit user action; the extension never probes ports on its own.
* The resource gauge (`LUT 41% | DSP 6/16`) is the fit estimate against the board's device.

### 2f. Generated Verilog beside the source

A read-only editor (a virtual document, `siliconize-verilog:`) opens beside the Python file.
The cursor in one side highlights the matching region in the other, using the same source
references as the hardware view. Statements that came from no line (handshake logic, wrapper)
are not highlighted. The file on disk (`build/<top>.v`) is the same text; the virtual document
only adds the decorations.

### 2g. ML model import

Right-click a `.onnx`, `.tflite`, `.keras`, `.h5` or `.pt2` file in the explorer:
*siliconize: import model*. A small form asks for a calibration data file (`.npy`/`.csv`) and the
output name, then runs the importer (`siliconize.ml`, see docs/ML.md) and opens the generated
Python module next to an **accuracy report**: float accuracy, integer-model accuracy, and a
table per layer. After that the file is an ordinary design: CodeLens, hardware view and
verification all work on it. Today the importer reads ONNX, TFLite, Keras (`.keras`/`.h5`) and
`torch.export` programs; `.pt2` maps to the last. A `.safetensors` file is refused with the reason
(a weight file alone has no architecture: export the model, or use `siliconize.ml.from_torch` in Python). A format the importer does not support
yields its own error text in the panel, not a partial result.

### 2h. Run on FPGA

(Design as first planned. In Studio 0.3.0, *Run on FPGA* runs a whole program through `siliconize run`; the per-function lens is *Prepare for FPGA*.) The fourth CodeLens action. One click takes a function from source to a running board.

**User story.** "I wrote `dot`. I press *Run on FPGA*. The extension builds the bitstream for my
board, loads it, and asks whether to paste a calling snippet. I type `a = [1,2,3]`,
`b = [4,5,6]` into the *Try it* panel and see `32` from Python and `32` from the FPGA, side by
side."

Steps, each one a visible, cancellable stage in a progress notification:

1. **Build** the bitstream for the selected board (the board's own flow from the catalog:
   Yosys + nextpnr for iCE40, ECP5 and Gowin, or a vendor tool where one is required). Cached by content hash (section 3.2): an
   unchanged function is not rebuilt.
2. **Load.** With the board's programmer: `openFPGALoader` for the common boards. A board whose
   catalog entry names a different loader uses that one; this is an implementation detail of the
   entry, not something the user sees. A missing programmer stops the step with the install hint
   (section 4).
3. **Check identity.** The host reads the design hash the board reports and refuses a board whose
   design differs from what the source compiles to now (`DesignMismatch`). Nothing is called on a
   mismatched board.
4. **Offer a snippet and open the *Try it* panel**, below.

**(a) Insert a calling snippet.** The extension offers to *insert* a snippet at the cursor or in
a new file, and it never replaces or edits the user's function: the Python function stays the
golden reference. The snippet uses the existing device API, in which the targets `python`, `ir`,
`sim` and `fpga` share one interface (the host packs and unpacks values, adds a CRC to every
frame, retries, and checks the design hash):

```python
import siliconize.device

with siliconize.device.open("dot.py", target="fpga", port="<serial port>") as fpga:
    y = fpga.dot(a, b)               # one call
    ys = fpga.call_many(batch)       # many calls pipelined over the link
```

Changing `target="fpga"` to `"sim"`, `"ir"` or `"python"` runs the same code on another model,
which is how the user compares them. The port is filled in from the selected board and is shown
for confirmation; it is never guessed by scanning.

![Try it panel](images/vscode/try_it.svg)

**(b) *Try it* panel.** A form with one field per argument (typed with the function's
annotations; out-of-range values are rejected before any call, as `device.open` does), a target
selector (FPGA or simulation, when no board is attached), a *Call* button and a *Random batch*
button. It shows the Python result and the FPGA result side by side, a match tick, and the rate
for a batch (calls per second, frames in flight, link retries).

**The honest limit.** The board is reached over USB serial. Expect on the order of
2,000 small calls per second, however fast the circuit is, and one call costs a round trip. The FPGA wins on batches and streams (`call_many`,
`stream`), where results are pipelined and the design's own throughput counts, not on single
calls. The panel says this next to the rate and does not present a single call as a speed-up.

*Verified on hardware:* the project's hardware regression runs the whole flow (build, load, identity
check, batches) on a real board; the measured rates there are 1,700 to 2,200 small calls per second.

## 3. Architecture

```
 VS Code (TypeScript)                        Python (siliconize)
 +---------------------------+  stdio JSON-RPC  +-------------------------------+
 | extension host            | <--------------> | siliconize serve              |
 |  CodeLens, diagnostics,   |  (LSP framing)   |  compile, analyses, verify,   |
 |  commands, status bar     |                  |  boards, board runner         |
 |  webview host             |                  |  content-addressed cache      |
 +------------+--------------+                  +---------------+---------------+
              | postMessage                                     | subprocess
 +------------v--------------+                  Yosys, nextpnr, Verilator,
 | webviews: hardware view,  |                  Icarus, vendor tools (user's machine)
 | waveform, verification    |
 +---------------------------+
```

* The extension is TypeScript. Webviews are separate bundles (no access to the file system);
  they receive plain JSON from the extension host.
* The service `siliconize serve` is a long-lived process per workspace, speaking JSON-RPC 2.0
  with `Content-Length` framing over stdio (the same framing as LSP, so existing client libraries
  work). Progress and long-running results come as notifications. The extension finds the Python
  with the Python extension's selected interpreter and checks `siliconize --version` against the
  protocol version it needs; a mismatch gives a one-click "update siliconize".
* Open files are sent to the service as buffer contents (`text` + `version`), so unsaved edits
  can be compiled. The service never writes into the source tree; build products go to
  `build/` (setting) or a cache directory.

### 3.1 Message sketch

All positions are 1-based lines and 0-based columns. Every response carries `inputHash` (see
3.2) and `tool` (versions). `ref` is a source reference `{file, line, col, endLine, endCol}`.

```jsonc
// initialize: protocol version, which tools were found
-> {"method":"initialize","params":{"protocol":1,"root":"<workspace>"}}
<- {"result":{"version":"0.1.0","tools":{"yosys":"0.40","nextpnr-ice40":null,"verilator":"5.0",
                                       "iverilog":"12","vivado":null}}}

// compile: front end + scheduling + Verilog; diagnostics even on failure
-> {"method":"compile","params":{"file":"a.py","text":"...","version":7,"top":"mac",
     "options":{"board":"icebreaker","clock":null,"strict":false}}}
<- {"result":{"ok":true,"top":"mac","inputHash":"...","diagnostics":[{"severity":"warning",
     "message":"...","ref":{"file":"a.py","line":15,"col":4,"endLine":15,"endCol":24},
     "code":"overflow"}],
     "summary":{"luts":42,"dsp":1,"ffs":20,"latencyCycles":[3,3],"clockMHz":50,"timingMet":true},
     "functions":[{"name":"mac","ref":{}}],"verilog":{"path":"build/mac.v","map":"build/mac.map.json"}}}
// on error: {"ok":false,"diagnostics":[{"severity":"error",...}]}

// ir_graph: operations and registers, with ranges and widths (dataflow view, hovers)
-> {"method":"ir_graph","params":{"top":"mac","inputHash":"..."}}
<- {"result":{"nodes":[{"id":5,"op":"mul","args":[2,3],"lo":-16256,"hi":16384,"width":16,
      "signed":true,"refs":[{"line":13}],"delayNs":4.2,"unit":"mul0"}],
     "inputs":[],"outputs":[]}}

// schedule: phases, cycle numbers, loops, shared units
<- {"result":{"kind":"fsm","blocks":[{"id":0,"kind":"loop","line":13,"maxTrips":8,
      "cyclesPerIteration":2,"nodes":[5,6]}],"units":[{"name":"mul0","class":"mul","nodes":[5,9]}],
     "nodeCycle":{"5":1,"6":2},"latency":{"min":3,"max":19}}}

// netlist_json: Yosys write_json after synthesis for a family, plus the critical path
-> {"method":"netlist_json","params":{"top":"mac","family":"ice40","inputHash":"..."}}
<- {"result":{"yosys":{},"critical":{"cells":["$abc$12"],"delayNs":9.1}}}

// placement: nextpnr result or the labelled estimate
-> {"method":"placement","params":{"top":"mac","device":"up5k","inputHash":"..."}}
<- {"result":{"kind":"placed","device":{"cols":26,"rows":32,"tiles":[]},
     "cells":[{"name":"...","type":"SB_LUT4","x":3,"y":7,"z":2,"refs":[]}],
     "utilization":{"luts":[41,5280],"dsp":[1,8]}}}   // kind is "placed" or "estimate"

// fit: the LUT estimate for a board's device
-> {"method":"fit","params":{"top":"mac","device":"up5k","inputHash":"..."}}
<- {"result":{"device":"up5k","luts":497,"limit":5280,"enforced":false,"yosysLuts":530}}

// simulate / verify: steps stream as notifications, then the result
-> {"method":"verify","params":{"top":"mac","steps":["ir","rtl","netlist","board"],
     "vectors":1000,"seed":1,"vcd":true}}
<- notification {"method":"verify/step","params":{"step":"rtl","state":"pass",
     "detail":"verilator, 1000 vectors"}}
<- {"result":{"steps":[{"step":"netlist","state":"fail","vectorsRun":32,
     "mismatches":[{"vector":17,"inputs":{"a":-128,"b":-128},"expected":16384,"got":-16384,
                    "cycle":41}],"vcd":"build/mac_netlist.vcd"}]}}

// boards / run_board
-> {"method":"boards"}
<- {"result":[{"name":"icebreaker","title":"iCEBreaker","vendor":"lattice","family":"ice40",
     "device":"up5k","clockHz":12000000,"flow":["icestorm"]}]}
-> {"method":"run_board","params":{"top":"mac","board":"icebreaker","port":"<serial port>"}}
<- {"result":{"matched":4096,"total":4096,"callsPerSecond":1980,"inFlight":64,
     "link":{"retries":0,"crcErrors":0,"timeouts":0,"outOfStep":0}}}

// doctor: toolchain check (new, section 4)
-> {"method":"doctor"}
<- {"result":{"tools":[{"name":"yosys","found":true,"version":"0.40","how":"pip","install":
     "pip install \"siliconize[synth]\""}],"features":[{"id":"schematic","ok":true},
     {"id":"deviceGrid","ok":false,"missing":["nextpnr-ice40"]}]}}

// load_board / try_call (Run on FPGA): identity is checked before any call
-> {"method":"load_board","params":{"top":"dot","board":"icebreaker","port":"<serial port>"}}
<- {"result":{"loaded":true,"designHash":"13e8c7bd0b78c3d0","identityMatches":true}}
-> {"method":"try_call","params":{"top":"dot","target":"fpga","args":[[1,2,3],[4,5,6]]}}
<- {"result":{"python":32,"target":32,"match":true,"ms":0.5}}

// import_model
-> {"method":"import_model","params":{"path":"m.onnx","calib":"calib.npy","out":"m_fpga.py"}}
<- {"result":{"module":"m_fpga.py","report":{"floatAccuracy":0.967,"intAccuracy":0.960,"layers":[]}}}

// cancel (any request id)
-> {"method":"$/cancel","params":{"id":42}}
```

Errors use JSON-RPC error objects with `code` (`compileError`, `toolMissing`, `cancelled`,
`stale`, `timeout`, `boardBusy`) and a human message. A tool that is not installed is an error
of its own kind so the UI can offer the install hint rather than a stack trace.

### 3.2 Caching and cancellation

* **Content hash.** Each analysis is keyed by a hash of (file text and imported local modules,
  top name, options that change the output, tool versions, protocol version). The same key
  names a directory in the cache; compile, netlist, placement and simulation results are stored
  there, so reopening a workspace, switching tabs and undoing an edit are instant. The
  cache is bounded (default 1 GB, least recently used first) and can be cleared from a command.
* **Dependencies between methods.** `ir_graph`, `schedule`, `netlist_json`, `placement` and `fit`
  take the `inputHash` of a prior `compile`; the service rejects an unknown hash with `stale`
  and the extension re-compiles.
* **Cancellation.** `$/cancel` stops the request; the service kills the process groups it
  started (Yosys, simulators, builds) and nothing else. A newer `compile` for the same file
  cancels an older one still running. Board runs are never cancelled by a newer request, only by
  the user.
* **Parallelism.** The service runs independent jobs concurrently (for example the Yosys
  netlist of each family, or RTL and netlist simulations), bounded by the machine's core count.

### 3.3 Rendering libraries

Candidates, with their published licenses. Apache-2.0 compatibility must be confirmed against
the exact version's license file before a dependency is added.

| Need | Candidate | License | Notes |
|---|---|---|---|
| Graph layout (schematic, dataflow) | ELK.js (`elkjs`) | EPL-2.0 | Weak, file-level copyleft; usable as an unmodified bundled dependency with its notice, to be decided (question 1). |
| Alternative layout | dagre | MIT | Simpler; no port constraints, no orthogonal routing. |
| Schematic drawing reference | netlistsvg | MIT | Model for the Yosys JSON to symbol mapping; use as a library or re-implement. |
| Renderer | plain SVG up to a few thousand elements; Canvas 2D (own code) beyond | n/a | Switch by element count; large designs are collapsed by module first. |
| Pan/zoom, selection | d3-zoom, d3-selection | ISC / BSD-3 | Small; no heavy framework needed. |
| Webview UI | Preact or lit | MIT / BSD-3 | Keeps the bundle small. |
| Waveform rendering | WaveDrom (render only) | MIT | Good for short traces. |
| VCD parsing | own parser (a VCD reader is about 200 lines) | Apache-2.0 | Avoids a dependency; traces are streamed from the service in chunks. |
| Full waveform GUI | Surfer (WASM build) | EUPL-1.2 | Strong copyleft family; do not bundle. An "open in external viewer" command is fine. |
| Extension toolkit | `vscode-languageclient`, `vscode-jsonrpc`, `@vscode/test-electron` | MIT | Standard. |

## 4. Toolchain: what must be installed

The extension does not assume any tool is installed. What each feature needs:

| Feature | Needs | How to get it |
|---|---|---|
| Compile to Verilog, diagnostics, hovers, dataflow view | Nothing: pure Python, no dependencies | `pip install siliconize` |
| Simulate, lint, verification (RTL steps) | Verilator, or Icarus Verilog | `pip install "siliconize[sim]"` (the `verilator` wheel); Icarus is a system package |
| Schematic view, resource counts, fit estimate (LUT figure in the CodeLens) | Yosys | `pip install "siliconize[synth]"` (`yowasp-yosys`: WebAssembly, no native install) |
| Device grid (placement) | nextpnr for the family | `pip install "siliconize[place]"`: `yowasp-nextpnr-ice40`, `yowasp-nextpnr-ecp5`, `yowasp-nextpnr-himbaechel-gowin` |
| Open-source bitstreams (iCE40, ECP5, Gowin) | the same nextpnr packages, plus the packers | `yowasp-icepack`, `yowasp-ecppack`; `apycula` (`gowin_pack`) for Gowin; all in `[place]` |
| Load a board | the board's programmer (openFPGALoader for the common boards); the design host link needs `pyserial` | `pip install "siliconize[boards]"`; openFPGALoader below |
| Vendor flows (Vivado, Quartus, ISE, ...) | the vendor tool | Cannot be auto-installed (licences, size). Detected if present; otherwise the feature says how to get it. |

**openFPGALoader.** A PyPI package `openfpgaloader` exists (checked: version 1.1.1.0, Apache-2.0).
It is a third-party wrapper, not published by the openFPGALoader project: it ships the native
binary in platform wheels (Linux x86-64, macOS arm64, Windows x86-64 at the time of checking) and
exposes it as the command `openfpgaloader-cli`, a pass-through to openFPGALoader's own options. It
is therefore usable as an optional convenience in `[boards]` on those platforms, but the design
must not depend on it: the loader lookup prefers a system `openFPGALoader` on `PATH`, then
`openfpgaloader-cli`. USB access rules (udev on Linux, drivers on Windows) are not installed by
either route and are shown as a separate "needs permission" row by the check.

**Toolchain check.** On first use (and from a command) the extension runs `siliconize doctor`
(new, section 5.10), which reports for each tool: found or not, version, where, and for each
feature whether it is available. The extension shows the result as a table, for example:

```
Feature                 Status     Needs
Compile, diagnostics    ready      -
Simulate, lint          ready      verilator 5.0
Schematic view          missing    yosys          [Install: pip install "siliconize[synth]"]
Device grid (ice40)     missing    nextpnr-ice40  [Install: pip install "siliconize[place]"]
Build for <your-board>   missing    vivado         [How to get it]
```

It offers a one-click install of the pip-installable open-source tools into the user's chosen
environment (it shows the exact command first and never uses `sudo`). Proposed extras in
`pyproject.toml`: `sim` (`verilator`), `synth` (`yowasp-yosys`), `place` (the YoWASP nextpnr
and pack packages, `apycula`), `boards` (`pyserial`, `openfpgaloader`) and `all`; the existing
`tools` extra stays as the union of what the test suite needs. Tools that cannot be installed this
way (Vivado, Quartus, ISE, system Icarus) get a link and a one-line instruction.

**Graceful degradation.** A missing tool disables only the views and actions that need it. The
CodeLens action or tab stays visible but greyed, with a message such as "Schematic view needs
Yosys: install" and a button; it never produces an error dialog or a stack trace. The service
reports the missing tool with the `toolMissing` error code and the feature id, and the
verification panel shows "not run: <tool> not found" for the affected steps.

## 5. Compiler prerequisites

Read from the current code. Sizes are rough estimates for one developer, tests included.

**5.1 Source lines on IR nodes. Done.** `ir.Node.src` is a sorted tuple of distinct
`(file name, line)` pairs. The front ends set the current references per statement and expression
(`Compiler.at`, an `ir.source` context), so no lowering helper signature changed; a node that
`Graph._cse` or a simplification hands out again gains the current references (`Node.cite`). An
inlined helper's nodes carry the helper's line and the call's line (also `yield from` helpers of
cycle-level designs, from any file); if-conversion multiplexers carry the `if` line; the hardware
loop's registers carry the loop line. The passes that copy or replace nodes (scheduling phases and
phase registers, RAM conversion, pipelining) give the new node the references of the one it
implements. The emitters append `// a.py:13` (ranges `3-5`, at most six items per file) to every
line that implements a node: wires, register declarations and updates, output assignments, RAM
ports, shared units. `scripts/snapshot_verilog.py --ignore-src-comments` compares outputs without
them. Still missing: warnings in a structured `{message, ref}` form (they are text).

**5.2 Verilog name and line map. Done (as an API).** `siliconize.srcmap.mapped(emitter, ...)`
returns the emitter's text and a list of `SourceRef(line, name, src)`; `srcmap.design_map(graph,
compiler, source_name, clock, board)` does it for the `.v` file exactly as the command line writes
it, and `CompiledFunction.source_map()` for `CompiledFunction.verilog`. It is built from markers the
emitters write next to each comment (removed before the text leaves the compiler), not by reading
comments back. No sidecar `.map.json` is written yet; serving the list as JSON is the service's
job. Yosys keeps the Verilog position of each cell in its `src` attribute, so Verilog position to
Python line closes the loop for the netlist with no change to the synthesis tools.

**5.3 JSON export of IR, schedule and fit. Done (service methods `ir_graph`, `schedule`, `fit` in siliconize/serve.py).** Original analysis: `--dump-ir` prints text
(`Graph.dump`, `ScheduledGraph.describe`/`dump`); the board layout is JSON already
(`*_board.json`), but there is no machine-readable IR, schedule or resource report, and
`fit.Fit` only has `summary()`. Add `to_dict()` for `Graph` (nodes with op, args, range, width,
refs), `ScheduledGraph` (blocks, units, node cycles, latency bounds, phase registers), the
pipeline plan (stage per node) and `Fit`, and a `--json` switch that prints one document.
Reuse existing data; no new analysis. **Size: medium, about 1 week.**

**5.4 Yosys JSON netlist step. Done (service method `netlist_json`).** Original analysis: `tools.synthesize` runs
`read_verilog; synth_<target>; stat`, and `vendors/yosys_netlist.synthesize_netlist` writes a
Verilog netlist for simulation; neither writes JSON. Add `write_json` to the same scripts (one
command) for the families already supported, keeping the `src` attributes. **Size: small,
2 to 3 days.**

**5.5 Placement. Done (service method `placement`).** Original analysis: nextpnr is already driven by `vendors/flows.py` for iCE40,
ECP5 and Gowin (`nextpnr-ice40`, `nextpnr-ecp5`, `nextpnr-himbaechel`); there `--json` is the
*input* netlist. For the view we need the placed design (nextpnr `--write`, which adds cell
placement attributes) and the device geometry from the chip database. For families that only a
vendor tool builds (for example Spartan-6 and Artix-7) there is no open placer in the current flows, so the grid uses a packed estimate
from the `fit.py` coefficients; Spartan-6, ECP5, Artix-7 and MAX 10 (against Quartus) are calibrated, other families would be marked
"not calibrated". **Size: medium for the nextpnr readers (about 1 week for three families),
small for the estimate (2 to 3 days).**

**5.6 Per-line delay and critical path. Done (`delayNs` per node and `critical` in the service results).** Original analysis: `scheduling._delay` and `_path` and
`timing.py` give per-node delays and path delays from a family model, and pipelining already
reports timing warnings. Export the per-node delay and the longest path (node ids); needs 5.3.
**Size: small, 2 to 3 days.**

**5.7 VCD dump. Done (`--vcd`, `simulate(..., vcd=True)`, `CompiledFunction.simulate`).** Whole-run dump (cut at 64 MiB), not a window; RTL simulations only, the vendor-netlist simulation has no switch yet. Original analysis: no `$dumpfile`/`$dumpvars` exists anywhere in the package, and the
generated testbench (`testbench.py`) does not dump. Add a testbench option that dumps
`$dumpfile`/`$dumpvars`, limited to a window around the failing vector so files stay small;
the vendor-netlist simulation (`yosys_netlist._simulate`) needs the same switch, and Verilator
needs `--trace`. **Size: small to medium, 3 to 5 days.**

**5.8 `siliconize serve`, structured diagnostics, caching. Done (siliconize/serve.py; designs are cached by `inputHash`).** Original analysis: The CLI prints text and
returns an exit code; `cli.main()` is one long function that writes files and prints. Refactor
its body into callable steps (compile, write files, simulate, synthesize, fit) that return
objects, and call them from both `main()` and the service. The content-hash cache is new
(build output is already deterministic). **Size: medium to large, 1.5 to 2 weeks, partly
overlapping 5.3.**

**5.9 Smaller items.** `--list-boards --json` (today `boards.describe` returns text); the host
summary as data (`Board.stats` has the counters, the text comes from `summary()`); a
non-interactive board run entry point that takes the serial port as a parameter (the extension
never guesses a port); the ML importer's accuracy report as data (`siliconize.ml` returns a
`QuantizedModel`; the accuracy table is printed by scripts, not returned). **Size: small,
3 to 4 days in total.**

**5.10 `siliconize doctor`. Done (siliconize/doctor.py; the extras `sim`, `synth`, `place`, `boards`, `all` are in `pyproject.toml`).** Original analysis: A command that finds each tool the package can use
(`tools.find_verilator`, `find_iverilog`, `find_yosys`, the nextpnr and pack tools used by
`vendors/flows.py`, the loaders, vendor tools), reports version and path, maps tools to
features, and prints text or `--json`. The lookup functions already exist per tool; the new part
is one table and the report. Also add the install extras (`sim`, `synth`, `place`, `boards`,
`all`) to `pyproject.toml`. **Size: small, 2 to 3 days.**

**5.11 `@siliconize.hardware(board="<your-board>")`. Done (siliconize/hardware.py).** A decorator for
the user's own function. A call goes to the FPGA when a board that holds exactly this design
(the same design hash `device.open` checks) is connected; otherwise the call runs the plain
Python function and prints a one-line notice once. The original stays available as `dot.python`,
so the golden model is never hidden. It reuses `device.open(..., target="fpga")` and the
identity check in `host`; the new work is port discovery (limited to serial devices with the
board's USB identifiers; an explicit `port=` or environment setting wins; never a scan of
unrelated ports and never a bootloader command), a lazy open that closes cleanly at exit, and
the fallback. The extension's snippet does not use it; it is for users who want a function that
is transparently accelerated. **Size: small to medium, 3 to 5 days, tested on the simulated
board (`port="sim"`).**

Total compiler-side work is roughly 7 to 9 weeks for one developer. Items 5.1, 5.3 and 5.8 are
critical and block every view.

## 6. Milestones

**v0.1: editing loop and schematic.** The toolchain check (`siliconize doctor`, extras, greyed
features), CodeLens (Compile, Simulate, View hardware, summary),
diagnostics (errors and warnings with line and column, strict setting), generated Verilog side
by side with highlighting, and the schematic view with source linking and critical path. Needs
5.1 to 5.4, 5.8 and 5.10 (cache can follow: compile on demand first). Exit criterion: every example in
`examples/` gives a correct summary and a schematic whose element count equals the Yosys cell
count.

**v0.2: understanding and trust.** Dataflow/FSM view, hovers (widths, ranges, delays),
verification panel with the equivalence chain, board bar (picker, build, run, host summary),
*Run on FPGA* (build, load, snippet insertion, *Try it* panel), the content-hash cache and
cancellation. Needs 5.3, 5.6, 5.9. The `@siliconize.hardware` decorator (5.11) can ship in the
package at any time and is not a dependency of the extension.

**v0.3: device and detail.** Device grid (nextpnr placement, labelled estimates), waveform view
from VCD for a failing check, ML model import with the accuracy report. Needs 5.5, 5.7.

**v1.0.** Marketplace release, documentation, settings, a stable protocol version.

### Testing

* **Service unit tests (Python, pytest, parallel with `-n`).** Every method is called directly
  with fixtures and compared to golden JSON: compile of all examples, error positions for every
  `CompileError` kind in the test suite, schedule/IR export equal to the text dump, cache hits
  and invalidation, cancellation leaving no stray subprocess, stale-hash handling. A consistency
  test checks the line map (each `refs` entry points to a line that holds the operator in
  question).
* **Protocol tests.** A recorded session (requests and responses) is replayed against the
  service in CI; the TypeScript client is tested against a fake service using the same fixtures.
* **Webview snapshot tests.** The three views are rendered headlessly (Playwright, or jsdom plus
  the SVG serializer) from fixed JSON and compared as SVG snapshots; the layout is deterministic
  (ELK with fixed options and the snap grid), so snapshots are stable. Interaction tests drive
  click-to-source and cursor-to-highlight through the message layer.
* **Extension integration tests.** `@vscode/test-electron` opens a workspace, runs the commands
  and checks diagnostics, CodeLens text and the Verilog document.
* **Board tests** use the existing UART-level board simulation and a fake transport; the real
  board is exercised by hand before a release, never in CI.
* Tests of tool-dependent features skip with an explicit reason when the tool is missing; they
  never pass silently.

## 7. Open design questions

1. **Layout license.** Is ELK.js (EPL-2.0, file-level copyleft) acceptable to bundle in an
   Apache-2.0 project, or should the extension use only MIT/BSD/Apache layout code (dagre, own
   layered layout), at a cost in schematic quality?
2. **Repository.** Keep the extension in this repository (one release train, shared protocol
   schema) or in its own (independent releases, TypeScript tooling out of the Python repo)?
3. **Compile trigger.** On save only, on demand only, or as you type with a debounce? Larger
   designs take seconds to minutes with Yosys, which suggests on save plus a fast "check only"
   path that stops after the front end.
4. **Python discovery.** Require `siliconize` in the workspace interpreter, or offer a private
   environment managed by the extension? Which minimum Python version?
5. **Vendor tools.** Detect and use an installed Vivado, Quartus or ISE, or limit v1 to the open
   flows? Who maintains any container-based path for users?
6. **Device grid for closed flows.** Is a clearly labelled estimate acceptable for Spartan-6 and
   Artix-7, or should the grid wait for a real placement (for example parsed from the vendor
   tool's reports)?
7. **Line comments in generated Verilog.** May the generated Verilog gain `// a.py:13`
   comments (a one-time change to every snapshot), or must it stay as it is with the map only
   in a sidecar file?
8. **Board safety.** After the first time, may "run on board" start without a confirmation
   prompt? Should the extension refuse to open a serial port that another program holds?
9. **Waveform viewer.** Own minimal VCD view, WaveDrom-based, or only "open in the user's
   external viewer"?
10. **ML import limits.** Which formats are required at v0.3? A bare `.safetensors` file needs a
    model definition. Should calibration data be mandatory?
11. **Telemetry.** None is assumed; confirm.
12. **Decorator.** Is `@siliconize.hardware(board=...)` wanted in the library (5.11)? If the
    board is absent, is a one-line notice the right behaviour, or should it be an error by
    default and a fallback only with an option?
13. **Extras and installs.** Are the proposed extras (`sim`, `synth`, `place`, `boards`, `all`)
    the right split? May the extension run `pip install` into the user's environment after one
    click, or only show the command?
14. **openFPGALoader.** Depend on the third-party `openfpgaloader` wheel as an optional extra,
    or require a system install only? Which boards are in scope for *Run on
    FPGA* in v0.2 (those the project can test on hardware)?
15. **Honest rates.** Should the *Try it* panel withhold a speed comparison below some number of
    calls, to avoid a misleading "FPGA is slower" impression from single calls?
16. **Name and branding.** Marketplace identifier, publisher and icon.
