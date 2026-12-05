# Portability: does the generated Verilog work on every FPGA?

siliconize promises that the core design it generates (`<name>_comb` and `<name>`) works with
every vendor's synthesizer and behaves exactly like the Python function. A promise like that
needs evidence, and we can only run some of the tools locally. This page lists what is
checked, with which tools, for which device families, and what is **not** verified.

Everything here runs in the test suite (`tests/test_portability.py`), the whole netlist matrix
included (every representative design on all 18 families; the full suite was measured at ~47 min on
6 workers with it, ~38 min without). For a quick run with a representative netlist subset only:

    SILICONIZE_FULL_MATRIX=0 pytest tests/test_portability.py

From the command line:

    python -m siliconize design.py --portability                # subset lint + every front end
    python -m siliconize design.py --netlist yosys-<family>     # e.g. yosys-xc7, yosys-ice40up, yosys-cyclonev
    python -m siliconize design.py --netlist ise                # Xilinx XST (ISE 14.7 in Docker)
    python -m siliconize design.py --netlist quartus            # Intel Quartus synthesis (MAX 10), Intel's cell models

## The three layers of evidence

1. **Portable subset (static lint).** `siliconize.portability.lint_portable` checks the generated
   text against the rules below. It runs on **every** design in the test suite (108 designs:
   `tests/programs.py`, `tests/seq_programs.py`, `tests/fixed_programs.py`, `tests/sched_programs.py` and five
   reference examples).
2. **Every available front end, strictest mode.** The same 108 designs are parsed and
   elaborated by:
   * Verilator `--lint-only -Wall --default-language 1364-2001` (no warnings allowed);
   * Icarus Verilog `-g2001 -Wall` (no warnings allowed);
   * Yosys `read_verilog -noautowire` (Verilog-2005 mode, no `-sv`), `hierarchy -check`,
     `proc`, then an assertion that there are **no latches, no tri-state buffers and no
     asynchronous flip-flops**, plus `check -assert` (no multiple drivers, no combinational
     loops, no undriven wires).
3. **Gate-level netlists simulated against Python.** The circuit a synthesizer actually built
   is simulated with that family's cell models, using the same generated self-checking
   testbench and the golden vectors computed by running the Python function:
   * **Yosys, 18 device families** (`siliconize.vendors.yosys_netlist`): `synth_<family>` maps
     the design onto the family's real primitives (LUTs, carry chains, flip-flops, DSP
     multipliers), `write_verilog -noattr` writes the netlist, and Icarus (or Verilator, see
     below) runs it with the Yosys `cells_sim.v` models. A netlist that still contains
     generic `$` cells, or uses a cell whose model is only a black box, is rejected.
   * **Xilinx ISE 14.7 / XST** (`siliconize.vendors.ise`), a real vendor tool: XST synthesizes,
     `netgen` exports the netlist, and it is simulated with Xilinx's own UNISIM models.

Vectors: exhaustive when the inputs have 16 bits or fewer (e.g. 65536 for `add`), otherwise
corner cases plus random values. For multi-cycle designs with an exhaustive input space
(e.g. `gcd`, up to 256 cycles per call) the netlist checks use a fixed sample of 2002 vectors
including both ends of the input space, because gate-level simulation of all 65536 is slow.

## What is verified (tool × family × design)

### Yosys netlists, 15 representative designs × 18 families

| family | add | neuron | fixed_neuron | gcd | neuron_array | mixed | early_return | div_const | div_var | div_wide | shift_var | rom_big | table_2d | index_write | sort4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xc7 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| xc6s | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| xcup | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| ice40 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| ice40up | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| ecp5 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| machxo2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| nexus | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| gowin | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| cycloneive | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| cyclone10lp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| cyclonev | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ᵇ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| efinix | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| polarfire | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| sf2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| gatemate | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| anlogic | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| quicklogic | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

Result (Yosys 0.71, Icarus 12.0, Verilator 5 (pip `verilator`), 2026-11-26): **269 of 270 pass**; the one failure is Yosys bug 3 below.

The sign-extension repro (`y = 3*a - 2*b`, all 65536 inputs) through all 18 families: the canonical signed form siliconize emits passes on **18/18**; the hand-replicated form fails on xc7 and xc6s (Yosys bug 2) and passes on the other 16.

✅ every vector matched Python. ❌ᵇ a **known tool bug** (marked `xfail(strict=True)` in the
tests; see "Tool bugs found" below). Nothing fails for a reason in siliconize.

Families, devices and how each is checked:

| `--netlist` | Vendor | Devices | Yosys flow | DSP | Simulator | Model fixes |
|---|---|---|---|---|---|---|
| `yosys-xc7` | AMD Xilinx | 7-series: Artix-7, Kintex-7, Zynq-7000 (DSP48E1) | `synth_xilinx -family xc7` | yes | Icarus |  |
| `yosys-xc6s` | AMD Xilinx | Spartan-6 (DSP48A1) | `synth_xilinx -family xc6s` | yes | Icarus |  |
| `yosys-xcup` | AMD Xilinx | UltraScale+ fabric (CARRY8, LUT6) | `synth_xilinx -family xcup -nodsp` | no | Icarus |  |
| `yosys-ice40` | Lattice | iCE40 HX/LP (iCEstick) | `synth_ice40` | no | Icarus |  |
| `yosys-ice40up` | Lattice | iCE40 UltraPlus (SB_MAC16), e.g. iCEBreaker | `synth_ice40 -dsp` | yes | Icarus |  |
| `yosys-ecp5` | Lattice | ECP5 (ULX3S, OrangeCrab) | `synth_ecp5 -nodsp` | no | Icarus |  |
| `yosys-machxo2` | Lattice | MachXO2 | `synth_lattice -family xo2` | no | Icarus |  |
| `yosys-nexus` | Lattice | Nexus: CrossLink-NX, Certus-NX | `synth_nexus` | yes | Icarus |  |
| `yosys-gowin` | Gowin | GW1N/GW2A (Tang Nano) | `synth_gowin -nodsp` | no | Verilator |  |
| `yosys-cycloneive` | Intel (Altera) | Cyclone IV E (DE0-Nano) | `synth_intel -family cycloneive -nobram` | no | Icarus | `dffeas` |
| `yosys-cyclone10lp` | Intel (Altera) | Cyclone 10 LP | `synth_intel -family cyclone10lp -nobram` | no | Icarus | `dffeas` |
| `yosys-cyclonev` | Intel (Altera) | Cyclone V (DE10-Nano, DE1-SoC) | `synth_intel_alm -family cyclonev -nobram` | yes | Icarus |  |
| `yosys-efinix` | Efinix | Trion | `synth_efinix -nobram` | no | Icarus |  |
| `yosys-polarfire` | Microchip | PolarFire | `synth_microchip -nodsp` | no | Verilator | `SLE` |
| `yosys-sf2` | Microchip | SmartFusion2 / IGLOO2 | `synth_sf2` | no | Verilator | `SLE` |
| `yosys-gatemate` | Cologne Chip | GateMate | `synth_gatemate -nomx8` | yes | Icarus | `CC_MULT` |
| `yosys-anlogic` | Anlogic | Eagle (Sipeed Tang) | `synth_anlogic` | no | Icarus |  |
| `yosys-quicklogic` | QuickLogic | K6N10F eFPGA | `synth_quicklogic -family qlf_k6n10f` | yes | Icarus |  |

"DSP" means multipliers were mapped onto (and simulated as) the family's DSP blocks; the test
`test_dsp_families_really_use_dsp_blocks` makes sure those families really use them.
Elsewhere multipliers are LUTs and carry chains, either because the family has no DSP blocks
that Yosys maps to or because Yosys ships only black-box stubs for them (ECP5 `MULT18X18D`,
Gowin `MULT9X9`/`MULT18X18`, PolarFire `MACC_PA`, UltraScale+ `DSP48E2`), so those use
`-nodsp`. Block RAMs are disabled (`-nobram`) for Cyclone IV E/10 LP/V and Efinix, whose RAM
models are black boxes or not legal Verilog.

### Xilinx ISE 14.7 / XST (Spartan-6, `xc6slx9-2-tqg144`) with UNISIM models

All pass:

* the representative set in `tests/test_compiler.py::test_ise_netlist_matches_python`
  (neuron, fixed_neuron, mixed, early_return, div_const, div_var, div_wide, shift_var,
  rom_big, table_2d, index_write, sort4, gcd, neuron_array);
* plus, in `tests/test_portability.py`: add, big (40×40-bit multiply), div_signs, powers,
  isqrt and mac (multi-cycle), fx_round_modes (fixed point);
* plus the sign-extension repro below (canonical form passes; the replicated form is the
  known XST bug).

The hardware-regression board (a Spartan-6, see [HW_RESULTS.md](HW_RESULTS.md)) runs neuron, fixed_neuron and gcd with every vector matching
(see [HW_RESULTS.md](HW_RESULTS.md)).

### Front ends

Verilator 5, Icarus Verilog 12 (`-g2001`) and Yosys 0.71 `read_verilog` accept all 68
designs with no warnings, and Yosys finds no latch, tri-state or asynchronous flip-flop in
any of them.

## What is NOT verified

* **Vendor synthesizers other than XST, Vivado (Artix-7) and Quartus Prime (MAX 10) are not installed here:**
  Lattice Diamond and Radiant, Gowin EDA, Microchip Libero SoC, Efinix Efinity. For
  their families we verified the *Yosys* mapping onto the same primitives, not what the
  vendor tool builds. The portable-subset rules are what makes the vendor tools likely to
  agree; the XST case shows that a vendor tool can still get valid Verilog wrong, so each
  vendor flow should get a netlist check (as `--netlist ise` and `--netlist quartus` do) when its tool is available.
* **No timing.** These are zero-delay functional simulations. Timing closure is checked separately (docs/TIMING.md).
* **Place and route and bitstreams.** Bitstreams for iCE40, ECP5 and Gowin boards are built with nextpnr
  (`tests/test_boards.py`) but not loaded on hardware; only the reference board (Mojo V3) has been tested on silicon.
* **Yosys cell models are themselves only models.** We found and corrected two wrong ones
  (below); others may be wrong in ways these designs do not exercise. The XST check uses the
  vendor's own UNISIM models, the strongest evidence here.
* **Verilator-simulated families** (Gowin, PolarFire, SmartFusion2) are 2-state: an X that
  reaches an output would read as 0 instead of failing. Icarus (4-state) is used everywhere
  else.
* Block RAMs on Cyclone IV E/10 LP/V and Efinix, and DSP blocks on ECP5, Gowin, PolarFire and
  UltraScale+, are not exercised (see above).

## Tool bugs found

All of these are bugs in the tools, not in siliconize's output. Each has a minimal exhaustive
reproduction in `tests/test_portability.py`.

### 1. Xilinx XST 14.7 drops hand-replicated sign bits (DSP48A1) — real silicon

`test_xst_sign_extension_miscompile`: `y = 3*a - 2*b` for `a, b: SInt[8]`, all 65536 inputs.

```verilog
// "replicated" form (what siliconize emitted before commit 3b535b2): 32768/65536 wrong after XST
wire [9:0]  p = 10'd3    * {{2{a[7]}}, a};
wire [9:0]  q = 10'd1022 * {{2{b[7]}}, b};
wire [11:0] y = {{2{p[9]}}, p} + {{2{q[9]}}, q};
// canonical signed form (what siliconize emits now): 65536/65536 correct
wire signed [9:0]  p = 10'sd3 * a;
wire signed [9:0]  q = -10'sd2 * b;
wire signed [11:0] y = p + q;
```

Both forms are correct Verilog (Icarus and Verilator RTL simulation agree with Python on
every input). XST merges the multipliers and the adder into DSP48A1s and loses the sign
extension of the truncated products. This caused the neuron failures on the reference board
(256 of 1512 wrong) and is why siliconize never writes sign extension by hand.

### 2. Yosys `synth_xilinx` has the same bug (xc7 DSP48E1, xc6s DSP48A1)

`test_sign_forms_in_yosys[replicated-xc7|xc6s]`: the same replicated form, 32768/65536
wrong, confirmed with both Icarus and Verilator. Stopping `synth_xilinx` at each step
(`-run :<label>`) and simulating the partial netlist with Yosys' `simlib`/`simcells` shows it
correct after `coarse` and wrong once `map_dsp` has run. The DSP packer feeds
`A = {8'h00, sext10(a)}`, `B = 3` and absorbs `{{2{p[9]}}, p} + q` into the post-adder,
using the DSP's full-width product bits 11:10 where p's sign bit belongs. Other families
(including LUT-only Xilinx `-nodsp`) get it right. siliconize is not affected: it never emits
this form, and the portable-subset lint rejects it.

*Fix (upstream Yosys):* when absorbing an adder into the DSP post-adder, the packer must check
that the multiplier output is used at its full product width, or sign-/zero-extend the
truncated product correctly.

### 3. Yosys `synth_intel_alm` (Cyclone V) loses multiplier signedness — affects siliconize output

`test_cyclonev_unsigned_multiply_miscompile`: siliconize emits `b * 171` (`b: UInt[9]`) as
`$signed({1'b0, b}) * 9'shab`, which is correct. Yosys narrows the operand to an unsigned
9-bit value and maps it to a `MISTRAL_MUL9X9` with `A = b`, but
`techlibs/intel_alm/common/dsp_map.v` does not pass `A_SIGNED`/`B_SIGNED` on to the
primitive, whose default is signed. Every `b >= 256` is read as negative: 256 of 512 inputs
wrong (e.g. 256 * 171 gives 87296 instead of 43776). Confirmed with both Icarus and
Verilator. The siliconize design `div_const` (division by constants, which multiplies by a
reciprocal) fails on Cyclone V for this reason (512/1024 wrong); other families pass.

*Fix (upstream Yosys):* pass `A_SIGNED`/`B_SIGNED` through `dsp_map.v` (and set the DSP's
signedness configuration accordingly), or extend unsigned operands by one bit before
choosing the 9/18/27-bit multiplier. *Workaround until then:* `synth_intel_alm -nodsp` for
Cyclone V builds with Yosys. Quartus is a different tool and is not known to be affected.
siliconize's emission is not at fault and is not changed.

### 4. Wrong Yosys cell simulation models (corrected locally, simulation only)

`siliconize.vendors.yosys_netlist.MODEL_FIXES` replaces these modules when simulating; the
synthesized netlists are unchanged:

* `dffeas` (Cyclone IV E, Cyclone 10 LP): the model ignores `ena`, so every enabled
  flip-flop loads on every clock and every FSM (e.g. gcd) mis-simulates (1972/2002 wrong).
* `SLE` (PolarFire, SmartFusion2): the latch branch assigns the flip-flop register, which
  makes the flip-flop transparent while `CLK` is high.
* `CC_MULT` (GateMate): the product is computed in `always @(*)`, which only runs when an input
  changes. A testbench that drives its first vector at time 0 races with the start of that process,
  so `P` stays `x` until some input changes. This was the "x on the 8-term dot product": vector #0
  only (every later vector changes the inputs), reproduced with one cell:
  `reg signed [7:0] a=3, b=-5; CC_MULT #(.A_WIDTH(8),.B_WIDTH(8),.P_WIDTH(16)) m(.A(a),.B(b),.P(p));`
  prints `p=x` at #1 and is right after `a` changes. Not our Verilog (the RTL and the netlist
  structure are right); the replacement model uses `assign P = A * B`, and the dot product netlist
  then matches all 812 vectors. Other designs passed only because their first vector arrived later.

Other Yosys model problems, avoided rather than fixed: black-box-only DSP and RAM models
(listed above); the Cyclone V M10K model (non-constant part select) and the Efinix
`EFX_RAM_5K` model (overridden localparams) are not legal Verilog; `synth_intel -family
cycloneive` fails on ROMs (`Can't find object for defparam INIT` in `brams_map_m9k.v`).

### 4b. Yosys `synth_microchip` (PolarFire) crashes in ABC on the gcd FSM

Since back-pressure support (the FSM's `in_ready` and `out_valid` now also depend on
`out_ready`), YoWASP Yosys 0.71 `synth_microchip -nodsp -top gcd` aborts inside ABC with a wasm
`unreachable` trap, with and without `-noabc9`. It is a tool crash, not wrong hardware: the same
Verilog passes Verilator, Icarus, the XST netlist and the Yosys netlists of every other family.
Recorded as a strict xfail (`tests/test_portability.py::KNOWN_FAILURES`); not reported upstream yet.

### 5. Simulator problems

* **Icarus Verilog 12.0** aborts in its code generator
  (`t-dll-api.cc:1785: ivl_nexus_ptrs: Assertion 'net' failed`) on the Gowin netlist of
  fixed_neuron (reduced: two Gowin `ALU` cells chained through partly implicit nets, with
  the unmodified `gowin/cells_sim.v` ALU model; `iverilog -tnull` accepts it), and gives a
  wrong result for the Gowin netlist of the replicated-sign design (126 instead of -386 for
  a = -128, b = 1) where Verilator and a Yosys SAT evaluation of the same netlist both give
  the right answer. Gowin netlists are therefore simulated with Verilator.
* The Microchip `CFG*`/`ARI1` LUT models are X-pessimistic (`INIT >> {D, C, B, A}` gives X
  if any input is X, even one the function ignores). Registers that are don't-care until
  loaded (normal in siliconize's FSMs, and harmless in hardware, where flip-flops power up to a
  defined value) then hang a 4-state simulation, so PolarFire/SmartFusion2 use Verilator.
* The pip `verilator` package leaves `CFG_CXXFLAGS_PCH_I` empty, which breaks the C++ build
  of large models (`Vtb__pch.h.fast: linker input file not found`). The netlist check passes
  `-MAKEFLAGS CFG_CXXFLAGS_PCH_I=-include`. `siliconize.tools.simulate` has the same problem for
  very large RTL designs.

## Portable-coding rules (enforced by `lint_portable`)

Each rule exists because some tool mishandles, ignores, or rejects the construct.

| Rule | Why |
|---|---|
| Verilog-2001 only: no SystemVerilog keywords (`logic`, `always_ff`, `int`, ...), operators (`++`, `+=`), or unbased literals (`'0`) | XST, older Quartus/Diamond and Yosys without `-sv` reject them; Icarus `-g2001` and Verilator `--default-language 1364-2001` check it. |
| **No hand-replicated sign bits** `{n{x[msb]}}`; every operand is a signed expression and widening is left to Verilog's signed context extension | XST *and* Yosys' Xilinx DSP packing miscompile the replicated form (bugs 1 and 2, proven exhaustively). The canonical form passes every tool and family. |
| Wires are declared with their true signedness; truncation only by assignment to a narrower wire | Keeps the signed/unsigned expression rules out of play; one meaning in every tool. |
| No `initial` blocks or register initial values in the core | ASIC-style and some FPGA flows ignore initial values; resets are explicit. (FSM registers that are don't-care until loaded have no reset by design.) |
| One clock, rising edge only; synchronous, active-high reset; no asynchronous resets | Every family has synchronous-reset or clock-enable flip-flops; the contract is the same on every board. |
| No latches: combinational `always @(*)` only, with blocking assignments, and every `case` has a `default` | Latches are slow, badly supported (some families emulate them) and a classic simulation/synthesis mismatch. Yosys asserts none are inferred. |
| Clocked blocks use only non-blocking assignments | Avoids simulation races and simulation/synthesis mismatches. |
| No tri-states, `inout`, wired nets, `z` literals | Tri-states only exist at device pins; internal ones are emulated differently per vendor. |
| No `casex`/`casez`, delays (`#n`), system tasks other than `$signed`/`$unsigned` | X/Z matching and delays are simulation-only and differ between simulation and synthesis. |
| No vendor primitives or external modules in the core; no `generate`, `function`, `task`, `defparam` | Portability (no vendor library), and a small subset every front end handles identically. Vendor/board specifics live in the board layer. |
| `` `default_nettype none `` | Implicit nets hide typos; every tool honours it. |
| No `/` or `%` operators: division is a reciprocal multiply (constants) or an explicit array divider | Many synthesizers reject or badly implement `/`; siliconize's divider has exact Python floor semantics. |

### Verilator 5.49 (--timing): wrong combinational results with a rising-edge testbench block

`tests/programs.py:sort4` (a combinational sorting network into an output register) simulated wrongly in Verilator (41568 of 65536 vectors) when the testbench had an `always @(posedge clk)` watchdog; with the same block on `negedge`, without it, in Icarus, and on the reference board (65536/65536) the design is correct. The generated testbenches act on the falling edge only. Not reduced further or reported upstream yet.

### XST 14.7: stale sum from an inferred multiply-accumulate (fixed in the scheduler)

When an accumulator sum `acc + a*b` (a loop register plus a product) is also used by other logic, XST merges the multiplier, the adder and the register into one DSP48A1 MAC and gives the other users a value one cycle late. systolic4 scheduled for 50 MHz (its loop exit reads the sums, `acc = mux(break, acc + a*b, acc)`) computed one wrong output on the reference board (103/1512 correct); RTL, Icarus and Verilator were correct, the XST netlist simulation reproduced the board (16 DSP, 928 LUT, wrong), and `-use_dsp48 No` made it correct. `(* keep *)` does not help.

Rule (siliconize/scheduling.py `_exit_reads`, general for every loop): when a loop's exit value of an accumulator is `mux(sel, acc + product, acc)`, the register also loads the sum when `sel` holds on leaving (`Block.commit`, one `if (sel) acc <= sum;` in the iteration's last phase), the exit logic reads the register in the phases after the iteration (the scheduler holds every reader of the multiplexer until then), and the multiplexer and its phase register disappear. The sum then has one user, the register, and XST builds the MAC correctly. It applies only when no other exit logic reads that register (it would see the loaded value) and the multiplexer is not needed by the iteration. The leaving cycle count is unchanged for systolic4 (exit phase 1 already existed). Measured on systolic4 at 50 MHz (XST, xc6slx9): with the old guard `use_dsp48="no"` 2770 LUT / 0 DSP; now 919 LUT / 16 DSP, XST netlist simulation correct (the same vectors that failed without the guard); yosys 967 -> 678 LUT, 1257 -> 968 FF.

Rejected: a second, duplicated adder for the exit users (with `use_dsp48="no"` on it XST still moved the multipliers to the fabric, 2660 LUT / 1 DSP; without the attribute XST merged the two adders and was wrong again).

Backstop: `VerilogEmitter.mac_guard` still emits `(* use_dsp48 = "no" *)` on any accumulator sum with a second user that the scheduler rule did not remove (unscheduled FSMs, other patterns); XST applies it to the whole expression, so the multiplier also moves to the fabric. Regression: tests/test_bench_dataflow.py `test_mac_sums_are_read_through_their_registers`, `test_xst_keeps_systolic4_multipliers_in_dsps` and the XST netlist and ISE timing tests of `systolic4_50mhz`.

### XST 14.7: a lane's `in_valid && in_ready` folded into a self-loop (fixed in the lanes wrapper)

With `--lanes`, the wrapper gave each lane `lane<i>_valid = in_valid && (in_sel == i) && lane<i>_free`, where `lane<i>_free` includes the lane's own `in_ready`; inside the lane the FSM takes an input on `in_valid && in_ready`. On `chain` with 2 lanes, one shared multiplier and a multi-cycle multiplier (150 MHz), XST flattened the two and built `lane0_valid` as a LUT whose output is one of its own inputs, where the top-level `in_valid` belongs (`Xst:2170: the following signal(s) form a combinatorial loop: lane0_valid`): the netlist never takes an input (0 of 1125 results). RTL in Verilator was correct; one lane, or the same design with a single-cycle multiplier, did not trigger it; `use_dsp48="no"` on the multiplier made no difference.

Rule (siliconize/scheduling.py, lanes wrapper, every design): a lane's `in_valid` leaves out the lane's own ready (`in_valid && (in_sel == i) && !pending && !done`); the lane still only takes an input when ready, and the wrapper's `in_ready` and round robin are unchanged, so the behaviour is identical. With it the same XST netlist matches Python on all 1125 vectors and the warning is gone. Regression: tests/test_schedule.py `test_lane_valid_leaves_out_the_lane_ready` and the XST netlist tests of the lanes designs.
