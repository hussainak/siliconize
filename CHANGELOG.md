# Changelog

All notable changes to siliconize are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The VS Code extension (Siliconize Studio) is versioned separately.

## [0.11.1] - 2026-12-06

### Fixed

* siliconize imports again on Python 3.10 and 3.11 (0.10.0 and 0.11.0 did not: the board wrapper had an f-string nested in an
  f-string with the same quotes, which only Python 3.12 accepts). The CI smoke test on Python 3.10 passes again.
* Tests that need an optional package (scipy for the cost fits, onnx for the InstanceNormalization operator) or the editor
  extension's `studio/` folder are skipped where these are not installed or not part of the checkout.

## [0.11.0] - 2026-12-06

### Changed

* **RAM layer cost per family measured (M16.27).** The RAM terms of `layout.FAMILY_COST` (base and cost per register element of a
  Dense layer with its weights in block RAM) are fitted to 40 builds counted with each family's own tool
  (`scripts/calibrate_ram_cost.py`, `tests/data/ram_cost.json`, recomputed by `tests/test_ram_cost.py`); the ECP5 estimate was
  below Yosys for a 64-64-2 model. The formula's first layout changes for `tiny_transformer` on the MAX1000 (14 -> 13 loops) and `seq_lstm` on
  the iCEBreaker (1 -> 2; the fit judge then settles at 15 and 1, both simulated equal to Python); new constants (base, per element):
  iCE40 372/36, ECP5 647/32, Spartan-6 450/23, Artix-7 406/12, MAX 10 0/150 (were 1236/15, 600/7 and 231/4); Quartus keeps a MAX 10 weight ROM in logic elements, which the table now says.
* **Delay model of a multi-cycle unit's first cycle (M16.23).** The first cycle of a shared multi-cycle multiplier or divider
  now counts the select levels of its operand multiplexer (`mc_geometry`, all families), and a unit that still misses the
  period registers its operands in a cycle of its own (one cycle more per operation, a few more flip-flops; a registered multiplier takes the next
  operation in its last cycle and may take another unit's result in the same state; units that fit are unchanged). `ml_groupnorm` on the Arty A7: 93.1 -> 103.1 MHz in Vivado (met; it missed 100 MHz). Of the generated
  designs of the snapshot set only `wide_among_narrow` on the Mojo V3 changes (ISE 54.9 -> 54.8 MHz, 50 MHz met); iCE40 and
  ECP5 output is byte-identical (docs/TIMING.md, section 2b).
* **Artix-7 fit estimate calibrated against Vivado (M16.24).** `scripts/calibrate_fit.py --board arty_a7_35` compiles all 75 board
  designs of `scripts/hw_regress.py` (the two pin-level designs have no board wrapper), runs Vivado 2026.1 synthesis on each (LUTs,
  flip-flops, DSP48E1, block RAM tiles; `tests/data/vivado_map_luts.json`) and fits `fit.XILINX7` (`1484 + 0.305 LUT + 2.18 CARRY4 +
  48.4 DSP48E1` over Yosys' counts) with the linear programme of Spartan-6 and MAX 10: never below Vivado, 1.00 / 1.06 / 1.26
  (minimum / mean / maximum) of Vivado's slice LUTs for the 7 designs above 5,000 LUTs. The DSP term is new: Vivado builds the multipliers
  of many designs (`matmul4_fit`, `ml_conv_dilated`) from LUTs where Yosys uses DSP blocks. Artix-7 is now an enforced family: a board
  build whose estimate is over the 20,800 LUTs is refused and the ML layout loop judges layouts with it (it was reported only). No generated file changes:
  the 75 designs of the hardware regression and the 294 functions of `scripts/snapshot_verilog.py` for `--board arty_a7_35`
  are byte-identical before and after (the largest, `ml_groupnorm`, is estimated at 15,205 LUTs, 73%; Vivado 14,504, so nothing is refused or re-laid out). `tests/test_fit.py`
  recomputes the coefficients from the data. `scripts/snapshot_verilog.py` has an `xilinx7` variant (`--board arty_a7_35`).

* **Loop and unrolled costs of the layout formula measured per family (M16.21, M16.25).** `layout.LOOP_COST` (the LUTs of a
  LayerNorm / RMSNorm loop and of a Softmax loop) and `layout.OP_COST` (the LUTs per element of the unrolled multiply-accumulate,
  LayerNorm element, Softmax element and Add element) are now the means of designs measured with each family's own tool: Quartus
  for MAX 10, Vivado for Artix-7, Yosys of the build flow for iCE40 and ECP5, the calibrated Yosys count for Spartan-6
  (`scripts/calibrate_loop_cost.py` and `scripts/calibrate_op_cost.py`, `tests/data/loop_cost.json` and `tests/data/op_cost.json`,
  70 and 115 builds; `tests/test_loop_cost.py` and `tests/test_op_cost.py` recompute the tables). The old values were guesses (the
  iCE40 norm loop was 9,000 and is 1,310 to 1,840, the iCE40 LayerNorm element 890 is 137, the MAX 10 / Artix-7 Softmax element 300 is
  about 1,000). A loop's cost grows with its row length (4.1 times from 16 to 64 values on Spartan-6), so the loop table has one entry
  per row length (16, 32, 64) and `layout.loop_cost` interpolates. The formula is still only the first layout the fit judge tries
  (docs/ML.md, "The loop cost table", "The unrolled cost table"). Layouts that change (formula, before the fit judge): the tiny
  transformer takes 14 loops instead of 15 on the XC6SLX9 (the embedding stays unrolled) and the MAX 1000, 11 instead of 13 on
  Artix-7, 10 instead of 13 on the ECP5-25F; `ml_groupnorm` takes 3 loops instead of 4 on the iCEBreaker, 2 instead of 3 on the
  Mojo V3 and 1 instead of 3 on the MAX 1000; `ml_layernorm` and `ml_softmax` keep their layout on every board. The formula now stops earlier than it used to (it says 3,559 LUTs
  for the tiny transformer with every stage a loop on the XC6SLX9, ISE measured about 4,900, and leaves the embedding unrolled, which
  does not fit: 6,275 by the fit estimate), so `examples/ml/train_tiny_transformer.py --board B` now writes through the fit judge like
  the other board flows (`report.finish(board=)`: more stages become loops while the board's estimate says the design does not fit);
  for the Mojo V3 that gives the same all-loop layout as before (ISE 4,899 LUTs, timing met).

* **`examples/ml/tiny_transformer_fpga.py` regenerated** with the measured costs (`train_tiny_transformer.py --board ulx3s_25f`):
  same weights, the output layer now keeps its weights in block RAM; the ECP5 estimate in its docstring is about 9,165 LUTs
  (was 18,221).
* **The ISE timing check of the ML layers follows the board flow:** a design the fit estimate refuses for the Mojo V3 (GroupNorm:
  about 6,076 of 5,720 LUTs, the board flow writes the Verilog and stops) is not expected to place in ISE; any other ISE failure
  still fails the test. Board regression for 0.11.0: 76 of 77 designs PASS with 0 link retries (`ml_groupnorm` does not fit).

### Fixed

* The Mojo loader repeats its whole documented handshake (reboot, load command, length, wait for `O`), at most three times,
  when a stray byte from a free-running design arrives where the bootloader's `O` belongs (M16.26: three loads after
  `concurrent_echo` failed); pending input is dropped before the length is sent. A failure after the bitstream is still raised at once.
* The board-level UART testbench's time budget counts the design's proven latency per call, not only the UART frames: the
  Mojo board transformer (68k cycles per call) timed out in simulation ("256 sent, 241 received") and passes.
* `FloatModel.write` takes a `board` (laid out for its device), as `QuantizedModel.write` does: the tiny transformer example
  (`examples/ml/train_tiny_transformer.py --board B`) writes through the board's fit judge since M16.25, and the float16
  variant failed.
* A multi-cycle multiplier that registers its operands first (M16.23) cost `fir_acc` on one multiplier at 100 MHz its fast
  schedule (8 cycles per iteration, the pipelined loop slower than the plain one for short trip counts): such a unit now
  takes the next operation in its last cycle and another unit's result in the same state (it only registers it), and
  `fir_acc` is back at 7 cycles per iteration, pipelined at II 6.

## [0.10.0] - 2026-12-05

### Added

* **TFLite `LayerNormalization` (M16.17).** The TFLite importer reads the converter's chain (`MEAN`, `SQUARED_DIFFERENCE` or `SUB` + `MUL`,
  `ADD` epsilon, `RSQRT`, `MUL` gamma, `ADD` beta, over the last axis) as one LayerNorm layer, so Keras models and attention
  transformers with LayerNorms export to TFLite and import; operators of such a chain in any other combination are still refused.
* **Float layout cost model refit (M16.19).** `FLOAT_COST` norm / softmax are fitted by `scripts/fit_float_cost.py` to Yosys
  LUTs of every float model the repository builds in float16, bfloat16 and float32 (`tests/data/float_cost.json`; a test
  recomputes the fit); the "loop" and "input" terms are gone. The float transformer block is estimated at 9.5k LUTs (17.5k
  before; Yosys 7.3k to 10.4k), so the layout fit decision changes for several devices (docs/ML.md).
* **Weights loaded at run time (M16.6).** `QuantizedModel.write(..., runtime_weights=True)` keeps a Dense model's weights, biases
  and requantization numbers in block-RAM tables that the host writes over the link (`QuantizedModel.load_weights(board)`,
  `Board.load_tables`), so one bitstream runs every network of one shape. A module-level `RUNTIME_TABLES` dict marks any
  list of a program as such a table (read by index in a scheduled loop; the range analysis uses the word type). The link
  protocol stays 5: a table-write frame is a call frame with one more flag bit, in designs with tables only (every other
  design, wrapper and layout is byte-identical). `python -m siliconize.host` gains `--tables` and `--vectors`; hw_regress has
  `ml_runtime_weights` (two networks, one bitstream; on the Mojo V3 1512/1512 and 256/256 results matched Python). Dense models only so far; no lanes, no streams.
* **Studio exposes every command-line switch (M16.10).** Each `siliconize` and `siliconize run` option is a Studio setting
  or a mapped behaviour (table in `studio/README.md`; `tests/test_docs_current.py` fails for an option with none). The
  service `compile` gains the options `exampleArgs`, `exampleMargin` and `examples`; the `netlist` step of `verify` takes
  `quartus` and the CLI spelling `yosys-<family>`.
* **Attention in the Keras, TFLite and JAX importers (M16.5).** Keras `MultiHeadAttention` (self and cross attention,
  `use_causal_mask`, any head count), the TFLite export of it (the causal mask the converter writes as `FILL` / `LOGICAL_AND` /
  `SELECT_V2` is read as an additive mask) and JAX / Flax attention written with `jnp.einsum`: `dot_general` of two activations
  with the heads on any axis, `DenseGeneral` kernels with several axes, `jnp.where` masks and the scale of the queries or scores.
  All become the layers of the PyTorch attention (Q K^T, Softmax with mask, V), so the Verilog path is unchanged;
  `jax.nn.dot_product_attention` is refused by name. The head split / merge helpers are shared with the ONNX `Attention` import.
* **Fit judge for MAX 10 (M16.13).** The layout loop of the ML flow and the LUT-fit check of every `--board max1000` compile (also
  the pipelining and automatic-lane decisions) now judge fit on the MAX1000, where they printed "fit: not verified" (YoWASP
  `synth_intel` fails on initialised block RAM). With Quartus installed the judge is Quartus' own Analysis & Synthesis on the board
  design with the board's constraints, and the Fitter where the synthesis is up to 20% over the device (the Fitter places 0.5 to
  19.8% fewer elements; 19 designs measured). Without Quartus it is a Yosys count (`synth_ice40 -dsp`) with coefficients fitted by
  linear programme to Quartus' synthesis count of all 72 `scripts/hw_regress.py` designs built for the MAX1000
  (`tests/data/quartus_les.json`, `scripts/calibrate_fit_quartus.py`), conservative (1.2 times the synthesis count above 3,000
  elements). `ml_groupnorm` (9,383 elements by the formula's layout) and `ml_bilstm` (8,373) are laid out by the loop, build with
  Quartus and meet the clock: 7,726 and 6,785 of 8,064 elements. docs/ML.md, "The fit judge", explains why a GroupNorm loop costs about
  4,050 MAX 10 elements, not the model's 1,700 (`layout.LOOP_COST["max10"]` norm is now 4,000). `ml_float16_norm`, `fft64_loop` and
  `tiny_transformer` do not fit the MAX1000 (10,049, 11,277 and 12,018 elements) and are refused with these numbers.
* **GroupNorm and InstanceNorm (M16.5).** PyTorch `nn.GroupNorm`, Keras `GroupNormalization`, ONNX `GroupNormalization` and
  `InstanceNormalization` (and the `Reshape`, `InstanceNormalization`, `Reshape`, `Mul`, `Add` chain PyTorch exports). The model
  graph builds a group from the LayerNorm loop (a group is one row) and a per-channel scale and offset.
* **Bidirectional LSTM and GRU (M16.5).** PyTorch `bidirectional=True`, Keras `Bidirectional(merge_mode="concat")`, ONNX
  `direction="bidirectional"`: two recurrent loops, the second on the time-reversed input, outputs concatenated per step or as
  the two final states. New graph layers `GroupNorm`, `Bidirectional` (both expanded when the model graph is built) and `Flip`.
* **Dilated convolutions (M16.5).** `Conv2D(dilation=...)` and `dilation=` / `dilation_rate` (Keras), `nn.Conv1d/2d(dilation=...)`
  (PyTorch), `Conv` `dilations` (ONNX), `rhs_dilation` (JAX) and the TFLite dilation factors. The folded loop reads the taps
  `dilation` apart; the output size and `SAME` padding use the window's span. Float inference refuses them by name.
* **Grouped and depthwise convolutions (M16.5).** `Conv2D(groups=...)` in the model graph and `groups=` / `DepthwiseConv2D`
  (Keras), `nn.Conv1d/2d(groups=...)` (PyTorch), `Conv` `group` (ONNX), `feature_group_count` (JAX) and
  `DEPTHWISE_CONV_2D` (TFLite). The folded convolution loop reads only the input channels of its group; the Verilog of
  ungrouped models is unchanged. Float inference (`weight_format=`) refuses them by name.

* **AMD Vivado flow run with the real tool (M16.9).** The generated Arty A7 / Basys 3 flow is no longer untested. `--board
  arty_a7_35 --build` runs `build_vivado.tcl` with Vivado (2026.1) to a bitstream and reports Fmax, the timing verdict, slice
  LUTs / registers, DSP48E1 and block RAM tiles; `--timing vivado` places and routes a design in the register harness;
  `--netlist vivado` simulates Vivado's `funcsim` netlist with the UNISIM models in Icarus against the Python vectors (a
  netlist with one LUT changed is caught). Vivado is found via `XILINX_VIVADO` or `vivado` on PATH; the build keeps its files
  in `build/vivado/`, the script is shared with the checks (`flows.vivado_project`) and Quartus and Vivado share the native-Tcl
  runner in `flows.run_flow`. Vendor-tier tests in `tests/test_vivado.py`. Not run on a board.
* **Artix-7 delay model calibrated against Vivado (M16.15).** `xilinx7` is fitted to the post-route periods of the 59
  probe designs (`scripts/timing_probes.py --flow vivado`, `tests/data/vivado_probes.json`; median model / Vivado 0.87 -> 1.29,
  31 optimistic probes -> 0), with a per-family safety margin (`Family.margin`, `timing.safe_margin`) computed from the ratio
  of Vivado's critical path to the model's over the probes and the ML designs built for the Arty
  (`scripts/calibrate_margin.py`, `tests/data/vivado_margin.json`): 0.32. On the Arty A7 at 100 MHz the small MLP (83.9 ->
  105.9 MHz), `ml_conv_grouped`, `ml_conv_dilated` and `ml_bilstm` (61.5 -> 101.1 MHz) now meet timing; `ml_groupnorm` reaches
  93.1 MHz (was 80.1): open, see docs/TIMING.md section 2b. Spartan-6, iCE40 and ECP5 output is byte-identical.
  `scripts/calibrate_fit.py --board arty_a7_35` fits the Artix-7 LUT estimate once enough Vivado builds exist.
* **Intel Quartus flow run with the real tool (M16.9).** The generated MAX1000 flow is no longer untested. `--board max1000
  --build` runs `build_quartus.tcl` with Quartus Prime Lite to a `.sof` and reports Fmax, TimeQuest's verdict, logic elements,
  multipliers and M9K blocks; `--timing quartus` places and routes a design in the register harness; `--netlist quartus`
  simulates Quartus' functional netlist with Intel's cell models in Icarus against the Python vectors. Quartus is found via
  `QUARTUS_ROOTDIR` or `quartus_sh` on PATH. Vendor-tier tests in `tests/test_quartus.py`. The shared netlist-simulation step
  moved to `siliconize/vendors/netlist_sim.py` (ISE uses it too). The generated SDC now has `derive_clock_uncertainty`, the
  build keeps its files in `build/quartus/`, and the LUT-fit check no longer crashes for a MAX 10 board (it was skipped; the
  fit judge above replaced that). Not run on a board.
* **Timing model calibrated for the open flows (M16.4).** The iCE40UP5K (iCEBreaker) and ECP5-25F -6 (ULX3S) delay
  models are fitted to the post-route Fmax of Yosys + nextpnr on the same 59 probe designs and register harness as the
  Spartan-6 calibration (`scripts/timing_probes.py --flow ice40|ecp5`; tables in docs/TIMING.md section 2a). Before, the
  iCE40 model was 0.3 to 0.7 times nextpnr on adders, compares, dividers and every LUT path (it let designs through
  that miss the clock by a factor of two) and the ECP5 model was pessimistic on wide multipliers and constant products.
  New `Family` fields, neutral for Spartan-6 (its generated Verilog is byte-identical): `lut_inputs` (4-input LUTs),
  `cmp_extra`, `const_mul_dsp` (Yosys maps a constant product that is not a shift-add tree to a DSP, also the
  remainder's `q * d`). Reports no longer say "not calibrated" for these two families. The iCE40 DSP delays are
  estimates: nextpnr does not time the MAC16's inside path. `scripts/calibrate_open.py` builds every hw_regress design
  for an open-flow board and tabulates the model against nextpnr; `scripts/snapshot_verilog.py` also hashes the iCE40
  and ECP5 builds.
* **`--prove`: a formal proof that the generated Verilog equals the IR (M16.3).** `siliconize/formal.py` writes a plain
  combinational reference module straight from the IR (one wire per node, `/` and `%` with the floor correction written
  out, no scheduling, pipelining or sharing) and asks the Yosys SAT solver whether any input makes the generated top
  level differ from it. It covers combinational and pipelined designs for every input, however large the input space
  (32-bit operands included). Loops, multi-cycle designs, streams and cycle-level designs report `unsupported`; a solver
  timeout (120 s) reports `not proved`, never a pass; a mismatch prints the inputs that differ. The compile report
  now ends with a `verification:` line: simulation exhaustive or random, and the proof proved, not proved or not run.
  Not covered: reset and back-pressure behaviour (simulation), Python = IR (simulation). Some designs are too hard for
  the solver (a multiplier split into partial products, run-time dividers of 24 bits, the Iris MLP).
* **Functions with no parameters** are hardware functions (M16.2). The call frame carries no arguments (the one padding
  byte every frame has), so the link, the protocol version and the wrapper's frame format are unchanged; a function that
  computes the same answer on every call (a loop that works for many cycles, a table lookup) runs on the board, alone or
  in a bundle. `siliconize run` and Studio's Enable for FPGA no longer refuse it.
* **NumPy integer scalars and fixed-shape arrays in `while` loops** (M16.2). A NumPy value the loop changes is a
  register of the dtype's width (one per array element) and wraps in the dtype as NumPy does; the function run with
  real NumPy is the golden model. A variable must keep its dtype and shape in the loop (a compile error says so).
  NumPy float values in loops are still refused.
* **Stream designs in a bundle** (M16.2). A program may mix stream functions (generators over `Stream[T]`) and
  functions of numbers in one board design, also through `siliconize run` (a lone stream function is the ordinary stream
  design). The bundle is then a stream design on the link: every frame is one transfer, the function select is in the
  frame, one stream runs at a time, and a call of a function of numbers is a stream of one element (one round trip
  per call). The call frame and the protocol version are unchanged; a bundle of numbers only is byte-identical.
  Designs on pins stay refused (they own the pins).
* **Many calls fast (M16.1).** `f.call_many(list)` works for every hardware function of a `siliconize run` program (a
  test on the simulated board covers a bundle); README and Getting Started show a loop of single calls against one
  `call_many`. `scripts/call_rate.py` measures both on a board that holds a design.
* **Automatic lanes (M16.1).** With a board and no `lanes`, the compiler picks the number of lanes of a loop design from
  the link (calls per second against the mean cycles per call at the board's clock) and the device (the DSP blocks are
  shared out; Yosys must find the whole design fits, else the count goes down; only builds that run this fit check
  choose lanes, a compile with the board's defaults alone keeps one). Explicit `lanes=` / `--lanes` win;
  `--no-auto-lanes` (also for `siliconize run`; `SILICONIZE_AUTO_LANES=0`) means one lane; the service takes the option
  `autoLanes`. No design of the hardware regression changes: one lane already outpaces a UART link unless a call takes
  thousands of cycles.

### Changed

* **The timing/netlist harness builds what the board flow builds (M16.16).** `benchmarks.harness.build(..., board=)` compiles
  with `board_design.compile_for_board` (automatic lanes and pipelining only where the fit estimate accepts them) and writes
  the design and testbench with `siliconize.steps` (the code `--board` uses), so there is no second compile path; the ML ISE
  tests lay their models out with `QuantizedModel.write(board=)` (the fit-judged layout). `tests/test_ml_ise.py` lost its
  `NO_FIT` list: layernorm, rmsnorm, lstm, gru, matmul_attention, attention_softmax, conv_transpose, upsample_bilinear,
  conv_dilated, groupnorm and bilstm now place and route, at the board's clock (50 MHz, no longer 80 MHz). Harness output
  (Verilog, testbench) now carries the prototyping header, and a function's own `@schedule(clock=)` applies as on the command line.
  The benchmark designs (`benchmarks.harness.DESIGNS`) are built for `mojo_v3` the same way and the `fits=False` list is gone: `matmul4` now builds at 871 LUTs; `sort32` and `fft32` (10,583 and 8,755 LUTs, straight-line) do not fit the XC6SLX9 and are not folded; their test asserts the build's "does not fit ... needs about N of M LUTs" report instead (`harness.fit_report`). The board flow's output is unchanged by this harness change (see Fixed for the one compiler change).


* **The fit report names the selected board and its part, in the family's own unit.** `fit:` lines and "does not fit" /
  "may not route" messages say `max1000 (10M08SAU169C8G): about 10,049 of 8,064 logic elements` instead of
  `10m08: about 10049 of 8064 LUTs` (MAX 10 counts logic elements; the other families LUTs); Studio's fit result carries the
  same text.
* **Store-to-load forwarding in the block RAM pass (M16.18).** A read of a list after a store to it in the same loop
  iteration (`xs[i] = v; w = xs[j]`) no longer keeps the whole list in registers: the read is the RAM's word at `j`,
  replaced by `v` when the store's condition holds and `i == j` (a compare and a multiplexer per store, the last store
  winning), equal to Python for any addresses (`memory._convert_in`, `forwarded`). The statement order of a program no
  longer decides its cost, so `folded._fsoftmax` is back in its natural order (store to `es`, then the read of `es`): float16
  transformer block of `tests/test_ml_float_transformer.py` (Yosys, Spartan-6, no board wrapper) 7,499 LUTs / 4,899 FFs
  with the reads-first order of M16.8, 7,601 / 4,918 with the natural order and forwarding (same 17 RAMs; Python = Verilator
  RTL on all 520 vectors). Forwarding applies to reads in the loop's own iteration; a later loop's read of the exit values of
  a loop that stored in its last iteration keeps its registers as before (the RISC-V benchmark `rv32i` stays one instruction
  per clock). A later loop's read at a run-time index over values that all depend on one RAM read of another list (the
  Softmax read of `es` after its store, computed from the previous loop's output) no longer keeps that other list in registers.
  Designs with no such read generate the same Verilog as before (`scripts/snapshot_verilog.py`).
* **Smaller float designs (M16.8).** The float16 transformer block (every stage a loop) goes from 27,099 to 7,656 LUTs
  (Yosys, Spartan-6, the design without the board wrapper), from 21,772 to 6,557 flip-flops, and the proven cycle bound
  from 859,662 to 464,781. Two general causes, no per-design setting: (1) the block RAM pass took a store guarded by
  `if ph == 2:` for the index test of element 2 of the list, found the chains of the elements different, and fell back
  to rewriting the whole list in every iteration (128 writes, a 128-way data multiplexer and 128 FSM states per loop:
  8,300 LUTs for the three tensors of the LayerNorm and Softmax loops); the index is now the node most elements compare
  with their own number (`memory._chain_writes`). (2) The Softmax loop read `es[a]` after storing to `es` in the same
  iteration, which keeps both its lists in registers (4,100 flip-flops and the read multiplexers); the read comes first
  now (`folded._fsoftmax`, same results; M16.18 made this workaround unnecessary). Verilog of designs without such a list is unchanged. The modulo scheduler
  computes each pair of RAM accesses' distance once and skips pairs that touch disjoint words: the transformer compiles in
  7 minutes instead of 37. Whole board design (Yosys, with the wrapper): 28,017 to 8,807 LUTs, 23,034 to 7,937
  flip-flops; 454,209 to 306,112 cycles per call; Python = Verilator RTL on all 515 vectors. `ml_float16_norm` on the Mojo V3
  (ISE): 4,348 to 4,263 LUTs, 56.2 to 54.5 MHz (timing met), vendor netlist simulation PASS; the other float designs of
  `scripts/hw_regress.py` are unchanged.
* **RAM address analysis in the modulo scheduler (M16.7).** A pipelined loop no longer orders every read of a RAM after
  the previous iteration's writes. The compiler evaluates the addresses that follow the loop counters (a stride, an
  offset, a modulo) for every iteration, finds the smallest iteration distance at which two accesses can meet, and
  allows `d * II >= write phase + 1 - read phase`; address ranges that do not overlap never meet. Data-dependent
  addresses (a histogram) keep the order, so every result is still equal to Python. `ram_scan` II 2 -> 1 (195 -> 132
  cycles per call), `ram_stride` (`a[i + 3] = f(a[i])`) 2 -> 1, `bitonic.sort32_loop` 818 -> 584 cycles. A board build pipelines
  loops only if the pipelined design fits the board's device (LUT estimate); otherwise it is compiled again unpipelined
  (`fft64_loop` on the LX9). Designs whose loops do not touch a RAM are unchanged.

### Fixed

* **Software pipelining is refused for a crowded design too (M16.16).** `board_design.fit_pipelining` compiled a board design
  without pipelining when the pipelined one did not fit the device; it now does so when the pipelined design is also above
  90% of the LUTs (`fit.CROWDED`). `ocr8_cnn4` pipelined was 5,596 of 5,720 LUTs, 99% of the slices and 31.5 ns against the
  20 ns clock in ISE; unpipelined it is 4,202 LUTs and met 50 MHz on the board. The board build of a design in that state
  changes (it is no longer pipelined); a design whose pipelined board design is not crowded is unchanged.


* **ECP5 boards get their device budget and meet their clock (M16.14).** `board_defaults` cut the part at the first `-`
  (`LFE5U`), so no ULX3S board matched `scheduling.DEVICES`: no multiplier budget, no `fit` device. It now matches the whole
  part string (every board of the catalog checked). The ECP5 DSP counts are the `MULT18X18D` nextpnr reports for the die
  (28 for the 12F and 25F, 72 for the 45F, 156 for the 85F; the entries said 56 and 80 for the 25F and 45F). `mlp_fit`,
  `matmul4_fit`, `seq_lstm`, `ocr8_cnn`, `ocr8_jax` and `ocr8_cnn4` share their multipliers and now place on the ULX3S-25F
  (before: "no BELs remaining for MULT18X18D"). Four of them then missed 25 MHz: the ECP5 model now charges the net from a
  mux into a compare or adder (`Family.lut_to_carry`, fitted to new `argmax2/4/8` probes), and a multi-cycle design that
  fills the device is scheduled for slower nets (`Family.crowd_slope` 1.76 from 0% of the device, `board_design.fit_crowding`,
  fitted by `timing.fit_crowd` to the measured designs in `tests/data/crowding_points.json`). The ECP5 LUT estimate was the Spartan-6
  one with no carry cells counted (7,100 for a design nextpnr counts at 16,400), so `tiny_transformer` got two lanes and needed 170%
  of the device: it is now a linear model of nextpnr's `TRELLIS_COMB` from Yosys' LUT4 and CCU2C counts (never below it on 63
  builds, `tests/data/nextpnr_comb.json`) and the family is enforced. Spartan-6 and iCE40 output is unchanged. When Yosys' fit check fails (missing or erroring) the crowding rule cannot apply, and the
  compile now says so ("warning: fit check failed (...): crowding not applied, timing estimate may be optimistic"). docs/TIMING.md 2c.
* **Large float lists in loops (M16.11).** A list of more than about 90 floats that a data-dependent loop wrote
  (`a = [Float32(0)] * 256`) failed with "cannot bound the value range of loop variable": the range analysis grew the
  elements one per round and gave up. A loop-carried float register now holds every bit pattern of its format from the
  start (a float is opaque to the range analysis anyway). Such lists compile, and on a board become RAMs like integer
  lists. A while loop whose state space is astronomically large (hundreds of registers) no longer overflows the automatic
  lane count (`OverflowError: int too large to convert to float`). REFERENCE.md said float lists in `while` loops were
  not supported; they always were (as registers), and as RAMs in scheduled designs.
* **Output no longer depends on what was compiled before (M16.11).** The pipelined module of a shared float unit is cached
  per format and clock, and its names came from an emitter namer that moved on with every design that used the unit
  (`advance` became `advance_1` and the stage registers were renamed in the next design). Each module now takes its names
  from the emitter's names as they were after the datapath was emitted. Only designs compiled after another one in the
  same process (the Studio server, the snapshot script) were affected; a design compiled alone is byte-identical.
* **Counters of a loop with float lists (M16.11 regression).** Fixing float registers to their whole range took them out
  of the size the range analysis uses for its ascent rounds, so the integer counters of the folded float dense loop
  (`_frows`, 48 outputs) were widened to 2**512 and the float16 transformer no longer compiled. The rounds are sized by
  the float registers again.

## [0.9.0] - 2026-12-03

### Added

* **Bundled designs (M15.1).** A program with several `@siliconize.hardware` functions (also in several modules) becomes
  ONE board design: one core per function and a `bundle` module that routes each call by a function select in the call
  frame and returns the results in call order (`siliconize/bundle.py`). One design hash covers the bundle; the identity
  record lists the functions with the design hash each has compiled alone, so a host can tell that a board holds a bundle
  containing a given function. Link protocol 5 (wrapper 5.1): the call and result frames of a single-function design are
  unchanged, only the identity record gained a function count (0). `siliconize FILE --bundle --board B` builds and checks
  a bundle (lint, RTL and board simulation with all functions' calls interleaved, netlist simulation, fit of the whole
  design, `--build`); `hw_regress` has a two-function bundle (`bundle_add_gcd`) built with `--board` alone. Stream designs
  and designs on pins are refused in a bundle, by name, with the reason.
* **`python -m siliconize run [--board B] [--port P] FILE [ARGS]` (M15.2).** Runs a whole program as `__main__` (stdin and
  stdout untouched, `input()` works, the program's exit status) with its `@siliconize.hardware` functions on the FPGA: at the
  first call of any, every hardware function registered so far is compiled, verified (fit, lint, Python = IR = RTL simulation
  = board simulation, the vendor netlist when ISE exists), built and loaded into the FPGA's RAM as one design, cached by
  content in `.siliconize/build/<key>` next to the program; a board that already holds the design is not loaded again; a
  function registered later triggers a rebuild with a notice. Progress goes to stderr as `siliconize:` lines. Anything
  that makes the board impossible is a printed reason and the functions run as plain Python; a verification mismatch stops
  the program. `@siliconize.hardware` can be used bare (`@siliconize.hardware`, `@siliconize.hardware()`); the board
  comes from `board=`, `run --board` or `SILICONIZE_BOARD`, the port from `port=`, `run --port` (`sim`: the simulated
  board), `SILICONIZE_PORT` or the search by USB ids; with no board the function runs as plain Python.
* **`infer_signature` (M15.3):** the edits add the bare `@siliconize.hardware` decorator (and `import siliconize` when the
  module lacks it); refusals name the real reason, found before compiling (a parameter or result that is text, bytes, a
  dictionary, a set or a class; `input()`, `print()`, `open()` and other I/O; no parameters at all), and every refusal
  carries `rules`, what a function needs to run on the FPGA. Protocol 1 and the method are unchanged
  (docs/SERVICE_PROTOCOL.md).

* `siliconize run --bitstream BIN` loads a bitstream built elsewhere instead of building one (no vendor tools needed on
  that computer); the board must then report the program's design.
* The service's `boards` gives each board's `runNeeds` / `loadNeeds`: the doctor features a program needs to run on it
  (`siliconize.doctor.board_needs`).

### Fixed

* `infer_signature` no longer refuses a function whose parameters still need a range because of the placeholder type
  it compiles with: `gcd`'s `a % b` under `while b != 0` was refused as a possible division by zero before the ranges
  were asked. The questions come first; the answers are compiled again and a real problem is reported then.
* `siliconize run` says "on the simulated board" for `--port sim`, says when the board already holds the design, and
  runs the vendor netlist simulation only for boards built with ISE.


### Changed

* Link protocol 5 (wrapper 5.1): every design's identity record carries a function count (0 for a single function), so
  bitstreams built by earlier versions must be rebuilt (the host refuses them with that message, as before).

## [0.8.0] - 2026-12-02

Float models with normalisation, Softmax and transformer blocks, a faster float adder, and Siliconize Studio's
"Enable for FPGA" (types written into a plain Python function). On a Spartan-6 board (Mojo V3) all 64 reference
designs pass, bit-exact against Python, including a float16 model with LayerNorm and a Softmax output.

### Added

* `siliconize.annotate` and the service method `infer_signature`: hardware type annotations for a plain Python function
  as text edits (the editor's "Enable for FPGA"). Each `int` / unannotated / `float` / `list` parameter is decided in the
  compiler's own order (range asserts, then the program's own calls, then a range or type the caller supplies); floats
  get `Float32` (or the format the caller picks), fixed-length lists `Array[T, n]`; the return type is what range analysis
  gives for those types; the function is compiled with the edits before they are returned, and one that cannot become
  hardware is refused with the compiler's reason and line. The program is run only for its calls, in a child process with
  no standard input, its output discarded and a 10 second limit (`api.observe_calls` has an `on_call` hook for this).
  Protocol 1 is unchanged (docs/SERVICE_PROTOCOL.md).
* Float LayerNorm, RMSNorm and Softmax as hardware loops (`weight_format=`): one element per iteration with one shared float
  unit per operation kind, chosen by the layout rule when the unrolled model does not fit the device (no flag). The float16
  Dense-LayerNorm-ReLU-Dense-Softmax test model goes from 44,115 LUTs (unrolled) to 4,735 LUTs and 7 DSP blocks (5,456 in the
  whole Mojo board flow) and fits the XC6SLX9; the arithmetic order, and so the results, are unchanged (Python = IR = RTL).

* Float inference (`weight_format=`) does transformer blocks: Dense per row of a sequence, MatMul of two activations, Transpose /
  Slice / Concat, GELU (tanh form, defined with softfloat `exp`) and residual Add, besides LayerNorm and Softmax. Unrolled and as hardware loops, priced by `layout.choose_layout`; one fixed rounding order shared by
  `FloatModel.forward` and the hardware. The erf-form GELU, Mul and Gather are refused by name. int8 output is unchanged;
  `examples/ml/train_tiny_transformer.py --weight-format float16` builds the float16 tiny transformer (26.7k LUTs on Spartan-6,
  it does not fit the XC6SLX9).


### Changed

* The float adder (`add` and `sub`, every format) is a near / far path design with a much shorter longest path: the two
  operands are unpacked at once, a far path normalises by a three-way select instead of a leading-zero count and a barrel
  shifter, a near path (cancellation) counts leading zeros with a tree, and both round with one addition. Results are
  bit for bit those of the previous adder (exhaustive on the 8-bit formats, random and special pairs on Float16, BFloat16 and
  Float32). A Float32 running sum in a `Stream` takes 3 cycles per element instead of 7, the exponential moving average 11
  instead of 19, Float16 `acc + x * 0.5` 3 instead of 6; the Float32 adder is 554 instead of 670 LUTs on Spartan-6 (95 -> 39 ns
  estimated path), 5 to 15% more LUT4 on iCE40 and ECP5. The Verilog of every float design that adds changes; integer designs
  are byte-identical. The Python reference of `add` (`softfloat.python_op`) is about three times slower per call.

### Fixed

* Verilator in a folder whose path contains a space (a virtual environment under macOS's `~/Library/Application
  Support`, or `~/My Projects/venv`) failed with an obscure `Can't exec ".../Application"` error from its driver
  script. siliconize now says what is wrong and how to fix it (a path without spaces, or Icarus Verilog). Siliconize
  Studio 0.1.5 keeps its private environment on such a path for the same reason.
* iCE40 board builds (`--build`, `build_icestorm.sh`, the placement preview) survive the YoWASP Yosys abc9 stack overflow
  on very long carry chains: the synthesis is repeated without abc9 (`-noabc` and a classic `abc -lut 4`, so nextpnr
  gets LUTs). The generated build script does the retry itself; scripts of other flows are unchanged. The earlier plain
  `-noabc` retry left gates nextpnr cannot place.

* Verilog: the slice of a variable shift amount is no wider than the amount's wire (Verilator lint warned SELRANGE when the
  range analysis had narrowed the amount after the shift's bound was recorded).

## [0.7.0] - 2026-12-02

Float units sized to the device, faster recurrent float streams, float LayerNorm / RMSNorm / Softmax and `exp`. On a
Spartan-6 board (Mojo V3) all 63 reference designs pass, bit-exact against Python.

### Added

* Float units and the device budget: the DSP blocks inside shared float units (a Float32 multiplier unit is 4 on a
  Spartan-6) are counted in the device's DSP budget (`fit`), and the integer multipliers share what is left; the
  compile report says how many the units use. A class whose blocks do not fit is lowered to the shared integer
  multipliers.
* A second (or further) unit of a float class when the loop is bound by it and the device has room: the compiler tries one
  more unit per class and keeps those that improve the loop iteration's cycles x the units' estimated LUTs, within half
  of the device's LUTs and the DSP blocks left. No flag; without a device there is one unit per class. A loop iteration of
  16 independent Float32 additions goes from 16 to 8 cycles with two adders (127.8 -> 75.4 cycles per call).
  Designs that do not gain stay byte-identical, except that a design whose float units hold DSP blocks gets one more
  line in its schedule report.
* Float inference (`weight_format=`) does LayerNorm, RMSNorm and Softmax (last axis, optional mask; a final Softmax leaves the
  class to its scores). Fixed rounding order, bit-exact NumPy reference (`FloatModel.forward`), unrolled units counted by
  `choose_layout`. int8 output is unchanged.
* `siliconize.exp(x)`: the float exponential of any `Float[E, M]` (softfloat op `exp`), within 0.52 ulp of the exact value, the
  same integer algorithm in Python and hardware (docs/FLOAT.md).


### Changed

* Stream designs with a recurrence longer than the clock: the work that does not read the registers (e.g. the product
  `w * x` in `acc = acc + w * x`) now runs in a front pipeline at one element per cycle, found from the registers' cone in
  the graph, so the initiation interval is the latency of the state-dependent part only. Float16 `acc + x * 0.5`: 10 -> 6
  cycles per element. Designs with nothing to hoist (the Float32 running sum and moving average) and all other streams
  are byte-identical.

### Fixed

* Yosys synthesis for iCE40 no longer fails on very long combinational carry paths (a Float32 divider): YoWASP Yosys
  0.71 overflows its stack in the abc9 pass, so a crashed `synth_ice40` run is repeated with `-noabc`.
* Verilog emission: a right shift of an unsigned wire is written as the logical shift `x >> k` instead of
  `$signed({1'b0, x}) >>> k` (the same value). Verilator 5.49 evaluated the signed form wrongly when a 32-bit product above
  2**31 was shifted and the result summed (Icarus was right). Generated Verilog of designs with unsigned right shifts changes
  textually (38 of the snapshot designs), not in meaning.

## [0.6.0] - 2026-12-02

Smaller and faster floating point. On a Spartan-6 board (Mojo V3), every result equals Python: a float16 neural network
folded into loops in 1,680 LUTs (it needed 48,204 unrolled), a Float32 Newton square root in 2,678 LUTs (was 3,363) and a
Float32 moving-average stream at 76 MHz.

### Added

* Stream designs with a loop-carried update longer than the clock (a float running sum, a moving average) meet the
  board clock: the stream takes `k` cycles per element (initiation interval `k`, from the timing model and the clock;
  the update and the yields are one pipelined datapath, `in_ready` is low while an element is inside), instead of a
  timing warning. Float32 running sum 7 cycles per element at 50 MHz, Float32 exponential moving average 19. Streams whose
  update fits the clock are byte-identical.
* `np.sqrt` on `np.float16/32/64` scalars and `NDArray`s (correctly rounded, NaN for a negative input).
* Folded float inference (M14.9): a model imported with `weight_format="float16" | "bfloat16" | "float32"` now follows
  the same layout rule as int8 (`ml.layout.choose_layout`, from the device's LUTs and block RAM): a Dense or Conv layer that
  would not fit unrolled becomes a hardware loop doing one float multiply-add per iteration with its weights as float bit
  patterns in a ROM (`folded._fconv`), pooling becomes a loop too (`folded._fpool`), ReLU is fused into the layer's loop.
  Same golden arithmetic (left-to-right accumulation, a rounding after every product and sum). The Iris 4-8-3 MLP in
  float16 takes 2,231 LUTs on the Mojo V3 flow (was 48,204 unrolled) and the digits CNN 3,794 LUTs (was at least 0.67 M):
  it fits the XC6SLX9 (5,720 LUTs). A model that does not fit even as loops is reported (`ModelDoesNotFit`), never moved
  to another format. int8 output is unchanged (byte-identical generated modules).

### Changed

* Shared float units in loops (M14.8): in a `while`-loop design with a clock (the board's by default), the float
  operations of one kind and format that do not fit one clock cycle run on one shared unit instead of one copy of the
  soft-float logic each: the operation pipelined for the clock (a new operation every cycle), its operands multiplexed
  by the FSM state, like a shared multiplier. A subtraction runs on the adder, `a > b` on the `<` unit; divisions stay on
  the scheduler's iterative divider, and operations that fit one phase or occur once stay plain logic. No per-design
  option. Float32 Newton square root (`examples/float_newton.py`): 4303 -> 3282 LUTs on Spartan-6 (Yosys, bare design), 6578
  -> 5387 on iCE40, 3678 -> 2829 on ECP5, +3% cycles per call; the other float loops lose 38 to 67% of their LUTs for 9 to
  33% more cycles (docs/FLOAT.md, "Floats in loops: shared units"). Combinational, pipelined, stream and integer designs
  compile to the same Verilog as before; `scripts/float_loop_cost.py` measures a design through the board flow.
* `multipliers=` / `dividers=` bound the integer units; a float multiplier on a float unit is not one of them.

## [0.5.0] - 2026-12-01

Floating point everywhere: square root, the ML float8 format, arrays, loops, streams and opt-in float inference for
imported models. On a Spartan-6 board (Mojo V3), a Float32 Newton square root in a `while` loop matches Python on
1041 of 1041 inputs (3,363 LUTs, 56 MHz).

### Added

* Arrays of floats: `Array[Float32, n]` (any `Float[E, M]`) and `NDArray[np.float16 / np.float32 / np.float64, shape]` as
  inputs, results and locals; float lists with constant and run-time indices; elementwise `+ - * /`, `-`, `abs`,
  comparisons, broadcasting, in-place operators, `.astype`, `np.zeros` / `np.array` with a float dtype and module-level
  float arrays; `sum`, `min`, `max` over the elements. Bit-exact against Python and NumPy; Python's `sum` adds left to
  right with a rounding after every addition. `np.sum`, `np.dot`, `@` on float arrays are refused (NumPy's pairwise and
  BLAS summation order cannot be reproduced). One float port per element in the layout, host and Device API.
* Float inference for imported models (M14.7): `weight_format="float16" | "bfloat16" | "float32"` on every import function
  (`from_torch`, `from_onnx`, `from_keras`, `from_jax`, `from_sklearn`, `from_tflite`, `from_graph`) keeps weights and
  activations in that IEEE format instead of int8 quantization. Opt-in only (int8 stays the default, its output is
  byte-identical) and exclusive with `weight_bits=`. Dense, Conv, MaxPool, AvgPool, ReLU, Flatten and Add; other layers are
  refused with the layer named. The generated module is an ordinary program over `Float16` / `BFloat16` / `Float32`
  ports (Python = IR = RTL), with a NumPy reference (`FloatModel.forward`) and an accuracy report of float32, int8 and the
  chosen format. See docs/ML.md "Float inference".
* Square root of floats, correctly rounded (nearest, ties to even) in every format: `x ** 0.5` and `math.sqrt(x)`.
  `sqrt(-0) = -0`, `sqrt(+inf) = +inf`, a negative number and NaN give the canonical NaN. A digit-recurrence circuit;
  checked against the exact rational model (exhaustive for formats up to 16 bits) and NumPy.
* `Float8E4M3FN`, the OCP 8-bit float of machine learning (no infinities, a single NaN pattern, largest value 448; results
  beyond the range are NaN, as in `ml_dtypes.float8_e4m3fn`), with all float operations and conversions, checked
  exhaustively for every input pair.
* Floating point in `while` loops and data-dependent loops: loop-carried float registers, float loop conditions,
  Newton iterations and float accumulators with a data-dependent trip count. The loop body is lowered to integer
  logic and cut into phases for the clock; the float multiplications and divisions share the scheduler's multiplier
  and divider units.
* `Stream[Float32]` (any float format) designs: float elements in and out, float registers, golden streams from the
  Python generator, board-level UART simulation. Float operations on the yields are pipelined like any datapath;
  a loop-carried float register update is one clock cycle and gets the existing timing warning.
* Floats as arithmetic inside cycle-level designs (the register update is one cycle: the timing note says when a float
  operation does not fit it).
* Float lists and `Array[Float32, n]` values carried by `while` loops (as registers: no block RAM for floats).
* `a and b` in a loop condition now narrows both operands inside the body (`while n < 20 and err > tol:` bounds `n`).


### Changed

* The compile errors "floating point is not supported in multi-cycle / stream and cycle-level designs" are gone.

## [0.4.0] - 2026-12-01

Floating point. Programs can use IEEE-754 binary floating point in any format, bit-exact against Python. `a * x + y` in
Float32 runs on a Spartan-6 board (Mojo V3): 1,876 LUTs, 4 DSP blocks, 63.4 MHz, 1506 of 1506 results equal to Python.

### Added

* Types `Float16`, `BFloat16`, `Float32`, `Float64`, `Float8E5M2` and any `Float[E, M]`, and `np.float16` / `np.float32` /
  `np.float64` annotations. Every operation rounds to nearest, ties to even, with subnormals, infinities and one
  canonical quiet NaN; the Python function stays the golden model (float values in Python round each operation to the
  declared format).
* Operators `+ - * /`, unary `-`, `abs`, comparisons, `min`, `max`, conversions between formats and to and from
  integers (`Float32(n)`, `SInt[16](x)`: truncation toward zero, NaN gives 0, saturating). Python int and float literals
  adopt the format of the float they meet; mixing formats promotes to the format that holds both, or asks for an explicit
  conversion.
* The arithmetic is written in the compiler's own Python subset (`siliconize/softfloat.py`), so float designs are
  pipelined to the board clock and verified like any other design. It is checked against an exact rational model (every
  input pair of the 8-bit formats) and NumPy. See [docs/FLOAT.md](docs/FLOAT.md).
* Board link, `siliconize.host --call` and the Device API take and print floats for float ports.
* Example: `examples/float_axpy.py` (`a * x + y` in Float32), in the hardware regression.

### Known limits

* No square root yet; no arrays of floats (`Array[Float32, n]`, `NDArray[np.float32, ...]`); floats are refused in
  `while` loops, stream and cycle-level designs (0.4.0 only).
* Yosys (YoWASP 0.71) crashes synthesizing a Float32 divider for iCE40; Spartan-6 and ECP5 synthesize it.

## [0.3.0] - 2026-12-01

Transformers now fit small FPGAs. The tiny transformer example (token embedding, attention, LayerNorm, GELU MLP,
residuals) runs on a Mojo V3 board (Spartan-6 XC6SLX9): 4,900 of 5,720 LUTs, 50 MHz met, 1512 of 1512 results equal to
Python. The hardware regression passes 59 of 59 designs.

### Added

* Tensors in RAM: a loop's output tensor is kept in block RAM and read by later loops; permutations (Transpose, Slice)
  become address tables instead of copies.
* Element-wise stages (tables, Add, Mul, requantization) as loops, and LayerNorm and Softmax one element per iteration,
  chosen automatically from the device's resources.
* `siliconize.ml.layout.board_device()`: the device of a board, from its part number. The ML examples take `--board`
  and generate the model for that board's device; nothing in them names a device.
* The package page and the README link the VS Code extension,
  [Siliconize Studio](https://marketplace.visualstudio.com/items?itemName=hussainak.siliconize-studio), and its source,
  [hussainak/siliconize-studio](https://github.com/hussainak/siliconize-studio).


### Changed

* Smaller hardware for every program: loop-carried lists of 256 bits or more that are only updated by indexed stores
  go to RAM; registers that hold or are assigned bounded values get the width of those values; ML accumulators are
  wrapped to their proven width.
* The fit estimate counts constant ROM bits (which the Xilinx flow puts in block RAM), refitted on 43 ISE builds and
  still never below ISE on any of them.

### Known limits

* Keras `MultiHeadAttention` and the TFLite / JAX attention patterns are not recognised.
* SDRAM weight streaming has not run on hardware. The GRU and the resampling layers were not run on a board.

## [0.2.0] - 2026-12-01

This release extends model import from layer chains to graphs: residual blocks, attention, recurrent layers and
embeddings. Everything below was checked in the project's verification chain (Python, IR, RTL simulation, vendor
netlist simulation) and, where marked, on a Mojo V3 board: the hardware regression passes 58 of 58 designs.

### Added

* Lookup-table activations: GELU (both forms), sigmoid, tanh, SiLU / Swish, HardSigmoid, HardSwish, LeakyReLU, ELU, ReLU6 /
  Hardtanh, clamp and exp, from PyTorch, Keras, JAX, ONNX and TFLite where the framework has the operation.
* Softmax (any axis, with an exact mask), LayerNorm and RMSNorm (every row of a vector or a sequence), integer-only.
  BatchNorm is folded into the preceding Dense or Conv layer and costs no hardware.
* Graph models (a tensor may feed several layers): residual Add and Mul, MatMul of two activations, Transpose, Reshape,
  Concat, Split and Slice, and Gather as an embedding table (the model then takes token ids).
* Attention: PyTorch `nn.MultiheadAttention`, `scaled_dot_product_attention` and hand-written attention, the same
  modules exported to ONNX, and the ONNX `Attention` operator, with causal and padding masks.
* LSTM and GRU (PyTorch, Keras, ONNX), transposed convolution (ConvTranspose 1-D / 2-D) and upsampling (nearest, bilinear).
* 4-bit weights: `weight_bits=4`.
* Automatic weight layout from the target device: a layer's weights move to block RAM ROMs when the unrolled model would not
  fit the device's LUTs. No per-design setting; `device=` or `--board` names the target.
* Weight streaming from SDR SDRAM for boards with a controller (ULX3S, MAX1000), chosen automatically when the weights
  exceed half of the device's RAM. **Simulation only: never run on silicon.**
* Examples: a sequence classifier with an LSTM (`examples/ml/train_seq_lstm.py`) and a tiny transformer
  (`examples/ml/train_tiny_transformer.py`).

### Fixed

* The Mojo loader reboots the board and retries when a stray byte from the running design arrives in place of the
  bootloader's answer.
* A crash in the pipeline-register minimiser.
* A race on the shared ISE UNISIM cache when several builds ran at once.
* Board-simulation tests accept either simulator (Verilator or Icarus).

### Known limits

* Transformers import and simulate bit-exactly (Python = IR = RTL), but they do not fit small FPGAs yet: the tiny
  transformer of the example needs about 67,000 LUTs on a Spartan-6 with 5,720. See [docs/ML.md](docs/ML.md), "Transformer
  capacity", and [docs/ROADMAP.md](docs/ROADMAP.md).
* Keras `MultiHeadAttention` and the TFLite / JAX attention patterns are not recognised.
* SDRAM weight streaming has not run on hardware. The GRU and the resampling layers were not run on a board.
* int4 weights were not run through the ISE netlist simulation or on a board.

## [0.1.1] - 2026-11-30

### Fixed

* An f-string in `tools.py` that did not parse on Python 3.10 and 3.11.
* CI installs the place-and-route tools, and the tests that need them skip when they are missing.

## [0.1.0] - 2026-11-30

First public release.

* Python to Verilog-2001 compiler for integer functions, with range analysis that infers bit widths, and automatic
  pipelining to a target clock.
* Multi-cycle designs (loops with modulo scheduling, shared multipliers and dividers), fixed point, NumPy types, lists in RAM,
  streams with valid/ready back-pressure, and cycle-level designs on pins (UART, I2C).
* Verification chain: Python, IR, RTL simulation (Verilator, Icarus), vendor netlist simulation, real board.
* Boards as data, generated build flows for iCE40, ECP5, Gowin, Xilinx, Intel, Microchip and Lattice families, and a
  CRC-checked USB-serial link with a host runner.
* Model import: PyTorch, Keras, TensorFlow Lite, JAX, ONNX and scikit-learn dense, convolution and pooling networks, and tree
  ensembles, quantized to `int8`.
* VS Code extension support through a JSON service (`siliconize serve`).

[0.2.0]: https://github.com/hussainak/siliconize/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/hussainak/siliconize/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/hussainak/siliconize/releases/tag/v0.1.0
