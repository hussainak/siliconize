# Boards and build flows

`python -m siliconize design.py --board <your-board>` wraps the compiled function in a UART bridge for
that board and writes its constraints and build scripts. `--list-boards` shows the registry.

```console
python -m siliconize --list-boards
python -m siliconize examples/add.py --board icebreaker --sim --build     # simulate, then build a bitstream
python -m siliconize examples/add.py --board tangnano9k --toolchain gowin  # only the Gowin EDA flow
```

## What is tested, and how far

Every board's wrapper passes the board-level UART testbench in Verilator (identity record,
tagged calls, stop-and-wait and pipelined phases, LEDs; a one-cycle design and a multi-cycle
FSM). The *flows* differ:

| Board | FPGA | Clock | Link | Flow(s) | Status |
|---|---|---|---|---|---|
| `mojo_v3` | Spartan-6 XC6SLX9-2TQG144 | 50 MHz | ATmega32U4, 500 kbaud, busy line | `ise` | **run on real hardware** (hardware regression, [HW_RESULTS.md](HW_RESULTS.md)) |
| `icebreaker` | iCE40UP5K-SG48 | 12 MHz | FT2232H, 115200 | `icestorm` ✅, `radiant` ⚠️ | bitstream built in the test suite; no hardware run |
| `ulx3s_12f/25f/45f/85f` | ECP5 LFE5U-xxF-6BG381C | 25 MHz | FT231X, 115200 | `trellis` ✅, `diamond` ⚠️ | 85F bitstream built in the test suite; no hardware run |
| `tangnano9k` | GW1NR-LV9QN88PC6/I5 | 27 MHz | BL702, 115200 | `apicula` ✅, `gowin` ⚠️ | bitstream built in the test suite; no hardware run |
| `arty_a7_35` | Artix-7 XC7A35T-1L CSG324 | 100 MHz | FT2232HQ, 115200 | `vivado` ✅ | built and verified in Vivado 2026.1 (netlist simulation, timing, bitstream), not run on a board; pins from the vendor XDC |
| `basys3` | Artix-7 XC7A35T-1 CPG236 | 100 MHz | FT2232HQ, 115200 | `vivado` ✅ | built in Vivado 2026.1 (add; the Arty A7 carries the full verification), not run on a board; pins from the vendor XDC |
| `max1000` | MAX 10 10M08SAU169C8G | 12 MHz | FT2232H, 115200 | `quartus` ✅ | built and verified in Quartus Prime Lite 25.1 (netlist simulation, timing, `.sof`), not run on a board; UART pins from LiteX only |
| (none) | Microchip PolarFire etc. | | | `libero` ⚠️ | generator only, no board registered |

✅ = siliconize runs the generated script end to end to a bitstream (`tests/test_boards.py`;
Yosys + nextpnr + the packer from the `yowasp-*` / `apycula` Python packages) and checks that
nextpnr's timing meets the board clock. ISE runs in Docker. Quartus runs natively (`QUARTUS_ROOTDIR`, below): the build
reports TimeQuest's Fmax and verdict and the Fitter's resources, and `--netlist quartus` simulates Quartus' own netlist.
⚠️ = **UNTESTED**: the vendor tool was not available. The files say so in their first line and
the CLI prints it. The only check is syntax level: every Tcl file (build script, XDC, SDC, QSF,
PDC) is evaluated by `tclsh` in a safe interpreter with all vendor commands stubbed out, which
catches quoting/bracing mistakes and unbraced bus indices (`led[0]` would be a command
substitution). Command names and options follow the vendors' documentation but have never been
executed.

Measured with `--build --leds` (nextpnr 0.11.1 via yowasp, seed 1; Fmax is nextpnr's post-route
estimate for the whole board design, target = the board clock):

| Board / flow | design | Fmax | Resources |
|---|---|---|---|
| iCEBreaker / icestorm | add | 33.9 MHz (12) | 880/5280 LC |
| | neuron | 30.8 MHz (12) | 1442/5280 LC, 2/8 DSP |
| | gcd | 33.9 MHz (12) | 950/5280 LC |
| ULX3S 85F / trellis | add | 139.7 MHz (25) | 814 LUT4 + 184 FF of 83640, 48 RAMW |
| | neuron | 49.0 MHz (25) | 1206 LUT4 + 222 FF, 72 RAMW, 3 MULT18 |
| | gcd | 133.9 MHz (25) | 843 LUT4 + 192 FF, 40 RAMW |
| Tang Nano 9K / apicula | add | 97.5 MHz (27) | 885/8640 LUT4, 470 DFF, 48 RAM16SDP4 |
| | neuron | 47.3 MHz (27) | 1307 LUT4, 652 DFF, 72 RAM16SDP4, 2 MULT9X9 |
| | gcd | 80.0 MHz (27) | 900 LUT4, 430 DFF, 40 RAM16SDP4 |

The iCEBreaker caps the credit at `fifo_depth=8` (the others 64). The figures above were measured
with wrapper 3.x (FIFOs in flip-flops / LUT-RAM); wrapper 4.0 (byte FIFOs in block RAM) has only been
run through ISE and Yosys for the Mojo V3, not through these toolchains.

**Pins.** Every pinout was copied from the source cited in the board file (`sources=`), mostly
the vendor's or the board project's own constraint file. Known doubts are in `notes=` and
`--list-boards`/the CLI repeat that the board was never run with siliconize. The bitstream loaders are
in the board catalog (`loader=`): the Mojo V3's own, and openFPGALoader for the others (see "Running the hardware regression on your board"). To use another programmer
(`iceprog`, the vendor's tool), load the bitstream yourself, then run `python -m siliconize.host <name>_board.json
--port /dev/ttyUSB1` (the host checks the board's design identity before any call, see below).

## Intel Quartus (MAX1000, MAX 10)

`--board max1000 --build` runs the generated `build_quartus.tcl` with `quartus_sh -t` (everything Quartus writes goes to
`build/quartus/`) and reports the Fitter's logic elements, 9-bit multipliers and M9K blocks and TimeQuest's Fmax and verdict
at the board clock; the bitstream is `build/quartus/siliconize_top.sof` (and `.pof` for the flash). Quartus is found
through the environment variable `QUARTUS_ROOTDIR` (the `quartus` folder of the install, e.g.
`/opt/intelFPGA_lite/25.1/quartus`), else `quartus_sh` on `PATH`; `siliconize doctor` shows what it found. Quartus Prime
Lite (free) covers the MAX 10 10M08.

* **Fit check.** Every `--board max1000` compile judges whether the design fits the 8,064 logic elements before the build starts:
  with Quartus installed by running its Analysis & Synthesis (and the Fitter, where the synthesis is up to 20% over the device)
  on the board design with the board's constraints; without Quartus by a Yosys count calibrated against it. The ML layout
  loop uses the same judge. docs/ML.md, "The fit judge", has the method and the measurements.

* `--netlist quartus` has Quartus synthesize the design (Analysis & Synthesis), write the functional Verilog netlist with
  `quartus_eda` and simulates it with Icarus Verilog against the Python vectors, using Intel's own simulation models
  (`eda/sim_lib/fiftyfivenm_atoms.v`, `altera_primitives.v`). One thing is replaced: the I/O buffer atoms wrap an
  encrypted (IEEE 1735) model no open simulator can read, so their two inner modules are pass-throughs (a pad buffer is a wire
  in a functional simulation). The netlist is post-synthesis, not post-fit: the fit would have to place every port of a wide
  design on the device's pins. The check was seen to fail when a LUT of the netlist is altered.
* `--timing quartus` places and routes the design in the same register harness as `--timing ise` (on the 10M08) and reports
  TimeQuest's worst slack and Fmax.
* Tested with Quartus Prime Lite 25.1 (add, gcd, a pipelined multiplier, a small MLP; `tests/test_quartus.py`). Not run on a board.

## AMD Vivado (Arty A7, Basys 3: Artix-7)

`--board arty_a7_35 --build` (or `basys3`) runs the generated `build_vivado.tcl` with `vivado -mode batch` (everything Vivado
writes goes to `build/vivado/`: `report_timing_summary` and `report_utilization` reports and the bitstream
`build/vivado/siliconize_top.bit`) and reports Fmax and Vivado's verdict at the board clock, with the slice LUTs, slice
registers, DSP48E1 blocks and block RAM tiles it used. Vivado is found through the environment variable `XILINX_VIVADO` (the
install folder, which Vivado's `settings64.sh` sets), else `vivado` on `PATH`; `siliconize doctor` shows what it found. Vivado
needs a licence file (the free Basic tier covers the Artix-7 35T) and, on a recent Linux, `libncurses.so.5` and `libtinfo.so.5`
(CONTRIBUTING.md).

* **Fit check.** Every `--board arty_a7_35` (or `basys3`) compile estimates the LUTs of the board design (wrapper included) against the
  20,800 of the XC7A35T and refuses a design that does not fit; the ML layout loop uses the same judge. The estimate is a linear model of
  Yosys' counts (LUTs, CARRY4 cells, DSP48E1 blocks) fitted to Vivado's synthesis of all 75 `scripts/hw_regress.py` designs built for the
  Arty A7 (`tests/data/vivado_map_luts.json`, `scripts/calibrate_fit.py --board arty_a7_35`; docs/TIMING.md, "Fit estimate"): never
  below Vivado's slice LUTs, 1.06 times them on average for the designs above 5,000 LUTs.

* `--netlist vivado` has Vivado synthesize the design (out of context, so the ports stay as written), writes the
  post-synthesis netlist with `write_verilog -mode funcsim` and simulates it with Icarus Verilog against the Python vectors,
  using AMD's UNISIM models and `glbl.v` from the install (`data/verilog/src`, compiled at run time, none copied). The check
  was seen to fail when one LUT's `INIT` of the netlist is changed (`tests/test_vivado.py`).
* `--timing vivado` places and routes the design in the same register harness as `--timing ise` (on the XC7A35T-1L) and reports
  the worst setup slack and Fmax from Vivado's timing summary.
* Tested with Vivado 2026.1 (add, gcd, a pipelined multiplier, a small MLP; `tests/test_vivado.py`): netlist simulation matches
  Python for all four, the harness meets 50 MHz for all four (Fmax 440, 208, 429 and 56 MHz), and the Arty A7 board design of
  add (327 LUTs / 246 FFs / 1 block RAM, 155 MHz at the 100 MHz clock), gcd (332 / 258, 160 MHz) and the multiplier meet 100 MHz;
  add also builds for the Basys 3 (323 / 245, 153 MHz).
* The ML designs of the hardware regression, built for the Arty A7 with `scripts/hw_regress.py --board arty_a7_35` (build and
  timing only, no board): `ml_conv_grouped` meets 100 MHz (102 MHz; 5080 LUTs, 5512 FFs, 2 DSP48E1, 4 block RAM tiles) and
  `ml_conv_dilated` too (108 MHz; 4360 / 4024 / 2 / 2). With the calibrated `xilinx7` model (docs/TIMING.md, section 2b):
  `ml_conv_grouped` 102.0 MHz, `ml_conv_dilated` 121.4 MHz and `ml_bilstm` 101.1 MHz (6837 LUTs, 5284 FFs, 40 DSP48E1, 6
  block RAM tiles) meet 100 MHz; `ml_groupnorm` (13772 LUTs of 20800, 18754 FFs, 22 DSP48E1, 3 block RAM tiles) fits and
  reaches 103.1 MHz (93.1 MHz before M16.23: see below).
* Memory: Vivado with its default threads needs more than 8 GB for the largest of these (`ml_groupnorm`: killed by an 8 GB
  limit in 3 of 4 runs, built in the fourth); the 4 designs of the hardware regression were built one at a time.
* **`ml_groupnorm` and 100 MHz:** `ml_groupnorm` reached 93.1 MHz until the first cycle of a shared multi-cycle multiplier (state register, 10-way operand multiplexer, then a DSP whose input is not registered) was counted and the operands got a register cycle of their own; it now reaches 103.1 MHz (Vivado) (docs/TIMING.md, section 2b; WORKPLAN M16.15, M16.23). The `xilinx7` model itself is calibrated against Vivado, with a
  margin computed from the measured designs. Only Artix-7 is installed here, so no other 7 series or UltraScale device was tried. Not run on a board.

## Running on a Mojo V3 (Spartan-6 XC6SLX9)

`--board mojo_v3` wraps the design in a UART bridge to the board's USB port (via the on-board
ATmega32U4 at 500 kbaud) and shows the low 8 bits of the result on the LEDs.

1. **Build the bitstream** with Xilinx ISE 14.7 (the only toolchain that supports Spartan-6; the
   free WebPACK licence covers the XC6SLX9): `build/build_ise.sh` → `build/ise/mojo_top.bin`.
   Without a native install the script runs ISE inside a Docker image that you provide and name
   with `ISE_IMAGE=...` (there is no default image).
2. **Load it** with the Mojo Loader (Embedded Micro / Alchitry), or `--load` below.
3. **Check it against Python on the real chip:**
   ```console
   python -m siliconize.host build/add_board.json --port /dev/ttyACM0             # golden vectors
   python -m siliconize.host build/add_board.json --port /dev/ttyACM0 --call 200 100
   python -m siliconize.host build/add_board.json --port /dev/ttyACM0 --identify  # which design is loaded?
   ```

**The board identifies its design.** Link protocol 5 (below): every
call frame is a tag byte `1ttttttt` plus the arguments packed little-endian (first parameter in
the lowest bits) plus a CRC-16, and the board answers with the same tag plus the results plus a
CRC-16. Before any call the
host sends IDENTIFY (`0x49`); the board answers with a design hash baked into the bitstream
(covering the design Verilog, the frame layout and the wrapper version). The host, the Device
API and the pytest plugin refuse to run a board whose hash does not match (a stale bitstream),
unless told `--no-verify` / `verify=False` / `--siliconize-no-verify`.

**The link is checked and self-repairing.** A byte changed, lost or inserted on the USB-UART link
cannot be delivered silently: the board drops and counts call frames with a bad CRC, and the host
checks the CRC and tag of every result. A bad or missing result makes the host resynchronise
(IDENTIFY barrier) and re-send the calls whose results are not yet verified (up to 3 attempts in
a row without progress, then it raises); a faulty stream is restarted from its first element.
The host prints how often this happened (`... 0 link retries`) and `scripts/hw_regress.py`
records it per design in docs/HW_RESULTS.md.

**Pipelined link.** The wrapper queues received frames in an input byte FIFO (block RAM; the design
gets a call once its whole frame is in the input register and `in_ready` is high) and results in an
output byte FIFO (drained by the UART transmitter, which pauses while the AVR raises `avr_rx_busy`).
Both hold `fifo_depth` frames: 64 for small frames, fewer for wide ones (the number follows from the
frame sizes and one RAMB16 per FIFO; recorded in `<name>_board.json`, docs/BOARDS.md). The design's
`out_ready` is only pulsed once its result is in the output FIFO, which has room by construction, so
results can never overflow it (output back-pressure stalls the design instead). The host uses
*credit* flow control: it never has more than `fifo_depth` frames outstanding (sent but not yet
answered), so the input FIFO cannot overflow either and the PC needs no handshake. `call_many` / the golden-vector check write frames back to back and read
results as they arrive. The UART is then the limit: `add` (5 bytes each way: tag, arguments, CRC-16; 10
bits per byte at 500 kbaud, full duplex) can do up to **10 000 calls/s**; real figures also depend on the USB round trip (at most `fifo_depth` calls per
round trip) and, on the Mojo, the AVR's forwarding speed.

## The link protocol (version 5)

Defined once in [siliconize/boards/protocol.py](../siliconize/boards/protocol.py) and shared by the
wrapper, its testbench, the simulated board and the host.

| direction | bytes | meaning |
|---|---|---|
| host → FPGA | `1ttttttt` + IN_BYTES + CRC16 | call with 7-bit tag `t`; arguments little-endian, first parameter in the lowest bits |
| FPGA → host | `1ttttttt` + OUT_BYTES + CRC16 | its result (always in call order) |
| host → FPGA | `0x49` (`I`) | IDENTIFY |
| FPGA → host | `I` `silicz` ver status crc_errors hash[8] in[2] out[2] log2(depth) n name[n] nf {len name hash[8]}×nf CRC16 | identity record (`nf`: the functions of a bundle, 0 for a single function) |
| host → FPGA | `0x50` (`P`) | PING |
| FPGA → host | `P` | answer to PING |
| host → FPGA | other `0x00`–`0x7f` | reserved: ignored, sets status bit 1 |

* **Identity.** The design hash is SHA-256 (first 64 bits) over the design Verilog with comments
  and whitespace removed, the frame layout (ports, widths, signedness, fixed-point formats,
  FIFO depth, baud, clock, board) and the wrapper version. It is baked into the bitstream as a
  ROM and written to `<name>_board.json`. Before any call, `siliconize.host`, `Device(target="fpga")`
  and the pytest plugin send IDENTIFY and refuse to run (`DesignMismatch`, exit code 2) unless
  hash, frame sizes, FIFO depth and protocol match: the layout JSON for `python -m siliconize.host`,
  the source *as it compiles now* for the Device API and pytest. A bitstream without the
  protocol (built by an older siliconize) never answers and is refused too; a protocol-2 or -3 bitstream
  (no CRC, CRC-8) is refused with a message to rebuild. Overrides:
  `--no-verify`, `verify=False`, `--siliconize-no-verify`. `python -m siliconize.host ... --identify`
  only asks.
* **Bundles** (protocol 5, wrapper 5.1; siliconize/bundle.py). A program with several `@siliconize.hardware`
  functions goes into ONE board design: one core per function and a small `bundle` module that routes each call to
  the core its function select names, keeps the order of the calls and returns the results in call order. The call
  frame is the ordinary frame with two fields: `fn` (the function number, `ceil(log2(n))` bits, in the lowest bits) and
  `pay` (that function's arguments packed exactly like its own single-function frame, zero padded to the widest);
  the result frame has one field `res`, zero padded to the widest result and unpacked by the host with the called
  function's own result fields. The wrapper, the CRC, tags, credit and barriers are unchanged, so a single-function
  design has the same call and result frames as in protocol 4 (only the identity record gained the count `nf`, 0). One design hash covers the
  bundle (all cores, the frame layout and the list of functions); the identity record lists each function's name and
  the design hash it has when compiled alone for the board, so a host can tell that the board holds a bundle containing
  a given function (`protocol.holds`). `Board.check_identity` names the bundle when the board holds one instead of the
  expected design. At most 16 functions with distinct ASCII names; designs on pins are refused by name with the
  reason (they own the pins). **Streams in a bundle** (generators over `Stream[T]`): their frames carry an end
  flag and their results do not pair with calls, so a bundle with a stream is a *stream design* on the link (the
  wrapper's stream mode, unchanged; frame format and protocol version unchanged): every frame is one transfer, `fn`
  selects the function, an element of a stream has its function's arguments in `pay`, and the end frame goes to the
  function whose stream is open (its `fn` is ignored). The bundle runs one stream at a time: the next stream starts
  when the last end marker has come out, or at once if it is for the same function. A function of numbers in such a
  bundle is a stream of one element: the host sends the call frame and an end frame, the bundle returns the result and
  then makes the end marker itself (so a call costs a round trip each, no pipelining of calls; a bundle of numbers
  only is unchanged and pipelines). The bundle also tells the wrapper when a function of numbers has a call inside
  (`busy`), because the wrapper's barrier waits for silence only as long as a stream core's latency, and a loop core
  may run for thousands of cycles. `siliconize FILE --bundle --board B` builds the bundle of the file's hardware functions with the same checks
  as one function (lint, RTL and board simulation with the calls of all functions interleaved, the netlist
  simulation); `python -m siliconize run` builds and loads it by itself.
* **Barrier.** The wrapper answers IDENTIFY and PING only after every earlier call has been
  answered, so the host also uses IDENTIFY to resynchronise after an error: everything before
  the record is a stale result and is dropped.
* **Flush (PING).** The Mojo's AVR USB firmware sends no zero-length packet, so when exactly a
  multiple of 64 bytes is waiting the PC's driver withholds them until more data arrives (found
  on real hardware). When the board goes quiet (50 ms on a real port) with answers
  outstanding, the host sends PING (up to 3 per stall); the one-byte answer releases the
  packet and is skipped. Because PING is a barrier, an answer to it while results are still
  missing proves they were lost (immediate `LinkTimeout` instead of waiting). IDENTIFY uses the
  same flush; the identity record of a single function is at most 59 bytes (24 fixed, the name of at most 32, the function count, the CRC-16; a bundle adds name length, name and 8-byte hash per function). No FIFO slot is needed, so the
  full `fifo_depth` window is used. Protocol-1 bitstreams keep the earlier workaround (an extra
  flush call, window `fifo_depth - 1`). `tests/test_device.py::test_host_survives_usb_without_zero_length_packets`
  reproduces the withholding on the simulated board.
* **CRC-16 on every frame** (protocol 4, wrapper 5.0, unchanged in protocol 5; protocol 3 had a CRC-8, which let about 1
  damaged frame in 200 through in a fault-injection fuzz under heavy byte loss). Each call and
  result frame ends in two CRC bytes, high byte first: CRC-16/CCITT-FALSE, polynomial 0x1021,
  initial value 0xFFFF, MSB first, no reflection, no final XOR (check value `0x29B1` for
  `"123456789"`), over the header byte and the payload, so the CRC of a whole good frame is 0.
  It catches every burst of up to 16 bits, every odd number of flipped bits and every 3-bit
  error in frames up to about 4 000 bytes; anything else escapes with probability 1/65536
  (`tests/test_link.py::test_damaged_frame_escape_rate_is_one_in_65536`). The identity record
  carries its own CRC-16, over the version byte too: a record is accepted only when it checks. IDENTIFY, PING and the answer `P` are single
  bytes without CRC: a damaged one is not answered (or answered wrongly) and is retried by the
  host's timeout. The FPGA checks every call frame: a bad one is dropped (the design never sees
  it, no result is produced), counted in a saturating 8-bit counter (`crc_errors` in the
  identity record) and noted in status bit 2. A byte lost inside a frame leaves a partial frame
  that the wrapper's ~1 ms timeout discards. The generated board testbench sends frames with a
  flipped bit (header, payload, either CRC byte), an inserted byte and a lost byte, checks that none is
  answered, that the counter is exact and that the next good call works.
  *Cost:* three more bytes per frame in each direction (tag and CRC-16), so a call of `add` is 5 bytes
  each way and the UART bound drops from 25 000 to 10 000 calls/s at 500 kbaud (the Mojo's AVR bridge, at about
  1 900 calls/s, is the real limit). On the Mojo (ISE, 50 MHz, timing met, slowest path 8.4 ns of 20) the
  wrapper grows by 26 flip-flops and 61 to 88 LUTs (`add`: 304 to 392 LUTs, 187 to 213 FFs; `neuron`: 448 to 509 LUTs, 235 to 261 FFs; 5720 LUTs available).
  Going from CRC-8 to CRC-16 (wrapper 5.0) costs 34 to 65 more LUTs (ISE, timing met in every case): `add` 387 to 434,
  `fir` 436 to 484, `iris_onnx` 1 545 to 1 579, `ocr8_cnn` 2 812 to 2 877, `fft64_loop` 5 546 to 5 561 (still fits, 1 430 of 1 430 slices as before).
* **Retry.** Calls are pure functions, so re-sending is safe. When a result has a bad CRC, a wrong
  tag, or does not arrive (timeout, or a PING answer proving it was lost), `Board.call_many`
  resynchronises (waits out a partial frame, IDENTIFY as barrier: stale bytes are dropped) and
  re-sends every call whose result is not yet verified. Each attempt that verifies at least one
  more result starts the budget over; `MAX_RETRIES` (3) attempts in a row without progress raise
  the last fault (`LinkCrcError`, `LinkError` or `LinkTimeout`, "still failing after 3 retries").
  An error of the serial port itself (pyserial's `SerialException` or another `OSError`: a USB
  hiccup, another program reading the port, the device dropping off the bus) is a fault like the
  others: the host closes and reopens the port (waiting up to `Board.REOPEN_TIMEOUT`, 5 s, for a
  device that re-enumerates; opening the port waits the same way, e.g. right after `--load`) and
  retries. A resynchronisation that fails is a fault too, never an error of its own.
  `Board.stats` counts `retries`, `crc_errors`, `timeouts`, `out_of_step`, `port_errors`, `resyncs` and
  `fpga_crc_errors`; `python -m siliconize.host` prints "... 0 link retries" in its summary and
  `scripts/hw_regress.py` records the count per design in docs/HW_RESULTS.md, so flakiness is
  visible. The loader itself repeats its documented handshake (reboot, load command, length, `O`) up to three times when a stray byte from the running design arrives instead of an answer. A fault that the retries do not cure (and a bootloader error of `--load`) ends the host
  with one line, `error: <cause> [<Board.stats summary>]`, and exit code 2, never a traceback
  (`tests/test_host_faults.py` drives the host through a fake port that fails in all these ways).
  A reply to IDENTIFY that is lost or fails its CRC is asked for again, as is a record whose
  version byte names another protocol (its CRC is not one this siliconize can check), until every attempt does.
* **Streams are restarted, not resumed.** A stream design is stateful, so a fault in a stream
  (a bad output frame, a timeout) restarts the whole stream: the host sends an end marker
  (which returns the design to its initial state), checks that the board answered it with its own
  end marker frame (else sends it again), discards stale outputs and streams from the first
  element, up to 3 times. Dropped *input* frames are invisible in the outputs, so after every
  stream the host asks IDENTIFY and requires the board's `crc_errors` counter not to have moved
  (the counter is saturating: at 255 the host can no longer tell and raises, reset the board).
  Outputs are only returned once a whole stream passed all checks.
* **Tags.** Every result carries its call's tag; the host checks each one, so a lost, extra or
  stale byte raises `LinkError` instead of shifting results silently.
* **Status byte**: bit 0 = a frame was dropped because the input FIFO was full (a host broke the
  credit rule), bit 1 = a reserved header byte arrived, bit 2 = a call frame was dropped for a bad
  CRC. Sticky until reset.
* **Output back-pressure** (wrapper 2.3): the design's `out_ready` is only pulsed once its result
  has been copied into the output FIFO, and the copy only starts while fewer than FIFO_DEPTH frames
  are in it, so the output FIFO can never overflow; a design whose results pile up stalls. The tags
  of the calls between the design's input and the UART live in a FIFO_DEPTH-entry ring, and a frame
  is handed to the design only while fewer than FIFO_DEPTH calls are in that window (this replaces
  the former `inflight`/`reserved` accounting; a host keeping the credit rule never hits it).
* **Byte FIFOs in block RAM** (wrapper 4.0; the wire protocol was unchanged at that point). Earlier
  wrappers held every frame about six times in flip-flops or LUT-RAM (frame assembler, input FIFO
  entries, input register, output FIFO entries, output shift register), so wide frames (a
  128-byte matmul call) did not fit a small device. Now each direction is one byte-wide FIFO, one
  array with a synchronous write and a synchronous registered read (inferred as RAMB16/RAMB8 by
  ISE and Yosys, no vendor primitive):
  * *Input.* Received bytes (the header byte `1ttttttt`, then the payload) are written straight into
    the input FIFO at a tentative pointer; the frame is counted only when its CRC byte checks, so a
    bad frame (or a partial frame discarded by the ~1 ms timeout) is forgotten by moving the pointer
    back. A frame arriving while FIFO_DEPTH frames wait is not stored and flagged in the status byte.
    The input register `hold_frame` (with `hold_tag`) is the only full-width copy: it is filled one
    byte per cycle from the FIFO and `in_valid` goes to the design only when a whole frame is in it.
  * *Output.* When the design has a result, its bytes (the header byte first, then the payload) are
    copied one per cycle into the output FIFO, then `out_ready` is pulsed (the design's outputs are
    held until then, see siliconize/verilog.py); the frame is counted after its last byte. The UART
    transmitter reads the bytes from the FIFO and adds the CRC-16 on the fly. IDENTIFY and PING
    answers are produced as before; the bytes on the wire are identical to wrapper 3.x.
  * *Depth is derived from the frame sizes*, no per-design flag: `fifo_depth` (the host's credit,
    in the layout JSON and the identity record) is `RAM_BYTES // (max(in_bytes, out_bytes) + 1)`
    with `RAM_BYTES = 2048` (one RAMB16), rounded down to a power of two, at most the board's
    `fifo_depth` (default 64, the tag limit) and at least 2; each byte FIFO then has
    `fifo_depth * (bytes + 1)` bytes rounded up to a power of two. E.g. `add`: 64 frames in
    256-byte FIFOs; `matmul8_loop` (128 in, 152 out): 8 frames in two 2048-byte FIFOs.
    `bridge.write_files(..., fifo_depth=N)` overrides it from Python (a power of two >= 2); there is no CLI switch.
* **Stream designs** (generators over `Stream[T]`, layout `"stream": true`). Every frame is one
  transfer: the element's fields, then the end flag (bit `in_end`); an end-marker frame has only
  the flag set. Output frames carry the design's outputs and its end markers (flag at bit
  `out_end`) with a running tag that restarts at 0 after every end marker. Outputs do not pair
  with inputs, so the host's credit is per chunk: at most `fifo_depth` frames, then a PING, whose
  answer means the chunk was consumed and every output before it sent. For the barrier the wrapper
  knows a stream design is empty when nothing was taken or offered for longer than the design's
  latency. On opening, the host ends any half-finished stream with an end-marker frame and
  discards its outputs (IDENTIFY barrier). `python -m siliconize.host <name>_board.json` checks the
  golden streams in `<name>_streams.json`; `--stream 1 2 3` runs one stream.

Why a header byte per frame: data bytes can take any value, so a command needs either a
per-frame header, byte stuffing (variable-length frames, more logic) or a timing-based window
(fragile over USB, and a 1-byte design's frame would look like a command). One header byte is
the simplest unambiguous choice and it also carries the tag. **Cost:** one byte per frame each
way. `add` goes from 2 to 3 bytes per direction: the 500 kbaud UART limit drops from 25 000 to
16 667 calls/s, `neuron` (4 in / 3 out → 5 / 4) from 12 500 to 10 000. The Mojo's measured
~1 900 calls/s is set by the AVR's USB forwarding, not the UART; whether that bottleneck is
per byte (then expect up to 33 % fewer calls/s for 2-byte designs) or per USB transfer
(then no change) has to be measured on the board. Protocol 3 added a CRC-8 byte on top (`add` 4 bytes each way, 12 500 calls/s); protocol 4's CRC-16 makes it
`add` 5 bytes each way (10 000 calls/s), `neuron` 7 in / 6 out (7 143 calls/s); the same measurement applies.

## Cycle-level designs on a board's pins

A design written as a generator over pins ([REFERENCE.md](REFERENCE.md), siliconize/cycle.py) has no host protocol: its pins
*are* the interface. `siliconize design.py --top fn --board mojo_v3` writes `<fn>.v` (the pin top level, portable
Verilog), `<fn>_mojo_v3.v` (the board top level `mojo_top`), `mojo_v3.ucf`, `build_ise.sh`, a board testbench and
`<fn>_board.json`, and prints which design pin is on which package pin. Pins are bound by name
(siliconize/boards/pins.py), never per design:

| name | pin |
|---|---|
| `uart_rx` (In[UInt[1]]) / `uart_tx` (Out[UInt[1]]) | the USB-UART pins (Mojo: `avr_tx` P55 into the FPGA / `avr_rx` P59 out, high-Z until the AVR is ready) |
| `led` (Out, up to 8 bits) / `led<i>` | the 8 LEDs |
| `io<i>` | header pin i of `Board.header` |
| anything else | the next free `io` pins in parameter order, a bus on consecutive ones |

The board top level is the bridge's kind of wrapper: reset, `cclk` ready detection (the design is held in reset until
the AVR is ready), unused pins constrained, `hiz` pins floating. Open-drain pins are `inout` there
(`assign io3 = low ? 1'b0 : 1'bz`) with `PULLUP` in the UCF. The board testbench plays the USB-UART bridge at the
board's baud rate: for a design with `uart_rx` and `uart_tx` pins it sends bytes and compares the answers with the
Python model's (the *exchanges*, also in the layout JSON).

**Mojo V3 header pins** (`Board.header`, `io0`..`io47`): the 48 pins that the Mojo IO Shield uses for its LEDs
(`io_led[0..23]`: P97 P98 P94 P95 P92 P93 P87 P88 P84 P85 P82 P83 P80 P81 P11 P14 P15 P16 P17 P21 P22 P23 P24 P26)
and DIP switches (`io_dip[0..23]`: P120 P121 P118 P119 P116 P117 P114 P115 P112 P111 P105 P104 P102 P101 P100 P99
P79 P78 P75 P74 P67 P66 P58 P57), taken from a community project's `mojo.ucf` (the base project's ucf lists no header
pins). **Not verified on a board**: the pins are named by FPGA package pin; match them to the Mojo's header labels
with the board pinout / schematic before wiring anything to them.

`python -m siliconize.host <fn>_board.json --port <port> --load <bitstream>` loads the bitstream (the documented
loader) and runs the layout's exchanges over the USB serial port at the board's baud rate (a PASS needs exactly the
Python model's answers and nothing else); `scripts/hw_regress.py uart_echo i2c_probe` does build, timing and board
check. Measured (ISE, 50 MHz, whole board design): `uart_echo` 109 LUT / 71 FF, minimum period 6.0 ns;
`i2c_probe` 285 LUT / 165 FF (latest figures: [HW_RESULTS.md](HW_RESULTS.md)).

**Concurrent processes** (siliconize/procs.py): a design made of several processes and channels has the same pins and
the same board files as a single process (its top level `<fn>` has the design's pins; every process that reads a
design pin has its own synchroniser, channel signals have none). `examples/concurrent.py`: `concurrent_echo` (UART
receiver -> FIFO -> UART transmitter, the same exchanges as `uart_echo`) and `concurrent_probe` (UART -> I2C master
-> UART, the answers of `i2c_probe`); `scripts/hw_regress.py concurrent_echo concurrent_probe`. Measured (ISE, 50 MHz,
whole board design; both pass on the Mojo V3, 10/10 exchanges, see [HW_RESULTS.md](HW_RESULTS.md)): `concurrent_echo` 173 LUT / 109 FF, 5.3 ns; `concurrent_probe`
353 LUT / 222 FF, 7.8 ns.

## Running the hardware regression on your board

`scripts/hw_regress.py` builds every reference design for a board, loads it and checks it against the Python
golden vectors. It is one path for every board: what differs (the build flow, the loader) comes from the board
catalog and `siliconize/vendors/flows.py`, so it works with any board that has a *tested* build flow
(`python -m siliconize --list-boards`: `icestorm`, `trellis`, `apicula`, `ise`, `vivado`, `quartus`; boards with only
untested flows cannot be built by the script).

On iCE40, a very long combinational carry chain (about 400 cells) makes YoWASP Yosys' abc9 pass die with "call stack
exhausted"; the flow, and `build_icestorm.sh` itself, then repeat the synthesis without abc9. Nothing to configure.

```console
$ pip install yowasp-yosys yowasp-nextpnr-ice40 yowasp-icepack     # the flow's tools (ECP5: ...-ecp5, -ecppack; Gowin: ...-himbaechel-gowin, apycula)
$ python scripts/hw_regress.py --board icebreaker add fir          # build + timing only: no board needed
$ python scripts/hw_regress.py --board icebreaker --port /dev/ttyUSB1 --jobs 4   # all designs, on the board
```

For each design it compiles with `--board B` and simulates, builds with the same flow as `--board B --build`
(cached by a hash of the generated sources), takes the timing verdict, Fmax and resources **from that flow's own
report**, loads the bitstream into the board's volatile memory and runs `python -m siliconize.host` against it.
Builds run `--jobs N` at a time; the board checks run one at a time.
`--port` is the board's UART (the USB-serial port the bridge shows up as); without it, or with `--no-board`, nothing
touches a board. The results go to `build/hw_regress/HW_RESULTS.md` and `results.json` (never into `docs/`):

| Design | Result | Timing met | Fmax (MHz) | LUTs | FFs | DSP/mult | BRAM | Build | Link retries | Board (vs Python) |
|---|---|---|---|---|---|---|---|---|---|---|

Resources are what the flow reports: LUTs (an iCE40 logic cell counts as one; ISE: slice LUTs, ECP5: `TRELLIS_COMB`,
Gowin: `LUT4`), flip-flops (`-` where the flow does not report them separately, as for iCE40), DSP blocks or
multipliers, block RAMs. "Timing met" is the flow's verdict at the board clock (ISE: `trce`; nextpnr: Fmax at least
the target). "Build" says whether the bitstream was built or taken from the cache.

**Loaders.** `siliconize.boards.load_bitstream` dispatches on the board's `loader`, and always loads to volatile memory
(FPGA RAM/SRAM) unless `--flash` is given on the host command line:

| Board | `loader` | openFPGALoader `-b` name | name checked? |
|---|---|---|---|
| `mojo_v3` | `mojo` (its own AVR loader, RAM only, `--flash` for SPI flash) | - | run on hardware |
| `icebreaker` | `openfpgaloader:icebreaker` | `icebreaker` | **unverified** |
| `ulx3s_12f/25f/45f/85f` | `openfpgaloader:ulx3s` | `ulx3s` | **unverified** |
| `tangnano9k` | `openfpgaloader:tangnano9k` | `tangnano9k` | **unverified** |
| `arty_a7_35` | `openfpgaloader:arty_a7_35t` | `arty_a7_35t` | **unverified** |
| `basys3` | `openfpgaloader:basys3` | `basys3` | **unverified** |
| `max1000` | `openfpgaloader:max1000` | `max1000` | **unverified** |

The openFPGALoader names are from its documentation as remembered, not checked against an installed copy: confirm yours
with `openFPGALoader --list-boards` and fix `loader=` in `siliconize/boards/catalog.py` if it differs. The command is
`openFPGALoader -b <name> -m <bitstream>` (`-m`: SRAM; `-f` only with `--flash`). siliconize finds the system binary
`openFPGALoader` or the pip package's `openfpgaloader-cli`, and tells you how to install it if neither is there.

**Contributing your results.** See "Contributing results for another board" in [CONTRIBUTING.md](../CONTRIBUTING.md).

## External memory (SDRAM)

`Board.memory` (`siliconize/boards/spec.py: Memory`) records a board's external memory: kind, part, size, data width,
geometry (banks, row and column bits), the datasheet times in ns (tRCD, tRP, tRAS, tRFC, tWR, power-up pause, number of
power-up refreshes, refresh period and row count), the CAS latency each clock period allows, the datasheet URL and the pins
with the constraint file they come from.

| Board | Memory | Controller |
|---|---|---|
| ULX3S (12F/25F/45F/85F) | 32 MB SDR SDRAM, 16 bit: Micron MT48LC16M16A2 (the README says "MT48LC32M16", the 8/16/32/64 MB family of the footprint); pins from `ulx3s_v20.lpf` | yes |
| MAX1000 | 8 MB Winbond W9864G6JT-6 SDR SDRAM; pins from the LiteX platform | yes |
| Tang Nano 9K | 8 MB PSRAM (HyperRAM-like) inside the FPGA package, no package pins | recorded only |
| Arty A7-35T | 256 MB DDR3L; needs the vendor's memory interface IP | recorded only |
| Mojo V3, iCEBreaker, Basys 3 | none | |

**Timing values come from the datasheets** (checked 2026-11-30): ULX3S, Micron `256Mb_sdr.pdf` rev. W 05/15, speed grade -75 (the
slowest, so a fitted -6A or -7E also works): tRCD 20, tRP 20, tRAS 44, tRC 66, tRFC 66, tWR 15 ns (PRECHARGE mode), CAS latency 3
from a 7.5 ns clock and 2 from 10 ns, 8192 refresh cycles per 64 ms, 100 us power-up pause, 2 AUTO REFRESH
(<https://www.alliancememory.com/wp-content/uploads/Micron_256M_SDRAM_PartNo.MT48LC16M16A2.pdf>; Micron's own URL
returned 404). MAX1000, Winbond `w9864g6jt_a03_20170331.pdf` table 9.5, -6 grade: tRC 60, tRAS 42, tRCD 15, tRP 15 ns, tWR 2
clocks, CL3 from 6 ns and CL2 from 7.5 ns, 4096 refresh cycles per 64 ms, 200 us power-up pause, 8 AUTO REFRESH, mode register
set 2 clocks; the datasheet has no tRFC, an auto refresh takes tRC (<https://www.winbond.com/resource-files/w9864g6jt_a03_20170331.pdf>).
The MAX1000 part is the one the LiteX target names, not read from the board's schematic; the ULX3S boards of the series built
with ISSI or Alliance chips of this organisation were not checked. The CAS latency of a board is the smallest its clock allows
(ULX3S 25 MHz: 2, MAX1000 12 MHz: 2). `tests/test_sdram.py::test_catalog_values_are_the_datasheets` pins the numbers.

**The controller** (`siliconize/hdl/sdram_ctrl.v`, module `siliconize_sdram`, portable Verilog-2001, lint clean with
`verilator -Wall`) serves any 16-bit SDR SDRAM. All numbers are parameters from `siliconize.boards.sdram.parameters(board)`:
the geometry, the CAS latency, and every datasheet time converted to whole clock cycles of the board's clock (`ceil(ns *
clock)`); nothing is set per design. Power-up (wait, PRECHARGE ALL, the chip's number of AUTO REFRESH, MODE REGISTER SET with
burst length 8), automatic refresh at 90% of the interval, open-page operation (consecutive bursts of one row need no ACTIVATE;
PRECHARGE before a refresh or another row), one command = one burst of 8 words. The chip's clock pin is the inverted board
clock, so no PLL phase shift is needed at the clocks of these boards; that is one inverter on a clock output (use an ODDR
where the board has one: not done here). Interface: `cmd_valid/cmd_ready/cmd_we/cmd_addr` (burst address), `wr_take` +
`wr_data` (the data is read in the cycles `wr_take` is high), `rd_valid` + `rd_data` (8 cycles).

**Verification of the controller** (`tests/test_sdram.py`, Icarus): a behavioural chip (`siliconize/hdl/sdram_model.v`, written
for this project, cycle based so Verilator runs it too) stores data and reports every protocol or timing violation (power-up
order and refresh count, tRCD, tRP, tRAS, tRFC, tWR, access to a closed row, refresh interval, a write while read data is on
the bus); a random read/write test over rows and banks, with refreshes in between, passes on the timing of three boards, and a
controller with its tRCD cut is caught by the model.

### Weights in the board's external memory: loading over the link

A model whose weights exceed the device's RAM is generated as a *streamed-weight stream design* (docs/ML.md, "Weights in
external memory"); `siliconize <model.py> --board ulx3s_85f` then makes a board top that carries the memory:

* **Pins.** The wrapper's ports gain the SDRAM pins from the catalog (`sdram_clk`, `sdram_cke`, `sdram_cs_n`, `sdram_ras_n`,
  `sdram_cas_n`, `sdram_we_n`, `sdram_a[..]`, `sdram_ba[..]`, `sdram_dqm[..]`, `sdram_dq[..]` inout, roles `mem_out` / `mem_io`)
  and every constraint flow writes them with the board's I/O standard. The wrapper file also contains the weight memory and the
  controller (one file: every flow takes design + wrapper). Designs without SDRAM have byte-identical wrappers (checked with
  `scripts/snapshot_verilog.py`) and the link protocol number is unchanged (5).
* **The memory-write command is an ordinary link frame.** The frame of a stream design is the element (8 bits) and the end flag;
  a design with memory has two more bits (so its frame is one bit wider, 2 payload bytes for an 8-bit element): LOAD (bit
  `layout["memory"]["load_bit"]`) and COMMIT. A LOAD frame carries one byte of the weight image for the memory instead of a stream
  element; a LOAD+COMMIT frame ends the load. They have the tag, the CRC-16, the credit/PING barrier and the host's retries
  of every other frame, nothing new on the wire. One byte per frame is slow (5 bytes on the link per weight byte, about 2,300
  weights per second at 115,200 baud: 1 MB takes 7 minutes); a wider frame would be faster and costs every inference element more.
* **Read-back check.** When the load ends, the memory reads the whole image back and compares its CRC-16 (the link's, over the
  image bytes in order) with the one compiled into the design (`WEIGHT_MEMORY["crc16"]`, in the layout JSON). IDENTIFY is answered
  once that is done, and its status byte tells: bit 3 verified, bit 4 mismatch (set only in designs with memory; a design
  without one never sets them). A dropped frame (the board's CRC error counter) restarts the load from the first byte.
* **Host.** `siliconize.host.Board.load_memory(image)` does all of it (`siliconize.device` with `target="fpga"` calls it
  after opening the board, from `<name>_weights.bin` that `qm.write(..., board=)` writes beside the generated module and
  `--board` copies to the build directory with the layout). It refuses an image that is not the one the design was compiled
  for before sending a byte, and raises if the read-back check fails (`is the SDRAM wired and initialised?`). All targets of
  `siliconize.device` take the input elements alone; the target adds the weights where no memory exists.
* **Simulation.** The generated board testbench loads the image as LOAD frames, checks the identity status, runs the streamed
  inputs and compares every output with the Python generator; `port="sim"` (the Verilator simulated board) holds the chip model
  and runs the host's `load_memory` and `check_against_python` unchanged, also with a damaged frame (tests/test_sdram.py).

Not done: any silicon (no SDRAM board here: **untested on hardware**), the vendor netlist simulations (ISE, Yosys) and the
bitstream builds of a memory design, an ODDR for the chip's clock, a wider load frame, controllers for HyperRAM and DDR3.

## Weights loaded at run time (table-write frames)

A design with *run-time tables* (docs/REFERENCE.md, "Tables loaded at run time"; the weights of a `runtime_weights=True` model,
docs/ML.md) keeps those lists in block RAMs that the host writes over the link, so one bitstream serves every network of one
shape. It is the same link: the frames, tags, CRC-16, PING barrier and retries are unchanged, **the protocol stays 5**, and a design
without tables has byte-identical wrapper, frames and identity.

* **The write command is an ordinary link frame.** A design with tables has one more flag bit after its arguments
  (`layout["tables"]["ld_bit"]`; its frame is padded to hold a write too: `in_bytes` is the larger of the arguments and one write,
  plus the flag). A frame with the flag set is not a call: its low bits are `data` (the word, `data_bits`), `addr`
  (`addr_bits`) and `mem` (`mem_bits`, the table's number in `layout["tables"]["list"]`), little-endian from bit 0 like the arguments.
  The wrapper takes it from its input register the cycle it is whole and writes the design's table port (`tw_valid`, `tw_mem`,
  `tw_addr`, `tw_data`); it is not a call (no tag is used, no result is sent), so it counts nothing against the host's credit
  and is neither answered nor counted by the design. A call frame behind it in the FIFO sees the new words.
* **Host.** `siliconize.host.Board.load_tables({name: words})` (`QuantizedModel.load_weights(board)` for models) validates
  every table first (known name, the whole depth, each word within the table's type: nothing is sent otherwise), then sends
  the words in chunks of the credit window, each chunk ended by a PING whose answer says it was consumed, and compares the
  board's CRC error counter before and after (IDENTIFY, a barrier): a damaged frame is dropped by the board, so the counter
  moves and the whole load is repeated (a write is idempotent). Write only while no call is in flight (a PING first is a
  barrier). The words the design holds at power-up are the ones of its Python module; `<name>_tables.json` beside the layout holds them
  (`python -m siliconize.host <name>_board.json --port P` writes them first, then checks the golden vectors; `--tables FILE`
  writes another network's words and `--vectors FILE` checks another network's golden vectors: the same bitstream, another network).
* **Cost.** One frame per word (`in_bytes + 3` bytes on the link, no answer): the `6 -> 8 -> 3` model is 99 words; at the Mojo's
  measured ~1 900 frames/s a 1 000-word network loads in about half a second. Verified: `tests/test_runtime_weights.py` (the real
  wrapper in Verilator through `--port sim`, two networks on one design, a damaged table frame); on the Mojo: hw_regress
  `ml_runtime_weights` passes (1512/1512 results for the first network, 256/256 for the second; docs/HW_RESULTS.md).

## How to add a board

A board is a `Board(...)` value; add it to `siliconize/boards/catalog.py` (and to `BOARDS` at the
bottom). Example (the iCEBreaker):

```python
Board(
    name="icebreaker", title="1BitSquared iCEBreaker", vendor="lattice", family="ice40",
    part="iCE40UP5K-SG48", clock_hz=12_000_000, bridge="FTDI FT2232H (channel B)",
    toolchains=("icestorm", "radiant"), fifo_depth=8,
    device={"nextpnr-ice40": ["--up5k", "--package", "sg48"], "yosys": "-dsp",
            "radiant": {"part": "iCE40UP5K-SG48I", "performance": "High-Performance_1.2V"}},
    sources=("https://github.com/icebreaker-fpga/icebreaker-verilog-examples/.../icebreaker.pcf",),
    ports=(
        Port("CLK", "clock", ("35",), comment="12 MHz"),
        Port("RX", "uart_rx", ("6",)),            # into the FPGA (the bridge's TX)
        Port("TX", "uart_tx", ("9",)),            # out of the FPGA
        Port("LED_N", "led", ("11", "37"), active_low=True),
    ),
)
```

* **Ports** have a role (see `siliconize/boards/spec.py`): exactly one `clock`, `uart_rx`,
  `uart_tx`; optional `reset` (else a 16-cycle power-on reset), `ready` (Mojo `cclk`:
  must be high `ready_cycles` cycles before the UART transmits; with `tx_hiz_until_ready` the
  TX pin floats until then), `uart_busy` (pauses the transmitter), `led` (a bus), `hiz`
  (outputs tied to `z`), `unused` (inputs that are only constrained). Pins are listed bit 0
  first; `iostandard`/`pull` per port or board-wide.
* **Toolchains** are names from `siliconize/vendors/flows.py` (`ise`, `icestorm`, `trellis`,
  `apicula`, `vivado`, `quartus`, `radiant`, `diamond`, `gowin`, `libero`); `device` holds the
  tool-specific device names they need (see the existing boards).
* **Loader**: `loader="openfpgaloader:<name>"` with the name openFPGALoader's `-b` takes (check it with
  `openFPGALoader --list-boards`), or a loader of your own in `siliconize/boards/__init__.py:load_bitstream`.
* **`usb_ids`**: the USB (vendor, product) pairs of the serial bridge, how `@siliconize.hardware` finds the port
  (`siliconize.boards.find_ports`). Read them from a real board (`lsusb`); say in a comment when they are only the chip's defaults.
* **Cite the source** of every pin in `sources`, and put anything you could not confirm in
  `notes`. Keep `hardware_tested=False` until someone has run `python -m siliconize.host` on one.
* `baud` must be reachable from the clock within 1 % (the wrapper counts whole clock cycles
  per bit); 115200 is the default.
* Then run `pytest tests/test_boards.py`: add the board to `DISTINCT` there to simulate it
  and check its constraints, and to `OPEN_FLOWS` if its flow is an open one.

Changing the wrapper's logic: bump `protocol.WRAPPER_VERSION` (it is part of the hash) and
regenerate `tests/golden/*.v`, which pin the Mojo V3 wrapper verified on hardware.
