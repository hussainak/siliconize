# Contributing to siliconize

Thank you for helping. This page explains how to set up, test and submit a change.

## License of contributions

siliconize is licensed under the [Apache License 2.0](LICENSE). By submitting a contribution you
agree that it is licensed under the same terms (inbound = outbound). Every source file carries
`# SPDX-License-Identifier: Apache-2.0` and a copyright line; keep them (and add the same header to
new `.py` files, and `// SPDX-License-Identifier: Apache-2.0` to hand-written `.v` files in the package).

### Sign off your commits (DCO)

Every commit must carry a `Signed-off-by` line, which certifies the
[Developer Certificate of Origin 1.1](https://developercertificate.org/): that you wrote the change or
have the right to submit it under the project's license. Use `git commit -s`:

```
Signed-off-by: Your Name <you@example.com>
```

Do not copy code from other projects unless its license is compatible with Apache-2.0, and say so
in the pull request (and add it to `NOTICE`).

## Set up

```console
$ python3 -m venv .venv && . .venv/bin/activate
$ pip install -e '.[dev]'          # pytest, pytest-xdist, pytest-split, pytest-testmon, Verilator, Yosys, pyserial, NumPy, pycryptodome
```

The ML importers and their tests need the optional frameworks: `pip install -e '.[ml]'`. Tests that need a
missing tool or framework skip with an explicit reason; they do not pass silently.

## Run the tests

```console
$ pytest                            # the default set, all cores: everything except `hardware`
$ pytest -m "not slow"              # fast tier: skips netlist/board simulations and tests over ~10 s
$ pytest -m slow                    # only the slow tier
$ pytest --ff -x -m "not slow"      # fail-fast: the last failures first, stop at the first new one
$ pytest --testmon                   # affected-only: reruns the tests whose code changed since the last run
$ pytest -n 0 tests/test_fixed.py   # serial, to debug one file
$ pytest -m hardware                # needs vendor tools (Xilinx ISE in Docker, Intel Quartus, AMD Vivado) or a board; deselected by default
$ QUARTUS_ROOTDIR=/opt/intelFPGA_lite/25.1/quartus pytest -n 2 -m hardware tests/test_quartus.py   # the Quartus tests only
$ XILINX_VIVADO=/opt/Xilinx/2026.1/Vivado pytest -n 2 -m hardware tests/test_vivado.py             # the Vivado tests only
```

The tiers are plain markers. `slow` is applied automatically in `tests/conftest.py`: a test is `slow` if
it was measured above 10 s in `tests/data/.test_durations`, or its name or source marks it as a netlist
or board-level (UART) simulation. Nothing is hand-marked; `pytest` with no `-m` still runs every
non-`hardware` test, and `-m hardware` never runs by accident (`-m "not slow"` does not select it).
The Quartus tests (`tests/test_quartus.py`: netlist simulation, timing and the MAX1000 build of add, gcd, a multiplier and a
small MLP) run natively; they find Quartus Prime through `QUARTUS_ROOTDIR` (the `quartus` folder of the install) or `quartus_sh`
on `PATH` and are skipped, with the reason, without it. Each Quartus run is single-threaded: use `-n 2` or more.
The Vivado tests (`tests/test_vivado.py`: netlist simulation (and a deliberately wrong netlist), timing and the Arty A7 / Basys 3
builds) find Vivado through `XILINX_VIVADO` (the install folder; `source <install>/settings64.sh` sets it) or `vivado` on `PATH`
and are skipped, with the reason, without it. Vivado needs a licence (the free Basic tier covers the Artix-7 35T: get a
WebPACK/Basic licence file from AMD and put it in `~/.Xilinx/Xilinx.lic`, or point `XILINXD_LICENSE_FILE` at it), and on a
recent Linux the old `libncurses.so.5` and `libtinfo.so.5` (copy or link them into Vivado's `lib/lnx64.o`, as on the
development machine; the Ubuntu package is `libncurses5` / `libtinfo5`). Vivado is slow (a board build takes minutes) and
memory-hungry (3 GB for a small design, more than 8 GB for the largest ML designs): run at most 2 at a time (`-n 2`), and the big ones alone.

Testmon records which source lines each test executes and reruns only the tests affected by a change.
It works with the default `-n auto`. The first run builds the database (`.testmondata`, ignored by git);
later runs select only what changed (nothing changed: 0 tests). Testmon switches its selection off when
`-m` is given, so use `--testmon` on its own, not together with `-m "not slow"`. Use the full run
before you submit.

CI runs the fast tier first, then the full set in 6 shards balanced by the stored durations
(`pytest --splits 6 --group N`). After adding many tests or changing the cost of a slow one, refresh the
durations file:

```console
$ pytest --store-durations --durations-path tests/data/.test_durations
```

The full default run takes a long time on one core; use all your cores. Tests must be
parallel-safe: no fixed directory names; use `tmp_path` or the `ise_dir` fixture.

Hardware tests and `scripts/hw_regress.py` need the vendor tool and a connected board. Never run them
against a board you are not prepared to risk; read [DISCLAIMER.md](DISCLAIMER.md) first.

## Contributing results for another board

Run `python scripts/hw_regress.py --board <your-board> --port <the board's UART>` (see "Running the hardware
regression on your board" in [docs/BOARDS.md](docs/BOARDS.md)); it builds with the board's own flow, loads each design into
the FPGA's volatile memory and checks it against Python. Open an issue or pull request with
`build/hw_regress/HW_RESULTS.md`, the board and tool versions, and anything that failed, as it failed: a nonzero
"link retries" count or a failing design is a finding, not noise. If openFPGALoader's board name differs from the
catalog's `loader=`, or a pin is wrong, fix the catalog entry and say so. Only when designs pass on the
real board do we set `hardware_tested=True`.

## Code principles

* **Python is the golden model.** The user's Python function defines correct behavior. Nothing is
  "done" until Python, the IR, the RTL simulation, the synthesized-netlist simulation and (where it
  applies) a real board agree. Never claim a flow works unless it was run; mark untested things as such.
* **Portable Verilog-2001 only** ([docs/PORTABILITY.md](docs/PORTABILITY.md)): no SystemVerilog, no vendor
  primitives, no initial values or latches. Emit signed-typed wires and let Verilog widen operands;
  never hand-build sign extension (a vendor synthesizer miscompiles it). Rename names that are reserved
  words in IEEE 1800-2017. Generated Verilog must lint clean with `verilator --lint-only -Wall`.
* **No per-design flags.** Every fix is a general compiler or wrapper rule that applies to all programs.
  What the user does not state is inferred: bit widths from range analysis, the clock from the board,
  resource limits from the device, FIFO depths from frame sizes. A per-design switch added to make one
  design work is a bug to remove.
* **DRY, YAGNI, KISS.** Reuse existing helpers, add nothing speculative, prefer the simplest correct design.
  Refactors must leave generated output byte-identical (`scripts/snapshot_verilog.py`).
* **Anything unsupported is a compile error** that points at the source line; the compiler never quietly
  compiles something that would behave differently from Python.

## Submitting a change

1. Open an issue first for anything large, or for a new board or flow.
2. Add tests with the change, and keep the default suite green.
3. For a new board: follow "How to add a board" in [docs/BOARDS.md](docs/BOARDS.md), cite the source of every
   pin, and keep `hardware_tested=False` until someone has run `python -m siliconize.host` on the real board.
   Results from real boards are very welcome.
4. Update the documentation that describes the behavior you changed.
5. Open a pull request with your signed-off commits.
