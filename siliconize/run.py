# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""``python -m siliconize run [--board B] [--port P] FILE [ARGS...]``: run a whole Python program, its hardware
functions on the FPGA.

FILE runs as ``__main__`` (``sys.argv = [FILE, *ARGS]``, its folder on ``sys.path``, standard input and output
untouched, so ``input()`` works).  Its ``@siliconize.hardware`` functions (bare, or with ``board=``/``port=``) are
collected as the program imports them.  At the FIRST CALL of any of them the whole set registered so far goes
to the board as one design (siliconize/bundle.py; one function: the ordinary single-function design):

    compile        every function for the board, exactly as ``siliconize FILE --board B`` does
    verify         the checks of Prepare for FPGA: fit, lint, Python = IR, Python = RTL simulation (the design's own
                   testbench: every function of a bundle, calls interleaved), the board-level simulation (the
                   wrapper and the link) and, when the toolchain exists, the vendor (ISE) netlist simulation
    build          the board's tested build flow (``ise`` in Docker or native, or the open-source flow)
    load           into the FPGA's RAM (the documented loader path; NEVER the flash), unless the board already
                   identifies as this very design (the design hash)

and every call goes to the board from then on.  Everything is cached by content in ``.siliconize/build/<key>`` next to
the program (the key: the design's hash, the board and the siliconize version), so an unchanged program loads in
seconds.  A function registered later (a lazy import) triggers a rebuild that includes it, with a notice.

Progress goes to standard error as short lines starting with ``siliconize:``.  When something is not possible (a
tool is missing, the design does not fit, no board is found) the reason is printed once and the functions run as plain
Python.  A verification MISMATCH stops the program (exit status 1): hardware that disagrees with Python must never
answer silently.  The exit status is the program's own.

Board and port: ``board=`` / ``port=`` of the decorator, else ``--board`` / ``--port``, else the environment variables
``SILICONIZE_BOARD`` / ``SILICONIZE_PORT``, else the port is found by the board's USB ids.  ``--port sim`` is the
simulated board (nothing real is touched).

``--no-auto-lanes`` (or ``SILICONIZE_AUTO_LANES=0``): one lane for every loop design; without it the compiler chooses the
number of lanes from the link and the device.  For many calls use ``f.call_many(list)`` (one batch on the link).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import sys
import threading
import time
import traceback
from pathlib import Path

from . import __version__, boards, bundle, device, steps
from .boards.mojo_loader import LoaderError
from .hardware import NO_BOARD, find_port_list, set_session
from .host import DesignMismatch, LinkError

VECTORS = 300           # golden vectors per function
CACHE = Path(".siliconize")


def progress(text: str) -> None:
    print(f"siliconize: {text}", file=sys.stderr, flush=True)


class RunFailure(Exception):
    """The program's hardware functions cannot be run on the board: they run as plain Python, for this reason."""


class VerificationFailed(SystemExit):
    """The hardware (or its simulation) disagrees with Python: the program stops, nothing answers silently."""

    def __init__(self, message: str):
        super().__init__(f"siliconize: error: {message}")


class Group:
    """The functions of one (board, port) and the design that holds them."""

    def __init__(self, design, devices: dict):
        self.design = design
        self.devices = devices              # (source file, function name) -> Device
        self.alive = True

    def close(self):
        self.alive = False
        for dev in self.devices.values():
            dev.close()


class Session:
    """Everything one ``siliconize run`` knows: the board and port it was given, the hardware functions registered,
    and the board designs built for them."""

    def __init__(self, board: str | None, port: str | None, root: Path, bitstream: Path | None = None,
                 auto_lanes: bool = True):
        self.board, self.port, self.root = board, port, Path(root)
        self.auto_lanes = auto_lanes        # False (--no-auto-lanes): one lane for every loop design
        self.bitstream = Path(bitstream) if bitstream else None     # built elsewhere: loaded instead of a build here
        self.functions: list = []
        self.groups: dict[tuple, Group] = {}
        self.lock = threading.RLock()

    def register(self, fn) -> None:
        self.functions.append(fn)

    # -- at a function's first call ------------------------------------------------------------------
    def open(self, fn) -> None:
        """Put `fn` (and every function registered with the same board and port) on the board; each function ends
        up with a device or with the reason it runs as plain Python (``fn.settle``)."""
        with self.lock:
            board, port = fn.board, fn.explicit_port
            if board is None:
                return fn.settle(None, NO_BOARD)
            try:
                boards.get(board)
            except ValueError as exc:
                return fn.settle(None, str(exc))
            key = (board, port)
            group = self.groups.get(key)
            if group is not None and group.alive and self._id(fn) in group.devices:
                return fn.settle(group.devices[self._id(fn)], None)
            funcs = [f for f in self.functions if f.bitstream is None and f.board == board and f.explicit_port == port]
            if group is not None:
                progress(f"{fn.python.__name__} was registered after the board design was built: rebuilding with it")
                group.close()
                del self.groups[key]
            outcome = self.build(key, funcs)
            for f in funcs:
                dev, reason = outcome[id(f)]
                f.settle(dev, reason)

    @staticmethod
    def _id(fn):
        return (str(fn._source()), fn.python.__name__)

    # -- compile, verify, build, load --------------------------------------------------------------------
    def build(self, key, funcs) -> dict:
        """{id(function): (Device or None, reason)} for `funcs` on the board `key`."""
        board, port = key
        out: dict = {}
        members, owners = [], []
        try:
            names = ", ".join(f.python.__name__ for f in funcs)
            progress(f"compiling {names} for {board}")
            for f in funcs:
                try:
                    members.append(bundle.compile_member(f._source(), f.python.__name__, board, run_program=False,
                                                          auto_lanes=self.auto_lanes))
                    owners.append(f)
                except Exception as exc:          # a function the compiler refuses runs as plain Python, the rest go on
                    out[id(f)] = (None, _first_line(exc))
            if not members:
                raise RunFailure(next(iter(out.values()))[1] if out else "no hardware function")
            design = bundle.design_of(members, board)
            devices = self.load(design, port)
            by_id = {self._id(f): devices[m.name] for f, m in zip(owners, members)}
            self.groups[key] = Group(design, by_id)
            where = "on the simulated board" if port == "sim" else "on the FPGA"
            progress(f"{where}: {', '.join(design.names)}")
            for f in owners:
                out[id(f)] = (by_id[self._id(f)], None)
        except RunFailure as exc:
            for f in funcs:
                out.setdefault(id(f), (None, str(exc)))
        except bundle.BundleError as exc:
            for f in funcs:
                out.setdefault(id(f), (None, str(exc)))
        return out

    def load(self, design, port: str | None) -> dict:
        board = boards.get(design.board)
        key = hashlib.sha256(json.dumps([design.layout()["design_hash"], design.board, __version__]).encode()).hexdigest()[:16]
        out = self.root / CACHE / "build" / key
        ports = []
        if port != "sim":                           # no board: say so before spending minutes on checks
            ports, reason = find_port_list(design.board, port)
            if reason:
                raise RunFailure(reason)
        files = self.verify(design, out)
        if port == "sim":
            progress("building: not needed on the simulated board")
            return device.open_design(design, "sim")
        why = []
        bitstream = None
        for p in ports:
            try:
                try:                                  # the board may hold this very design already: no build, no load
                    devices = device.open_design(design, p)
                    progress(f"the FPGA on {p} already holds this design: no build or load needed")
                    return devices
                except DesignMismatch:
                    pass
                if bitstream is None:
                    bitstream = self.bitstream or self.build_bitstream(out, board, files)
                    if self.bitstream:
                        progress(f"building: not needed, loading the bitstream {self.bitstream.name}")
                progress(f"loading into the RAM of the FPGA on {p}")
                boards.load_bitstream(board, bitstream, p, flash=False)
                time.sleep(0.3)
                return device.open_design(design, p)
            except DesignMismatch as exc:
                what = f"the bitstream {self.bitstream.name} is not this program's design" if self.bitstream else \
                    "the board does not report this design after loading it"
                why.append(f"{what} ({p}): {_first_line(exc)}")
            except (LinkError, LoaderError, OSError, NotImplementedError) as exc:
                why.append(f"cannot use {p}: {_first_line(exc)}")
            except (ImportError, RuntimeError) as exc:
                raise RunFailure(f"a tool is missing: {_first_line(exc)}") from None
        raise RunFailure("; ".join(why))

    def build_bitstream(self, out: Path, board, files: dict) -> Path:
        from .vendors import flows, ise

        tc = flows.tested_flow(board)
        if tc is None:
            raise RunFailure(f"siliconize has no build flow it can run for the {board.title}; build and load a "
                             "bitstream yourself")
        if tc == "ise" and (reason := ise.timing_available()):
            raise RunFailure(reason)
        progress(f"building with {tc} (cached by content; the first build takes minutes)")
        r, hit = flows.run_flow_cached(out, board, tc, self.root / CACHE / "flows")
        if hit:
            progress("building: cached")
        if not (r.ok and r.bitstream):
            raise RunFailure(f"the {tc} build failed: {_first_line(r.summary)}")
        return r.bitstream

    def verify(self, design, out: Path) -> dict:
        """The files of the design in `out`, after the checks of Prepare for FPGA passed (cached: `verified.json`)."""
        marker = out / "verified.json"
        if marker.exists():
            progress("verified (cached)")
            return json.loads(marker.read_text())["files"]
        from .vendors import ise

        board = boards.get(design.board)
        xilinx = "ise" in board.toolchains                # the vendor netlist simulation is the ISE flow's
        reason = ise.available() if xilinx else "no vendor netlist simulation for this board's toolchain"
        netlist = " = vendor netlist simulation" if reason is None else ""
        progress(f"verifying {', '.join(design.names)}: Python = IR = RTL simulation = board simulation{netlist}")
        out.mkdir(parents=True, exist_ok=True)
        gen, _, files = design.write(out, VECTORS, 1)
        top = design.graph.module
        fit = steps.check_fit(out, gen.design, files, board)
        if fit.refused:
            raise RunFailure(f"{', '.join(design.names)} does not fit {fit.device}: about {fit.fit.luts} LUTs needed, "
                             f"{fit.fit.limit} available")
        lint = steps.run_lint(out, gen.design, top)
        if not lint.ok:
            raise RunFailure(f"lint failed: {lint.summary}")
        ran = ["fit", "lint"]
        for m in design.members:                        # Python = IR, per function
            try:
                n = device.check_against_python(device.IRDevice(m.graph, m.fn, m.source), VECTORS, 1)
            except AssertionError as exc:
                raise VerificationFailed(f"{m.name}: the IR disagrees with Python:\n{exc}") from None
            ran.append(f"IR {m.name} ({n} vectors)")
        _check("RTL simulation", steps.run_simulation(out, gen.design, gen.tb, top), ran)
        _check("board simulation", steps.run_board_simulation(out, gen.design, files, board), ran)
        if reason is None:
            _check("vendor netlist simulation", steps.run_netlist(out, gen.design, top, gen.tb, "ise"), ran)
        elif xilinx:
            progress(f"vendor netlist simulation not run ({reason})")
        marker.write_text(json.dumps({"checks": ran, "files": files}))
        return files

    # -- the end -------------------------------------------------------------------------------------------
    def close(self):
        for group in list(self.groups.values()):
            group.close()
        self.groups.clear()


def _first_line(exc) -> str:
    text = str(exc).strip()
    return (text.splitlines() or [type(exc).__name__])[0]


def _check(what: str, r, ran: list) -> None:
    """A tool result: missing tool = the functions run as Python; a disagreement = stop the program."""
    if r.tool == "none" or r.summary.startswith("skipped"):
        raise RunFailure(f"{what} not possible: {_first_line(r.summary)}")
    if not r.ok:
        if "MISMATCH" in r.output or "FAIL" in r.summary:
            raise VerificationFailed(f"{what} disagrees with Python: {_first_line(r.summary)}\n{r.output[-1500:]}")
        raise RunFailure(f"{what} failed: {_first_line(r.summary)}")
    ran.append(what)


# -- the command ---------------------------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="siliconize run", description=__doc__.split("\n\n")[0],
                                epilog="the program's own arguments follow FILE")
    p.add_argument("--board", choices=boards.names(), metavar="BOARD", help="the board for @siliconize.hardware "
                   "without board= (default: $SILICONIZE_BOARD, else the functions run as plain Python)")
    p.add_argument("--port", help="serial port of the board ('sim': the simulated board; default: $SILICONIZE_PORT, "
                   "else found by the board's USB ids)")
    p.add_argument("--bitstream", type=Path, metavar="BIN", help="load this bitstream (built elsewhere, for example on "
                   "a machine with the board's vendor tools) instead of building one; the board must then report this "
                   "program's design")
    p.add_argument("--no-auto-lanes", dest="auto_lanes", action="store_false",
                   default=os.environ.get("SILICONIZE_AUTO_LANES", "1").lower() not in ("0", "false", "no", "off"),
                   help="one lane for every loop design: without it the compiler picks the number of lanes (copies "
                        "the link can feed and the device holds); $SILICONIZE_AUTO_LANES=0 does the same")
    p.add_argument("file", type=Path, metavar="FILE", help="the Python program")
    p.add_argument("args", nargs=argparse.REMAINDER, metavar="ARGS", help="arguments of the program")
    a = p.parse_args(argv)
    path = a.file.resolve()
    if not path.is_file():
        print(f"siliconize run: {a.file}: no such file", file=sys.stderr)
        return 2
    if a.bitstream and not a.bitstream.is_file():
        print(f"siliconize run: {a.bitstream}: no such bitstream file", file=sys.stderr)
        return 2
    session = Session(a.board, a.port, path.parent, a.bitstream.resolve() if a.bitstream else None, a.auto_lanes)
    set_session(session)
    sys.argv = [str(a.file), *a.args]
    sys.path.insert(0, str(path.parent))
    try:
        runpy.run_path(str(path), run_name="__main__")
        return 0
    except SystemExit as exc:
        code = exc.code
        if code is None or isinstance(code, int):
            return code or 0
        print(code, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except BaseException:
        traceback.print_exc()
        return 1
    finally:
        session.close()
        set_session(None)
        sys.stdout.flush()
