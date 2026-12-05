# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Drivers for external EDA tools: simulation (Icarus Verilog or Verilator),
lint (Verilator) and synthesis (Yosys)."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ToolResult:
    ok: bool
    tool: str
    output: str
    summary: str = ""
    vcd: Path | None = None          # the waveform dump, when one was asked for and written


def _find(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    local = Path(sys.executable).parent / name  # tools pip-installed into the same venv
    return str(local) if local.exists() else None


# Flags for every Verilator C++ build (use the cores):
# * the pip `verilator` package leaves CFG_CXXFLAGS_PCH_I empty, which breaks the C++ build of any model
#   large enough to use precompiled headers (seen on the 8x8 matmul and the 32-point FFT board benches);
# * two compile jobs per build: callers (pytest -n, hw_regress --jobs) already run several builds at once.
# * the pip package runs its includer as `python`, which stock Linux systems lack (only `python3`):
#   use the interpreter running siliconize.
VERILATOR_BUILD = ["-MAKEFLAGS", "CFG_CXXFLAGS_PCH_I=-include", "-MAKEFLAGS", f"PYTHON3={sys.executable}", "-j", "2"]


def find_verilator() -> str | None:
    return _find("verilator") or _find("verilator-cli")


def find_iverilog() -> tuple[list[str], list[str]] | None:
    """(iverilog command, vvp command) for Icarus Verilog, or None.

    Besides PATH, accepts an unpacked distribution package (e.g. `apt-get download iverilog`
    + `dpkg-deb -x`, no root needed) via SILICONIZE_IVERILOG_ROOT, default ~/.local/opt/iverilog-deb/root.
    """
    if shutil.which("iverilog") and shutil.which("vvp"):
        return ["iverilog"], ["vvp"]
    root = Path(os.environ.get("SILICONIZE_IVERILOG_ROOT", Path.home() / ".local/opt/iverilog-deb/root"))
    exe, lib = root / "usr/bin/iverilog", root / "usr/lib/x86_64-linux-gnu/ivl"
    if exe.exists() and lib.is_dir():
        return [str(exe), "-B", str(lib)], [str(root / "usr/bin/vvp"), "-M", str(lib)]
    return None


def find_yosys() -> list[str] | None:
    exe = _find("yosys") or _find("yowasp-yosys")  # native, or `pip install yowasp-yosys`
    return [exe] if exe else None


RUN_TIMEOUT = 1800                  # seconds any one tool run (synthesis, a simulation) may take


class Cancelled(Exception):
    """The request that started a tool run was cancelled (the tool's process group has been killed)."""


# Set by the editor service (siliconize.serve) in each request's thread: a threading.Event that, once set, makes
# `_run` kill the tool it started (its whole process group) and raise Cancelled. Unset: the plain blocking run.
CANCEL: ContextVar[threading.Event | None] = ContextVar("siliconize_cancel", default=None)


def verilator_path_problem(exe: str) -> str | None:
    """Why the Verilator at `exe` cannot run, or None. The pip package's Perl driver and the makefiles it generates
    split a path with whitespace (macOS: "~/Library/Application Support/..."), so Verilator fails from such a folder."""
    real = os.path.realpath(exe)
    if not any(c.isspace() for c in real):
        return None
    return (f"Verilator cannot run from a folder whose path contains a space ({os.path.dirname(real)}): install it "
            "(e.g. the Python environment with siliconize) under a path without spaces, or install Icarus Verilog "
            "(iverilog), which siliconize then uses")


def _run(cmd: list[str], cwd: Path, timeout: int = RUN_TIMEOUT) -> tuple[int, str]:
    if Path(cmd[0]).name.startswith("verilator") and (problem := verilator_path_problem(cmd[0])):
        return 1, f"%Error: {problem}\n"
    cwd = Path(cwd).resolve()
    cancel = CANCEL.get()
    if cancel is None:
        proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return proc.returncode, proc.stdout
    if cancel.is_set():
        raise Cancelled()
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)          # own process group: the kill reaches the tool's children
    waited = 0.0
    while True:
        try:
            out, _ = proc.communicate(timeout=0.05)
            return proc.returncode, out
        except subprocess.TimeoutExpired:
            waited += 0.05
            if cancel.is_set() or waited > timeout:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()
                if cancel.is_set():
                    raise Cancelled() from None
                raise subprocess.TimeoutExpired(cmd, timeout) from None


VCD_LIMIT = 64 << 20                # bytes: a waveform dump is cut here, at a time step (the files stay bounded)


def _bound_vcd(path: Path, limit: int) -> bool:
    """Cut the dump `path` to at most `limit` bytes at a time-step boundary; True if it was cut."""
    if path.stat().st_size <= limit:
        return False
    with open(path, "rb+") as f:
        f.truncate(max(f.read(limit).rfind(b"\n#"), 0) + 1)
    return True


def _with_dump(build_dir: Path, testbench: str, top: str, vcd: str) -> str:
    """Name of a copy of `testbench` that also dumps every signal below it to `vcd`.

    The testbench and the design stay as generated (portable, byte-identical): the dump block is added to the copy,
    just before the closing ``endmodule``, so it works for any testbench and both simulators.  The dump covers the
    whole run, so the failing vector is in it (the file is cut at VCD_LIMIT bytes, see :func:`_bound_vcd`)."""
    src = (Path(build_dir) / testbench).read_text()
    i = src.rindex("endmodule")
    block = f'    initial begin\n        $dumpfile("{vcd}");\n        $dumpvars(0, tb_{top});\n    end\n'
    name = f"{Path(testbench).stem}_vcd.v"
    (Path(build_dir) / name).write_text(src[:i] + block + src[i:])
    return name


def simulate(build_dir: Path, design: str, testbench: str, top: str, simulator: str = "auto",
             vcd: bool | str = False) -> ToolResult:
    """Run the generated testbench; `design`/`testbench` are file names inside build_dir.

    `vcd` (True: ``<top>.vcd``, or a file name) also writes the waveforms of the whole run into build_dir
    (:attr:`ToolResult.vcd`), for both simulators."""
    vcd_name = f"{top}.vcd" if vcd is True else (str(vcd) if vcd else None)
    if vcd_name:
        (Path(build_dir) / vcd_name).unlink(missing_ok=True)
        testbench = _with_dump(build_dir, testbench, top, vcd_name)
    icarus = find_iverilog() if simulator == "iverilog" else (["iverilog"], ["vvp"]) if (
        simulator == "auto" and shutil.which("iverilog") and shutil.which("vvp")) else None
    if icarus:
        iverilog, vvp = icarus
        code, out = _run([*iverilog, "-g2012", "-o", f"{top}.vvp", "-s", f"tb_{top}", testbench, *design.split()], build_dir)
        if code == 0:
            code, more = _run([*vvp, "-n", f"{top}.vvp"], build_dir)
            out += more
        tool = "iverilog"
    elif simulator in ("auto", "verilator") and find_verilator():
        exe = f"sim_{top}"
        code, out = _run(
            # one C++ file: Verilator's split output loses the sync variables of a testbench's fork/join (and the
            # pip package's split build lacks the coroutine flags): seen on the board benches of three designs
            [find_verilator(), "--binary", *VERILATOR_BUILD, "--output-split", "0", "-Wno-fatal", "-Wno-lint", "-Wno-style",
             *(["--trace"] if vcd_name else []),
             "--top-module", f"tb_{top}",
             "-o", exe, testbench, *design.split()],
            build_dir,
        )
        if code == 0:
            code, more = _run([str(Path(build_dir).resolve() / "obj_dir" / exe)], build_dir)
            out += more
        tool = "verilator"
    else:
        return ToolResult(False, "none", "", "no simulator found (install iverilog, or `pip install verilator`)")
    passed = code == 0 and "PASS:" in out and "FAIL" not in out and "MISMATCH" not in out
    lines = [ln for ln in out.splitlines() if ln.startswith(("PASS", "FAIL", "MISMATCH"))]
    if not lines and out.strip():
        lines = out.strip().splitlines()[-5:]
    dump = Path(build_dir) / vcd_name if vcd_name and (Path(build_dir) / vcd_name).exists() else None
    if dump and _bound_vcd(dump, VCD_LIMIT):
        lines.append(f"waveforms cut at {VCD_LIMIT >> 20} MiB: shorten the run (--vectors) to keep the end of it")
    return ToolResult(passed, tool, out, "\n".join(lines), dump)


def lint(build_dir: Path, design: str, top: str) -> ToolResult:
    v = find_verilator()
    if not v:
        return ToolResult(True, "none", "", "skipped (verilator not found)")
    code, out = _run([v, "--lint-only", "-Wall", "-Wno-DECLFILENAME", "--top-module", top, design], build_dir)
    warnings = [ln for ln in out.splitlines() if ln.startswith(("%Warning", "%Error"))]
    return ToolResult(code == 0 and not warnings, "verilator", out, "clean (verilator -Wall)" if not warnings else "\n".join(warnings))


SYNTH_TARGETS = {
    "generic": "synth -top {top} -flatten",
    "spartan6": "synth_xilinx -family xc6s -top {top} -flatten",  # e.g. XC6SLX9
    "xilinx7": "synth_xilinx -family xc7 -top {top} -flatten",    # Artix-7 / Alchitry Au, Basys 3, Arty
    "ice40": "synth_ice40 -top {top}",
    "ecp5": "synth_ecp5 -top {top}",
    "gowin": "synth_gowin -top {top}",
}

# Primitives worth reporting (everything else, e.g. IBUF/OBUF, is plumbing).
_RESOURCE_RE = re.compile(r"^\s+(\d+)\s+(LUT\d|CARRY\d|CCU2C|MUXF\d|FD\w*|DSP\w*|RAMB\w*|DP16KD|PDPW16KD|SB_\w+|TRELLIS_\w+|LUT4|MULT\w*|INV|\$_\w+_)\s*$")


def cell_counts(summary: str) -> dict[str, int]:
    """{cell: count} from the summary line of :func:`synthesize` ("12 LUT2, 3 FDRE")."""
    cells = {}
    for part in summary.split(", "):
        n, cell = part.split(" ", 1)
        cells[cell] = int(n)
    return cells


# YoWASP Yosys 0.71 `synth_ice40` and `synth_xilinx` die with "wasm trap: call stack exhausted" in its abc9 pass on a long combinational
# carry path (about 400 chained carry cells: the restoring divider of a Float32; a wide grouped convolution).
ABC9_CRASH = "call stack exhausted"


# What synth_xilinx's `map_luts` step does, with the classic `abc` in place of `abc9` (which has no off switch).
XILINX_CLASSIC_ABC = ("opt_expr -mux_undef -noclkinv; abc -luts 2:2,3,6:5; clean; xilinx_srl -fixed -minlen 3; "
                      "techmap -map +/xilinx/lut_map.v -map +/xilinx/cells_map.v -D LUT_WIDTH=6; xilinx_dffopt; "
                      "opt_lut_ins -tech xilinx")


def without_abc9(script: str) -> str:
    """`script` with its `synth_xilinx` run given `-noabc9`, and its `synth_ice40` run mapped to LUTs without abc9: `-noabc` (built-in mapping, same carry
    chains), whose gates nextpnr would reject, are first mapped by a classic `abc -lut 4` between the two halves of
    the synthesis (split at its `map_luts` label). Used by `run_yosys` and by the generated iCE40 build script."""
    script = re.sub(r"synth_xilinx([^;]*)", lambda m: f"synth_xilinx{m[1]} -run :map_luts; {XILINX_CLASSIC_ABC}; "
                    f"synth_xilinx{m[1]} -run finalize:", script, count=1)
    return re.sub(r"synth_ice40([^;]*)", lambda m: f"synth_ice40 -noabc{m[1]} -run :map_luts; abc -lut 4; "
                  f"synth_ice40 -noabc{m[1]} -run map_luts:", script, count=1)


def run_yosys(script: str, cwd: Path, log_name: str | None = None) -> tuple[int, str]:
    """Run a Yosys `script` (logging to `log_name`, if given); a `synth_ice40` or `synth_xilinx` run that crashes in
    abc9 is repeated without it (`without_abc9`)."""
    yosys = [*find_yosys(), "-q", *(["-l", log_name] if log_name else []), "-p"]
    code, out = _run([*yosys, script], cwd)
    if code != 0 and ABC9_CRASH in out and ("synth_ice40" in script or "synth_xilinx" in script):
        code, out = _run([*yosys, without_abc9(script)], cwd)
    return code, out


def synthesize(build_dir: Path, design: str, top: str, target: str = "spartan6", json_out: str | None = None,
               command: str | None = None) -> ToolResult:
    """Synthesize with Yosys and count the cells; `json_out`: also write the netlist as Yosys JSON (a file name
    inside build_dir). `command`: the Yosys synthesis command (less ``-top``) of the board's build flow, in place of
    the family's default (flows.board_synth)."""
    yosys = find_yosys()
    if not yosys:
        return ToolResult(False, "none", "", "yosys not found (install yosys, or `pip install yowasp-yosys`)")
    log_name = f"{top}_synth_{target}{'_flow' if command else ''}.log"
    synth = f"{command} -top {top}" if command else SYNTH_TARGETS[target].format(top=top)
    script = f"read_verilog {design}; {synth}; stat"
    if json_out:
        script += f"; write_json {json_out}"
    code, out = run_yosys(script, build_dir, log_name)
    log_path = Path(build_dir) / log_name
    log = log_path.read_text() if log_path.exists() else out
    # Resource counts from the first module block of the final `stat` report.
    stats = log[log.rfind("Printing statistics"):] if "Printing statistics" in log else ""
    block = stats.split("=== design hierarchy ===")[0]
    resources = {}
    for line in block.splitlines():
        m = _RESOURCE_RE.match(line)
        if m:
            resources[m.group(2)] = resources.get(m.group(2), 0) + int(m.group(1))
    ok = code == 0 and bool(stats)
    if not ok:
        return ToolResult(False, "yosys", log, "\n".join(log.strip().splitlines()[-8:]))
    summary = ", ".join(f"{n} {k}" for k, n in sorted(resources.items())) or "no logic cells (design is constant?)"
    return ToolResult(True, "yosys", log, summary)


def find_yosys_datdir() -> Path | None:
    """Yosys share directory (techlibs and cell simulation models such as xilinx/cells_sim.v).

    SILICONIZE_YOSYS_DATDIR overrides; otherwise the share dir that belongs to the Yosys that
    find_yosys() runs: `yosys-config --datdir` for a native install, the yowasp-yosys package's
    bundled share dir for `yowasp-yosys`."""
    env = os.environ.get("SILICONIZE_YOSYS_DATDIR")
    if env:
        return Path(env)
    yosys = find_yosys()
    cfg = _find("yosys-config")
    if yosys and "yowasp" not in Path(yosys[0]).name and cfg:
        proc = subprocess.run([cfg, "--datdir"], capture_output=True, text=True)
        if proc.returncode == 0 and Path(proc.stdout.strip(), "simcells.v").exists():
            return Path(proc.stdout.strip())
    try:
        import yowasp_yosys

        share = Path(yowasp_yosys.__file__).parent / "share"
        if (share / "simcells.v").exists():
            return share
    except ImportError:
        pass
    return None
