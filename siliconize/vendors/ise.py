# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Xilinx ISE 14.7 (Spartan-6 and older): vendor-netlist verification.

`netlist_check` answers the question RTL simulation cannot: *does the circuit the vendor tool
actually built behave like the Python?*  It

1. synthesizes the generated design with XST (a native ISE install, or the Docker image named by
   ``ISE_IMAGE``),
2. exports XST's netlist as structural Verilog with ``netgen -sim``,
3. simulates that netlist against the same golden Python vectors, using Xilinx's **official,
   unmodified UNISIM primitive models** and Icarus Verilog.

This is how the XST sign-extension miscompile (see verilog.py) was found.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from ..testbench import limit_vectors
from ..tools import ToolResult, _run, find_iverilog

IMAGE = os.environ.get("ISE_IMAGE")      # a Docker image with ISE 14.7, if there is no native install (no default)
PART = "xc6slx9-2-tqg144"
SETTINGS = "/opt/Xilinx/14.7/ISE_DS/settings64.sh"
UNISIM_CACHE = Path(os.environ.get("SILICONIZE_CACHE", Path.home() / ".cache" / "siliconize")) / "ise14.7-unisims"

_SYNTH_SCRIPT = """\
#!/usr/bin/env bash
set -eo pipefail
source {settings} >/dev/null
cd "$(dirname "$0")"
mkdir -p xst/projnav.tmp
echo 'verilog work "{design}"' > design.prj
cat > design.xst <<X
set -tmpdir "xst/projnav.tmp"
set -xsthdpdir "xst"
run
-ifn design.prj
-ifmt mixed
-top {top}
-ofn {top}.ngc
-ofmt NGC
-p {part}
-opt_mode Speed
-opt_level 1
-iobuf NO
X
xst -ifn design.xst -ofn {top}.syr > xst.log 2>&1 || {{ tail -30 xst.log; exit 1; }}
netgen -w -sim -ofmt verilog {top}.ngc {top}_netlist.v > netgen.log 2>&1 || {{ tail -30 netgen.log; exit 1; }}
{copy_unisims}
"""


def _docker() -> list[str] | None:
    exe = shutil.which("docker")
    if not exe or not IMAGE:
        return None
    probe = subprocess.run([exe, "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [exe] if probe.returncode == 0 else None


def _user_flag() -> list[str]:
    """Run the container so its files belong to the calling user: as that uid normally, and as
    container root under rootless Docker (which maps root, and only root, to the calling user)."""
    info = subprocess.run([*_docker(), "info", "--format", "{{.SecurityOptions}}"], capture_output=True, text=True)
    return ["-u", "0:0"] if "rootless" in info.stdout else ["-u", f"{os.getuid()}:{os.getgid()}"]


def available() -> str | None:
    """None if the check can run, else the reason it cannot."""
    if find_iverilog() is None:
        return "Icarus Verilog not found (needed to simulate vendor netlists with the UNISIM models)"
    if shutil.which("xst") or Path(SETTINGS).exists() or _docker():
        return None
    return "Xilinx ISE not found (install ISE 14.7, or set ISE_IMAGE to a Docker image that contains it)"


def _publish_unisims(src: Path) -> None:
    """Put the copied UNISIM models into the cache for every later run. Parallel tests (`pytest -n`) all find it
    empty the first time: copy to a private name beside it, then one atomic rename; the loser of the race keeps the
    winner's directory (the files are identical)."""
    UNISIM_CACHE.parent.mkdir(parents=True, exist_ok=True)
    private = UNISIM_CACHE.parent / f"{UNISIM_CACHE.name}.{os.getpid()}"
    shutil.rmtree(private, ignore_errors=True)
    shutil.copytree(src, private)
    try:
        os.rename(private, UNISIM_CACHE)
    except OSError:                 # already there (another process won)
        shutil.rmtree(private, ignore_errors=True)


def netlist_check(build_dir: Path, design: str, top: str, testbench: str) -> ToolResult:
    """Synthesize `design` (file in build_dir) with XST and run `testbench` on the netlist."""
    reason = available()
    if reason:
        return ToolResult(False, "ise", "", f"skipped: {reason}")
    build_dir = Path(build_dir).resolve()
    work = build_dir / "netlist_ise"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    shutil.copy(build_dir / design, work / design)
    need_unisims = not (UNISIM_CACHE / "LUT6.v").exists()
    copy = "cp -r /opt/Xilinx/14.7/ISE_DS/ISE/verilog/src/unisims ./unisims" if need_unisims else ""
    (work / "synth.sh").write_text(_SYNTH_SCRIPT.format(settings=SETTINGS, design=design, top=top, part=PART,
                                                        copy_unisims=copy))
    (work / "synth.sh").chmod(0o755)

    if shutil.which("xst") or Path(SETTINGS).exists():
        code, out = _run(["bash", "./synth.sh"], work)
    else:
        code, out = _run([*_docker(), "run", "--rm", "--entrypoint", "bash", *_user_flag(),
                          "-e", "HOME=/tmp", "-v", f"{work}:/work", "-w", "/work", IMAGE, "./synth.sh"], work)
    if code != 0:
        return ToolResult(False, "ise", out, "XST synthesis failed:\n" + "\n".join(out.strip().splitlines()[-10:]))
    if need_unisims:
        _publish_unisims(work / "unisims")

    # Simulate the netlist (module name == top) with the generated testbench and vectors.
    for f in build_dir.glob("*.hex"):   # golden vectors (stream designs: inputs and expected outputs)
        shutil.copy(f, work / f.name)
    netlist_lines = (work / f"{top}_netlist.v").read_text().count("\n")
    cycles = (build_dir / testbench).with_suffix(".cycles")
    (work / testbench).write_text(limit_vectors((build_dir / testbench).read_text(),
                                                float(cycles.read_text()) if cycles.exists() else None, netlist_lines))
    iverilog, vvp = find_iverilog()
    code, out = _run([*iverilog, "-g2005", "-o", "netlist.vvp", "-s", f"tb_{top}", "-s", "glbl",
                      "-y", str(UNISIM_CACHE), testbench, f"{top}_netlist.v"], work)
    if code != 0:
        return ToolResult(False, "ise", out, "netlist compile failed:\n" + "\n".join(out.strip().splitlines()[-10:]))
    code, out = _run([*vvp, "-n", "netlist.vvp"], work)
    lines = [ln for ln in out.splitlines() if ln.startswith(("PASS", "FAIL", "MISMATCH"))]
    passed = code == 0 and any(ln.startswith("PASS") for ln in lines) and not any(
        ln.startswith(("FAIL", "MISMATCH")) for ln in lines)
    return ToolResult(passed, "ise", out, "\n".join(lines[:11]) or out.strip()[-500:])


# -- timing: place and route + trce ---------------------------------------------------------
#
# `timing_check` measures what the design alone can do on the device: a small harness
# (`siliconize_timing_top`, ISE-only, never part of the portable core) feeds every input port from a
# flip-flop of a serial shift chain and captures every output in a parallel-load shift register, so
# all of the design's paths are register-to-register and covered by one PERIOD constraint. The
# harness's own paths are a single LUT long. The flow is XST -> ngdbuild -> map -> par -> trce,
# the same as the board build script of `boards/mojo_v3.py`, and `parse_twr` reads its report
# (also the board build's `ise/mojo_top.twr`: `python -m siliconize.vendors.ise build/ise/mojo_top.twr`).

@dataclass
class TimingReport:
    """What `trce` says about one PERIOD constraint (all times in ns)."""
    constraint: str = ""
    period: float | None = None        # requirement
    min_period: float | None = None    # achieved (critical path incl. clock skew/uncertainty)
    worst_slack: float | None = None   # worst setup slack; negative = failed
    errors: int | None = None          # failing paths
    score: int | None = None
    worst_path: dict = field(default_factory=dict)  # source, destination, delay, levels

    @property
    def met(self) -> bool:
        return self.period is not None and not self.errors and (self.worst_slack is None or self.worst_slack >= 0)

    @property
    def fmax_mhz(self) -> float | None:
        return 1000.0 / self.min_period if self.min_period else None

    def summary(self) -> str:
        if self.period is None:
            return "no PERIOD constraint found in the timing report"
        s = f"timing {'MET' if self.met else 'FAILED'} at {1000.0 / self.period:.1f} MHz ({self.period:.3f} ns): "
        s += f"worst slack {self.worst_slack:+.3f} ns" if self.worst_slack is not None else "no constrained paths"
        if self.min_period:
            s += f", minimum period {self.min_period:.3f} ns (Fmax {self.fmax_mhz:.1f} MHz)"
        if self.errors:
            s += f", {self.errors} failing path(s)"
        p = self.worst_path
        if p:
            s += (f"\n  worst path: {p.get('source')} -> {p.get('destination')}, {p.get('delay')} ns data path, "
                  f"{p.get('levels')} logic level(s)")
        return s


def parse_twr(text: str) -> TimingReport:
    """Parse an ISE `trce` report (.twr): the first PERIOD constraint and the overall summary."""
    r = TimingReport()
    m = re.search(r"^Timing constraint: (.*PERIOD.*)$", text, re.M)
    if not m:
        return r
    r.constraint = m.group(1).strip().rstrip(";")
    start = m.end()
    nxt = re.search(r"^(Timing constraint:|Derived Constraint Report|Data Sheet report:)", text[start:], re.M)
    body = text[start:start + nxt.start()] if nxt else text[start:]
    per = re.search(r"PERIOD\s+TIMEGRP\s+\"?[^\"\s]+\"?\s+([\d.]+)\s*(ns|MHz)", r.constraint)
    req = re.search(r"Requirement:\s+([\d.]+)ns", body)
    if per:
        v = float(per.group(1))
        r.period = v if per.group(2) == "ns" else 1000.0 / v
    elif req:
        r.period = float(req.group(1))
    mp = re.search(r"Minimum period is\s+([\d.]+)ns", body)
    if mp:
        r.min_period = float(mp.group(1))
    er = re.search(r"(\d+) timing errors? detected", body)
    if er:
        r.errors = int(er.group(1))
    slacks = [(float(s.group(1)), s.start()) for s in re.finditer(r"Slack \(setup path\):\s+(-?[\d.]+)ns", body)]
    if slacks:
        r.worst_slack, pos = min(slacks)
        end = body.find("Slack (setup path)", pos + 10)
        block = body[pos:end if end > 0 else len(body)]
        for key, pat in (("source", r"Source:\s+(\S+)"), ("destination", r"Destination:\s+(\S+)"),
                         ("delay", r"Data Path Delay:\s+([\d.]+)ns"), ("levels", r"Levels of Logic = (\d+)"),
                         ("logic", r"Total\s+[\d.]+ns \(([\d.]+)ns logic"), ("route", r"ns logic, ([\d.]+)ns route")):
            mm = re.search(pat, block)
            if mm:
                r.worst_path[key] = mm.group(1)
    elif r.min_period is not None and r.period is not None:
        r.worst_slack = r.period - r.min_period
    sc = re.search(r"Timing errors: (\d+)\s+Score: (\d+)", text)
    if sc:
        r.score = int(sc.group(2))
        if r.errors is None:
            r.errors = int(sc.group(1))
    return r


def timing_harness(graph) -> str:
    """ISE-only harness: every design port is driven from / captured into flip-flops."""
    from ..verilog import port_names

    ins, outs = port_names(graph)
    in_w = [n.attrs["type"].width for n in graph.inputs]
    out_w = [t.width for _, _, t in graph.outputs]
    stream = bool(getattr(graph, "is_stream", False))
    ni, no = sum(in_w) + 2 + stream, sum(out_w) + 1 + stream   # + in_valid, out_ready (in_end) / out_valid (out_end)
    conns, off = [".clk(clk)", ".rst(ld_q)", ".in_valid(sin[0])", ".in_ready(in_ready)"], 2 + stream
    for name, w in zip(ins, in_w):
        conns.append(f".{name}(sin[{off + w - 1}:{off}])")
        off += w
    conns += [".out_valid(out_valid)", ".out_ready(sin[1])"]   # back-pressure from a register, as on a board
    if stream:
        conns += [".in_end(sin[2])", ".out_end(out_end)"]
    decls, cat = (["    wire out_end;"], ["out_end"]) if stream else ([], [])
    for name, w in zip(outs, out_w):
        decls.append(f"    wire [{w - 1}:0] r_{name};")
        conns.append(f".{name}(r_{name})")
        cat.append(f"r_{name}")
    return f"""\
// Timing harness for `{graph.name}` (generated by siliconize for ISE trce; not part of the design).
module siliconize_timing_top (input wire clk, input wire din, input wire ld, output wire dout);
    (* shreg_extract = "no" *) reg [{ni - 1}:0] sin;
    (* shreg_extract = "no" *) reg [{no - 1}:0] sout;
    reg ld_q;
    wire in_ready, out_valid;
{chr(10).join(decls)}
    {graph.module} u_dut ({", ".join(conns)});
    always @(posedge clk) begin
        ld_q <= ld;
        sin  <= {{sin[{ni - 2}:0], din ^ in_ready}};
        sout <= ld_q ? {{{", ".join(cat + ["out_valid"])}}} : {{1'b0, sout[{no - 1}:1]}};
    end
    assign dout = sout[0];
endmodule
"""


_PAR_SCRIPT = """\
#!/usr/bin/env bash
set -eo pipefail
source {settings} >/dev/null
cd "$(dirname "$0")"
mkdir -p xst/projnav.tmp
printf 'verilog work "{design}"\\nverilog work "timing_top.v"\\n' > design.prj
cat > design.xst <<X
set -tmpdir "xst/projnav.tmp"
set -xsthdpdir "xst"
run
-ifn design.prj
-ifmt mixed
-top siliconize_timing_top
-ofn timing.ngc
-ofmt NGC
-p {part}
-opt_mode Speed
-opt_level 1
X
cat > timing.ucf <<X
NET "clk" TNM_NET = clk;
TIMESPEC TS_clk = PERIOD "clk" {period:.3f} ns HIGH 50%;
X
xst -ifn design.xst -ofn timing.syr > xst.log 2>&1 || {{ tail -30 xst.log; exit 1; }}
ngdbuild -uc timing.ucf -p {part} timing.ngc timing.ngd > ngdbuild.log 2>&1 || {{ tail -30 ngdbuild.log; exit 1; }}
map -w -p {part} -o timing_map.ncd timing.ngd timing.pcf > map.log 2>&1 || {{ tail -30 map.log; exit 1; }}
par -w timing_map.ncd timing.ncd timing.pcf > par.log 2>&1 || {{ tail -30 par.log; exit 1; }}
trce -v 3 -s 2 -n 3 -fastpaths -o timing.twr timing.ncd timing.pcf > trce.log 2>&1 || {{ tail -30 trce.log; exit 1; }}
"""


def _ise_native() -> bool:
    return bool(shutil.which("xst") or Path(SETTINGS).exists())


def timing_available() -> str | None:
    """None if `timing_check` can run (it needs ISE, not Icarus), else the reason it cannot."""
    if _ise_native() or _docker():
        return None
    return "Xilinx ISE not found (install ISE 14.7, or set ISE_IMAGE to a Docker image that contains it)"


def run_script(work: Path, script: str, timeout: int = 3600) -> tuple[int, str]:
    """Run a bash script in `work` with ISE (native, or in the Docker image)."""
    (work / "run.sh").write_text(script)
    (work / "run.sh").chmod(0o755)
    if _ise_native():
        return _run(["bash", "./run.sh"], work, timeout)
    return _run([*_docker(), "run", "--rm", "--entrypoint", "bash", *_user_flag(),
                 "-e", "HOME=/tmp", "-v", f"{work}:/work", "-w", "/work", IMAGE, "./run.sh"], work, timeout)


def timing_check(build_dir: Path, design: str, graph, clock_mhz: float = 50.0,
                 workdir: str = "timing_ise") -> ToolResult:
    """Place and route `design` (a file in build_dir whose top is `graph.name`) in the register
    harness on an XC6SLX9-2 and report trce's verdict for a `clock_mhz` PERIOD constraint.

    `result.summary` is human-readable; `result.report` is the parsed :class:`TimingReport`."""
    reason = timing_available()
    if reason:
        res = ToolResult(False, "ise", "", f"skipped: {reason}")
        res.report = None
        return res
    build_dir = Path(build_dir).resolve()
    work = build_dir / workdir
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy(build_dir / design, work / design)
    (work / "timing_top.v").write_text(timing_harness(graph))
    code, out = run_script(work, _PAR_SCRIPT.format(settings=SETTINGS, design=design, part=PART,
                                                    period=1000.0 / clock_mhz))
    if code != 0 or not (work / "timing.twr").exists():
        res = ToolResult(False, "ise", out, "ISE implementation failed:\n" + "\n".join(out.strip().splitlines()[-10:]))
        res.report = None
        return res
    report = parse_twr((work / "timing.twr").read_text(errors="replace"))
    res = ToolResult(report.met, "ise", out, report.summary())
    res.report = report
    return res


def _main(argv=None) -> int:
    """python -m siliconize.vendors.ise <report.twr> ...: print met/failed and the worst slack."""
    import sys

    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        print("usage: python -m siliconize.vendors.ise <report.twr> ...", file=sys.stderr)
        return 2
    ok = True
    for p in paths:
        rep = parse_twr(Path(p).read_text(errors="replace"))
        print(f"{p}: {rep.summary()}")
        ok &= rep.met
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
