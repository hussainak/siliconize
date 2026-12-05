# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Calibrate siliconize.timing against Xilinx ISE (Spartan-6 XC6SLX9-2): build probe designs, place and
route each in the register harness (siliconize.vendors.ise.timing_check), and compare trce's minimum
period with the model's estimate.

    PYTHONPATH=. python scripts/timing_probes.py [--jobs 6] [--only NAME...] [--out build/probes]
    PYTHONPATH=. python scripts/timing_probes.py --flow ice40 --jobs 2     # the same probes, Yosys + nextpnr
    PYTHONPATH=. python scripts/timing_probes.py --flow ecp5 --jobs 2
    PYTHONPATH=. python scripts/timing_probes.py --flow vivado --jobs 2   # Vivado on an Artix-7 (XILINX_VIVADO)

`--flow ice40|ecp5` runs the open flow on the same register harness (iCEBreaker's iCE40UP5K, ULX3S's ECP5-25F -6)
and takes nextpnr's post-route Fmax as the measured period, against the model family of that flow. Without --clock the
target is far above what the part reaches, so nextpnr works as hard as it can and Fmax is the real limit.
`--flow vivado` does the same with Vivado (siliconize.vendors.vivado.timing_check on the XC7A35T-1L, the model family
`xilinx7`): the measured period is the clock period minus the worst setup slack.

Writes <out>/results.json ({probe: {measured, model, worst_path}}) and prints the table used in
docs/TIMING.md. Probes are ordinary siliconize programs (strings below) plus designs from tests/programs.py.
The `--pipeline MHZ` option instead builds every probe pipelined for that clock (verifies the cut model).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from siliconize import timing  # noqa: E402
from siliconize.frontend import compile_file  # noqa: E402
from siliconize.verilog import emit_verilog  # noqa: E402
from siliconize import boards  # noqa: E402
from siliconize.vendors import flows, ise, vivado  # noqa: E402

HEAD = "from siliconize import SInt, UInt\n"


def _probes() -> dict[str, tuple[str, str | None]]:
    """name -> (python source or 'file:path', top)."""
    p: dict[str, tuple[str, str | None]] = {}
    for w in (4, 8, 16, 24, 32, 48, 64):
        p[f"add{w}"] = (f"def f(a: UInt[{w}], b: UInt[{w}]) -> UInt[{w + 1}]:\n    return a + b\n", None)
    for w in (8, 16):
        p[f"sum4_{w}"] = (f"def f(a: SInt[{w}], b: SInt[{w}], c: SInt[{w}], d: SInt[{w}]) -> SInt[{w + 2}]:\n"
                          "    return a + b + c + d\n", None)
        p[f"sum8_{w}"] = (f"from siliconize import Array\ndef f(x: Array[SInt[{w}], 8]) -> SInt[{w + 3}]:\n"
                          "    return sum(x)\n", None)
    for w in (8, 16, 32, 64):
        p[f"lt{w}"] = (f"def f(a: SInt[{w}], b: SInt[{w}]) -> UInt[1]:\n    return a < b\n", None)
    p["eq32"] = ("def f(a: UInt[32], b: UInt[32]) -> UInt[1]:\n    return a == b\n", None)
    p["max16"] = ("def f(a: SInt[16], b: SInt[16]) -> SInt[16]:\n    return max(a, b)\n", None)
    for n in (2, 4, 8):         # a chain of compare + select stages (an argmax): the nets between the stages
        p[f"argmax{n}"] = (f"from siliconize import Array\ndef f(x: Array[SInt[18], {n}]) -> UInt[{max(1, (n - 1).bit_length())}]:\n"
                           f"    best = x[0]\n    k = 0\n    for i in range(1, {n}):\n        if x[i] > best:\n"
                           "            best = x[i]\n            k = i\n    return k\n", None)
    p["mux16"] = ("def f(c: UInt[1], a: UInt[16], b: UInt[16]) -> UInt[16]:\n    return a if c else b\n", None)
    p["xor32"] = ("def f(a: UInt[32], b: UInt[32]) -> UInt[32]:\n    return a ^ b\n", None)
    for w in (8, 12, 16, 18, 24, 32, 40):
        p[f"mul{w}"] = (f"def f(a: SInt[{w}], b: SInt[{w}]) -> SInt[{2 * w}]:\n    return a * b\n", None)
    p["mul8u"] = ("def f(a: UInt[8], b: UInt[8]) -> UInt[16]:\n    return a * b\n", None)
    for w, k in ((8, 91), (16, 12345), (24, 1234567), (8, -3)):
        p[f"cmul{w}_{abs(k)}"] = (f"def f(a: SInt[{w}]) -> SInt[{w + abs(k).bit_length() + 1}]:\n"
                                  f"    return a * {k}\n", None)
    p["mac16"] = ("def f(a: SInt[16], b: SInt[16], c: SInt[32]) -> SInt[34]:\n    return a * b + c\n", None)
    for wa, wb in ((8, 4), (8, 8), (16, 8), (16, 16), (32, 16)):
        p[f"div{wa}_{wb}"] = (f"def f(a: UInt[{wa}], b: UInt[{wb}]) -> UInt[{wa}]:\n"
                              "    return a // b if b != 0 else 0\n", None)
    p["divs16_8"] = ("def f(a: SInt[16], b: SInt[8]) -> SInt[17]:\n    return a // b if b != 0 else 0\n", None)
    p["cdiv16_10"] = ("def f(a: UInt[16]) -> UInt[13]:\n    return a // 10\n", None)
    for wi in (4, 6, 8):
        tbl = [((k * 2654435761) >> 7) % 4093 - 2000 for k in range(1 << wi)]
        p[f"rom{wi}"] = (f"T = {tbl}\ndef f(i: UInt[{wi}]) -> SInt[12]:\n    return T[i]\n", None)
    p["vidx8"] = ("from siliconize import Array\ndef f(x: Array[UInt[8], 8], i: UInt[3]) -> UInt[8]:\n"
                  "    return x[i]\n", None)
    p["shlv16"] = ("def f(a: UInt[16], s: UInt[4]) -> UInt[31]:\n    return a << s\n", None)
    # (paths relative to the repository: the data files record them and are published)
    for name in ("div_wide", "div_var", "div_const", "rom_big", "shift_var", "big", "sort4", "mixed"):
        p[f"prog_{name}"] = ("file:tests/programs.py", name)
    p["ex_neuron"] = ("file:examples/neuron.py", None)
    p["ex_fixed_neuron"] = ("file:examples/fixed_neuron.py", None)
    for name in ("mlp_iris", "dot8", "div_chain", "poly", "mul_wide"):
        p[name if name == "mlp_iris" else f"pipe_{name}"] = ("file:tests/pipe_programs.py", name)
    return p


def _compile(name, spec, top, out):
    src, top = spec, top
    if src.startswith("file:"):
        path = ROOT / src[5:]
    else:
        path = out / f"{name}.py"
        path.write_text(HEAD + src)
    return compile_file(path, top)


# The open flows: board whose device and Yosys options are used, and nextpnr's option for a design with no pin
# constraints. iCEBreaker: iCE40UP5K (the only iCE40 board of the catalog); ULX3S 25F: ECP5-25F, speed grade 6.
OPEN = {"ice40": ("icebreaker", ""), "ecp5": ("ulx3s_25f", "--lpf-allow-unconstrained")}
# The model family each flow calibrates (the flow names the tool or the part, the family is siliconize.timing's).
FAMILY = {"spartan6": "spartan6", "ice40": "ice40", "ecp5": "ecp5", "vivado": "xilinx7"}


def nextpnr_timing(work: Path, design: str, graph, clock_mhz: float, flow: str) -> tuple[float | None, str]:
    """Yosys + nextpnr on the register harness of `graph` (a design file in `work`): (post-route Fmax in MHz, log tail)."""
    board, extra = OPEN[flow]
    spec = boards.get(board)
    tc = flows.tested_flow(spec)
    (work / "timing_top.v").write_text(ise.timing_harness(graph))
    key = {"icestorm": "nextpnr-ice40", "trellis": "nextpnr-ecp5"}[tc]
    exe = Path(sys.executable).parent
    script = (f'"{exe}/yowasp-yosys" -q -l synth.log -p "read_verilog {design} timing_top.v; '
              f'{flows.open_synth(spec, tc)} -top siliconize_timing_top -json t.json" && '
              f'"{exe}/yowasp-{key}" {" ".join(spec.device[key])} --json t.json --freq {clock_mhz:g} --seed 1 {extra} '
              f'--log pnr.log')
    p = subprocess.run(["bash", "-c", script], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = work / "pnr.log"
    return flows.parse_nextpnr_log(log.read_text() if log.exists() else "")[0], p.stdout[-300:]


def _stage_period(graph, fam: str) -> float:
    """The pipeliner's view of one unpipelined stage: the model's period with no margin and no input delay."""
    from siliconize.pipeline import pipeline

    return pipeline(graph, clock_mhz=1.0, family=fam, margin=0.0, input_delay=0.0).est_period


def vivado_period(work: Path, design: str, graph, clock_mhz: float) -> tuple[float | None, str]:
    """Vivado place and route of the register harness of `graph` (`design` is a file of `work`): (the achieved period in
    ns, summary). With a clock out of reach this is the part's limit: the clock period minus the worst setup slack."""
    r = vivado.timing_check(work, design, graph, clock_mhz)
    rep = r.report
    return (1000.0 / clock_mhz - rep.worst_slack if rep and rep.worst_slack is not None else None), r.summary[-300:]


def run_probe(name, spec, top, out: Path, clock_mhz: float, pipeline_mhz: float | None, flow: str = "spartan6"):
    d = out / name
    fam = FAMILY[flow]
    d.mkdir(parents=True, exist_ok=True)
    graph, _ = _compile(name, spec, top, d)
    if pipeline_mhz:
        from siliconize.pipeline import pipeline

        plan = pipeline(graph, clock_mhz=pipeline_mhz, family=fam)
        verilog = plan.verilog()
        model, latency = plan.est_period, plan.latency
        design, workdir = f"{graph.name}_pipe{pipeline_mhz:g}.v", f"timing_ise_pipe{pipeline_mhz:g}"
    else:
        verilog = emit_verilog(graph)
        model, latency = (timing.min_period(graph, fam) if flow == "spartan6" else _stage_period(graph, fam)), 1
        design, workdir = f"{graph.name}.v", "timing_ise"
    (d / design).write_text(verilog)
    if flow == "vivado":
        period, tail = vivado_period(d, design, graph, clock_mhz)
        measured = round(period, 3) if period else None
        print(f"{name:<18} model {model:7.2f}  measured {measured}  latency {latency}", flush=True)
        return name, {"model": round(model, 3), "latency": latency, "measured": measured, "ok": bool(period), "msg": tail}
    if flow != "spartan6":
        w = d / f"nextpnr_{flow}{'_pipe%g' % pipeline_mhz if pipeline_mhz else ''}"
        w.mkdir(exist_ok=True)
        shutil.copy(d / design, w / design)
        fmax, tail = nextpnr_timing(w, design, graph, clock_mhz, flow)
        measured = round(1000.0 / fmax, 3) if fmax else None
        print(f"{name:<18} model {model:7.2f}  measured {measured}  latency {latency}", flush=True)
        return name, {"model": round(model, 3), "latency": latency, "measured": measured, "ok": bool(fmax), "msg": tail}
    r = ise.timing_check(d, design, graph, clock_mhz, workdir=workdir)
    rep = getattr(r, "report", None)
    # requirement - slack = the worst path's data delay - clock skew + uncertainty. (trce's "minimum
    # period" is floored at the clock tree's switching limit, 2.666 ns on this part.)
    measured = round(1000.0 / clock_mhz - rep.worst_slack, 3) if rep and rep.worst_slack is not None else None
    row = {"model": round(model, 3), "latency": latency, "measured": measured,
           "min_period": rep.min_period if rep else None,
           "slack": rep.worst_slack if rep else None,
           "worst_path": rep.worst_path if rep else {}, "ok": bool(rep), "msg": r.summary[-300:]}
    print(f"{name:<18} model {model:7.2f}  measured {measured}  latency {latency}", flush=True)
    return name, row


def report(probes, out: Path, clock_mhz: float):
    """Model vs measured for every probe whose ISE report exists (markdown table + residual stats)."""
    fam = timing.family("spartan6")
    rows = []
    for name, (spec, top) in probes.items():
        twr = out / name / "timing_ise" / "timing.twr"
        if not twr.exists():
            continue
        graph, _ = _compile(name, spec, top, out / name)
        rep = ise.parse_twr(twr.read_text(errors="replace"))
        measured = 1000.0 / clock_mhz - rep.worst_slack
        model = timing.min_period(graph, fam)
        if not getattr(graph, "stages", None):  # the pipeliner's view: emitted signals, one stage
            from siliconize.pipeline import pipeline

            model = pipeline(graph, clock_mhz=1.0, family=fam.name, margin=0.0, input_delay=0.0).est_period
        rows.append((name, model, measured, rep.worst_path))
    print("| probe | model (ns) | ISE (ns) | model/ISE | ISE worst path |")
    print("|---|---:|---:|---:|---|")
    for name, model, meas, wp in rows:
        print(f"| {name} | {model:.2f} | {meas:.2f} | {model / meas:.2f} | {wp.get('levels', '?')} levels, "
              f"{wp.get('logic', '?')} logic + {wp.get('route', '?')} route |")
    import statistics as st
    ratios = [m / x for _, m, x, _ in rows if x > 3.0]  # below ~3 ns the harness/clock floor dominates
    errs = [m - x for _, m, x, _ in rows if x > 3.0]
    if ratios:
        print(f"\n{len(rows)} probes; on the {len(ratios)} above 3 ns: model/ISE median {st.median(ratios):.2f}, "
              f"min {min(ratios):.2f}, max {max(ratios):.2f}; error mean {st.mean(errs):+.2f} ns, "
              f"under-estimates {sum(e < 0 for e in errs)}, worst {min(errs):+.2f} ns")


def report_open(probes, out: Path, flow: str):
    """Model vs nextpnr for the probes of results.json (no builds: the model is re-evaluated, so a changed
    parameter is compared with the measurements already taken)."""
    import statistics as st

    measured = json.loads((out / "results.json").read_text())
    rows = []
    for name, (spec, top) in probes.items():
        if measured.get(name, {}).get("measured"):
            graph, _ = _compile(name, spec, top, out / name)
            rows.append((name, _stage_period(graph, FAMILY[flow]), measured[name]["measured"]))
    print("| probe | model (ns) | nextpnr (ns) | model/nextpnr |")
    print("|---|---:|---:|---:|")
    for name, model, meas in rows:
        print(f"| {name} | {model:.2f} | {meas:.2f} | {model / meas:.2f} |")
    errs = [m - x for _, m, x in rows]
    ratios = [m / x for _, m, x in rows]
    print(f"\n{len(rows)} probes: model/nextpnr median {st.median(ratios):.2f}, min {min(ratios):.2f}, max {max(ratios):.2f}; "
          f"error mean {st.mean(errs):+.2f} ns, under-estimates {sum(e < 0 for e in errs)}, worst {min(errs):+.2f} ns")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", type=Path, help="default: build/probes (build/probes_<flow> for the open flows)")
    ap.add_argument("--flow", choices=list(FAMILY), default="spartan6",
                    help="spartan6: ISE (default); ice40, ecp5: Yosys + nextpnr on the iCEBreaker / ULX3S part; "
                         "vivado: Vivado on the Arty A7's Artix-7")
    ap.add_argument("--clock", type=float, help="PERIOD constraint for P&R (MHz; default 100 for ISE, 200 for the "
                    "open flows: out of reach, so Fmax is the limit)")
    ap.add_argument("--pipeline", type=float, help="pipeline every probe for this clock (MHz) first")
    ap.add_argument("--report", action="store_true",
                    help="no ISE runs: re-read the existing reports and compare them with the current model")
    args = ap.parse_args()
    args.out = args.out or ROOT / "build" / ("probes" if args.flow == "spartan6" else f"probes_{args.flow}")
    args.clock = args.clock or (100.0 if args.flow == "spartan6" else 200.0)
    probes = _probes()
    if args.only:
        probes = {k: v for k, v in probes.items() if k in args.only}
    if args.report:
        return report(probes, args.out, args.clock) if args.flow == "spartan6" else report_open(probes, args.out, args.flow)
    args.out.mkdir(parents=True, exist_ok=True)
    resfile = args.out / ("results.json" if not args.pipeline else f"results_pipe{args.pipeline:g}.json")
    results = json.loads(resfile.read_text()) if resfile.exists() else {}
    with ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(run_probe, k, s, t, args.out, args.clock, args.pipeline, args.flow) for k, (s, t) in probes.items()]
        for f in futs:
            try:
                k, row = f.result()
                results[k] = row
            except Exception as exc:  # keep going: report at the end
                print("probe failed:", exc, flush=True)
    resfile.write_text(json.dumps(results, indent=1, sort_keys=True))
    print(f"wrote {resfile}")


if __name__ == "__main__":
    main()
