#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Does every reference design meet the board's clock with the open flow (iCE40 and ECP5, Yosys + nextpnr)?

Every design of scripts/hw_regress.py is compiled for a board (`--board B --lint`: the board's clock and device; the
compiler's own timing estimate is printed) and built with the board's open flow.  Per design the table has the model's
estimated period (the pipeline plan, a stream's yield datapath, a cycle-level design's register update; multi-cycle
designs are scheduled into phases under the clock and print none), the latency, nextpnr's Fmax against the clock, and
the resources.

    .venv/bin/python scripts/calibrate_open.py --board icebreaker [--jobs 2] [NAME...]

nextpnr times the whole board design (UART wrapper, FIFOs), so its period is only a bound for the datapath (the wrapper
alone reaches about 30 MHz on the iCE40UP5K).  The datapath against nextpnr, operation by operation, is
`timing_probes.py --flow`.  Results go to build/calibrate_open/<board>/results.json and the table is printed as
Markdown.  Builds are cached by content hash in build/hw_regress_cache.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import shutil
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import hw_regress as hw                                                   # noqa: E402
from siliconize import boards                                                 # noqa: E402
from siliconize.vendors import flows                                          # noqa: E402

OUT = hw.ROOT / "build" / "calibrate_open"
_PIPE = re.compile(r"estimated Fmax ([\d.]+) MHz")
_LATENCY = re.compile(r"latency (\d+) cycle")
_UPDATE = re.compile(r"register update \(one cycle[^)]*\):? estimated ([\d.]+) ns")


def model_period(log: str) -> tuple[float | None, int | None]:
    """(the compiler's estimated period in ns, latency in cycles) from its console output: the slowest of the
    pipeline plan's (or stream yield datapath's) estimate and the register update's; None for a multi-cycle design."""
    periods = [1000.0 / float(m) for m in _PIPE.findall(log)]
    periods += [float(m) for m in _UPDATE.findall(log)]
    lat = _LATENCY.search(log)
    return (max(periods) if periods else None), (int(lat.group(1)) if lat else None)


def failure(log: str) -> str:
    """Why a design has no result: the board has no pins for it, the device is too small (nextpnr cannot place it), or
    the compiler or a tool failed."""
    if "no more free header pins" in log:
        return "no pins"
    if re.search(r"no BELs remaining|Failed to expand region|does not fit|refus", log):
        return "too big for the device"
    return "failed"


def build(name: str, board: str, flow: str, root: Path) -> dict:
    source, top, flags = hw.DESIGNS[name]
    out = root / name
    shutil.rmtree(out, ignore_errors=True)
    res = {"design": name, "board": board}
    if callable(source):
        try:
            source = source()
        except RuntimeError as e:
            return {**res, "status": "no source", "log": str(e)[-500:]}
    cmd = [hw.PY, "-m", "siliconize", source, "--board", board, "--lint", "-o", str(out), *flags]
    if top:
        cmd += ["--top", top]
    code, log = hw.run(cmd)
    res["model_ns"], res["latency"] = model_period(log)
    if code != 0:
        return {**res, "status": failure(log), "log": log[:300] + log[-300:]}
    spec = boards.get(board)
    script = out / flows.script_name(flow)          # (a missed clock still ends in a bitstream and a Fmax to read)
    script.write_text(script.read_text().replace("--seed 1", "--seed 1 --timing-allow-fail"))
    r, _ = flows.run_flow_cached(out, spec, flow, hw.CACHE)
    if not r.ok:
        return {**res, "status": failure(r.log), "log": r.log[-600:]}
    res.update(status="built", target_mhz=spec.clock_hz / 1e6, fmax=r.fmax_mhz,
               real_ns=None if not r.fmax_mhz else 1000.0 / r.fmax_mhz,
               met=bool(r.fmax_mhz and r.fmax_mhz >= spec.clock_hz / 1e6), **r.generic_resources())
    return res


def table(rows: list[dict]) -> str:
    f = lambda v, p=1: "-" if v is None else f"{v:.{p}f}"                          # noqa: E731
    lines = ["| design | status | latency | model ns | nextpnr ns | target MHz | Fmax MHz | met | LUTs | DSP |",
             "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['design']} | {r['status']} | {r.get('latency') or '-'} | {f(r.get('model_ns'))} | "
                     f"{f(r.get('real_ns'))} | {f(r.get('target_mhz'))} | {f(r.get('fmax'))} | "
                     f"{'-' if 'met' not in r else 'yes' if r['met'] else 'NO'} | {r.get('luts', '-')} | {r.get('dsps', '-')} |")
    return "\n".join(lines) + "\n"


def compare(before: list[dict], after: list[dict]) -> str:
    """Before and after a model change, per design: latency, LUTs, DSPs and whether nextpnr met the clock."""
    old = {r["design"]: r for r in before}
    verdict = lambda r: r["status"] if r["status"] != "built" else "met" if r["met"] else "NOT MET"     # noqa: E731
    lines = ["| design | latency before / after | LUTs before / after | DSP before / after | clock before | clock after |",
             "|---|---|---|---|---|---|"]
    for r in after:
        o = old.get(r["design"], {"status": "-"})
        same = all(o.get(k) == r.get(k) for k in ("latency", "luts", "dsps")) and verdict(o) == verdict(r)
        lines.append(f"| {r['design']}{' (unchanged)' if same else ''} | {o.get('latency') or '-'} / {r.get('latency') or '-'} | "
                     f"{o.get('luts', '-')} / {r.get('luts', '-')} | {o.get('dsps', '-')} / {r.get('dsps', '-')} | "
                     f"{verdict(o)} | {verdict(r)} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("designs", nargs="*", help=f"subset of: {', '.join(hw.DESIGNS)}")
    ap.add_argument("--board", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--table", action="store_true", help="only print the table of the last run")
    ap.add_argument("--before", type=Path, help="with --table: results.json of an earlier run, compared with this one")
    args = ap.parse_args()
    spec = boards.get(args.board)
    flow = flows.tested_flow(spec)
    if flow not in flows.OPEN_FLOWS:
        ap.error(f"{args.board}: not an open flow board")
    hw.BOARD, hw.FLOW = spec.name, flow
    names = args.designs or list(hw.DESIGNS)
    root = OUT / spec.name
    root.mkdir(parents=True, exist_ok=True)
    if args.table:
        rows = [{**r, "status": r["status"] if r["status"] == "built" else failure(r.get("log", ""))}
                for r in json.loads((root / "results.json").read_text())]
        print(compare(json.loads(args.before.read_text()), rows) if args.before else table(rows))
        return 0
    hw.BUILD = root                                          # (generated ML sources go next to the builds)

    def one(n):
        r = build(n, spec.name, flow, root)
        print(f"{n}: {r['status']} model={r.get('model_ns')} real={r.get('real_ns')}", flush=True)
        return r

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(one, names))
    old = {r["design"]: r for r in json.loads((root / "results.json").read_text())} if (root / "results.json").exists() else {}
    old.update({r["design"]: r for r in rows})                  # (a run of a few designs keeps the others' results)
    rows = [old[n] for n in hw.DESIGNS if n in old]
    (root / "results.json").write_text(json.dumps(rows, indent=1))
    (root / "table.md").write_text(table(rows))
    print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
