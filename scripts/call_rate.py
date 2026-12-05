# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Calls per second of one design on a board: a loop of single calls against one ``call_many``.

    python scripts/call_rate.py --board mojo_v3 --port /dev/ttyACM0 examples/gcd.py
    python scripts/call_rate.py --board mojo_v3 --port sim examples/gcd.py --calls 200     # the simulated board

The board must already hold the design of FILE (built and loaded as ``siliconize FILE --board B --build`` or
``hw_regress.py`` do; a single function, the design ``siliconize FILE --top T --board B`` builds): it is checked by the
design hash, so a different design is refused. The same random vectors go through both ways; the results must be equal
and equal to the Python function. Prints the calls per second of each way, the ratio, and the link statistics
(a nonzero retry count is a real finding, docs/BOARDS.md).

A single call is one round trip over USB (about a millisecond or more: the host waits for the answer); `call_many`
writes the frames back to back and keeps up to the design's FIFO depth in flight (64 on the Mojo V3), so it is bounded
by the link, not by the round trip. In a program: `f.call_many(list_of_args)` instead of `[f(*a) for a in list_of_args]`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from siliconize import device  # noqa: E402
from siliconize.testbench import generate_inputs  # noqa: E402


def measure(dev, vectors: list, singles: int) -> dict:
    """Seconds per way for `vectors` (single calls: only the first `singles`), with the results of both."""
    t = time.perf_counter()
    one = [dev.call(*v) for v in vectors[:singles]]
    t_single = time.perf_counter() - t
    t = time.perf_counter()
    many = dev.call_many(vectors)
    t_many = time.perf_counter() - t
    return {"single": singles / t_single, "many": len(vectors) / t_many, "one": one, "many_results": many}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("source", type=Path, help="the Python file with the design")
    p.add_argument("--top", help="the function (default: the only one)")
    p.add_argument("--board", required=True, help="the board the design was built for")
    p.add_argument("--port", required=True, help="the serial port ('sim': the simulated board)")
    p.add_argument("--calls", type=int, default=2000, help="calls through call_many (default 2000)")
    p.add_argument("--single-calls", type=int, default=200, help="calls made one at a time (default 200)")
    a = p.parse_args(argv)
    dev = device.open(a.source, a.top, target="fpga", port=a.port, board=a.board)
    try:
        vectors, _ = generate_inputs(dev.graph, a.calls, 1)
        vectors = (vectors * (a.calls // len(vectors) + 1))[:a.calls]
        singles = min(a.single_calls, len(vectors))
        r = measure(dev, vectors, singles)
        want = [dev.fn(*v) for v in vectors]
        if r["many_results"] != want or r["one"] != want[:singles]:
            print("MISMATCH: the board's results differ from Python", file=sys.stderr)
            return 1
        stats = dev.board.stats
        print(f"{dev.name} on {a.board}: results equal Python for {len(vectors)} calls")
        print(f"  single calls : {r['single']:9.0f} calls/s  ({singles} calls, one round trip each)")
        print(f"  call_many    : {r['many']:9.0f} calls/s  ({len(vectors)} calls, pipelined)")
        print(f"  call_many is {r['many'] / r['single']:.1f} times faster")
        print(f"  link: {stats}")
        return 0
    finally:
        dev.close()


if __name__ == "__main__":
    sys.exit(main())
