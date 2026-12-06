# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Behaviour-preservation safety net for refactors: hash every generated artifact of a broad design set.

    python scripts/snapshot_verilog.py build/snapshot_before.json
    ... refactor ...
    python scripts/snapshot_verilog.py build/snapshot_after.json --compare build/snapshot_before.json

Every public function of the test program modules, the examples and the benchmarks is compiled through the
command line (in-process) in six variants: default, ``--clock 50MHz``, ``--board mojo_v3`` (Spartan-6), ``--board icebreaker`` /
``ulx3s_25f`` (iCE40 and ECP5, the delay models of the open flows) and ``--board arty_a7_35`` (Artix-7), without the
default check chain: only generation is hashed.  The SHA-256
of every file written (Verilog, testbench, vectors, board wrapper, host layout JSON, board testbench, build
scripts; not the tools' logs, which hold their run times) and of the console output goes into the JSON file.  A design or variant that legitimately fails to
compile is recorded with its exit code and the hash of its error message.

``--ignore-src-comments`` hashes the files without the Python source comments (``// file.py:line``,
siliconize.srcmap), so that a change of the source references alone compares as identical.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = [f"tests/{n}.py" for n in ("programs", "seq_programs", "fixed_programs", "sched_programs",
                                     "pipe_programs", "stream_programs", "numpy_programs")]
VARIANTS = {"default": [], "clock50": ["--clock", "50MHz"], "board": ["--board", "mojo_v3"],
            "ice40": ["--board", "icebreaker"], "ecp5": ["--board", "ulx3s_25f"],   # (the open families: their delay models)
            "xilinx7": ["--board", "arty_a7_35"]}                                       # (Artix-7: delay model and fit estimate)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sources() -> list[Path]:
    found = [ROOT / m for m in MODULES if (ROOT / m).exists()]
    found += sorted(p for p in (ROOT / "examples").glob("*.py") if not p.name.startswith("test_"))
    found += sorted((ROOT / "benchmarks").glob("*/*.py"))
    return found


def scratch_copy(src: Path, tmp: Path) -> Path:
    """A copy of an example or benchmark (the file and the files next to it, so its local imports work) in `tmp`:
    compiling a program runs it (its ``__main__`` is observed), and whatever it writes next to itself must land
    there, never in the source tree. The test program modules are libraries of functions and are compiled in place."""
    if (ROOT / "tests") in src.parents:
        return src
    dest = tmp / "src"
    dest.mkdir()
    for f in src.parent.iterdir():
        if f.is_file():
            shutil.copy(f, dest / f.name)
    return dest / src.name


def functions(path: Path) -> list[str]:
    """Public functions defined in the file (loaded the way the compiler loads it)."""
    from siliconize.frontend import load_module

    mod = load_module(path)
    return [n for n, f in vars(mod).items()
            if inspect.isfunction(f) and f.__module__ == mod.__name__ and not n.startswith("_")]


def run_one(task: tuple[str, str, str, bool]) -> tuple[str, dict]:
    """Compile one design in one variant in a scratch directory; return {file: sha} plus the console hash."""
    src, top, variant, ignore_src = task
    from siliconize import cli, srcmap
    from siliconize.cli import main

    def content(p: Path) -> bytes:
        return srcmap.strip_comments(p.read_text()).encode() if ignore_src and p.suffix == ".v" else p.read_bytes()

    cli._default_chain = lambda args, board: args      # hash what is generated, do not run the tools

    key = f"{Path(src).relative_to(ROOT)}:{top}:{variant}"
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        work = scratch_copy(Path(src), Path(tmp))
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main([str(work), "--top", top, "-o", "o"] + VARIANTS[variant])
        except SystemExit as exc:
            code = exc.code
        except Exception as exc:  # noqa: BLE001  a crash is a result too
            code = f"crash {type(exc).__name__}: {exc}"
        files = {p.name: sha(content(p)) for p in sorted(Path("o").glob("*")) if p.is_file() and p.suffix != ".log"} if Path("o").exists() else {}
        console = sha((out.getvalue() + "\n--\n" + err.getvalue()).replace(str(work.parent), str(Path(src).parent)).encode())
        return key, {"exit": code, "files": files, "console": console}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--skip", action="append", default=[], help="leave out sources whose path contains this "
                    "(quick runs: --skip benchmarks; the comparison then covers only what ran)")
    ap.add_argument("--variant", action="append", choices=list(VARIANTS), help="only these variants (default: all)")
    ap.add_argument("--ignore-src-comments", action="store_true", help="hash Verilog without the source comments")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    tasks = [(str(p), top, v, args.ignore_src_comments) for p in sources() if not any(x in str(p) for x in args.skip)
             for top in functions(p) for v in (args.variant or VARIANTS)]
    with ProcessPoolExecutor(args.j) as pool:
        result = dict(pool.map(run_one, tasks, chunksize=4))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, sort_keys=True))
    ok = sum(1 for r in result.values() if r["exit"] == 0)
    print(f"{len(result)} design x variant runs, {ok} compiled, {len(result) - ok} failed (recorded)")
    if args.compare:
        before = json.loads(args.compare.read_text())
        bad = [k for k in sorted(set(result) if args.skip or args.variant else set(before) | set(result)) if before.get(k) != result.get(k)]
        for k in bad:
            print("DIFFERS:", k)
        print("IDENTICAL" if not bad else f"{len(bad)} DIFFER")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
