# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""RTL co-simulation: drive the generated Verilog from Python, one call at a time or in batches.

The generated top level is compiled once with Verilator (``--cc --exe --build``) together with a
small C++ harness, and the resulting simulator runs as a persistent child process.  It speaks a
line protocol on stdin/stdout:

    host -> sim:  one hex word per input frame, then a line "."  (end of batch)
    sim -> host:  one hex word per result, then "."              ("! message" on error)

Frames are packed like the board's UART frames: the arguments little-endian, first parameter in
the least significant bits (see :func:`siliconize.host.pack_word`).  Hex text keeps any width exact
(e.g. 81-bit results).

The harness drives the design strictly through the top-level contract (``siliconize/verilog.py``):
it offers the next input with ``in_valid`` until a rising clock edge on which ``in_ready`` is
high, and takes a result on every rising edge with ``out_valid && out_ready``, so designs with
stalls and variable latency work unchanged.  ``out_ready`` is pulled low on a pseudo-random
fraction of the cycles (``stall``, default 25%), and a result left waiting must stay valid and
unchanged until it is taken, else the harness reports an error: every co-simulation also checks
output back-pressure.  Simulators are cached per design under :func:`cache_dir`, keyed by a
hash of the Verilog, the harness and the Verilator version.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .tools import VERILATOR_BUILD, find_verilator, verilator_path_problem

# Cycles without an accepted input or a result before the harness reports a hang.
STALL_LIMIT = 10_000_000


def cache_dir() -> Path:
    """Where built simulators are kept: $SILICONIZE_CACHE_DIR, else $XDG_CACHE_HOME/siliconize, else ~/.cache/siliconize."""
    env = os.environ.get("SILICONIZE_CACHE_DIR")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "siliconize"


_VERILATOR_VERSION: str | None = None


def _verilator_version(exe: str) -> str:
    global _VERILATOR_VERSION
    if _VERILATOR_VERSION is None:
        out = subprocess.run([exe, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        _VERILATOR_VERSION = out.stdout.strip()
    return _VERILATOR_VERSION


def build_verilator(name: str, top: str, sources: dict[str, str], harness: str,
                    extra_args: tuple[str, ...] = ()) -> Path:
    """Build (or reuse from the cache) a Verilator executable for `top` with a C++ `harness`.

    `sources` maps file names to Verilog text.  Returns the path of the executable.
    """
    exe = find_verilator()
    if exe is None:
        raise RuntimeError("Verilator not found (`pip install verilator`)")
    if problem := verilator_path_problem(exe):
        raise RuntimeError(problem)
    h = hashlib.sha256()
    for part in (_verilator_version(exe), top, harness, *extra_args, *sorted(sources.items())):
        h.update(repr(part).encode())
    key = h.hexdigest()[:20]
    root = cache_dir() / "sim"
    target = root / f"{name}-{key}"
    if target.exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"build-{name}-", dir=root))
    try:
        files = []
        for fname, text in sources.items():
            (work / fname).write_text(text)
            files.append(fname)
        (work / "harness.cpp").write_text(harness)
        cmd = [exe, "--cc", "--exe", "--build", *VERILATOR_BUILD, "-Wno-fatal", "-Wno-lint", "-Wno-style",
               "--top-module", top, "-Mdir", "obj", "-o", "sim", *extra_args, *files, "harness.cpp"]
        proc = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        built = work / "obj" / "sim"
        if proc.returncode != 0 or not built.exists():
            raise RuntimeError(f"Verilator build of {top} failed:\n{proc.stdout[-4000:]}")
        tmp_target = root / f".{name}-{key}.{os.getpid()}"
        shutil.copy2(built, tmp_target)
        os.replace(tmp_target, target)   # atomic: concurrent builders agree on the result
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return target


# --- C++ helpers shared by the harnesses ---------------------------------------------

CPP_BITS = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

typedef std::vector<uint32_t> Words;   // little-endian 32-bit words

static Words parse_hex(const std::string& s, int nwords) {
    Words w(nwords, 0);
    int bit = 0;
    for (int i = (int)s.size() - 1; i >= 0; --i) {
        char c = s[i];
        int v;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else continue;
        if (bit / 32 < nwords) w[bit / 32] |= (uint32_t)v << (bit % 32);
        bit += 4;
    }
    return w;
}

static uint64_t get_bits(const Words& w, int off, int width) {   // width <= 64
    uint64_t v = 0;
    for (int i = 0; i < width; ++i) {
        int b = off + i;
        if ((w[b / 32] >> (b % 32)) & 1u) v |= (uint64_t)1 << i;
    }
    return v;
}

static void put_bits(Words& w, int off, int width, uint64_t v) {
    for (int i = 0; i < width; ++i) {
        int b = off + i;
        if ((v >> i) & 1u) w[b / 32] |= 1u << (b % 32);
    }
}

static std::string to_hex(const Words& w) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (int i = (int)w.size() - 1; i >= 0; --i)
        for (int k = 28; k >= 0; k -= 4) s += d[(w[i] >> k) & 15u];
    size_t nz = s.find_first_not_of('0');
    return nz == std::string::npos ? std::string("0") : s.substr(nz);
}
"""


def _set_port(name: str, offset: int, width: int, src: str) -> list[str]:
    if width <= 64:
        return [f"    top->{name} = get_bits({src}, {offset}, {width});"]
    return [f"    top->{name}[{i}] = (uint32_t)get_bits({src}, {offset + 32 * i}, {min(32, width - 32 * i)});"
            for i in range((width + 31) // 32)]


def _get_port(name: str, offset: int, width: int, dst: str) -> list[str]:
    if width <= 64:
        return [f"    put_bits({dst}, {offset}, {width}, (uint64_t)top->{name});"]
    return [f"    put_bits({dst}, {offset + 32 * i}, {min(32, width - 32 * i)}, (uint64_t)top->{name}[{i}]);"
            for i in range((width + 31) // 32)]


def rtl_harness(top: str, inputs: list[dict], outputs: list[dict], stream: bool = False) -> str:
    """C++ harness for the generated top level `top` (fields as in the board layout).

    `stream`: a stream design (siliconize.stream). Every word is one transfer with the end flag right
    after the fields (``in_end`` / ``out_end``); the reply lists every output transfer, and a batch
    is complete once every input was taken and as many end markers came out as went in."""
    in_bits = sum(f["width"] for f in inputs) + stream
    out_bits = sum(f["width"] for f in outputs) + stream
    in_words, out_words = max(1, (in_bits + 31) // 32), max(1, (out_bits + 31) // 32)
    set_inputs = [ln for f in inputs for ln in _set_port(f["name"], f["offset"], f["width"], "in")]
    get_outputs = [ln for f in outputs for ln in _get_port(f["name"], f["offset"], f["width"], "out")]
    if stream:
        set_inputs.append(f"    top->in_end = get_bits(in, {in_bits - 1}, 1);")
        get_outputs.append(f"    put_bits(out, {out_bits - 1}, 1, (uint64_t)top->out_end);")
        init = " top->in_end = 0;"
        count = f"for (const Words& w : batch) ends_in += get_bits(w, {in_bits - 1}, 1);"
        busy = "next < batch.size() || done < ends_in"
        on_give = """if (top->out_end && ++done > ends_in) { reply += "! more end markers out than in\\n"; break; }"""
    else:
        init = count = ""
        busy = "done < batch.size()"
        on_give = """if (done >= next) { reply += "! out_valid without a pending input\\n"; break; }
                ++done;"""
    nl = "\n"
    return f"""\
// siliconize RTL co-simulation harness for `{top}` (generated).
#include "V{top}.h"
#include "verilated.h"
#include <iostream>
{CPP_BITS}
static V{top}* top;

static void apply_inputs(const Words& in) {{
{nl.join(set_inputs)}
}}

static Words read_outputs() {{
    Words out({out_words}, 0);
{nl.join(get_outputs)}
    return out;
}}

static void tick() {{   // one clock cycle; inputs must already be set
    top->clk = 0; top->eval();
    top->clk = 1; top->eval();
}}

int main(int argc, char** argv) {{
    VerilatedContext* ctx = new VerilatedContext;
    unsigned stall = argc > 1 ? (unsigned)atoi(argv[1]) : 0;   // out_ready low if a random byte < stall
    uint64_t rng = argc > 2 ? (uint64_t)strtoull(argv[2], nullptr, 10) | 1u : 0x9e3779b97f4a7c15ULL;
    top = new V{top}{{ctx}};
    std::ios::sync_with_stdio(false);
    top->clk = 0; top->rst = 1; top->in_valid = 0; top->out_ready = 1;{init}
    top->eval();
    for (int i = 0; i < 4; ++i) tick();
    top->clk = 0; top->rst = 0; top->eval();

    std::vector<Words> batch;
    std::string line;
    while (std::getline(std::cin, line)) {{
        if (line == "q") break;
        if (line != ".") {{ batch.push_back(parse_hex(line, {in_words})); continue; }}
        size_t next = 0, done = 0, ends_in = 0;
        {count}
        uint64_t quiet = 0;
        bool holding = false;
        Words held;
        std::string reply;
        while ({busy}) {{
            top->clk = 0;
            if (next < batch.size()) {{ top->in_valid = 1; apply_inputs(batch[next]); }}
            else top->in_valid = 0;
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            top->out_ready = (rng & 255u) >= stall;
            top->eval();
            bool take = top->in_valid && top->in_ready;   // sampled before the rising edge
            bool give = top->out_valid && top->out_ready;
            if (holding && (!top->out_valid || read_outputs() != held)) {{
                reply += "! a result changed or was withdrawn while out_ready was low\\n"; break;
            }}
            if (give) {{
                {on_give}
                reply += to_hex(read_outputs()); reply += '\\n';
                quiet = 0; holding = false;
            }} else if (top->out_valid) {{
                holding = true; held = read_outputs();
            }}
            top->clk = 1; top->eval();
            if (take) {{ ++next; quiet = 0; }}
            if (!give && !take && ++quiet > {STALL_LIMIT}ULL) {{
                reply += "! no progress for {STALL_LIMIT} cycles (in_ready or out_valid stuck low)\\n";
                break;
            }}
        }}
        top->clk = 0; top->in_valid = 0; top->eval();
        reply += ".\\n";
        fputs(reply.c_str(), stdout);
        fflush(stdout);
        batch.clear();
    }}
    top->final();
    delete top;
    delete ctx;
    return 0;
}}
"""


class SimError(RuntimeError):
    pass


class RtlSim:
    """A running RTL simulator of one design.  `run(frames)` -> result words, in order."""

    def __init__(self, exe: Path, name: str = "design", stall: float = 0.25, seed: int = 1):
        """`stall`: fraction of the cycles with out_ready low (0 = always ready)."""
        if not 0.0 <= stall < 1.0:
            raise ValueError(f"stall must be in [0, 1), got {stall}")
        self.name = name
        args = [str(exe), str(round(stall * 256)), str(seed)]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, bufsize=1 << 16)

    def run(self, frames: list[int], stream: bool = False) -> list[int]:
        """Send input words, return the output words. `stream`: any number of outputs (stream
        designs); otherwise exactly one per input."""
        if self.proc.poll() is not None:
            raise SimError(f"simulator of {self.name} is not running")
        self.proc.stdin.write("".join(f"{f:x}\n" for f in frames) + ".\n")
        self.proc.stdin.flush()
        results = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.poll() is not None else ""
                raise SimError(f"simulator of {self.name} exited unexpectedly\n{err}")
            line = line.strip()
            if line == ".":
                break
            if line.startswith("!"):
                results.append(SimError(f"simulation of {self.name}: {line[1:].strip()}"))
                continue
            results.append(int(line, 16))
        errors = [r for r in results if isinstance(r, SimError)]
        if not errors and not stream and len(results) != len(frames):
            errors = [SimError(f"simulation of {self.name}: {len(results)} results for {len(frames)} inputs")]
        if errors:
            self.close()   # the design's state is no longer in step with the host
            raise errors[0]
        return results

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("q\n")
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        for f in (self.proc.stdout, self.proc.stderr):
            if f:
                f.close()
