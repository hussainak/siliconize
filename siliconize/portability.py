# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Portability checks for the generated core Verilog (`<name>_comb`, `<name>`).

The core design must be accepted, and mean the same thing, in every vendor synthesizer
(Xilinx ISE/XST and Vivado, Intel Quartus, Lattice Diamond/Radiant, Gowin EDA, Microchip
Libero, Yosys). Two layers of checking:

* `lint_portable(text)`: a static check of the generated text against the portable subset
  that the emitters promise (docs/PORTABILITY.md explains each rule and why it exists).
* `check_frontends(build_dir, design, top)`: parse and elaborate the design with every
  available front end in its strictest Verilog-2001 mode: Verilator (``--default-language
  1364-2001``, ``-Wall``), Icarus Verilog (``-g2001``), and Yosys ``read_verilog`` without
  ``-sv`` followed by a latch and tri-state check after ``proc``.

Neither replaces the gate-level netlist checks (`siliconize.vendors.yosys_netlist`,
`siliconize.vendors.ise`), which prove the synthesized circuits match Python.
"""

from __future__ import annotations

import re
from pathlib import Path

from .tools import ToolResult, _run, find_iverilog, find_verilator, find_yosys

# Keywords added by SystemVerilog (IEEE 1800) that Verilog-2001 tools treat as identifiers or
# reject. The generated core must use none of them (as keywords or as names).
SV_KEYWORDS = set(
    """alias always_comb always_ff always_latch assert assume before bind bins binsof bit break byte chandle
    checker class clocking const constraint context continue cover covergroup coverpoint cross dist do
    endchecker endclass endclocking endgroup endinterface endpackage endprogram endproperty endsequence enum
    eventually expect export extends extern final first_match foreach forkjoin global iff ignore_bins
    illegal_bins implies import inside int interface intersect join_any join_none let local logic longint
    matches modport new null package packed priority program property protected pure rand randc randcase
    randsequence ref restrict return sequence shortint shortreal solve static string strong struct super
    sync_accept_on sync_reject_on tagged this throughout timeprecision timeunit type typedef union unique
    unique0 until until_with untyped var virtual void wait_order weak wildcard with within""".split()
)

# Constructs that are legal Verilog but not portable to every synthesizer, or that the
# portable-coding rules forbid in the core. (pattern, message)
_FORBIDDEN = [
    (r"\binitial\b", "`initial` block (initial values are not portable: ASIC-style flows and some "
                     "FPGA tools ignore them; resets are explicit)"),
    (r"\breg\b[^;=]*\b\w+\s*=(?!=)", "register declared with an initial value"),
    (r"\b(?:casex|casez)\b", "casex/casez (X/Z matching differs between simulation and synthesis)"),
    (r"\b(?:tri|tri0|tri1|triand|trior|trireg|wand|wor|supply0|supply1|inout)\b",
     "tri-state or wired net (tri-states only exist at device pins)"),
    (r"'[bdh]?[zZ?]|\b\d*'[bh]\w*[zZ?]", "Z/? literal (inferred tri-state)"),
    (r"#\s*\d", "delay (#n) in synthesizable code"),
    (r"\$(?!signed\b|unsigned\b)\w+", "system task or function other than $signed/$unsigned"),
    (r"\bnegedge\b", "negedge clocking (the contract is one rising-edge clock)"),
    (r"\balways\s*@\s*\([^)]*\bposedge\s+\w+\s+or\b", "asynchronous reset or multi-edge always block "
                                                       "(resets are synchronous, active high)"),
    (r"\{\s*\d+\s*\{\s*[\w$]+\s*\[\s*\d+\s*\]\s*\}\s*\}",
     "hand-replicated sign bits {n{x[msb]}} (XST drops them when packing DSPs; widen by signed "
     "context extension instead)"),
    (r"'[01xXzZ](?![\w'])", "unbased unsized literal '0/'1 (SystemVerilog)"),
    (r"\+\+|--|[+\-*/%&|^]=|<<=(?=[^=])|>>=", "SystemVerilog assignment operator (++, +=, ...)"),
    (r"(?<![/*])/(?![/*=])|%(?!=)", "`/` or `%` operator (division is emitted as a reciprocal multiply or an "
                                    "explicit divider; vendor support for `/` varies)"),
    (r"`(?!default_nettype\b|timescale\b)\w+","compiler directive other than `default_nettype"),
    (r"\b(?:generate|genvar|function|task|defparam|specify|primitive)\b",
     "construct outside the generated subset (generate/function/task/defparam/specify/UDP)"),
]


def strip_comments(text: str) -> str:
    """Remove // and /* */ comments and string literals, keeping line structure."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * text.count("\n", i, j))
            i = j
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append('""')
            i = j + 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def lint_portable(text: str) -> list[str]:
    """Problems ('line N: message: excerpt') of a core design against the portable subset."""
    code = strip_comments(text)
    problems = []

    def report(pos: int, msg: str, excerpt: str):
        line = code.count("\n", 0, pos) + 1
        problems.append(f"line {line}: {msg}: {excerpt.strip()[:80]}")

    for pattern, msg in _FORBIDDEN:
        for m in re.finditer(pattern, code):
            report(m.start(), msg, code[m.start():code.find("\n", m.start())])
    for m in re.finditer(r"[A-Za-z_][\w$]*", code):
        if m.group(0) in SV_KEYWORDS and code[m.start() - 1:m.start()] not in ("`", "$", "\\"):
            report(m.start(), f"SystemVerilog keyword `{m.group(0)}`", code[m.start():code.find("\n", m.start())])

    # Every module instantiated must be defined in the same file: no vendor primitives or
    # external IP in the core.
    defined = set(re.findall(r"\bmodule\s+([A-Za-z_]\w*)", code))
    for m in re.finditer(r"^\s*([A-Za-z_]\w*)\s+(?:#\s*\(.*?\)\s*)?([A-Za-z_]\w*)\s*\(", code, re.M):
        kind = m.group(1)
        if kind in ("module", "always", "if", "else", "case", "assign", "wire", "reg", "input", "output",
                    "localparam", "parameter", "begin", "end", "default"):
            continue
        if kind not in defined:
            report(m.start(), f"instance of `{kind}`, which is not defined in the design (vendor primitive?)",
                   m.group(0))

    # Clocked blocks use only non-blocking assignments; combinational blocks only blocking ones.
    for m in re.finditer(r"\balways\s*@\s*\(([^)]*)\)", code):
        body = _block_body(code, m.end())
        clocked = "posedge" in m.group(1)
        if clocked and re.search(r"(?<![<>=!])=(?!=)", re.sub(r"\([^()]*\)", "()", body)):
            report(m.start(), "blocking assignment in a clocked always block", body.strip().split("\n")[0])
        if not clocked:
            if m.group(1).strip() != "*":
                report(m.start(), "combinational always block without @(*)", m.group(0))
            if "<=" in re.sub(r"\([^()]*\)", "()", body):
                report(m.start(), "non-blocking assignment in a combinational always block", m.group(0))
            if re.search(r"\bcase\b", body) and not re.search(r"\bdefault\s*:", body):
                report(m.start(), "case without default in combinational logic (latch risk)", m.group(0))
    if not re.search(r"`default_nettype\s+none", code):
        problems.append("missing `default_nettype none (implicit nets hide typos)")
    return problems


def _block_body(code: str, pos: int) -> str:
    """The statement following an always @(...) header: a begin/end block or one statement."""
    m = re.compile(r"\s*begin\b").match(code, pos)
    if not m:
        end = code.find(";", pos)
        return code[pos:end + 1]
    depth = 0
    for t in re.finditer(r"\b(begin|end)\b", code[pos:]):
        depth += 1 if t.group(1) == "begin" else -1
        if depth == 0:
            return code[pos:pos + t.end()]
    return code[pos:]


# -- front ends --------------------------------------------------------------------------------

def frontend_verilator(build_dir: Path, design: str, top: str) -> ToolResult:
    v = find_verilator()
    if not v:
        return ToolResult(True, "verilator", "", "skipped (verilator not found)")
    code, out = _run([v, "--lint-only", "-Wall", "-Wno-DECLFILENAME", "--default-language", "1364-2001",
                      "--top-module", top, design], build_dir)
    msgs = [ln for ln in out.splitlines() if ln.startswith(("%Warning", "%Error"))]
    return ToolResult(code == 0 and not msgs, "verilator", out, "clean (Verilog-2001, -Wall)" if not msgs else "\n".join(msgs))


def frontend_icarus(build_dir: Path, design: str, top: str) -> ToolResult:
    found = find_iverilog()
    if not found:
        return ToolResult(True, "iverilog", "", "skipped (iverilog not found)")
    code, out = _run([*found[0], "-g2001", "-Wall", "-Wno-timescale", "-o", "/dev/null", "-s", top, design], build_dir)
    msgs = [ln for ln in out.splitlines() if ln.strip()]
    return ToolResult(code == 0 and not msgs, "iverilog", out, "clean (-g2001 -Wall)" if not msgs else "\n".join(msgs[:10]))


def frontend_yosys(build_dir: Path, design: str, top: str) -> ToolResult:
    """read_verilog (Verilog-2005 mode, no -sv), elaborate, and require no latches and no
    tri-state buffers after process lowering."""
    yosys = find_yosys()
    if not yosys:
        return ToolResult(True, "yosys", "", "skipped (yosys not found)")
    script = (f"read_verilog -noautowire {design}; hierarchy -check -top {top}; proc; flatten; tribuf; opt_clean; "
              "select -assert-none t:$dlatch t:$adlatch t:$dlatchsr t:$sr t:$tribuf t:$_TBUF_ t:$adff t:$aldff; "
              "check -assert")
    code, out = _run([*yosys, "-q", "-p", script], build_dir)
    msgs = [ln for ln in out.splitlines() if ln.strip()]
    return ToolResult(code == 0, "yosys", out,
                      "clean (read_verilog, no latches/tri-states/async FFs)" if code == 0 else "\n".join(msgs[-10:]))


FRONTENDS = {"verilator": frontend_verilator, "iverilog": frontend_icarus, "yosys": frontend_yosys}


def check_frontends(build_dir: Path, design: str, top: str) -> dict[str, ToolResult]:
    return {name: fn(Path(build_dir), design, top) for name, fn in FRONTENDS.items()}


def check(build_dir: Path, design: str, top: str) -> ToolResult:
    """Static portability lint plus every available front end; one combined result."""
    text = (Path(build_dir) / design).read_text()
    problems = lint_portable(text)
    results = check_frontends(build_dir, design, top)
    lines = [f"portable subset: {'clean' if not problems else f'{len(problems)} problem(s)'}"] + [
        "  " + p for p in problems[:20]]
    lines += [f"{name}: {r.summary}" for name, r in results.items()]
    ok = not problems and all(r.ok for r in results.values())
    return ToolResult(ok, "portability", "\n".join(r.output for r in results.values()), "\n".join(lines))
