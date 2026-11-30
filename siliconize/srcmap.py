# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Python source references in the generated Verilog, and the line map of a design.

Every IR node carries ``src``: the (file basename, line) pairs of the Python code it implements
(siliconize.ir). The emitters append them to the Verilog line that implements the node, as a
comment::

    wire [8:0] y = $signed({1'b0, a}) + $signed({1'b0, b});  // UInt[9] in [0, 510]  // add.py:4

Consecutive lines are written as a range (``f.py:3-5``), at most :data:`MAX_ITEMS` items per file
(then ``,...``); the map below always holds the complete set.

The same information as data, without reading comments: :func:`mapped` runs an emitter and returns
its result together with a list of :class:`SourceRef` (Verilog line number, net or register name,
source references) for the text it returned::

    from siliconize import srcmap
    text, refs = srcmap.mapped(emit_verilog, graph, "add.py:add")
    text, refs = srcmap.design_map(graph, compiler, "add.py", board_name="mojo_v3")   # the file the CLI writes

``siliconize.compile(fn).source_map()`` gives the map of ``CompiledFunction.verilog``.

How it works: :func:`note` returns the comment followed by a private marker that holds the name and
the complete references. Emitters build their text with markers; every public emitter function is
wrapped in :func:`emitter`, which removes the markers when the outermost emitter returns (so texts
composed of several emitters' output, or with a header in front, keep the markers until the end).
:func:`mapped` takes the markers out itself and records the line each one was on.
"""

from __future__ import annotations

import ast
import contextvars
import functools
import re
from typing import NamedTuple

MAX_ITEMS = 6          # line numbers / ranges printed per file in one comment
_START, _SEP, _END = "\x1d", "\x1f", "\x1e"
_MARK = re.compile(f"{_START}([^{_SEP}{_END}]*){_SEP}([^{_END}]*){_END}")
_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar("siliconize_emit_depth", default=0)
# A source comment as `note` writes it, at the end of a line (for tools that compare outputs without them).
_COMMENT = re.compile(r"  // [\w.-]+\.py:[\d,.-]+(?: [\w.-]+\.py:[\d,.-]+)*$", re.M)


class SourceRef(NamedTuple):
    line: int        # 1-based line number in the Verilog text
    name: str        # the net / register / port the line drives
    src: tuple       # ((file basename, line), ...), sorted


def _ranges(lines: list[int]) -> list[str]:
    out, start = [], None
    for i, n in enumerate(lines):
        if start is None:
            start = n
        if i + 1 == len(lines) or lines[i + 1] != n + 1:
            out.append(str(start) if start == n else f"{start}-{n}")
            start = None
    return out


def format_src(src) -> str:
    """`a.py:3,5-7 b.py:12` for the references `src` (at most MAX_ITEMS items per file, then `,...`)."""
    files: dict[str, list[int]] = {}
    for f, n in src:
        files.setdefault(f, []).append(n)
    parts = []
    for f, ns in files.items():
        items = _ranges(sorted(set(ns)))
        if len(items) > MAX_ITEMS:
            items = items[:MAX_ITEMS] + ["..."]
        parts.append(f"{f}:{','.join(items)}")
    return " ".join(parts)


def note(name: str, src) -> str:
    """The comment for a Verilog line that drives `name` and implements the references `src` ("" if none).

    Append it at the very end of the line."""
    if not src:
        return ""
    refs = ";".join(f"{f}:{n}" for f, n in src)
    return f"  // {format_src(src)}{_START}{name}{_SEP}{refs}{_END}"


def first_src(*nodes) -> tuple:
    """The references of the first of `nodes` that has any (a line implementing one node, else its fallbacks)."""
    for n in nodes:
        if n is not None and n.src:
            return n.src
    return ()


def _extract(text: str) -> tuple[str, list[SourceRef]]:
    refs = []
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if _START not in line:
            continue
        for m in _MARK.finditer(line):
            src = tuple((f, int(n)) for f, n in (r.rsplit(":", 1) for r in m.group(2).split(";")))
            refs.append(SourceRef(i + 1, m.group(1), src))
        lines[i] = _MARK.sub("", line)
    return "\n".join(lines), refs


def _strip(result):
    if isinstance(result, str):
        return _extract(result)[0] if _START in result else result
    if isinstance(result, tuple) and result and isinstance(result[0], str):
        return (_strip(result[0]),) + result[1:]
    return result


def emitter(fn):
    """Decorator for a function returning Verilog text (or a tuple starting with it): the outermost one
    removes the markers of `note`."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        token = _DEPTH.set(_DEPTH.get() + 1)
        try:
            result = fn(*args, **kwargs)
        finally:
            _DEPTH.reset(token)
        return result if _DEPTH.get() else _strip(result)

    return wrapper


def mapped(fn, *args, **kwargs):
    """``(result, [SourceRef, ...])``: call `fn` (anything that returns Verilog text, or a tuple starting with
    it, e.g. ``emit_verilog`` or ``lambda: header + emit_verilog(g)``) and map its text's lines to the source.
    The result is exactly what `fn` returns on its own."""
    token = _DEPTH.set(_DEPTH.get() + 1)
    try:
        result = fn(*args, **kwargs)
    finally:
        _DEPTH.reset(token)
    text = result if isinstance(result, str) else result[0]
    clean, refs = _extract(text)
    if _DEPTH.get():                      # inside an emitter: leave the markers for the outer one
        return result, refs
    return (clean if isinstance(result, str) else (clean,) + tuple(result[1:])), refs


def design_map(graph, compiler, source_name: str, clock_mhz: float | None = None, board_name: str | None = None):
    """``(Verilog text, [SourceRef, ...])`` of the design file ``<top>.v`` exactly as the command line writes it
    (``siliconize SOURCE --top TOP [--clock C] [--board B]``; `source_name`: the file name, e.g. ``"add.py"``)."""
    if getattr(graph, "is_cycle", False):
        from .cycle import emit_cycle

        return mapped(emit_cycle, graph, f"{source_name}:{graph.top}")
    from .board_design import design_verilog

    (text, _, _), refs = mapped(design_verilog, graph, compiler, source_name, clock_mhz, board_name)
    return text, refs


def python_scopes(text: str, top: str) -> list[dict]:
    """The functions and loops of a Python file, in source order: ``{"kind": "function"|"for"|"while", "name"
    (functions), "line", "endLine", "parent" (index of the enclosing scope, -1 at module level), "depth"
    (functions: calls away from `top`, 0 for `top` itself, 99 when `top` does not reach it)}``."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    scopes: list[dict] = []
    calls: dict[str, set[str]] = {}

    def walk(node, parent, fn):
        for ch in ast.iter_child_nodes(node):
            p, f = parent, fn
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append({"kind": "function", "name": ch.name, "line": ch.lineno, "endLine": ch.end_lineno,
                               "parent": parent})
                p, f = len(scopes) - 1, ch.name
                calls.setdefault(f, set())
            elif isinstance(ch, (ast.For, ast.While)):
                scopes.append({"kind": "for" if isinstance(ch, ast.For) else "while", "line": ch.lineno,
                               "endLine": ch.end_lineno, "parent": parent})
                p = len(scopes) - 1
            elif isinstance(ch, ast.Call) and fn is not None:
                callee = ch.func.id if isinstance(ch.func, ast.Name) else getattr(ch.func, "attr", None)
                if callee:
                    calls[fn].add(callee)
            walk(ch, p, f)

    walk(tree, -1, None)
    depth = {top: 0}
    queue = [top]
    while queue:
        f = queue.pop(0)
        for g in sorted(calls.get(f, ())):
            if g in calls and g not in depth:
                depth[g] = depth[f] + 1
                queue.append(g)
    for s in scopes:
        if s["kind"] == "function":
            s["depth"] = depth.get(s["name"], 99)
    return scopes


def source_json(verilog_name: str, refs: list[SourceRef], python: dict[str, str], top: str) -> dict:
    """The line map of a design as plain data (the ``source`` of the service's ``netlist_json``)::

        {"verilog": {"gcd.v": [[line, "name driven", [["gcd.py", 20], ...]], ...]},
         "python": {"gcd.py": {"lines": {"20": "if a > b:"}, "scopes": [...]}}, "top": "gcd"}

    `refs`: the map of the Verilog text (:func:`design_map`); `python`: the text of the Python files by the
    name the references use (a file that is not given gets no lines and no scopes). ``lines`` holds the
    lines that became hardware and the first line of every scope, with runs of blanks folded."""
    used: dict[str, set[int]] = {}
    for r in refs:
        for f, n in r.src:
            used.setdefault(f, set()).add(n)
    files = {}
    for name, lines in used.items():
        entry: dict = {"lines": {}, "scopes": []}
        if name in python:
            text = python[name].splitlines()
            entry["scopes"] = python_scopes(python[name], top)
            want = lines | {s["line"] for s in entry["scopes"]}
            entry["lines"] = {str(n): " ".join(text[n - 1].split()) for n in sorted(want) if 0 < n <= len(text)}
        files[name] = entry
    return {"verilog": {verilog_name: [[r.line, r.name, [list(x) for x in r.src]] for r in refs]},
            "python": files, "top": top}


def strip_comments(text: str) -> str:
    """`text` without the source comments (for comparing generated files with and without them)."""
    return _COMMENT.sub("", text)


__all__ = ["SourceRef", "format_src", "note", "first_src", "emitter", "mapped", "design_map", "python_scopes", "source_json", "strip_comments",
           "MAX_ITEMS"]
