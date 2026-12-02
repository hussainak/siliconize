# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Hardware type annotations for a plain Python function, as source edits (the editor's "Enable for FPGA").

``propose_signature`` decides each ``int`` / unannotated / ``float`` / ``list`` parameter with the compiler's own
order (docs/REFERENCE.md, "How a parameter's width is decided"): an annotation, then the range asserts at the top
of the body (proven), then the calls the program itself makes (observed in a child process: stdin closed, output
discarded, a time limit; UNPROVEN), then nothing (the caller supplies a range or a type: ``given``).  The return
type is what the compiler derives from range analysis for those parameters.  The answer carries the text edits
(annotations, and the ``from siliconize import ...`` line) so that an editor can apply them as one change; the
function is compiled with exactly those edits applied before it is proposed, so the result is known to compile.

The child process is ``python -m siliconize.annotate FILE TOP OUT`` (see :func:`observe`)."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import tokenize
from pathlib import Path

from .types import type_for_range

OBSERVE_SECONDS = 10.0                       # a program that runs longer is stopped; the calls seen so far count
FLOAT_FORMATS = ("Float32", "Float16", "BFloat16", "Float64")
_PLAIN = {"int", "float", "list", "tuple"}   # annotations that say nothing the hardware can use
_LINE_END = re.compile(r"\r\n|\r|\n")


# -- what the program passes: a small summary per argument, merged call by call (runs in the child) -----------------

def describe(v) -> dict:
    """The summary of one argument value: its kind, and the range of numbers / the lengths of sequences."""
    if isinstance(v, (bool, int)):
        return {"k": "bool" if isinstance(v, bool) else "int", "lo": int(v), "hi": int(v)}
    if isinstance(v, float):
        return {"k": "float", "lo": v, "hi": v}
    if isinstance(v, (list, tuple)):
        elem = None
        for x in v:
            elem = merge(elem, describe(x))
        return {"k": "seq", "n": [len(v), len(v)], "elem": elem}
    return {"k": "other", "t": type(v).__name__}


def _names(a: dict) -> set[str]:
    return set(a["t"].split(", ")) if a["k"] == "other" else {"list" if a["k"] == "seq" else a["k"]}


def merge(a: dict | None, b: dict) -> dict:
    """The summary of both: bool and int merge to int, int and float to float; anything else that differs is `other`."""
    if a is None:
        return b
    ka, kb = a["k"], b["k"]
    if ka == kb == "seq":
        return {"k": "seq", "n": [min(a["n"][0], b["n"][0]), max(a["n"][1], b["n"][1])],
                "elem": b["elem"] if a["elem"] is None else a["elem"] if b["elem"] is None else merge(a["elem"], b["elem"])}
    rank = {"bool": 0, "int": 1, "float": 2}
    if ka in rank and kb in rank:
        return {"k": ka if rank[ka] >= rank[kb] else kb, "lo": min(a["lo"], b["lo"]), "hi": max(a["hi"], b["hi"])}
    if ka == kb == "other" and a["t"] == b["t"]:
        return a
    return {"k": "other", "t": ", ".join(sorted(_names(a) | _names(b)))}


def _child(argv: list[str]) -> int:
    """Run the program as ``__main__`` and keep the summary of the calls of `top` in the file OUT."""
    from .api import observe_calls

    path, top, out = argv
    sys.argv = [path]
    state: dict = {"calls": 0, "args": [], "ended": "running"}
    last = [time.monotonic()]

    def flush():
        with open(out + ".tmp", "w") as f:
            f.write(json.dumps(state))
        os.replace(out + ".tmp", out)

    def on_call(args):
        state["calls"] += 1
        changed = False
        for i, v in enumerate(args):
            if i == len(state["args"]):
                state["args"].append(None)
            new = merge(state["args"][i], describe(v))
            changed |= new != state["args"][i]
            state["args"][i] = new
        if changed or time.monotonic() - last[0] > 0.5:          # (a program killed at the limit leaves a recent file)
            flush()
            last[0] = time.monotonic()

    observe_calls(path, top, on_call=on_call)
    state["ended"] = "finished"
    flush()
    return 0


_OBSERVED: dict = {}      # (file text, top) -> summary: the second question of one edit does not run the program again


def observe(path: Path, top: str, pythonpath=(), seconds: float = OBSERVE_SECONDS, check=lambda: None) -> dict:
    """{"calls", "args": [summary per parameter], "ended": "finished" | "timeout"}: run the program (`path`) in a child
    process with no standard input (``input()`` raises EOFError), its output discarded, stopped after `seconds`.
    `check` is called while waiting and may raise to cancel."""
    key = (path.read_text(), top, tuple(map(str, pythonpath)))
    if key in _OBSERVED:
        return _OBSERVED[key]
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "seen.json")
        root = str(Path(__file__).resolve().parent.parent)        # the child runs the same siliconize as we do
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [root, *map(str, pythonpath), *filter(None, [os.environ.get("PYTHONPATH")])])}
        proc = subprocess.Popen([sys.executable, "-m", "siliconize.annotate", str(path), top, out], env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)
        deadline, ended = time.monotonic() + seconds, "finished"
        try:
            while True:
                try:
                    proc.wait(0.05)
                    break
                except subprocess.TimeoutExpired:
                    check()
                    if time.monotonic() > deadline:
                        ended = "timeout"
                        break
        finally:
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        try:
            state = json.loads(Path(out).read_text())
        except (OSError, ValueError):
            state = {"calls": 0, "args": []}
    result = {"calls": state["calls"], "args": state["args"], "ended": ended}
    if len(_OBSERVED) >= 8:
        _OBSERVED.pop(next(iter(_OBSERVED)))
    _OBSERVED[key] = result
    return result


# -- the type of one parameter from what was seen --------------------------------------------------------------------

def _number(x) -> str:
    return str(x) if isinstance(x, int) else f"{x:g}"


def _scalar_type(agg: dict, fmt: str) -> str:
    if agg["k"] == "bool":
        return "UInt[1]"
    return repr(type_for_range(agg["lo"], agg["hi"])) if agg["k"] == "int" else fmt


def from_observed(name: str, agg: dict, calls: int, fmt: str = "Float32") -> tuple[str | None, str, str | None]:
    """(annotation, evidence, refusal) of a parameter from the summary of the values it received."""
    seen = f"{calls} observed call{'s' if calls != 1 else ''}"
    k = agg["k"]
    if k in ("int", "bool", "float"):
        what = "bool values" if k == "bool" else f"values {_number(agg['lo'])}..{_number(agg['hi'])}"
        return "bool" if k == "bool" else _scalar_type(agg, fmt), f"{seen}, {what}", None
    if k == "seq":
        lo, hi = agg["n"]
        e = agg["elem"]
        if lo != hi:
            return None, f"{seen}, lists of {lo} to {hi} values", (
                f"parameter {name!r} was passed lists of different lengths ({lo} to {hi}); hardware arrays have a fixed "
                "length, so annotate it (e.g. Array[SInt[8], 4]) once you have chosen one")
        if lo == 0 or e["k"] not in ("int", "bool", "float"):
            what = "empty lists" if lo == 0 else "nested lists" if e["k"] == "seq" else f"{', '.join(sorted(_names(e)))} items"
            return None, f"{seen}, {what}", f"parameter {name!r} was passed {what}; only lists of numbers can become an Array"
        rng = "" if e["k"] == "bool" else f", each {_number(e['lo'])}..{_number(e['hi'])}"
        return f"Array[{_scalar_type(e, fmt)}, {lo}]", f"{seen}, lists of {lo} values{rng}", None
    return None, f"{seen}, {agg['t']} values", (
        f"parameter {name!r} was passed {agg['t']} values; only int, float, bool and fixed-length lists of numbers can "
        "be hardware parameters")


def parse_type(text: str) -> str:
    """`text` as a hardware annotation (``UInt[8]``, ``Float16``, ``Array[SInt[8], 4]``, ``bool``), or ValueError."""
    import siliconize

    allowed = set(siliconize.__all__) - {"compile"}
    bad = ValueError(f"{text!r} is not a type such as UInt[8], SInt[9], Float32 or Array[SInt[8], 4]")
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        raise bad from None
    for n in ast.walk(node):
        ok = (isinstance(n, (ast.Subscript, ast.Tuple, ast.Load)) or (isinstance(n, ast.Constant) and type(n.value) is int)
              or (isinstance(n, ast.Name) and n.id in allowed))
        if not ok:
            raise bad
    try:
        eval(compile(ast.Expression(node), "<type>", "eval"), {"__builtins__": {}}, vars(siliconize))  # noqa: S307 (checked above)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{text!r}: {exc}") from None
    return ast.unparse(node)


def from_given(name: str, given) -> tuple[str, str]:
    """(annotation, evidence) of what the caller decided: a type text or ``{"range": [lo, hi]}``."""
    if isinstance(given, str):
        return parse_type(given), "chosen by you"
    if isinstance(given, dict) and isinstance(given.get("range"), list) and len(given["range"]) == 2:
        lo, hi = given["range"]
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in (lo, hi)) or lo > hi:
            raise ValueError(f"{name!r}: the range must be two integers, the low one first")
        return repr(type_for_range(lo, hi)), f"range {lo}..{hi} given by you"
    raise ValueError(f"{name!r}: give a type text or a range")


# -- source positions and edits ------------------------------------------------------------------------------------

class Source:
    """Text with its line starts: AST positions (UTF-8 byte columns) become offsets, offsets become LSP positions."""

    def __init__(self, text: str):
        self.text = text
        self.starts = [0] + [m.end() for m in _LINE_END.finditer(text)]

    def offset(self, line: int, byte_col: int) -> int:
        """Offset of an AST position (1-based line, byte column)."""
        start = self.starts[line - 1]
        end = self.starts[line] if line < len(self.starts) else len(self.text)
        return start + len(self.text[start:end].encode()[:byte_col].decode(errors="ignore"))

    def position(self, offset: int) -> dict:
        line = max(i for i, s in enumerate(self.starts) if s <= offset)
        return {"line": line, "character": len(self.text[self.starts[line]:offset].encode("utf-16-le")) // 2}

    def line_end(self, line0: int) -> int:
        """Offset after the text of line `line0` (before its newline)."""
        end = self.starts[line0 + 1] if line0 + 1 < len(self.starts) else len(self.text)
        return len(self.text[:end].rstrip("\r\n"))


def apply_edits(text: str, edits: list[tuple[int, int, str]]) -> str:
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    return text


def close_paren(src: Source, fdef: ast.FunctionDef) -> int:
    """Offset just after the `)` that closes the parameter list of `fdef`."""
    depth = 0
    for tok in tokenize.generate_tokens(io.StringIO(src.text).readline):
        if tok.start[0] < fdef.lineno or tok.type != tokenize.OP:
            continue
        if tok.string in ("(", "[", "{"):
            depth += 1
        elif tok.string in (")", "]", "}"):
            depth -= 1
            if depth == 0:
                return src.starts[tok.end[0] - 1] + tok.end[1]
    raise ValueError("no closing parenthesis")


def bound_names(tree: ast.Module) -> set[str]:
    """Names the module binds at the top level (imports, classes, functions, assignments)."""
    names: set[str] = set()
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    return names


def import_edit(src: Source, tree: ast.Module, fdef: ast.FunctionDef, names: list[str]) -> tuple[int, int, str] | None:
    """The edit that makes `names` importable: they join an existing `from siliconize import ...`, else a new line.
    None when there is nothing to add."""
    if not names:
        return None
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module == "siliconize" and n.level == 0 and all(a.name != "*" for a in n.names):
            at = src.offset(n.names[-1].end_lineno, n.names[-1].end_col_offset)
            return at, at, "".join(f", {x}" for x in names)
    line = f"from siliconize import {', '.join(names)}"
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and n.end_lineno < fdef.lineno]
    first = tree.body[0] if tree.body else None
    doc = first if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str) else None
    last = imports[-1] if imports else doc
    if last is None:
        return 0, 0, line + "\n\n\n"
    at = src.line_end(last.end_lineno - 1)
    return at, at, ("\n" if imports else "\n\n") + line


def siliconize_names(edits: list[tuple[int, int, str]], tree: ast.Module) -> list[str]:
    """The names of the siliconize package that the annotation texts of `edits` use and the module lacks."""
    import siliconize

    words = set(re.findall(r"[A-Za-z_]\w*", " ".join(t for _, _, t in edits)))
    return sorted(words & (set(siliconize.__all__) - {"compile"}) - bound_names(tree))


@contextlib.contextmanager
def no_stdin():
    """The program's own top-level code must not read the service's protocol stream: input() gets EOF."""
    saved, sys.stdin = sys.stdin, io.StringIO("")
    try:
        yield
    finally:
        sys.stdin = saved


# -- the proposal --------------------------------------------------------------------------------------------------

def refuse(function: str, line: int, reason: str) -> dict:
    return {"ok": False, "function": function, "line": line, "reason": reason}


def same_file(path: Path, text: str) -> bool:
    try:
        return path.read_text() == text
    except OSError:
        return False


def propose_signature(path, text: str, top: str, given: dict | None = None, seconds: float = OBSERVE_SECONDS,
                      check=lambda: None) -> dict:
    """Annotations for `top` in `text` (the editor buffer of the file `path`): see the module docstring.

    ``given``: {parameter or "return": type text | {"range": [lo, hi]} | {"format": "Float16"}}, decided by the
    caller (a parameter without evidence, a float format, a return type the compiler cannot infer).
    Returns ``{"ok": False, "reason", "line", "function"}`` when `top` cannot become hardware, else
    ``{"ok": True, "function", "line", "params", "return", "complete", "signature", "edits", "imports", "observed"}``;
    with ``complete`` false something still needs an answer (``needsInput``) and there are no edits yet."""
    with no_stdin():
        return _propose(Path(path), text, top, dict(given or {}), seconds, check)


def _propose(path: Path, text: str, top: str, given: dict, seconds: float, check) -> dict:
    import inspect

    from . import steps
    from .api import asserted_params
    from .frontend import CompileError, Compiler

    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return refuse(top, exc.lineno or 1, f"the file has a syntax error: {exc.msg}")
    fdef = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == top), None)
    if fdef is None:
        raise ValueError(f"no top-level function {top!r} in {path.name}")
    a = fdef.args
    unknown = set(given) - {x.arg for x in a.args} - {"return"}
    if unknown:
        raise ValueError(f"no parameter named {', '.join(sorted(unknown))}")
    if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
        return refuse(top, fdef.lineno, "only plain positional parameters (no defaults, *args, **kwargs) can be hardware")
    src = Source(text)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / path.name
        work.write_text(text)
        cand = Path(tmp) / "cand" / path.name
        cand.parent.mkdir()
        run = path if same_file(path, text) else work      # the program as saved, or the buffer when it differs

        def shown(m: str) -> str:
            return m.replace(str(work), path.name).replace(str(cand), path.name)

        try:
            compiler = Compiler(work)
            annotations = inspect.get_annotations(getattr(compiler.module, top), eval_str=True)
            bounds = compiler.assert_bounds(compiler.functions[top], annotations)
            proven = asserted_params(compiler, compiler.functions[top], annotations)
        except CompileError as exc:
            return refuse(top, exc.lineno or fdef.lineno, shown(exc.message))
        except Exception as exc:  # noqa: BLE001 - the program itself fails to load
            return refuse(top, fdef.lineno, f"loading {path.name} failed: {type(exc).__name__}: {exc}")

        # 1. what is known about each parameter: annotation > the caller's answer > asserts > observed calls > nothing
        params, refusals, observed = [], [], None
        for i, arg in enumerate(a.args):
            ann = ast.unparse(arg.annotation) if arg.annotation else None
            p = {"name": arg.arg, "annotation": ann, "type": None, "evidence": "", "source": "none", "formats": None,
                 "needsInput": False}
            params.append(p)
            choice = given.get(arg.arg)
            if ann not in (None, *_PLAIN):
                p.update(type=ann, evidence="already annotated", source="annotation")
            elif choice is not None and not (isinstance(choice, dict) and "format" in choice):
                p["type"], p["evidence"] = from_given(arg.arg, choice)
                p["source"] = "given"
            elif arg.arg in proven:
                b = bounds[arg.arg]
                p.update(type=repr(type_for_range(b[0], b[1])), source="assert",
                         evidence="assert at line " + ", ".join(str(s.lineno) for s in b[2]))
            else:
                fmt = choice["format"] if isinstance(choice, dict) else "Float32"
                if fmt not in FLOAT_FORMATS:
                    raise ValueError(f"parameter {arg.arg!r}: float format {fmt!r} is not one of {', '.join(FLOAT_FORMATS)}")
                observed = observed or observe(run, top, [path.parent], seconds, check)
                agg = observed["args"][i] if i < len(observed["args"]) else None
                if agg is None:
                    stopped = f" (the program was stopped after {seconds:g} s)" if observed["ended"] == "timeout" else ""
                    p.update(needsInput=True, evidence="no evidence: no range assert at the top of the body, and "
                                                       f"the program never calls {top}(){stopped}")
                else:
                    p["type"], p["evidence"], why = from_observed(arg.arg, agg, observed["calls"], fmt)
                    p["source"] = "observed"
                    p["formats"] = list(FLOAT_FORMATS) if "Float" in (p["type"] or "") else None
                    if why:
                        refusals.append((agg["k"] == "seq", why))
        ret_ann = ast.unparse(fdef.returns) if fdef.returns else None
        ret_open = ret_ann in (None, *_PLAIN)
        ret = {"type": None if ret_open else ret_ann, "evidence": "" if ret_open else "already annotated",
               "source": "none" if ret_open else "annotation", "needsInput": False}
        if ret_open and "return" in given:
            ret["type"], ret["evidence"] = from_given("return", given["return"])
            ret["source"] = "given"

        # 2. the function with exactly these annotations (a placeholder where nothing is known yet), compiled
        edits: list[tuple[int, int, str]] = []
        for arg, p in zip(a.args, params):
            t = p["type"] or "SInt[32]"
            if p["annotation"] == t:
                continue
            if arg.annotation is not None:
                edits.append((src.offset(arg.annotation.lineno, arg.annotation.col_offset),
                              src.offset(arg.annotation.end_lineno, arg.annotation.end_col_offset), t))
            else:
                at = src.offset(arg.end_lineno, arg.end_col_offset)
                edits.append((at, at, f": {t}"))

        def with_return(t: str | None) -> list[tuple[int, int, str]]:
            if not t or t == ret_ann:
                return edits
            if fdef.returns is not None:
                return edits + [(src.offset(fdef.returns.lineno, fdef.returns.col_offset),
                                 src.offset(fdef.returns.end_lineno, fdef.returns.end_col_offset), t)]
            at = close_paren(src, fdef)
            return edits + [(at, at, f" -> {t}")]

        shift: list[tuple[int, int]] = []      # (offset, lines) of the import the candidate has: its line numbers are later

        def edits_for(return_text: str | None) -> list[tuple[int, int, str]]:
            """All the edits for these annotations and this return type: the import included."""
            more = with_return(return_text)
            imp = import_edit(src, tree, fdef, siliconize_names(more, tree))
            shift[:] = [(imp[0], imp[2].count("\n"))] if imp else []
            return more + ([imp] if imp else [])

        def original_line(line: int | None) -> int:
            """The line of the program for a line of the candidate."""
            if line and shift:
                at, k = shift[0]
                if line - k >= 1 and src.starts[line - k - 1] >= at:
                    return line - k
            return line or fdef.lineno

        def trial(return_text: str | None) -> str:
            """The result type the compiler derives for the function annotated like that."""
            cand.write_text(apply_edits(text, edits_for(return_text)))
            c = Compiler(cand)
            c.infer_return = True              # the exact widths of the computed values, as in prototyping mode
            graph = c.compile(top, None)
            outs = steps.ports(graph)[1]
            return f"tuple[{', '.join(t for _, t in outs)}]" if graph.out_is_tuple else outs[0][1]

        float_fmt = next(iter(re.findall(r"BFloat16|Float\d+", " ".join(p["type"] or "" for p in params))), None)
        inferred, failure = None, None             # failure: (line, message) of the compiler
        if any(why[0] for why in refusals):        # (a list of the wrong shape: the placeholder would only add noise)
            return refuse(top, fdef.lineno, refusals[0][1])
        try:
            try:
                inferred = trial(ret["type"] if ret_open else None)
            except CompileError as exc:
                if not (ret_open and float_fmt and ret["source"] == "none"):
                    raise
                try:                           # a float result has no inferred width: it has the format of the inputs
                    inferred = trial(float_fmt)
                except CompileError:
                    raise exc from None
                ret.update(type=float_fmt, source="inferred", evidence=f"a float result: the format of the inputs ({float_fmt})")
        except CompileError as exc:
            if ret_open and ret["source"] == "none" and "annotate the return type" in exc.message:
                try:                           # (loops: the width cannot be inferred; is the rest hardware at all?)
                    trial("SInt[32]")
                    ret.update(needsInput=True, evidence="the compiler cannot infer it here: " + shown(exc.message).splitlines()[0])
                except CompileError as exc2:
                    exc = exc2
            if not ret["needsInput"]:
                failure = (original_line(exc.lineno), shown(exc.message))
        except ValueError as exc:
            failure = (fdef.lineno, str(exc))
        if refusals:
            reason = refusals[0][1] + (f"; the compiler also reports (line {failure[0]}): {failure[1]}" if failure else "")
            return refuse(top, failure[0] if failure else fdef.lineno, reason)
        if failure:
            return refuse(top, *failure)
        if inferred is not None and ret["source"] == "none":
            ret.update(type=inferred, source="inferred", evidence="from range analysis of the function with these types")
        complete = not ret["needsInput"] and not any(p["needsInput"] for p in params)
        if not complete and ret["source"] == "inferred":
            ret.update(type=None, source="none", evidence="")    # (derived from placeholders: not an answer yet)
        more = edits_for(ret["type"] if ret_open else None) if complete else []
    head = ", ".join(f"{p['name']}: {p['type']}" if p["type"] else p["name"] for p in params)
    return {"ok": True, "function": top, "line": fdef.lineno, "params": params, "return": ret, "complete": complete,
            "signature": f"def {top}({head})" + (f" -> {ret['type']}" if ret["type"] else "") + ":" if complete else None,
            "imports": siliconize_names(more, tree) if complete else [],
            "edits": [{"range": {"start": src.position(s), "end": src.position(e)}, "newText": t} for s, e, t in more],
            "observed": None if observed is None else {"calls": observed["calls"], "ended": observed["ended"]}}


if __name__ == "__main__":
    sys.exit(_child(sys.argv[1:]))
