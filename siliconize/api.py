# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Python API: ``siliconize.compile(fn)``, including the *prototyping mode* with example inputs.

    import siliconize

    def scale(a: int, b: int):
        return a * 3 - b

    design = siliconize.compile(scale, example_args=[(0, 0), (100, -20), (255, 50)])
    design.write("build/")        # scale.v (+ testbench and golden vectors)

Annotated functions need nothing else: ``siliconize.compile(fn)`` compiles exactly what
``python -m siliconize file.py --top fn`` compiles.

**Prototyping mode (UNPROVEN).** Parameters annotated ``int`` (or not annotated) normally have
no hardware width.  With ``example_args`` each such parameter gets the smallest width holding
every example value (plus ``margin`` extra bits), and an ``int``/missing return annotation
gets the exact width of the computed result.  The hardware is still bit-exact with Python for
every input that fits those ports, but nothing proves that the real inputs will fit them: the
examples are a guess.  So the result carries a warning (``UnprovenWidthWarning``, also in
``graph.warnings``, so ``--strict`` rejects it) and every generated file starts with an
``UNPROVEN`` comment.  Annotate the parameters (``a: SInt[9]``) for a design you can trust.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

from .types import HWType, type_for_range


class UnprovenWidthWarning(UserWarning):
    """Port widths were inferred from example inputs instead of annotations."""


def unproven_header(graph) -> str:
    """Comment lines for the top of every generated file of a design with inferred widths."""
    notes = getattr(graph, "unproven", None)
    if not notes:
        return ""
    lines = ["// UNPROVEN PORT WIDTHS (siliconize prototyping mode): inferred from example or observed inputs, not annotations:"]
    lines += [f"//   {n}" for n in notes]
    lines.append("// The design is exact for every input that fits these ports, but nothing guarantees that real")
    lines.append("// inputs fit them. Annotate the parameters (e.g. a: SInt[9]) for a checked design.")
    return "\n".join(lines) + "\n"


def asserted_params(compiler, fdef, annotations: dict) -> set[str]:
    """Open parameters whose width the range asserts at the top of the body prove (no inference needed)."""
    return {p for p, b in compiler.assert_bounds(fdef, annotations).items()
            if annotations.get(p, int) is int and b[0] is not None and b[1] is not None}


def infer_arg_types(fn, params: list[str], annotations: dict, example_args, margin: int = 0, what: str = "examples",
                    skip=()):
    """{param: HWType} for the ``int``/unannotated parameters, from example calls; and notes.
    `what` names the source of the calls in the notes ("examples", "N observed calls")."""
    if not isinstance(margin, int) or isinstance(margin, bool) or margin < 0:
        raise ValueError(f"margin must be a non-negative number of extra bits, got {margin!r}")
    examples = [tuple(ex) if isinstance(ex, (tuple, list)) else (ex,) for ex in example_args]
    if not examples:
        raise ValueError("example_args needs at least one example call, e.g. [(1, 2), (300, -5)]")
    for ex in examples:
        if len(ex) != len(params):
            raise ValueError(f"example {ex!r} has {len(ex)} argument(s); {fn.__name__} takes {len(params)}")
    overrides, notes = {}, []
    for i, p in enumerate(params):
        ann = annotations.get(p)
        if p in skip or (ann is not None and ann is not int):
            continue
        values = [ex[i] for ex in examples]
        if not all(isinstance(v, int) for v in values):
            bad = next(v for v in values if not isinstance(v, int))
            raise ValueError(f"parameter {p!r}: example value {bad!r} is not a Python int; annotate the parameter "
                             "instead (e.g. np.int8 or SInt[8])")
        lo, hi = min(values), max(values)
        base = type_for_range(lo, hi)
        t = HWType(base.width + margin, base.signed)
        overrides[p] = t
        notes.append(f"{p}: {t} ({what} span [{lo}, {hi}]{f', +{margin} bit margin' if margin else ''}; "
                     f"representable [{t.min}, {t.max}])")
    for ex in examples:  # the examples must run as Python (they are the golden model's first test)
        try:
            fn(*ex)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{fn.__name__}{ex!r} raised {type(exc).__name__}: {exc}") from exc
    return overrides, notes


def apply_examples(compiler, top: str, example_args, margin: int = 0, what: str = "examples") -> list[str]:
    """Configure `compiler` for prototyping mode; returns the notes describing the inferred ports."""
    fdef = compiler.functions.get(top)
    fn = getattr(compiler.module, top, None)
    if fdef is None or fn is None:
        from .frontend import CompileError

        raise CompileError(f"function {top!r} not found in {compiler.path}")
    annotations = inspect.get_annotations(fn, eval_str=True)
    params = [a.arg for a in fdef.args.args]
    overrides, notes = infer_arg_types(fn, params, annotations, example_args, margin, what,
                                       asserted_params(compiler, fdef, annotations))
    compiler.arg_overrides = overrides
    compiler.infer_return = True
    if overrides and annotations.get("return", int) is int:
        notes.append("result: the exact width of the computed values for those inputs")
    return notes


DEFAULT_WIDTH = HWType(32, True)  # a parameter with no annotation and no observed call: like `int`


def observe_calls(path, top: str, extra=(), on_call=None) -> list[tuple]:
    """Run the user's program (`path` as ``__main__``, then each file in `extra`, also as ``__main__``)
    and record the arguments of every call of the function `top` defined in `path`.

    Only the files the user named are run, with their standard output discarded.  A program that
    raises or exits early still yields the calls seen before that; the calls are what is wanted.
    With `on_call`, each call's arguments go to that function instead of the returned list (which stays empty):
    a program that calls `top` a million times then costs no memory."""
    import contextlib
    import io
    import runpy
    import sys

    from .hardware import compiling

    path = Path(path).resolve()
    seen: list[tuple] = []
    known: dict = {}  # code-object filename -> is it the program?

    def tracer(frame, event, _arg):
        if event == "call" and frame.f_code.co_name == top:
            code = frame.f_code
            if known.setdefault(code.co_filename, Path(code.co_filename).resolve() == path):
                args = tuple(frame.f_locals[v] for v in code.co_varnames[:code.co_argcount])
                (on_call or seen.append)(args)

    saved_path, previous = list(sys.path), sys.getprofile()
    try:
        for file in (path, *map(Path, extra)):
            sys.path.insert(0, str(Path(file).resolve().parent))
            sys.setprofile(tracer)
            try:
                with contextlib.redirect_stdout(io.StringIO()), compiling():   # never reaches for a board here
                    runpy.run_path(str(file), run_name="__main__")
            except (Exception, SystemExit):  # noqa: BLE001 - keep what was observed
                pass
            finally:
                sys.setprofile(previous)
                sys.path[:] = saved_path
    finally:
        sys.setprofile(previous)
    return seen


def infer_from_program(compiler, top: str, margin: int = 0, extra=(), observe: bool = True) -> list[str]:
    """Widths of the ``int``/unannotated parameters of `top` from the program's own calls, else a default.

    Annotation > observed calls > default (`DEFAULT_WIDTH`, with a warning).  Returns the notes of
    the inferred ports for :func:`mark_unproven` (empty: every parameter was annotated, nothing
    changes).  The warnings of the default go to ``compiler.default_warnings``."""
    fdef = compiler.functions.get(top)
    fn = getattr(compiler.module, top, None)
    if fdef is None or fn is None:
        return []
    annotations = inspect.get_annotations(fn, eval_str=True)
    proven = asserted_params(compiler, fdef, annotations)
    open_params = [a.arg for a in fdef.args.args if annotations.get(a.arg, int) is int and a.arg not in proven]
    if not open_params:
        return []
    seen = observe_calls(compiler.path, top, extra) if observe else []
    if seen:
        return apply_examples(compiler, top, seen, margin, f"{len(seen)} observed call(s) span")
    compiler.arg_overrides = {p: DEFAULT_WIDTH for p in open_params}
    compiler.infer_return = True
    compiler.default_warnings = [
        f"parameter {p!r} has no annotation and the program never calls {top}(): using the default "
        f"{DEFAULT_WIDTH}; annotate it (e.g. {p}: SInt[8]) or call {top}() in an `if __name__ == \"__main__\":` "
        "block (or pass --examples FILE) so the width is inferred" for p in open_params]
    return []


def mark_unproven(graph, notes: list[str]):
    graph.unproven = list(notes)
    graph.warnings.insert(0, "UNPROVEN: port widths were inferred from example inputs (prototyping mode): "
                             + "; ".join(notes) + ". Annotate the parameters for a checked design")


class CompiledFunction:
    """The result of :func:`compile`: the dataflow graph, Verilog text and the golden model."""

    def __init__(self, graph, compiler, source: Path):
        self.graph = graph
        self.compiler = compiler
        self.source = source
        self.name = graph.name
        self.fn = getattr(compiler.module, graph.name)  # the golden model (the user's function)

    @property
    def unproven(self) -> bool:
        return bool(getattr(self.graph, "unproven", None))

    @property
    def verilog(self) -> str:
        from .verilog import emit_verilog

        return unproven_header(self.graph) + emit_verilog(self.graph, f"{self.source.name}:{self.name}")

    def source_map(self) -> list:
        """[(Verilog line number, net / register name, ((file, line), ...)), ...] of :attr:`verilog`: the Python
        source of every line of the hardware that has one (siliconize.srcmap.SourceRef)."""
        from . import srcmap

        return srcmap.mapped(lambda: self.verilog)[1]

    def write(self, out_dir, vectors: int = 1000, seed: int = 1) -> dict:
        """Write ``<name>.v``, a self-checking testbench and golden vectors from the Python function."""
        from .testbench import emit_testbench, generate_inputs, golden_outputs, vector_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        files = {"design": out / f"{self.name}.v", "testbench": out / f"tb_{self.name}.v",
                 "vectors": out / f"{self.name}_vectors.hex"}
        files["design"].write_text(self.verilog)
        inputs, _ = generate_inputs(self.graph, vectors, seed)
        expected = golden_outputs(self.fn, self.graph, inputs)
        files["vectors"].write_text(vector_file(self.graph, inputs, expected))
        tb = emit_testbench(self.graph, len(inputs), files["vectors"].name, getattr(self.graph, "max_latency", None))
        files["testbench"].write_text(unproven_header(self.graph) + tb)
        return files

    def simulate(self, out_dir, simulator: str = "auto", vcd: bool = False, vectors: int = 1000, seed: int = 1):
        """:meth:`write` the files, then run the testbench: a :class:`siliconize.tools.ToolResult` (``ok``, ``summary``,
        ``output``).  ``vcd=True`` also writes ``<name>.vcd`` (``result.vcd``): the waveforms of the whole run, so a
        failing vector is in it."""
        from .tools import simulate

        files = self.write(out_dir, vectors, seed)
        return simulate(Path(out_dir), files["design"].name, files["testbench"].name, self.graph.module, simulator, vcd)


def compile(fn, example_args=None, margin: int = 0, options: dict | None = None) -> CompiledFunction:  # noqa: A001
    """Compile the Python function `fn` (defined in a source file) to hardware.

    ``example_args``: a list of example argument tuples; turns on the UNPROVEN prototyping mode
    for ``int``/unannotated parameters (see the module docstring).  ``margin``: extra bits for
    each inferred port.  ``options``: scheduling options, as on the command line.
    """
    from .frontend import Compiler

    fn = inspect.unwrap(fn)
    src = inspect.getsourcefile(fn)
    if src is None:
        raise ValueError(f"{fn!r} has no source file; siliconize compiles functions defined in a .py file")
    compiler = Compiler(src)
    notes = (apply_examples(compiler, fn.__name__, example_args, margin) if example_args is not None
             else infer_from_program(compiler, fn.__name__, margin, observe=False))
    graph = compiler.compile(fn.__name__, options)
    graph.warnings[:0] = compiler.default_warnings
    for w in compiler.default_warnings:
        warnings.warn(w, UserWarning, stacklevel=2)
    if notes:
        mark_unproven(graph, notes)
        warnings.warn(graph.warnings[0], UnprovenWidthWarning, stacklevel=2)
    return CompiledFunction(graph, compiler, Path(src))
