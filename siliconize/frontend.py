# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Python AST -> dataflow IR.

The compiler accepts a synthesizable subset of Python:

* integer arithmetic ``+ - * & | ^ ~ << >> // % **`` with exact Python
  semantics: shifts by constants or by run-time amounts proven non-negative,
  floor division and modulo by any constant or by a run-time divisor proven
  non-zero, ``**`` with a constant exponent (and ``2 ** n``)
* comparisons (including chains like ``a < b < c``), ``and``/``or``/``not``
  with exact Python semantics, conditional expressions ``x if c else y``
* local variables, augmented assignment, ``if``/``elif``/``else`` (including
  early ``return``), ``for`` loops over ``range(...)`` / constant lists /
  ``enumerate(...)`` with compile-time bounds (fully unrolled)
* calls to other functions in the same file (inlined) and the builtins
  ``abs``, ``min``, ``max``, ``len``, ``zip``, ``range``, ``enumerate``
* local lists built with literals, ``+``, ``*``, ``.append(...)`` and
  ``list(...)``; indexing with run-time indexes (mux / ROM), item assignment
  ``xs[i] = v`` / ``xs[i] += v`` (also nested), slicing with constant bounds
* ``sum``, ``divmod``
* module-level integer constants and (nested) lists/tuples of integers, e.g.
  neural network weights
* returning a single value or a tuple of values (one output port each)
* explicit wrap-around with ``UInt[N](x)`` / ``SInt[N](x)`` (plain Python
  annotations never change values, exactly as in Python)
* fixed point ``SFixed[i, f]`` / ``UFixed[i, f]`` (see siliconize.fixed), lowered
  to integers by siliconize.fixed_lower
* NumPy integer scalars (``np.int8`` ... ``np.uint64``, ``np.bool_``) and fixed-shape
  NumPy arrays (``NDArray[np.int8, (4, 4)]``) with NumPy's exact semantics: wrap-around
  in NumPy's result dtype, NEP 50 promotion, element-wise operators with broadcasting,
  ``np.dot``/``@``, reductions, ``np.clip``/``np.where``/... (see siliconize.np_lower)

Everything is resolved at compile time into a pure dataflow graph, which is
exactly what an FPGA implements best.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import itertools
import inspect
import sys
import typing
from pathlib import Path

from . import fixed as fx
from . import ir
from .fixed_lower import FixedLowering, FixedNode, FloatConst, is_fixed_like
from . import floats as fl
from .float_lower import FloatLowering, FloatNode
from .np_float import NumpyFloatLowering
from .memory import Table
from .np_lower import NDArrayType, NpArray, NpScalar, NpScalarType, NumpyLowering, is_np, np_annotation
from .sequential import contains_return
from .asserts import parameter_bounds
from .types import ArrayType, HWType, from_annotation, type_for_range


class CompileError(Exception):
    def __init__(self, message: str, node: ast.AST | None = None, source: "SourceInfo | None" = None):
        self.message = message
        self.lineno = getattr(node, "lineno", None)
        self.col = getattr(node, "col_offset", None)
        self.end_lineno = getattr(node, "end_lineno", None)
        self.end_col = getattr(node, "end_col_offset", None)
        self.source = source
        super().__init__(self._format())

    def _format(self):
        if self.source is None or self.lineno is None:
            return self.message
        line = self.source.lines[self.lineno - 1] if self.lineno <= len(self.source.lines) else ""
        caret = " " * (self.col or 0) + "^"
        return f"{self.source.path}:{self.lineno}:{(self.col or 0) + 1}: error: {self.message}\n    {line}\n    {caret}"


class SourceInfo:
    def __init__(self, path: Path, text: str):
        self.path = path
        self.text = text
        self.lines = text.splitlines()


_PROV = itertools.count()
GLOBAL_PROV = -1  # provenance marker of module-level objects (never modified)


class Seq:
    """A compile-time sequence (list/tuple) of values.

    ``kind`` is the Python type it stands for ("list", "tuple", "range", "iter" for zip(), or
    "mixed" when if-conversion merged different kinds). ``prov`` identifies the Python list
    object(s) it may be. Seqs are values here, so modifying a list is only allowed when no
    other reference to the same Python object exists (see Compiler.check_mutable).
    """

    def __init__(self, items: list, kind: str = "list", prov: frozenset | None = None):
        self.items = items
        self.kind = kind
        self.prov = frozenset([next(_PROV)]) if prov is None else prov


def list_nodes(value) -> list[Seq]:
    """Every list inside `value` (itself, and lists nested in sequences)."""
    out = []
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, Seq):
            if v.kind == "list":
                out.append(v)
            stack.extend(v.items)
    return out


NO_VALUE = object()  # what a function without `return` returns (Python's None)


class Undefined:
    """A variable that is only assigned on some control-flow paths."""

    def __init__(self, name: str):
        self.name = name


_BINOPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.BitAnd: "and",
    ast.BitOr: "or",
    ast.BitXor: "xor",
}
_CMPOPS = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq", ast.NotEq: "ne"}

MAX_UNROLL = 1 << 16
MAX_WIDTH = 1024  # widest value a variable shift or ** may produce (Compiler.max_width)
MAX_INLINE_DEPTH = 64


def exec_definitions(module, path: Path) -> None:
    """Execute only what DEFINES things in the program at `path`: imports, functions, classes and plain assignments
    (an assignment that fails, e.g. ``n = int(input())`` with no input, is skipped).  Used while `siliconize run` is
    running the program itself, so that compiling its functions never runs the program a second time (it must not read
    its input or print again); the statements that do something (calls, loops, ``if __name__ == "__main__"``) are left
    to the real run."""
    import __future__
    import contextlib
    import io

    tree = ast.parse(path.read_text(), filename=str(path))
    flags = 0
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            flags |= sum(getattr(__future__, a.name).compiler_flag for a in stmt.names if hasattr(__future__, a.name))
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    quiet = (ast.Assign, ast.AnnAssign)
    for stmt in tree.body:
        if not isinstance(stmt, keep + quiet):
            continue
        code = compile(ast.Module([stmt], []), str(path), "exec", flags=flags, dont_inherit=True)
        if isinstance(stmt, keep):
            exec(code, module.__dict__)
            continue
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            stdin, sys.stdin = sys.stdin, io.StringIO("")
            try:
                exec(code, module.__dict__)
            except Exception:
                pass
            finally:
                sys.stdin = stdin


def load_module(path: str | Path):
    """Import the user's program as an ordinary Python module."""
    path = Path(path).resolve()
    name = f"_siliconize_user_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CompileError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))      # like running the script: it may import its neighbours
    from .hardware import compiling, running_program

    try:
        with compiling():                     # @siliconize.hardware leaves the function alone: it is the golden model
            if running_program():
                exec_definitions(module, path)
            else:
                spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def _scaled(xlo: int, xhi: int, xex: set, c: int):
    """(lo, hi, excluded) of x * c from those of x (c any constant)."""
    lo, hi = sorted((xlo * c, xhi * c))
    return lo, hi, {v * c for v in xex}


class Compiler(NumpyFloatLowering, FloatLowering, FixedLowering, NumpyLowering):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.source = SourceInfo(self.path, self.path.read_text())
        self.tree = ast.parse(self.source.text, filename=str(self.path))
        self.module = load_module(self.path)
        self.functions = {n.name: n for n in self.tree.body if isinstance(n, ast.FunctionDef)}
        self.graph: ir.Graph | None = None
        self._depth = 0
        self.max_width = MAX_WIDTH
        self.guards: list[tuple[ir.Node, bool]] = []  # conditions known to hold on the current path
        self._caller_envs: list[dict] = []
        self._iterating: list[frozenset] = []
        self.modified: set = set()  # provenance of the lists modified in place since the last reset
        self.tables: dict = {}  # provenance of a list that is a run-time table -> its memory.Table (RUNTIME_TABLES of the module)
        self._stmt_expr = False
        self._stmt_call: ast.Call | None = None  # the call that is the whole value of the statement being lowered
        self._wb: list[frozenset] = []  # per inlined call: provenance of the lists its caller passed in
        # prototyping mode (siliconize.compile(fn, example_args=...)): parameter types inferred from examples
        self.arg_overrides: dict = {}
        self.infer_return = False
        self.default_warnings: list[str] = []  # parameters that got the default width (siliconize.api)
        self.option_defaults: dict = {}        # scheduling defaults of the target board (clock, device)
        self._np_out = False
        self.consumed_asserts: set = set()   # leading range asserts that became port widths / input ranges
        self.input_bounds: dict = {}         # port name -> asserted (lo, hi), narrower than the port type
        self.notes: list[str] = []           # informational lines for the command line (graph.assert_notes)
        self._calls: tuple = ()              # source references of the calls being inlined (outermost first)

    def error(self, message, node=None):
        return CompileError(message, node, self.source)

    # -- source references (ir.Node.src) ---------------------------------
    def here(self, node: ast.AST) -> tuple:
        """The source references of code at `node`: its line, plus the lines of the calls it is inlined into
        (`src_refs` on a node: set by a front end that rewrote the code, siliconize.cycle)."""
        refs = getattr(node, "src_refs", None)
        if refs is not None:
            return ir.merge_src(self._calls, refs)
        line = getattr(node, "lineno", None)
        if line is None:
            return ir.current_source()
        return ir.merge_src(self._calls, ((self.path.name, line),))

    def at(self, node: ast.AST):
        """Nodes built inside implement the Python code at `node` (see `here`)."""
        return ir.source(self.here(node))

    # -- entry point ------------------------------------------------------
    def public_functions(self) -> list[str]:
        return [name for name in self.functions if not name.startswith("_")]

    def top_candidates(self) -> list[str]:
        """Public functions with a fully annotated hardware signature."""
        return [name for name in self.public_functions()
                if self.functions[name].returns is not None
                and all(a.annotation is not None for a in self.functions[name].args.args)]

    def compile(self, top: str, options: dict | None = None) -> ir.Graph:
        """Compile `top`; scheduling options (``@siliconize.schedule``/``@siliconize.share`` on the function,
        overridden by `options`, e.g. from the command line) are applied by siliconize.scheduling."""
        self._options = options
        self.notes = []
        graph = self._compile(top)   # (schedule.apply lowers the float operations to integer logic, siliconize.softfloat)
        from . import scheduling as schedule

        try:
            opts = schedule.options_for(getattr(self.module, top), options, self.option_defaults)
            graph = schedule.apply(graph, opts)
            graph.assert_notes = list(self.notes)
            wm = getattr(self.module, "WEIGHT_MEMORY", None)      # weights in the board's external memory (siliconize.ml.streamed)
            if wm is not None and getattr(graph, "is_stream", False):
                graph.weight_memory = dict(wm, image=Path(self.path).with_name(f"{Path(self.path).stem}_weights.bin"))
            return graph
        except ValueError as exc:
            raise self.error(str(exc), self.functions[top]) from None

    def _compile(self, top: str) -> ir.Graph:
        if top in self.functions:
            self._calls = ()
            with self.at(self.functions[top]):   # the ports (and anything not inside a statement): the `def` line
                return self._compile_top(top)
        return self._compile_top(top)

    def _compile_top(self, top: str) -> ir.Graph:
        if top not in self.functions:
            raise CompileError(f"function {top!r} not found in {self.path}; available: {', '.join(self.functions) or 'none'}")
        fdef = self.functions[top]
        fn = getattr(self.module, top)
        try:
            annotations = inspect.get_annotations(fn, eval_str=True)
        except Exception as exc:  # noqa: BLE001 - surface any annotation problem
            raise self.error(f"cannot evaluate annotations: {exc}", fdef) from exc

        self._check_signature(fdef)
        from . import cycle, stream

        if cycle.is_cycle_function(fdef, annotations):   # pins: one clock cycle per `yield`
            from . import scheduling as schedule

            clock = schedule.options_for(fn, getattr(self, "_options", None), self.option_defaults).clock
            return cycle.compile_cycle(self, fdef, top, annotations, clock)
        if stream.is_stream_function(fdef, annotations):
            return stream.compile_stream(self, fdef, top, annotations)
        arg_types = []
        bounds = self.assert_bounds(fdef, annotations)
        for arg in fdef.args.args:
            ann = annotations.get(arg.arg)
            try:
                t = self.arg_overrides.get(arg.arg) or np_annotation(ann)
            except ValueError as exc:
                raise self.error(f"parameter {arg.arg!r}: {exc}", arg) from None
            if t is None and arg.arg in bounds:
                t = self.asserted_type(arg, ann, bounds[arg.arg])
            if t is None:
                t = ann if isinstance(ann, ArrayType) else fl.float_annotation(ann) or fx.fixed_annotation(ann) or from_annotation(ann)
            if isinstance(t, ArrayType) and not isinstance(t.elem, fl.FloatType) and fx.fixed_annotation(t.elem) is not None:
                raise self.error(f"parameter {arg.arg!r}: arrays of fixed-point values are not supported yet", arg)
            if t is None:
                raise self.error(
                    f"parameter {arg.arg!r} needs a hardware type annotation such as UInt[8], SInt[16] "
                    f"or Array[SInt[8], 4]", arg
                )
            arg_types.append((arg.arg, t))
            if arg.arg in bounds and isinstance(t, HWType):
                self.narrow_input(arg, t, ann, bounds[arg.arg])
        infer = self.infer_return and annotations.get("return", int) is int  # prototyping mode: exact widths
        if infer:
            out_spec, out_is_tuple = None, False
            if any(isinstance(s, ast.While) for s in fdef.body):
                raise self.error("width inference from examples supports single-cycle functions only "
                                 "(no while loops); annotate the return type", fdef)
        elif "return" not in annotations:
            raise self.error("the top-level function needs a return annotation, e.g. -> UInt[9]", fdef)
        else:
            out_spec, out_is_tuple = self._output_spec(annotations["return"], fdef)

        from . import sequential  # multi-cycle (FSM) designs: only for functions with hardware loops

        if not infer and sequential.may_be_sequential(fdef, self.functions):
            has_fixed = any(isinstance(t, fx.FixedType) for _, t in arg_types + out_spec)
            fixed_msg = ("fixed-point ports in multi-cycle (while-loop) designs are not supported yet; "
                         "pass raw integers (x.raw) or keep the loop unrolled")
            try:
                g = sequential.compile_function(self, fdef, top, arg_types, out_spec, out_is_tuple)
            except CompileError:
                raise
            except Exception:  # noqa: BLE001 - only reachable for the unsupported fixed-point combinations
                if has_fixed:
                    raise self.error(fixed_msg, fdef) from None
                raise
            if g is not None:
                if has_fixed:
                    raise self.error(fixed_msg, fdef)
                return g
            self._depth = 0  # no hardware loop after all: compile it as a plain datapath
        g, env = self.new_graph(top, arg_types, out_spec or [], out_is_tuple)
        result = self.lower_function_body(fdef, env)
        if infer:  # every result port gets the exact type of its value
            result = self.np_port_value(result, fdef)
            g.out_is_tuple = isinstance(result, Seq) and result.kind == "tuple"
            out_spec = [(None, self.as_node(v, fdef).type) for v in (result.items if g.out_is_tuple else [result])]
            g.out_shapes = [None] * len(out_spec)
        for name, node, t in self.flatten_outputs(result, out_spec, fdef):
            if node.name is None and node.op not in ("const", "input"):
                node.name = f"{name}_w"
            g.add_output(name, node, t)
        return g

    def assert_bounds(self, fdef: ast.FunctionDef, annotations: dict) -> dict:
        """{param: [lo, hi, asserts]} from the range asserts that start the body (siliconize.asserts); the
        recognised asserts are consumed (they restrict the inputs; the hardware does not re-check them)."""
        self.input_bounds, self.consumed_asserts = {}, set()
        eligible = {a.arg for a in fdef.args.args
                    if annotations.get(a.arg) in (None, int) or isinstance(annotations.get(a.arg), HWType)}
        bounds, used = parameter_bounds(fdef, eligible, vars(self.module), self.error)
        self.consumed_asserts = set(used)
        return bounds

    def asserted_type(self, arg: ast.arg, ann, b):
        """The proven port type of an `int`/unannotated parameter bounded on both sides by asserts."""
        if ann not in (None, int):
            return None
        lines = ", ".join(str(s.lineno) for s in b[2])
        if b[0] is None or b[1] is None:
            return None
        t = type_for_range(b[0], b[1])
        self.infer_return = True  # proven inputs: result widths are exact, like prototyping mode
        self.notes.append(f"{arg.arg}: {t} from assert at line {lines} (proven)")
        return t

    def narrow_input(self, arg: ast.arg, t: HWType, ann, b):
        """Check the asserts against an annotation; remember the asserted range for the range analysis.

        The asserted range goes on the input node (``attrs["range"]``: test vectors stay inside it) and
        narrows its value range for the range analysis; the port keeps the width of the annotation (or the
        inferred width)."""
        lo, hi = (t.min if b[0] is None else b[0]), (t.max if b[1] is None else b[1])
        if ann not in (None, int) and (lo < t.min or hi > t.max):
            raise self.error(f"parameter {arg.arg!r}: the assert at line {b[2][0].lineno} allows [{lo}, {hi}], wider than "
                             f"its annotation {t} [{t.min}, {t.max}]", b[2][0])
        lo, hi = max(lo, t.min), min(hi, t.max)
        if ann in (None, int) and (b[0] is None or b[1] is None):
            side = "upper" if b[0] is None else "lower"
            self.notes.append(f"{arg.arg}: the assert at line {b[2][0].lineno} bounds only the {side} side, so it gives no "
                              "finite width (the width comes from the other rules); bound both sides, e.g. "
                              "`assert lo <= x <= hi`. The range still narrows the internal values.")
        if (lo, hi) != (t.min, t.max):
            self.input_bounds[arg.arg] = (lo, hi)

    def new_graph(self, top, arg_types, out_spec, out_is_tuple, cls=ir.Graph):
        """A fresh graph with one input port per scalar parameter / array element."""
        self.graph = g = cls(top)
        env: dict = {}
        g.in_formats, g.out_formats = [], []
        # how the golden model receives each argument: None (int / list) or (NumPy dtype, array shape or None)
        g.arg_np = [(t.dtype.str, t.shape if isinstance(t, NDArrayType) else None)
                    if isinstance(t, (NpScalarType, NDArrayType)) else None for _, t in arg_types]
        for name, t in arg_types:
            if isinstance(t, NDArrayType):  # one port per element, C (row-major) order, like Array
                env[name] = NpArray(t.shape, t.dtype, [g.input(f"{name}_{i}", t.elem) for i in range(t.length)])
                g.in_formats += [t.ftype] * t.length  # float elements: the ports carry bit patterns
            elif isinstance(t, NpScalarType):
                env[name] = NpScalar(g.input(name, t.hw), [t.dtype])
                g.in_formats.append(None)
            elif isinstance(t, ArrayType) and isinstance(t.elem, fl.FloatType):
                env[name] = Seq([FloatNode(g.input(f"{name}_{i}", t.elem.raw_type), t.elem) for i in range(t.length)])
                g.in_formats += [t.elem] * t.length
            elif isinstance(t, ArrayType):
                env[name] = Seq([g.input(f"{name}_{i}", t.elem) for i in range(t.length)])
                g.in_formats += [None] * t.length
            elif isinstance(t, fl.FloatType):  # the port carries the bit pattern
                env[name] = FloatNode(g.input(name, t.raw_type), t)
                g.in_formats.append(t)
            elif isinstance(t, fx.FixedType):  # the port carries the raw integer value * 2**F
                env[name] = FixedNode(g.input(name, t.raw_type), t.frac_bits)
                g.in_formats.append(t)
            else:
                env[name] = node = g.input(name, t)
                if name in self.input_bounds:  # asserted: the range analysis sees the narrower range
                    node.lo, node.hi = node.attrs["range"] = self.input_bounds[name]
                g.in_formats.append(None)
        g.arg_shapes = [t.length if isinstance(t, (ArrayType, NDArrayType)) else None for _, t in arg_types]
        g.out_shapes = [n for n, _ in out_spec]
        g.out_is_tuple = out_is_tuple
        return g, env

    def flatten_outputs(self, result, out_spec, where) -> list:
        """(port name, node, declared type) for every output port; warns about possible wrap-around."""
        result = self.np_port_value(result, where)
        values = result.items if isinstance(result, Seq) and len(out_spec) > 1 else [result]
        if len(out_spec) == 1 and out_spec[0][0] is None and isinstance(result, Seq):
            values = result.items  # keeps the original "returns N values" diagnostic
        if len(values) != len(out_spec):
            raise self.error(f"function returns {len(values)} value(s) but the annotation declares {len(out_spec)}", where)
        bases = ["result"] if len(out_spec) == 1 else [f"result_{i}" for i in range(len(out_spec))]
        ports = []
        fixed_ports = set()
        for base, value, (length, t) in zip(bases, values, out_spec):
            if length is None and (isinstance(t, fl.FloatType) or isinstance(value, FloatNode)):
                if not isinstance(t, fl.FloatType):
                    raise self.error(f"{base}: a float value is returned through the integer port {t}; convert it "
                                     "explicitly with SInt[N](x) / UInt[N](x) or declare a float result", where)
                ports.append((base, self.fl_output(base, value, t, where), t.raw_type))
                self.graph.out_formats.append(t)
                continue
            if length is None and (isinstance(t, fx.FixedType) or is_fixed_like(value)):
                ft = t if isinstance(t, fx.FixedType) else None
                raw_t = ft.raw_type if ft is not None else t
                ports.append((base, self.fx_output(base, value, ft, raw_t, where), raw_t))  # warns itself
                self.graph.out_formats.append(ft)
                fixed_ports.add(base)
                continue
            if length is None:
                ports.append((base, self.as_node(value, where), t))
                self.graph.out_formats.append(None)
                continue
            is_float = isinstance(t, fl.FloatType)
            self.graph.out_formats += [t if is_float else None] * length
            if not isinstance(value, Seq) or len(value.items) != length:
                got = f"{len(value.items)} values" if isinstance(value, Seq) else "a single value"
                raise self.error(f"{base}: the annotation declares an array of {length} values but the function returns {got}", where)
            if is_float:
                ports += [(f"{base}_{i}", self.fl_output(f"{base}_{i}", v, t, where), t.raw_type) for i, v in enumerate(value.items)]
            else:
                ports += [(f"{base}_{i}", self.as_node(v, where), t) for i, v in enumerate(value.items)]
        for name, node, t in ports:
            if name not in fixed_ports and not (t.min <= node.lo and node.hi <= t.max):
                self.graph.warnings.append(
                    f"{name}: computed value range [{node.lo}, {node.hi}] does not fit the declared {t}; "
                    f"it will wrap around (widen the return type to {node.type} to keep every bit)"
                )
        return ports

    def _check_signature(self, fdef: ast.FunctionDef):
        a = fdef.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
            raise self.error("top-level function may only have plain positional parameters", fdef)
        from .scheduling import DECORATORS

        for d in fdef.decorator_list:  # only siliconize's scheduling decorators, which are no-ops in Python
            f = d.func if isinstance(d, ast.Call) else d
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            fn = getattr(self.module, fdef.name, None)
            if name not in DECORATORS or not hasattr(fn, "__siliconize_options__") or getattr(fn, "__name__", "") != fdef.name:
                raise self.error("decorators are not supported on the top-level function (except "
                                 "@siliconize.schedule(...), @siliconize.share(...) and @siliconize.hardware(...))", d)

    def _output_spec(self, ann, fdef):
        """[(array length or None, element type)] for each returned value, and whether it is a tuple.

        The element type is a HWType, or a FixedType for a fixed-point port."""
        def one(a):
            try:
                nt = np_annotation(a)
            except ValueError as exc:
                raise self.error(f"return annotation: {exc}", fdef) from None
            if isinstance(nt, fl.FloatType):
                return (None, nt)
            if nt is not None:
                self._np_out = True
                return (nt.length, nt.ftype or nt.elem) if isinstance(nt, NDArrayType) else (None, nt.hw)
            if isinstance(a, ArrayType):
                if not isinstance(a.elem, fl.FloatType) and fx.fixed_annotation(a.elem) is not None:
                    raise self.error("arrays of fixed-point results are not supported yet", fdef)
                return (a.length, a.elem)
            ft = fl.float_annotation(a) or fx.fixed_annotation(a)
            if ft is not None:
                return (None, ft)
            t = from_annotation(a)
            return None if t is None else (None, t)

        if one(ann) is not None:
            return [one(ann)], False
        if typing.get_origin(ann) is tuple:
            spec = [one(x) for x in typing.get_args(ann)]
            if spec and all(spec):
                return spec, True
        raise self.error(f"unsupported return annotation {ann!r}; use UInt[N], SInt[N], SFixed[i, f], UFixed[i, f], Float32 / Float[E, M], "
                         "Array[T, N], a NumPy type (np.int8, NDArray[np.int8, 4]) or tuple[...] of them", fdef)

    # -- statements -------------------------------------------------------
    def lower_function_body(self, fdef: ast.FunctionDef, env: dict, procedure_ok=False):
        """The value `fdef` returns. A helper without any `return` statement returns None (`NO_VALUE`):
        it is called for its effect on its list arguments (`procedure_ok`)."""
        env, ret = self.lower_block(fdef.body, env)
        if ret is None:
            if procedure_ok and not contains_return(fdef):
                return NO_VALUE
            raise self.error(f"function {fdef.name!r} can finish without returning a value", fdef)
        return ret

    def lower_block(self, stmts: list[ast.stmt], env: dict):
        """Lower statements; returns (env, return_value_or_None)."""
        for i, stmt in enumerate(stmts):
            if isinstance(stmt, ast.Return):
                if stmt.value is None:
                    raise self.error("hardware functions must return a value", stmt)
                self.mark_statement(stmt)
                return env, self.lower_expr(stmt.value, env)
            if isinstance(stmt, ast.If):
                with self.at(stmt):  # the condition and the multiplexers merging the branches
                    return_value = self.lower_if(stmt, stmts[i + 1:], env)
                if return_value is not None:
                    return return_value
                continue
            self.lower_stmt(stmt, env)
        return env, None

    def lower_if(self, stmt: ast.If, rest: list[ast.stmt], env: dict):
        cond = self.truthy(self.lower_expr(stmt.test, env), stmt.test)
        if cond.is_const:  # statically decided: only lower the live branch
            branch = stmt.body if cond.attrs["value"] else stmt.orelse
            return self.lower_block(branch + rest, env)

        if not contains_return(stmt):
            # Plain if/else: lower both branches and merge variables with muxes.
            with self.guarded(cond, True):
                then_env, _ = self.lower_block(stmt.body, dict(env))
            with self.guarded(cond, False):
                else_env, _ = self.lower_block(stmt.orelse, dict(env))
            merged = self.merge_envs(cond, then_env, else_env, stmt)
            env.clear()
            env.update(merged)
            return None
        # Some path returns early: each branch continues with the statements
        # that follow the `if` (hash-consing shares any duplicated logic).
        with self.guarded(cond, True):
            then_env, then_ret = self.lower_block(stmt.body + rest, dict(env))
        with self.guarded(cond, False):
            else_env, else_ret = self.lower_block(stmt.orelse + rest, dict(env))
        if then_ret is None or else_ret is None:
            raise self.error("not every path through this function returns a value", stmt)
        if self._wb:  # the caller's lists, as modified on the path that returned (see write_back)
            for name in sorted(then_env.keys() & else_env.keys()):
                x, y = then_env[name], else_env[name]
                if x is not y and any(n.prov & self._wb[-1] for n in list_nodes(x)):
                    env[name] = self.select(cond, x, y, stmt)
        return env, self.select(cond, then_ret, else_ret, stmt)

    def merge_envs(self, cond, a: dict, b: dict, where) -> dict:
        merged = {}
        for name in sorted(a.keys() | b.keys()):  # sorted: identical Verilog on every run
            if name not in a or name not in b:
                merged[name] = Undefined(name)
                continue
            x, y = a[name], b[name]
            if x is y:
                merged[name] = x
            elif isinstance(x, Undefined) or isinstance(y, Undefined):
                merged[name] = Undefined(name)
            else:
                merged[name] = self.select(cond, x, y, where)
        return merged

    def select(self, cond, x, y, where):
        if isinstance(x, FloatNode) or isinstance(y, FloatNode):
            return self.fl_select(cond, x, y, where)
        if is_np(x) or is_np(y):
            return self.np_select(cond, x, y, where)
        if isinstance(x, Seq) or isinstance(y, Seq):
            if not (isinstance(x, Seq) and isinstance(y, Seq) and len(x.items) == len(y.items)):
                raise self.error("both branches must produce sequences of the same length", where)
            return Seq([self.select(cond, a, b, where) for a, b in zip(x.items, y.items)],
                       kind=x.kind if x.kind == y.kind else "mixed", prov=x.prov | y.prov)
        if is_fixed_like(x) or is_fixed_like(y):
            return self.fx_select(cond, x, y, where)
        return self.graph.op("mux", cond, self.as_node(x, where), self.as_node(y, where))

    def mark_statement(self, stmt: ast.stmt):
        """Remember the call that is the whole value of `stmt` (`f(...)`, `y = f(...)`, `return f(...)`)."""
        value = getattr(stmt, "value", None)
        whole = isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Return)) and isinstance(value, ast.Call)
        self._stmt_call = value if whole else None
        self._stmt_expr = whole and isinstance(stmt, ast.Expr)

    def lower_stmt(self, stmt: ast.stmt, env: dict):
        with self.at(stmt):
            self._lower_stmt(stmt, env)

    def _lower_stmt(self, stmt: ast.stmt, env: dict):
        self.mark_statement(stmt)
        if isinstance(stmt, ast.Assign):
            value = self.lower_expr(stmt.value, env)
            for target in stmt.targets:
                self.assign(target, value, env)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                return
            # Like Python, a local annotation does not change the value; it is
            # checked instead. Use UInt[N](x) / SInt[N](x) to wrap on purpose.
            value = self.lower_expr(stmt.value, env)
            ann_obj = self._annotation_object(stmt.annotation)
            if self.fl_check_annotation(stmt, value, ann_obj):
                self.assign(stmt.target, value, env)
                return
            try:
                np_ann = np_annotation(ann_obj)
            except ValueError:
                np_ann = None
            if np_ann is not None or is_np(value):  # annotations never convert; only warn
                want = getattr(np_ann, "dtype", None)
                have = value.dtype if isinstance(value, (NpScalar, NpArray)) else None
                if want is None or have != want:
                    self.graph.warnings.append(
                        f"line {stmt.lineno}: the value is not of the annotated type {ann_obj!r}; annotations do not "
                        "convert - use np.<dtype>(x) or .astype(...) to convert explicitly")
                self.assign(stmt.target, value, env)
                return
            if self.fx_check_annotation(stmt, value, ann_obj):
                self.assign(stmt.target, value, env)
                return
            t = self.eval_annotation(stmt.annotation)
            node = self.as_node(value, stmt)
            if not (t.min <= node.lo and node.hi <= t.max):
                self.graph.warnings.append(
                    f"line {stmt.lineno}: value range [{node.lo}, {node.hi}] exceeds the annotation {t}; "
                    f"annotations do not truncate - write {t}(...) to wrap explicitly"
                )
            self.assign(stmt.target, value, env)
        elif isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Subscript):
                self.aug_assign_subscript(stmt, env)
                return
            if not isinstance(stmt.target, ast.Name):
                raise self.error("augmented assignment only supported on plain variables and list items", stmt)
            current = self.lookup(stmt.target.id, env, stmt.target)
            rhs = self.lower_expr(stmt.value, env)
            if isinstance(current, NpArray):  # in place: visible through every view of the array
                self.np_aug_assign_name(stmt, current, rhs, env)
                return
            if isinstance(current, Seq) and current.kind == "list" and isinstance(stmt.op, (ast.Add, ast.Mult)):
                # list += / *= modify the list object in place (visible through every alias)
                self.check_mutable(current, env, stmt)
                if isinstance(stmt.op, ast.Add):
                    rhs = Seq(self.as_seq(rhs, stmt).items)  # += accepts any iterable
                new = self.binop(stmt.op, Seq(current.items), rhs, stmt)
                env[stmt.target.id] = Seq(new.items, "list", current.prov)
                return
            value = self.binop(stmt.op, current, rhs, stmt)
            self.assign(stmt.target, value, env)
        elif isinstance(stmt, ast.For):
            self.lower_for(stmt, env)
        elif isinstance(stmt, ast.Expr) and self._is_append(stmt.value):
            call = stmt.value
            name = call.func.value.id
            seq = self.lookup(name, env, call)
            if not isinstance(seq, Seq) or name not in env:
                raise self.error(f"{name!r} is not a local list", call)
            item = self.lower_expr(call.args[0], env)
            self.check_mutable(seq, env, call)
            env[name] = Seq(seq.items + [item], "list", seq.prov)
        elif isinstance(stmt, ast.While):
            raise self.error("while loops are only supported at the top level of the compiled function, or of a "
                             "helper it calls as a top-level statement (`f(...)`, `y = f(...)` or `return f(...)`); "
                             "not inside if/else, other loops or larger expressions", stmt)
        elif isinstance(stmt, (ast.Break, ast.Continue)):
            raise self.error(f"{type(stmt).__name__.lower()} is only supported directly in a hardware loop at the top "
                             "level of the compiled function, or of a helper it calls as a top-level statement "
                             "(`f(...)`, `y = f(...)` or `return f(...)`); not in an unrolled inner loop, an "
                             "if/else or a larger expression", stmt)
        elif isinstance(stmt, ast.Pass) or stmt in self.consumed_asserts:
            pass
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Yield, ast.YieldFrom)):
            hook = getattr(self, "on_yield", None)
            if hook is None or isinstance(stmt.value, ast.YieldFrom):
                raise self.error("yield is only supported directly in a stream function: a generator over a "
                                 "Stream[T] parameter returning Stream[T] (not yield from, not in helpers)", stmt)
            hook(stmt, env)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            pass  # docstring / bare constant
        elif isinstance(stmt, ast.Expr) and self.is_user_call(stmt.value, env):
            self.lower_expr(stmt.value, env)  # a helper called for its effect on its list arguments
        elif isinstance(stmt, ast.Assert):
            raise self.error("only range asserts on parameters (e.g. `assert 0 <= a < 1000`) are supported, "
                             "at the very top of the compiled function", stmt)
        else:
            raise self.error(f"{type(stmt).__name__} statements are not supported in hardware functions", stmt)

    @staticmethod
    def _is_append(e):
        return (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "append"
                and isinstance(e.func.value, ast.Name) and len(e.args) == 1 and not e.keywords)

    def lower_for(self, stmt: ast.For, env: dict):
        if stmt.orelse:
            raise self.error("for/else is not supported", stmt)
        items = self.iteration_items(stmt.iter, env)
        if len(items) > MAX_UNROLL:
            raise self.error(f"loop unrolls to {len(items)} iterations (limit {MAX_UNROLL})", stmt)
        sources = self._iter_sources(stmt.iter, env)
        self._iterating += sources
        try:
            for item in items:
                self.assign(stmt.target, item, env)
                new_env, ret = self.lower_block(stmt.body, env)
                if ret is not None:
                    raise self.error("return inside a loop is not supported yet", stmt)
                env.update(new_env)
        finally:
            del self._iterating[len(self._iterating) - len(sources):]

    def _iter_sources(self, it: ast.expr, env: dict) -> list[frozenset]:
        """Lists a loop iterates over live (Python reads them item by item while the body runs)."""
        if isinstance(it, ast.Name) and isinstance(env.get(it.id), (Seq, NpArray)):
            return [env[it.id].prov]
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id in ("enumerate", "zip"):
            return [p for a in it.args for p in self._iter_sources(a, env)]
        return []

    def iteration_items(self, it: ast.expr, env: dict) -> list:
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "enumerate" and it.func.id not in env:
            if len(it.args) != 1 or it.keywords:
                raise self.error("enumerate() takes exactly one argument here", it)
            seq = self.lower_expr(it.args[0], env)
            if not isinstance(seq, Seq):
                raise self.error("enumerate() needs a compile-time sequence", it)
            return [Seq([self.graph.const(i), v], "tuple") for i, v in enumerate(seq.items)]
        value = self.lower_expr(it, env)
        if isinstance(value, Seq):
            return value.items
        if isinstance(value, NpArray):
            return self.np_axis0_items(value, it)
        raise self.error("loops must iterate over range(...) with constant bounds or a constant sequence", it)

    def comprehension_items(self, e, env: dict) -> list:
        """`[elt for t in it if cond ...]` (or a generator expression) over compile-time sequences:
        unrolled at compile time. Like Python 3, the loop variables are local to the comprehension.
        A filter must be decidable at compile time: otherwise the length would depend on run-time data."""
        items = []

        def run(level: int, scope: dict):
            if level == len(e.generators):
                items.append(self.lower_expr(e.elt, scope))
                return
            gen = e.generators[level]
            for item in self.iteration_items(gen.iter, scope):
                inner = dict(scope)
                self.assign(gen.target, item, inner)
                for cond_ast in gen.ifs:
                    cond = self.truthy(self.lower_expr(cond_ast, inner), cond_ast)
                    if not cond.is_const:
                        raise self.error("a comprehension filter must be known at compile time (it would make the "
                                         "length of the list depend on run-time data); select with a conditional "
                                         "expression instead: [x if c else 0 for ...]", cond_ast)
                    if not cond.attrs["value"]:
                        break
                else:
                    run(level + 1, inner)

        run(0, env)
        return items

    def assign(self, target: ast.expr, value, env: dict):
        if isinstance(target, ast.Name):
            node = value.node if isinstance(value, (FixedNode, NpScalar, FloatNode)) else value
            if isinstance(node, ir.Node) and node.name is None and node.op not in ("const", "input"):
                node.name = target.id
            if isinstance(value, NpArray):
                for i, n in enumerate(value.items):
                    if n.name is None and n.op not in ("const", "input"):
                        n.name = f"{target.id}_{i}"
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, NpArray):  # unpacking iterates over the first axis
                value = Seq(self.np_axis0_items(value, target), "tuple")
            if not isinstance(value, Seq) or len(value.items) != len(target.elts):
                raise self.error("cannot unpack: value is not a sequence of matching length", target)
            for t, v in zip(target.elts, value.items):
                self.assign(t, v, env)
        elif isinstance(target, ast.Subscript):
            self.assign_subscript(target, value, env)
        else:
            raise self.error("only assignments to plain variables are supported", target)

    # -- expressions ------------------------------------------------------
    def lower_expr(self, e: ast.expr, env: dict):
        with self.at(e):
            return self._lower_expr(e, env)

    def _lower_expr(self, e: ast.expr, env: dict):
        g = self.graph
        if isinstance(e, ast.Constant):
            if isinstance(e.value, (bool, int)):
                return g.const(int(e.value))
            if isinstance(e.value, float):
                return FloatConst(e.value)
            raise self.error(f"constant {e.value!r} is not an integer", e)
        if isinstance(e, ast.Name):
            return self.lookup(e.id, env, e)
        if isinstance(e, (ast.Tuple, ast.List)):
            return Seq([self.lower_expr(x, env) for x in e.elts], "tuple" if isinstance(e, ast.Tuple) else "list")
        if isinstance(e, (ast.ListComp, ast.GeneratorExp)):
            return Seq(self.comprehension_items(e, env), "list" if isinstance(e, ast.ListComp) else "iter")
        if isinstance(e, ast.BinOp):
            return self.binop(e.op, self.lower_expr(e.left, env), self.lower_expr(e.right, env), e)
        if isinstance(e, ast.UnaryOp):
            operand = self.lower_expr(e.operand, env)
            if isinstance(operand, FloatNode):
                return self.fl_unary(e.op, operand, e)
            if is_np(operand):
                return self.np_unary(e.op, operand, e)
            if is_fixed_like(operand):
                return self.fx_unary(e.op, operand, e)
            v = self.as_node(operand, e)
            if isinstance(e.op, ast.USub):
                return g.op("neg", v)
            if isinstance(e.op, ast.UAdd):
                return v
            if isinstance(e.op, ast.Invert):
                return g.op("inv", v)
            if isinstance(e.op, ast.Not):
                return g.op("eq", self.truthy(v, e), g.const(0))
        if isinstance(e, ast.Compare):
            result = None
            left = self.lower_expr(e.left, env)
            for op, comparator in zip(e.ops, e.comparators):
                if type(op) not in _CMPOPS:
                    raise self.error(f"comparison {type(op).__name__} is not supported", e)
                right = self.lower_expr(comparator, env)
                if isinstance(left, FloatNode) or isinstance(right, FloatNode):
                    c = self.fl_compare(_CMPOPS[type(op)], left, right, comparator)
                elif is_np(left) or is_np(right):
                    c = self.np_compare(_CMPOPS[type(op)], left, right, comparator)
                elif is_fixed_like(left) or is_fixed_like(right):
                    c = self.fx_compare(_CMPOPS[type(op)], left, right, comparator)
                else:
                    left, right = self.as_node(left, e), self.as_node(right, comparator)
                    c = g.op(_CMPOPS[type(op)], left, right)
                if result is None:
                    result = c
                elif is_np(result) or is_np(c):  # `a < b < c` is `(a < b) and (b < c)`
                    result = self.select(self.truthy(result, e), c, result, e)
                else:
                    result = g.op("and", result, c)
                left = right
            return result
        if isinstance(e, ast.BoolOp):
            # Exact Python semantics: `a and b` -> b if a else a ; `a or b` -> a if a else b
            # Each operand only runs when the previous ones let it: lower it under that
            # condition (so `b != 0 and a // b > 2` is accepted).
            values = []
            with contextlib.ExitStack() as stack:
                for v in e.values:
                    value = self.lower_expr(v, env)
                    if not (is_fixed_like(value) or isinstance(value, (NpScalar, FloatNode))):
                        value = self.as_node(value, v)
                    values.append(value)
                    stack.enter_context(self.guarded(self.truthy(value, e), isinstance(e.op, ast.And)))
            if not any(is_fixed_like(v) or is_np(v) or isinstance(v, FloatNode) for v in values):
                values = [self.as_node(v, src) for v, src in zip(values, e.values)]
            result = values[-1]
            for v in reversed(values[:-1]):
                cond = self.truthy(v, e)
                result = self.select(cond, result, v, e) if isinstance(e.op, ast.And) else self.select(cond, v, result, e)
            return result
        if isinstance(e, ast.IfExp):
            cond = self.truthy(self.lower_expr(e.test, env), e.test)
            if cond.is_const:
                return self.lower_expr(e.body if cond.attrs["value"] else e.orelse, env)
            with self.guarded(cond, True):
                body = self.lower_expr(e.body, env)
            with self.guarded(cond, False):
                orelse = self.lower_expr(e.orelse, env)
            return self.select(cond, body, orelse, e)
        if isinstance(e, ast.Subscript):
            fmt = self.fx_type_of(e, env)
            if fmt is not None:  # SFixed[i, f] as a compile-time value
                return fmt
            base = self.lower_expr(e.value, env)
            if is_np(base):
                return self.np_getitem(base, e.slice, env, e)
            if not isinstance(base, Seq):
                raise self.error("only sequences can be indexed", e)
            if base.kind == "iter":
                raise self.error("a zip() object cannot be indexed; use list(zip(...))", e)
            if isinstance(e.slice, ast.Slice):
                return self.slice_seq(base, e.slice, env)
            return self.read_index(base, self.np_index_node(self.lower_expr(e.slice, env), e.slice), e)
        if isinstance(e, ast.Call):
            return self.lower_call(e, env)
        if isinstance(e, ast.Attribute):  # x.raw, T.max, ...
            base = self.fx_type_of(e.value, env) or self.lower_expr(e.value, env)
            if is_np(base):
                return self.np_attribute(base, e.attr, e)
            return self.fx_attribute(base, e.attr, e)
        raise self.error(f"{type(e).__name__} expressions are not supported", e)

    def lookup(self, name: str, env: dict, where):
        if name in env:
            value = env[name]
            if isinstance(value, Undefined):
                raise self.error(f"variable {name!r} is not assigned on every path before this use", where)
            return value
        if hasattr(self.module, name):
            value = self.from_python(getattr(self.module, name), name, where)
            t = getattr(self.module, "RUNTIME_TABLES", {}).get(name)
            if t is not None:       # a list loaded at run time: its reads are RAM reads of any word of the type
                if not isinstance(value, Seq) or any(not isinstance(x, ir.Node) for x in value.items):
                    raise self.error(f"{name!r} is in RUNTIME_TABLES but is not a flat list of integers", where)
                table = Table(name, t, [x.attrs["value"] for x in value.items])
                for p in value.prov - {GLOBAL_PROV}:    # (the provenance survives loops and calls, the Seq object does not)
                    self.tables[p] = table
            return value
        raise self.error(f"name {name!r} is not defined", where)

    def from_python(self, obj, name, where):
        converted = self.fl_from_python(obj)
        if converted is not NotImplemented:
            return converted
        converted = self.np_from_python(obj, name, where)
        if converted is not NotImplemented:
            return converted
        if isinstance(obj, (bool, int)):
            return self.graph.const(int(obj))
        if isinstance(obj, float):
            return FloatConst(obj)
        if isinstance(obj, fx.FixedPoint):
            return FixedNode(self.graph.const(obj.raw), obj.frac)
        if isinstance(obj, fx.FixedType):
            return obj
        if isinstance(obj, (list, tuple)):
            return Seq([self.from_python(x, name, where) for x in obj], "list" if isinstance(obj, list) else "tuple",
                       frozenset([GLOBAL_PROV, next(_PROV)]))
        raise self.error(f"global {name!r} of type {type(obj).__name__} cannot be used in hardware", where)

    def binop(self, op: ast.operator, left, right, where):
        g = self.graph
        if isinstance(left, FloatNode) or isinstance(right, FloatNode):
            return self.fl_binop(op, left, right, where)
        if is_np(left) or is_np(right):
            return self.np_binop(op, left, right, where)
        if isinstance(op, ast.Add) and isinstance(left, Seq) and isinstance(right, Seq):
            if left.kind != right.kind or left.kind not in ("list", "tuple"):
                raise self.error(f"cannot concatenate {left.kind} and {right.kind}", where)
            return Seq(left.items + right.items, left.kind)
        if isinstance(op, ast.Mult) and (isinstance(left, Seq) or isinstance(right, Seq)):
            seq, count = (left, right) if isinstance(left, Seq) else (right, left)
            count = self.as_node(count, where)
            if seq.kind not in ("list", "tuple") or not count.is_const:
                raise self.error("a list can only be repeated a compile-time constant number of times", where)
            return Seq(seq.items * max(count.attrs["value"], 0), seq.kind)  # items are shared, as in Python
        if is_fixed_like(left) or is_fixed_like(right):
            return self.fx_binop(op, left, right, where)
        a = self.as_node(left, where)
        b = self.as_node(right, where)
        if type(op) in _BINOPS:
            return g.op(_BINOPS[type(op)], a, b)
        if isinstance(op, ast.Pow):
            return self.power(a, b, where)
        if isinstance(op, (ast.LShift, ast.RShift)):
            if not b.is_const:
                return self.var_shift(op, a, b, where)
            k = b.attrs["value"]
            if k < 0:
                raise self.error("negative shift count", where)
            return g.op("shl" if isinstance(op, ast.LShift) else "shr", a, k=k)
        if isinstance(op, (ast.FloorDiv, ast.Mod)):
            if not b.is_const or b.attrs["value"] <= 0 or b.attrs["value"] & (b.attrs["value"] - 1):
                return self.divide(op, a, b, where)
            k = b.attrs["value"].bit_length() - 1
            if isinstance(op, ast.FloorDiv):
                return g.op("shr", a, k=k)
            return g.op("and", a, g.const(b.attrs["value"] - 1))
        raise self.error(f"operator {type(op).__name__} is not supported", where)

    def is_user_call(self, e: ast.expr, env: dict) -> bool:
        return (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in self.functions
                and e.func.id not in env)

    def lower_call(self, e: ast.Call, env: dict):
        g = self.graph
        stmt_level = e is self._stmt_call  # read first: lowering the arguments lowers other statements
        discarded = stmt_level and self._stmt_expr
        converted = self.fl_lower_call(e, env)  # Float32(x), np.float32(x)
        if converted is not NotImplemented:
            return converted
        converted = self.fx_lower_call(e, env)  # SFixed[i, f](x), saturate(x, T), T.from_raw(n), ...
        if converted is not NotImplemented:
            return converted
        cast_type = self.cast_type(e.func, env)
        if cast_type is not None:  # UInt[N](x) / SInt[N](x): explicit wrap
            if len(e.args) != 1 or e.keywords:
                raise self.error(f"{cast_type}(...) takes exactly one value", e)
            value = self.lower_expr(e.args[0], env)
            if isinstance(value, FloatNode):  # truncate towards zero and saturate
                return self.fl_to_int(value, cast_type, e)
            if is_fixed_like(value):  # like int(x): truncate towards zero, then wrap
                value = self.fx_to_int(value, e)
            if isinstance(value, NpScalar):  # UInt[N](x) wraps int(x)
                value = value.node
            return g.op("cast", self.as_node(value, e), type=cast_type)
        converted = self.np_lower_call(e, env)  # np.dot(...), np.int8(x), a.sum(), ...
        if converted is not NotImplemented:
            return converted
        if not isinstance(e.func, ast.Name):
            raise self.error("only calls to plain function names are supported", e)
        if e.keywords:
            raise self.error("keyword arguments are not supported", e)
        name = e.func.id
        if name in env:
            raise self.error(f"{name!r} is a variable, not a function", e)

        if name == "range":
            bounds = [self.np_index_node(self.lower_expr(a, env), a) for a in e.args]
            if not all(b.is_const for b in bounds):
                raise self.error("range() bounds must be compile-time constants", e)
            r = range(*[b.attrs["value"] for b in bounds])
            if len(r) > MAX_UNROLL:
                raise self.error(f"range of {len(r)} elements is too large to unroll", e)
            return Seq([g.const(i) for i in r], "range")
        if name == "len":
            seq = self.lower_expr(e.args[0], env)
            if isinstance(seq, NpArray):
                return g.const(seq.shape[0])
            if isinstance(seq, NpScalar):
                raise self.error("len() of a NumPy scalar: NumPy raises TypeError", e)
            if not isinstance(seq, Seq) or seq.kind == "iter":
                raise self.error("len() needs a compile-time sequence", e)
            return g.const(len(seq.items))

        args = [self.lower_expr(a, env) for a in e.args]
        if name in ("min", "max", "abs", "int", "bool", "sum"):
            result = self.fl_builtin(name, args, e)
            if result is not NotImplemented:
                return result
            result = self.np_builtin(name, args, e)
            if result is not NotImplemented:
                return result
        if name == "zip":
            if not all(isinstance(a, Seq) for a in args):
                raise self.error("zip() needs compile-time sequences", e)
            return Seq([Seq(list(items), "tuple") for items in zip(*[a.items for a in args])], "iter")
        if name in ("list", "tuple"):
            if len(args) > 1:
                raise self.error(f"{name}() takes at most one argument", e)
            return Seq(list(self.as_seq(args[0], e).items) if args else [], name)
        if name == "sum":
            if len(args) not in (1, 2):
                raise self.error("sum() takes a sequence and an optional start value", e)
            terms = [self.as_node(args[1], e) if len(args) == 2 else g.const(0)]
            terms += [self.as_node(x, e) for x in self.as_seq(args[0], e).items]
            return self.op_tree("add", terms)
        if name == "divmod":
            if len(args) != 2:
                raise self.error("divmod() takes two arguments", e)
            return Seq([self.binop(ast.FloorDiv(), args[0], args[1], e),
                        self.binop(ast.Mod(), args[0], args[1], e)], "tuple")
        if name in ("min", "max", "abs", "int", "bool"):
            result = self.fx_builtin(name, args, e)
            if result is not NotImplemented:
                return result
        if name in ("min", "max"):
            if len(args) == 1 and isinstance(args[0], Seq):
                args = args[0].items
            nodes = [self.as_node(a, e) for a in args]
            if not nodes:
                raise self.error(f"{name}() needs at least one value", e)
            result = nodes[0]
            for n in nodes[1:]:  # Python keeps the first of equal values
                better = g.op("gt" if name == "max" else "lt", n, result)
                result = g.op("mux", better, n, result)
            return result
        if name == "abs":
            v = self.as_node(args[0], e)
            return g.op("mux", g.op("lt", v, g.const(0)), g.op("neg", v), v)
        if name in ("int", "bool"):
            v = self.as_node(args[0], e)
            return v if name == "int" else self.truthy(v, e)
        if name in self.functions:
            self._caller_envs.append(env)
            try:
                return self.inline(self.functions[name], args, e, env, stmt_level, discarded)
            finally:
                self._caller_envs.pop()
        raise self.error(f"call to {name!r} is not supported (only functions defined in this file can be called)", e)

    def cast_type(self, func: ast.expr, env: dict):
        if isinstance(func, ast.Name) and func.id not in env and isinstance(getattr(self.module, func.id, None), HWType):
            return getattr(self.module, func.id)
        if isinstance(func, ast.Subscript):
            return self.eval_annotation(func, env)
        return None

    def bind_arguments(self, fdef: ast.FunctionDef, args: list, where) -> dict:
        """The variables of a call of `fdef`: its parameters bound to the (already lowered) arguments."""
        a = fdef.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
            raise self.error(f"{fdef.name}() may only have plain positional parameters", fdef)
        if len(args) != len(a.args):
            raise self.error(f"{fdef.name}() takes {len(a.args)} arguments, {len(args)} given", where)
        return {p.arg: v for p, v in zip(a.args, args)}

    def inline(self, fdef: ast.FunctionDef, args: list, where, caller_env: dict | None = None, stmt_level=False,
               discarded=False):
        env = self.bind_arguments(fdef, args, where)
        if self._depth >= MAX_INLINE_DEPTH:
            raise self.error("call depth limit reached (recursion is not synthesizable)", where)
        self._depth += 1
        sent = [n for v in args for n in list_nodes(v)]
        self._wb.append(frozenset().union(*[n.prov for n in sent]))
        calls = self._calls
        self._calls = self.here(where)   # the helper's nodes also implement the call
        try:
            result = self.lower_function_body(fdef, env, procedure_ok=True)
        finally:
            self._depth -= 1
            self._wb.pop()
            self._calls = calls
        self.write_back(sent, env, caller_env, where, stmt_level)
        if result is NO_VALUE and not discarded:
            raise self.error(f"{fdef.name}() returns no value (it has no `return`): call it as a statement", where)
        return result

    def write_back(self, sent: list[Seq], callee_env: dict, caller_env: dict | None, where, stmt_level: bool):
        """Python passes lists by reference: a list a call modified in place must change in the caller.

        `sent` are the lists (and the lists inside them) the caller passed; `callee_env` is the callee's
        final environment. Every caller variable (or element of a caller list) that is the same Python
        list object is replaced by the modified list. This is exact only if nothing else in the calling
        expression was computed from the old list, so the call must be a whole statement (`f(xs)`,
        `y = f(xs)`, `return f(xs)`). The callee itself refused to modify a list it can reach twice.
        """
        old = {n.prov: n for n in sent}
        new: dict[frozenset, Seq] = {}
        for v in callee_env.values():
            for n in list_nodes(v):
                o = old.get(n.prov)
                if o is None or n is o or (len(n.items) == len(o.items) and all(x is y for x, y in zip(n.items, o.items))):
                    continue
                if new.setdefault(n.prov, n) is not n:
                    raise self.error("the helper reaches a list it modifies through two different names; "
                                     "modify it through one name", where)
        if not new or caller_env is None:
            return
        if not stmt_level:
            raise self.error("a helper that modifies a list argument in place must be called as a whole statement "
                             "(`f(xs)`, `y = f(xs)` or `return f(xs)`), not inside a larger expression: in Python "
                             "the rest of the expression would see the modified list", where)
        keys = frozenset().union(*new)

        def rebuild(v):
            if not isinstance(v, Seq):
                return v
            if v.kind == "list" and v.prov in new:
                return new[v.prov]
            if v.kind == "list" and v.prov & keys:
                raise self.error("a list this call modifies in place may be any of several lists in the caller "
                                 "(chosen by an if/else); Python would modify exactly one of them", where)
            items = [rebuild(x) for x in v.items]
            return v if all(x is y for x, y in zip(items, v.items)) else Seq(items, v.kind, v.prov)

        for name, v in list(caller_env.items()):
            caller_env[name] = rebuild(v)

    # -- path conditions ---------------------------------------------
    #
    # If-conversion evaluates both sides of every `if` in hardware, so `a // b if b != 0 else 0`
    # really builds a divider that also sees b == 0. Python never runs that division, so we must
    # not reject it, and range analysis must stay sound. The approach:
    #
    # * While lowering code that only runs under a condition (if/else bodies, the statements
    #   after an early return, the arms of `x if c else y`, the later operands of and/or), the
    #   condition is on `self.guards`.
    # * Operations that can fail in Python (division, variable shifts, run-time indexing) ask
    #   `refine(node)` for the operand's range *on this path*. If that range still allows a
    #   failure (0 divisor, negative shift, out-of-range index) we raise a CompileError.
    # * The proven operand range becomes part of the IR op (attrs blo/bhi or the sel table), so
    #   the result's range is exact for that path and CSE never shares the node with a path
    #   where the proof does not hold. Outside the proven range the hardware still produces
    #   *some* defined value (the divider never yields X, a case ROM has a default); such values
    #   only exist on paths whose result the enclosing mux discards, so they never reach an output.

    @contextlib.contextmanager
    def guarded(self, cond: ir.Node, taken: bool):
        self.guards.append((cond, taken))
        try:
            yield
        finally:
            self.guards.pop()

    def refine(self, node: ir.Node, depth: int = 0):
        """(lo, hi, excluded) of `node` on the current path; lo > hi means the path is impossible."""
        if node.is_const:
            v = node.attrs["value"]
            return v, v, set()
        lo, hi, excl = node.lo, node.hi, set()
        for cond, taken in self.guards:
            for op, k in ir.implied_facts(cond, taken, node):
                lo, hi = ir.apply_fact(lo, hi, excl, op, k)
        # facts about x also bound x + c, x - c, c - x, -x and x * c
        if depth < 8 and node.id in self.graph.const_products:  # x * c lowered to shifts and adds
            x, c = self.graph.const_products[node.id]
            mapped = _scaled(*self.refine(x, depth + 1), c)
            lo, hi, excl = max(lo, mapped[0]), min(hi, mapped[1]), excl | mapped[2]
        elif depth < 8 and node.op in ("add", "sub", "neg", "mul"):
            args = node.args
            mapped = None
            if node.op == "neg":
                xlo, xhi, xex = self.refine(args[0], depth + 1)
                mapped = (-xhi, -xlo, {-v for v in xex})
            elif args[1].is_const or args[0].is_const:
                i = 0 if args[1].is_const else 1
                c = args[1 - i].attrs["value"]
                xlo, xhi, xex = self.refine(args[i], depth + 1)
                if node.op == "add":
                    mapped = (xlo + c, xhi + c, {v + c for v in xex})
                elif node.op == "sub" and i == 0:
                    mapped = (xlo - c, xhi - c, {v - c for v in xex})
                elif node.op == "sub":
                    mapped = (c - xhi, c - xlo, {c - v for v in xex})
                else:
                    mapped = _scaled(xlo, xhi, xex, c)
            if mapped is not None:
                lo, hi = max(lo, mapped[0]), min(hi, mapped[1])
                excl |= mapped[2]
        while lo <= hi and lo in excl:
            lo += 1
        while lo <= hi and hi in excl:
            hi -= 1
        return lo, hi, excl

    def check_width(self, node, where):
        if isinstance(node, ir.Node) and node.width > self.max_width:
            raise self.error(
                f"this value needs {node.width} bits (range [{node.lo}, {node.hi}]), more than the limit of "
                f"{self.max_width}; bound the shift amount or exponent, e.g. with min(n, 15) or an if-guard", where)
        return node

    # -- arithmetic -------------------------------------------------
    def divide(self, op, a: ir.Node, b: ir.Node, where):
        g = self.graph
        name = "floordiv" if isinstance(op, ast.FloorDiv) else "mod"
        lo, hi, excl = self.refine(b)
        if lo > hi:  # this code is unreachable
            return g.const(0)
        if lo <= 0 <= hi and 0 not in excl:
            what = "is zero" if lo == hi else f"may be zero (its range is [{lo}, {hi}])"
            raise self.error(
                f"the divisor {what}; Python raises ZeroDivisionError. Guard it, e.g. "
                f"`a {'//' if name == 'floordiv' else '%'} b if b != 0 else 0`", where)
        if lo == hi:  # on this path the divisor is a known constant
            b = g.const(lo)
            if lo > 0 and not lo & (lo - 1):
                k = lo.bit_length() - 1
                return g.op("shr", a, k=k) if name == "floordiv" else g.op("and", a, g.const(lo - 1))
        return g.op(name, a, b, blo=lo, bhi=hi)

    def var_shift(self, op, a: ir.Node, b: ir.Node, where):
        g = self.graph
        lo, hi, _ = self.refine(b)
        if lo > hi:
            return g.const(0)
        if lo < 0:
            raise self.error(
                f"shift amount may be negative (its range is [{lo}, {hi}]); Python raises ValueError for a "
                "negative shift count. Guard it (e.g. `x << n if n >= 0 else 0`) or use an unsigned type", where)
        name = "shl" if isinstance(op, ast.LShift) else "shr"
        if lo == hi:
            return g.op(name, a, k=lo)
        return self.check_width(g.op(name + "v", a, b, blo=lo, bhi=hi), where)

    def power(self, a: ir.Node, b: ir.Node, where):
        g = self.graph
        if b.is_const:
            k = b.attrs["value"]
            if k < 0:
                raise self.error("a negative exponent gives a float in Python; only integer results are supported", where)
            if k == 0:
                return g.const(1)
            return self.check_width(g.op("pow", a, k=k), where)
        if a.is_const and a.attrs["value"] > 0 and not a.attrs["value"] & (a.attrs["value"] - 1):
            lo, _, _ = self.refine(b)
            if lo < 0:
                raise self.error("the exponent may be negative, which gives a float in Python; guard it or use "
                                 "an unsigned type", where)
            m = a.attrs["value"].bit_length() - 1  # (2**m) ** n == 1 << (m * n)
            return self.var_shift(ast.LShift(), g.const(1), g.op("mul", b, g.const(m)), where)
        raise self.error("** needs a constant exponent (or a constant power-of-two base)", where)

    # -- sequences --------------------------------------------------
    def as_seq(self, value, where) -> Seq:
        if not isinstance(value, Seq):
            raise self.error("expected a sequence", where)
        return value

    def check_mutable(self, seq: Seq, env: dict, where):
        """A list may be modified only if the change is invisible to every other reference."""
        if seq.kind != "list":
            kind = "this value may be a tuple" if seq.kind == "mixed" else f"a {seq.kind} object"
            raise self.error(f"{kind} cannot be modified (only lists support item assignment)", where)
        self.check_unaliased(seq.prov, env, where, "list", "`xs = list(TABLE)`", "list(...)", by_reference=True)
        self.modified.update(seq.prov)

    def check_unaliased(self, prov: frozenset, env: dict, where, what: str, copy_example: str, copy: str,
                        by_reference=False):
        """Modifying the object `prov` (a list or a NumPy array) must be invisible to every other reference.

        With `by_reference` (lists) the variables of the calling functions may refer to the list too, even
        several times: `write_back` hands them the change when the call returns. Not while a loop iterates
        (its snapshot of the items would go stale): then each caller may hold the list at most once."""
        if GLOBAL_PROV in prov:
            raise self.error(f"module-level constants cannot be modified; make a local copy first, e.g. {copy_example}",
                             where)
        if any(prov & p for p in self._iterating):
            raise self.error(f"modifying a {what} while a for loop iterates over it is not supported", where)
        def holders(frames):
            counts = dict.fromkeys(prov, 0)
            stack = [v for frame in frames for v in frame.values()]
            while stack:
                v = stack.pop()
                if isinstance(v, (Seq, NpArray)):
                    for p in v.prov & prov:
                        counts[p] += 1
                if isinstance(v, Seq):
                    stack.extend(x for x in v.items if isinstance(x, (Seq, NpArray)))
            return counts.values()

        if not by_reference:
            groups = [[env, *self._caller_envs]]
        else:
            groups = [[env]] + ([[f] for f in self._caller_envs] if self._iterating else [])
        if any(c > 1 for group in groups for c in holders(group)):
            raise self.error(
                f"this {what} is also reachable through another name (another variable, an enclosing list, a loop "
                "variable, the caller, or for NumPy a view made by slicing/reshape/.T); Python would change it "
                f"everywhere. Make a copy with {copy} first", where)

    def slice_seq(self, base: Seq, s: ast.Slice, env: dict) -> Seq:
        kind = base.kind if base.kind in ("tuple", "range", "mixed") else "list"
        return Seq(base.items[self.const_slice(s, env)], kind)  # a slice is a new (shallow) copy

    def const_slice(self, s: ast.Slice, env: dict) -> slice:
        bounds = []
        for part in (s.lower, s.upper, s.step):
            if part is None:
                bounds.append(None)
                continue
            node = self.np_index_node(self.lower_expr(part, env), part)
            if not node.is_const:
                raise self.error("slice bounds must be compile-time constants", part)
            bounds.append(node.attrs["value"])
        if bounds[2] == 0:
            raise self.error("slice step cannot be zero", s)
        return slice(*bounds)

    def _index_range(self, n: int, index: ir.Node, where, store=False):
        """Reachable values of an index into `n` elements, after proving that none raises IndexError
        (None if unreachable)."""
        lo, hi, excl = self.refine(index)
        if lo > hi:
            return None
        if lo < -n or hi >= n:
            what = f"index {lo}" if lo == hi else f"the index range [{lo}, {hi}]"
            raise self.error(
                f"{what} may be out of range for a sequence of {n} element(s) (valid: {-n}..{n - 1}); Python would "
                f"raise IndexError. Clamp or guard the index, e.g. `xs[i] if i < {n} else 0`" if not store else
                f"{what} may be out of range for a list of {n} element(s) (valid: {-n}..{n - 1}); Python would "
                f"raise IndexError. Guard the assignment, e.g. `if i < {n}: xs[i] = v`", where)
        return [v for v in range(lo, hi + 1) if v not in excl]

    def table_of(self, seq: Seq, where):
        """The run-time table (``RUNTIME_TABLES`` of the module) that `seq` is, or None."""
        found = {self.tables[p] for p in seq.prov if p in self.tables}
        if not found:
            return None
        if len(found) > 1 or any(p not in self.tables and p != GLOBAL_PROV for p in seq.prov):
            raise self.error("a list that may be a run-time table or another list cannot be read: a run-time table must be "
                             "used as itself", where)
        return found.pop()

    def read_index(self, seq: Seq, index: ir.Node, where):
        values = self._index_range(len(seq.items), index, where)
        if values is None:  # unreachable path
            return seq.items[0]
        table = self.table_of(seq, where)
        if table is not None:           # a run-time table: the word is not the one the program holds now
            return self.graph.table_read(index, table)
        if len(values) == 1:
            return seq.items[values[0]]
        lo = values[0]
        return self._select_index(index, lo, [seq.items[v] for v in range(lo, values[-1] + 1)], where)

    def _select_index(self, index: ir.Node, lo: int, cands: list, where):
        first = cands[0]
        if all(c is first for c in cands):
            return first
        if isinstance(first, Seq):  # nested sequence: select every position (by composition)
            if not all(isinstance(c, Seq) and len(c.items) == len(first.items) for c in cands):
                raise self.error("the elements of this sequence have different shapes, so it cannot be indexed "
                                 "by a run-time value", where)
            kinds = {c.kind for c in cands}
            return Seq([self._select_index(index, lo, [c.items[k] for c in cands], where)
                        for k in range(len(first.items))],
                       kinds.pop() if len(kinds) == 1 else "mixed", frozenset().union(*(c.prov for c in cands)))
        if any(isinstance(c, FloatNode) for c in cands):
            return self.fl_select_index(index, lo, cands, where)
        if any(is_np(c) for c in cands):
            return self.np_select_index(index, lo, cands, where)
        nodes = [self.as_node(c, where) for c in cands]
        return self.graph.op("sel", index, *nodes, lo=lo)

    def write_index(self, seq: Seq, index: ir.Node, value, where, inplace=False) -> Seq:
        """`seq` after `seq[index] = value` (a new Seq for the same Python list)."""
        g = self.graph
        n = len(seq.items)
        items = list(seq.items)

        def put(pos, new):
            old = items[pos]
            if inplace and isinstance(new, Seq) and isinstance(old, Seq):
                new = Seq(new.items, new.kind, old.prov)  # the element is the same list, modified
            items[pos] = new

        values = self._index_range(n, index, where, store=True)
        if values is None:
            return seq
        if len(values) == 1:
            put(values[0] % n, value)
        else:
            for pos in range(n):
                hits = [v for v in values if v % n == pos]
                if not hits:
                    continue
                if len(hits) == len(values):
                    put(pos, value)
                    continue
                cond = None
                for v in hits:
                    c = g.op("eq", index, g.const(v))
                    cond = c if cond is None else g.op("or", cond, c)
                old = items[pos]
                if isinstance(old, Seq) != isinstance(value, Seq) or (
                        isinstance(old, Seq) and len(old.items) != len(value.items)):
                    raise self.error("the assigned value and the list element have different shapes, so the "
                                     "index must be a compile-time constant", where)
                put(pos, self.select(cond, value, old, where))
        return Seq(items, seq.kind, seq.prov)

    def assign_subscript(self, target: ast.Subscript, value, env: dict, inplace=False):
        seq = self.lower_expr(target.value, env)
        if isinstance(seq, NpArray):
            self.np_assign_subscript(target, value, env)
            return
        if isinstance(target.slice, ast.Slice):
            raise self.error("slice assignment is not supported", target)
        if not isinstance(seq, Seq):
            raise self.error("only list elements can be assigned by index", target)
        self.check_mutable(seq, env, target)
        index = self.np_index_node(self.lower_expr(target.slice, env), target.slice)
        new = self.write_index(seq, index, value, target, inplace)
        if isinstance(target.value, ast.Name):
            if target.value.id not in env:
                raise self.error(f"{target.value.id!r} is not a local list", target)
            env[target.value.id] = new
        elif isinstance(target.value, ast.Subscript):
            # xs[i][j] = v modifies the row xs[i]: write the modified row back into xs
            self.assign_subscript(target.value, new, env, inplace=True)
        else:
            raise self.error("cannot assign into this expression", target)

    def aug_assign_subscript(self, stmt: ast.AugAssign, env: dict):
        current = self.lower_expr(stmt.target, env)
        if isinstance(current, Seq):
            raise self.error("augmented assignment to a list element that is itself a sequence is not supported", stmt)
        if isinstance(current, NpArray):  # a[1:3] += v: in place on the view, then stored back
            value = self.np_inplace(stmt.op, current, self.lower_expr(stmt.value, env), stmt)
            self.assign_subscript(stmt.target, value, env)
            return
        value = self.binop(stmt.op, current, self.lower_expr(stmt.value, env), stmt)
        self.assign_subscript(stmt.target, value, env)

    # -- helpers ----------------------------------------------------------
    def op_tree(self, op: str, terms: list) -> ir.Node:
        """Balanced tree of an associative operation (integer `add` / `mul`)."""
        while len(terms) > 1:
            terms = [self.graph.op(op, terms[i], terms[i + 1]) if i + 1 < len(terms) else terms[i]
                     for i in range(0, len(terms), 2)]
        return terms[0]

    def as_node(self, value, where) -> ir.Node:
        if isinstance(value, ir.Node):
            return value
        if isinstance(value, Seq):
            raise self.error("expected a single number but got a sequence", where)
        if isinstance(value, NpScalar):
            raise self.error("this operation is not supported for NumPy values; convert explicitly with int(x) "
                             "if Python int semantics are meant", where)
        if isinstance(value, NpArray):
            raise self.error("expected a single number but got a NumPy array", where)
        if isinstance(value, FloatNode):
            raise self.error("a float value cannot be used as an integer here; convert it explicitly with "
                             "SInt[N](x) / UInt[N](x) (truncates towards zero, saturates)", where)
        if isinstance(value, FixedNode):
            raise self.error("a fixed-point value cannot be used here; convert it explicitly "
                             "(int(x) truncates, x.raw is the raw integer)", where)
        if isinstance(value, FloatConst):
            raise self.error("floats are only supported as constants combined with fixed-point values "
                             "or quantized with SFixed[i, f](...) / UFixed[i, f](...)", where)
        raise self.error("expected a number", where)

    def truthy(self, value, where) -> ir.Node:
        if isinstance(value, FloatNode):
            return self.fl_truthy(value)
        if is_np(value):
            return self.np_truthy(value, where)
        if is_fixed_like(value):
            return self.fx_truthy(value)
        node = self.as_node(value, where)
        return node if node.is_bool else self.graph.op("ne", node, self.graph.const(0))

    def _annotation_object(self, ann: ast.expr):
        try:
            return eval(compile(ast.Expression(ann), str(self.path), "eval"), vars(self.module))  # noqa: S307
        except Exception:  # noqa: BLE001 - eval_annotation reports it
            return None

    def eval_annotation(self, ann: ast.expr, env: dict | None = None):
        """The hardware type an annotation (or a cast ``UInt[N](x)``) names. In a cast, a width may be a constant
        variable of the function (a helper's parameter that every call passes as a constant: ``SInt[bits](acc + x)``)."""
        scope = dict(vars(self.module))
        for name, v in (env or {}).items():
            if isinstance(v, ir.Node) and v.is_const:
                scope[name] = v.attrs["value"]
        try:
            obj = eval(compile(ast.Expression(ann), str(self.path), "eval"), scope)  # noqa: S307
        except Exception as exc:  # noqa: BLE001
            raise self.error(f"cannot evaluate annotation: {exc}", ann) from exc
        t = from_annotation(obj)
        if t is None:
            raise self.error(f"annotation {obj!r} is not a hardware type", ann)
        return t


def compile_file(path: str | Path, top: str | None = None, options: dict | None = None,
                 example_args=None, margin: int = 0, observe: bool = False,
                 examples_files=(), option_defaults: dict | None = None,
                 run_program: bool = True) -> tuple[ir.Graph, Compiler]:
    """Compile `top` from the file at `path`. ``example_args``/``margin``: UNPROVEN prototyping mode,
    port widths of ``int`` parameters inferred from example calls (see siliconize.api).  ``observe``: with
    no ``example_args``, run the program (and `examples_files`) as ``__main__`` and infer the widths of
    unannotated parameters from the calls seen, else a warned default (``api.infer_from_program``);
    ``run_program=False`` does not run anything: the warned default."""
    compiler = Compiler(path)
    compiler.option_defaults = dict(option_defaults or {})   # e.g. the board's clock and device (lowest priority)
    if top is None:
        candidates = compiler.top_candidates() or compiler.public_functions()
        if len(candidates) != 1:
            raise CompileError(
                f"{path} defines {len(candidates)} fully annotated functions ({', '.join(candidates) or 'none'}); choose one with --top"
            )
        top = candidates[0]
    from .api import apply_examples, infer_from_program, mark_unproven

    try:
        if example_args is not None:
            notes = apply_examples(compiler, top, example_args, margin)
        elif observe:
            notes = infer_from_program(compiler, top, margin, examples_files, observe=run_program)
        else:
            return compiler.compile(top, options), compiler
    except ValueError as exc:
        raise CompileError(f"inferring parameter widths: {exc}") from None
    graph = compiler.compile(top, options)
    graph.warnings[:0] = compiler.default_warnings
    if notes:
        mark_unproven(graph, notes)
    return graph, compiler
