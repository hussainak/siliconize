# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Streams: Python generators over ``Stream[T]`` become valid/ready stream processors.

A stream function is an ordinary Python generator::

    def fir(samples: Stream[SInt[16]]) -> Stream[SInt[32]]:
        taps = [0, 0, 0, 0]
        for x in samples:              # one element per handshake
            taps = [x] + taps[:-1]
            yield sum(c * t for c, t in zip(COEFFS, taps))

In Python it runs on any iterable (``list(fir([1, 2, 3]))``) and is the golden model.  In hardware:

* **Shape.** Exactly one parameter, annotated ``Stream[T]``, and the return annotation
  ``Stream[U]``; T and U are ``UInt``/``SInt``/``SFixed``/``UFixed`` or a ``tuple[...]`` of them.
  The body is: initialisation (constants), one ``for x in <param>:`` loop at the top level, and
  optional code after the loop.
* **One element per handshake.** Each iteration of the loop consumes one input element
  (``in_valid``/``in_ready``). The loop body is straight-line code (``if``/``else``, unrolled
  constant loops, helper calls, ``continue``) and is evaluated in one clock cycle: the variables
  it carries from one element to the next become registers whose widths are proven by the same
  fixed-point range analysis as hardware loops (sequential.py).  A value that can grow without
  bound (a running sum) needs an explicit width, ``acc = SInt[32](acc + x)``, which wraps the
  same way in Python.
* **Yields.** Every ``yield v`` produces one output element (``out_valid``/``out_ready``). An
  iteration may yield zero, one or several values, conditionally (filters) or in unrolled loops
  (bounded expansion, e.g. a run-length decoder with a maximum run): the compiler lists the
  yield sites of one iteration in program order, each with its path condition, and a serializer
  sends the ones whose condition holds, one per cycle, in that order.  ``yield`` before the
  loop is not supported.
* **End of stream.** The input carries an end marker: a transfer with ``in_end = 1`` (its data
  fields are ignored) ends the stream, exactly like the end of the Python iterable.  The code
  after the loop then runs (it may yield: flushing a run-length encoder's last run), the output
  sends its own end marker (``out_end = 1``), and the registers return to their initial values,
  ready for the next stream. A stream may be empty (just the end marker).  Streams that never
  end are fine too: the code after the loop simply never runs.
* **Throughput.** One element per clock cycle (II = 1) while each element yields at most one
  value and the output is ready; an element with k yields takes k cycles. The yield values are
  computed by a separate combinational datapath (``<name>_yield``) which ``--clock`` pipelines
  like any combinational design (siliconize.pipeline), with back-pressure; only the register
  update (``<name>_next``) must fit one clock cycle (a timing warning says when it may not).

Top-level ports (the contract of verilog.py plus the end flags)::

    clk, rst, in_valid, in_ready, in_end, <element fields>, out_valid, out_ready, out_end, <results>

Element fields are named after the parameter (``samples``, or ``samples_0``, ``samples_1`` for a
tuple element), results ``result`` / ``result_0`` ... as for functions.
"""

from __future__ import annotations

import ast
import random

from . import ir, srcmap
from .ir import Graph, Node, evaluate
from .float_lower import FloatNode
from .sequential import CarryMore, SeqGraph, _assigned_names, _Leaf, _Lowering, _reg_name
from .types import HWType, UInt, field_slices, pack_fields, type_for_range


# ---------------------------------------------------------------------------------------------
# The annotation
# ---------------------------------------------------------------------------------------------
class StreamType:
    """``Stream[T]``: a sequence of T elements, one per handshake."""

    def __init__(self, elem):
        self.elem = elem

    def __repr__(self):
        return f"Stream[{getattr(self.elem, '__name__', None) or self.elem!r}]"

    def __eq__(self, other):
        return isinstance(other, StreamType) and other.elem == self.elem

    def __hash__(self):
        return hash(("Stream", repr(self.elem)))


class Stream:
    """``Stream[T]`` annotates a stream parameter / result.  In Python a stream is any iterable."""

    def __class_getitem__(cls, elem):
        return StreamType(elem)


def is_stream_function(fdef: ast.FunctionDef, annotations: dict) -> bool:
    if isinstance(annotations.get("return"), StreamType):
        return True
    if any(isinstance(annotations.get(a.arg), StreamType) for a in fdef.args.args):
        return True
    return any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(fdef)
               if not isinstance(n, (ast.FunctionDef, ast.Lambda)))


# ---------------------------------------------------------------------------------------------
# The compiled design
# ---------------------------------------------------------------------------------------------
class Slot:
    """One yield site of an iteration (or of the code after the loop), or the end marker."""

    def __init__(self, kind: str, pred: Node, values: list[Node], line: int | None):
        self.kind = kind          # "body", "flush" or "end"
        self.pred = pred          # 1: this site yields (for this element / at the end)
        self.values = values      # one node per output field (raw values; [] for "end")
        self.line = line


class StateReg:
    def __init__(self, name: str, node: Node, init: int, frac: int | None):
        self.name = name          # Verilog register name
        self.node = node          # the step graph's input node for the register's value
        self.init = init          # raw initial value (and after every end of stream)
        self.frac = frac          # fractional bits if it holds a fixed-point value
        self.next: Node | None = None

    @property
    def lo(self):
        return self.node.lo

    @property
    def hi(self):
        return self.node.hi

    @property
    def type(self) -> HWType:
        return self.node.attrs["type"]


class StreamGraph(Graph):
    """A compiled stream function.

    ``inputs`` / ``outputs`` describe the element ports (for port names, frame layouts and
    testbenches); the logic is in ``step`` (one iteration, combinational), split into
    ``next_graph`` (register update) and ``yield_graph`` (the yield datapath)."""

    is_stream = True

    def __init__(self, name):
        super().__init__(name)
        self.step: Graph | None = None
        self.eos: Node | None = None
        self.state: list[StateReg] = []
        self.slots: list[Slot] = []
        self.elem_is_tuple = False
        self.next_graph: Graph | None = None
        self.yield_graph: Graph | None = None
        self.clock: float | None = None
        self.update_plan = None       # the pipelined recurrence of a multi-cycle design (pipeline.Plan), set by emit_stream
        self.front_plan = None        # its II = 1 front pipeline (the work independent of the registers), if any
        self._merged = None
        self._split = None
        self.family = "spartan6"
        self.loop_line = 0
        self._cones = None

    # -- structure ---------------------------------------------------------------------------
    def live_nodes(self) -> list[Node]:
        live: set[int] = set()
        stack = [s.next for s in self.state] + [s.pred for s in self.slots] + \
            [v for s in self.slots for v in s.values]
        while stack:
            n = stack.pop()
            if n.id in live:
                continue
            live.add(n.id)
            stack.extend(n.args)
        return [n for n in self.step.nodes if n.id in live]

    @property
    def n_body_slots(self) -> int:
        return sum(1 for s in self.slots if s.kind == "body")

    def with_step(self, step: Graph, env: dict):
        """This design over the rebuilt step graph `step` (`env` maps the old node ids to its nodes): the soft-float
        lowering (siliconize.floats.lower_graph) replaces the float operations of the step."""
        import copy

        def m(n):
            return env[n.id]

        new = copy.copy(self)
        new.step, new.eos, new.inputs = step, m(self.eos), [m(n) for n in self.inputs]
        new.state = []
        for r in self.state:
            r2 = copy.copy(r)
            r2.node, r2.next = m(r.node), m(r.next)
            new.state.append(r2)
        new.slots = [Slot(s.kind, m(s.pred), [m(v) for v in s.values], s.line) for s in self.slots]
        new._cones = None
        _build_views(new)
        return new

    def interpret(self, *args):
        raise TypeError(f"{self.name} is a stream design: use run_stream(elements)")

    # -- reference model ------------------------------------------------------------------------
    def _cone_lists(self):
        if self._cones is None:
            def cone(roots):
                seen: set[int] = set()
                stack = list(roots)
                while stack:
                    n = stack.pop()
                    if n.id in seen:
                        continue
                    seen.add(n.id)
                    stack.extend(n.args)
                return [n for n in self.step.nodes if n.id in seen and n.op != "input"]

            ys = [s.pred for s in self.slots] + [v for s in self.slots for v in s.values]
            self._cones = (cone([s.next for s in self.state]), cone(ys))
        return self._cones

    def run_stream(self, elements) -> list[tuple[int, ...]]:
        """Bit-exact model of the hardware for one whole stream: the raw output elements (without
        the end marker). Every register value is checked against its proven range."""
        next_cone, yield_cone = self._cone_lists()
        fields = [n for n in self.inputs]
        types = [n.attrs["type"] for n in fields]
        out_types = [t for _, _, t in self.outputs]
        state = [r.init for r in self.state]
        outs: list[tuple[int, ...]] = []

        def emit(vals, eos):
            for s in self.slots:
                if s.kind == "end":
                    continue
                if (s.kind == "body") == (not eos) and vals[s.pred.id]:
                    outs.append(tuple(t.wrap(vals[v.id]) for v, t in zip(s.values, out_types)))

        def evaluate_all(nodes, vals):
            for n in nodes:
                vals[n.id] = vals[n.args[0].id] if n.op == "assume" else \
                    evaluate(n.op, [vals[a.id] for a in n.args], n.attrs)

        for e in elements:
            e = tuple(e)
            if len(e) != len(fields):
                raise TypeError(f"{self.name}: an element has {len(fields)} field(s), got {len(e)}")
            vals = {self.eos.id: 0}
            for n, t, v in zip(fields, types, e):
                if not t.fits(v):
                    raise ValueError(f"{v} does not fit stream element field {n.name}: {t}")
                vals[n.id] = v
            for r, v in zip(self.state, state):
                vals[r.node.id] = v
            evaluate_all(yield_cone, vals)
            emit(vals, False)
            evaluate_all(next_cone, vals)
            state = []
            for r in self.state:
                v = vals[r.next.id]
                if not r.lo <= v <= r.hi:  # self-check of the range analysis
                    raise AssertionError(f"internal error: register {r.name} = {v} outside its proven "
                                         f"range [{r.lo}, {r.hi}]")
                state.append(v)
        vals = {self.eos.id: 1}
        for n in fields:
            vals[n.id] = 0 if n.attrs["type"].fits(0) else n.attrs["type"].min
        for r, v in zip(self.state, state):
            vals[r.node.id] = v
        evaluate_all(yield_cone, vals)
        emit(vals, True)
        return outs

    def dump(self) -> str:
        lines = [f"stream {self.name}: {len(self.state)} register(s), {len(self.slots)} output slot(s)"]
        lines += [f"  {n!r}" for n in self.live_nodes()]
        for r in self.state:
            lines.append(f"  reg {r.name}: {r.type} in [{r.lo}, {r.hi}]  init {r.init}  next n{r.next.id}")
        for k, s in enumerate(self.slots):
            vals = ", ".join(f"n{v.id}" for v in s.values)
            where = f" (line {s.line})" if s.line else ""
            lines.append(f"  slot {k} {s.kind}{where}: if n{s.pred.id} -> ({vals})")
        return "\n".join(lines)

    def describe(self) -> list[str]:
        regs = ", ".join(f"{r.name}: {r.type}" for r in self.state) or "none"
        body = self.n_body_slots
        flush = sum(1 for s in self.slots if s.kind == "flush")
        lines = [f"stream loop at line {self.loop_line}: registers {regs}",
                 f"  up to {body} output(s) per element, {flush} at the end of a stream (+ the end marker)"]
        return lines


# ---------------------------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------------------------
def _path_range(cond: Node, v: Node, taken: bool):
    """Range of `v` on the path where `cond == taken` (None: impossible), from the facts the
    condition implies about v, or about x when v is x + k, x - k or k - x (k constant).
    Stronger than the datapath's ir._refine: understands `and`/`or` and excludes `!=` end points,
    which bounds counters such as `col = 0 if col == W - 1 else col + 1`."""
    target, shift, sign = v, 0, 1
    if v.op in ("add", "sub") and len(v.args) == 2:
        a, b = v.args
        if b.is_const and not a.is_const:
            target, shift = a, b.attrs["value"] * (1 if v.op == "add" else -1)
        elif a.is_const and not b.is_const:
            target, shift = b, a.attrs["value"]
            sign = 1 if v.op == "add" else -1
    lo, hi, excl = target.lo, target.hi, set()
    found = False
    for op, k in ir.implied_facts(cond, taken, target):
        lo, hi = ir.apply_fact(lo, hi, excl, op, k)
        found = True
    if not found:
        return v.lo, v.hi
    while lo <= hi and lo in excl:
        lo += 1
    while lo <= hi and hi in excl:
        hi -= 1
    if lo > hi:
        return None
    lo, hi = (shift + lo, shift + hi) if sign == 1 else (shift - hi, shift - lo)
    return max(lo, v.lo), min(hi, v.hi)


class StepGraph(SeqGraph):
    """The stream step's node container: a SeqGraph whose muxes also use _path_range."""

    def op(self, op, *args, **attrs):
        node = super().op(op, *args, **attrs)
        if op == "mux" and node.op == "mux":
            c, x, y = node.args
            ranges = []
            for v, taken in ((x, True), (y, False)):
                r = _path_range(c, v, taken)
                if r is not None and r[0] <= r[1]:
                    ranges.append(r)
            if ranges:
                lo = max(node.lo, min(r[0] for r in ranges))
                hi = min(node.hi, max(r[1] for r in ranges))
                if lo == hi:
                    return self.const(lo)
                if lo <= hi:
                    node.lo, node.hi = lo, hi
        return node


class _StreamLowering(_Lowering):
    """Lowering of the stream loop: the loop target is a fresh input every iteration."""

    unbounded_iterations = True
    threshold_widening = True
    min_rounds = 16
    scratch_graph_cls = StepGraph

    def __init__(self, compiler, fdef, graph, elem_maker, out_spec):
        super().__init__(compiler, fdef, graph)
        self.elem_maker = elem_maker
        self.out_spec = out_spec
        self.yields: list = []
        self.allow_yield = True
        self.frac: dict[int, int | None] = {}
        self.alive = graph.const(1)
        compiler.on_yield = self.on_yield

    # -- yields ----------------------------------------------------------------------
    def on_yield(self, stmt, env):
        c = self.c
        if not self.allow_yield:
            raise self.error("yield before the stream loop is not supported (initialise state before the "
                             "loop and yield inside it or after it)", stmt)
        if stmt.value.value is None:
            raise self.error("a stream must yield a value", stmt)
        value = c.lower_expr(stmt.value.value, env)
        pred = self.alive
        for cond, taken in c.guards:
            pred = self._and(pred, cond if taken else self._not(cond))
        g = c.graph
        saved = getattr(g, "out_formats", None)
        g.out_formats = []
        try:
            ports = c.flatten_outputs(value, self.out_spec, stmt)
        finally:
            g.out_formats = saved
        self.yields.append((pred, [n for _, n, _ in ports], stmt.lineno))

    # -- the loop ----------------------------------------------------------------------
    def _iterate(self, head):
        c, s = self.c, self.loop
        env = dict(head)
        g = self.cg
        c.assign(s.target, self.elem_maker(g), env)
        self.yields = []
        exits: list = []
        self.loop_depth += 1
        try:
            end_env, alive = self.lower_stmts(s.body, env, g.const(1), exits)
        finally:
            self.loop_depth -= 1
        for _, kind, _ in exits:
            if kind != "continue":
                raise self.error(f"{kind} is not supported in a stream loop (the loop ends with its input "
                                 "stream)", s)
        if end_env is not None:
            exits.append((alive, "continue", end_env))
        return g.const(1), exits

    def _wrap(self, lf, node):
        from .fixed_lower import FixedNode

        f = self.frac.get(lf.index)
        return node if f is None else FixedNode(node, f)

    def _build_head(self, entry, assigned, leaves, leaf_value):
        return super()._build_head(entry, assigned, leaves, lambda lf: self._wrap(lf, leaf_value(lf)))

    def _raw_leaf(self, env, lf, where):
        v = env.get(lf.name)
        shown = lf.name
        if v is None or isinstance(v, self.Undefined):
            raise self.error(f"variable {shown!r} is not assigned on every path through the loop body", where)
        for i in lf.path:
            if not isinstance(v, self.Seq) or i >= len(v.items):
                raise self.error(f"list {shown!r} changes length or shape inside the stream loop", where)
            v = v.items[i]
        if isinstance(v, self.Seq):
            raise self.error(f"{shown!r} changes from a number to a list inside the stream loop", where)
        return v

    def _leaf_of(self, env, lf, where):
        from .fixed_lower import FixedNode, is_fixed_like

        v = self._raw_leaf(env, lf, where)
        if lf.float or isinstance(v, FloatNode):
            return self.float_leaf(v, lf, where)
        f = self.frac.get(lf.index)
        g = self.cg
        if f is None:
            if is_fixed_like(v):
                raise self.error(f"{lf.name!r} changes from an integer to a fixed-point value inside the "
                                 "stream loop", where)
            return self.c.as_node(v, where)
        if isinstance(v, FixedNode):
            if v.frac > f:
                raise self.error(f"the fixed-point format of {lf.name!r} changes from element to element "
                                 f"({f} -> {v.frac} fractional bits); convert it explicitly, e.g. "
                                 f"{lf.name} = SFixed[i, f](...)", where)
            return g.op("shl", v.node, k=f - v.frac)
        return g.op("shl", self.c.as_node(v, where), k=f)

    def _discover_fractions(self, leaves, state, entry, assigned, where):
        """Fixed-point registers: the number of fractional bits each one needs (it may only grow
        from the initial value's, e.g. `acc = 0` then `acc = acc + x` with fixed-point x)."""
        from .fixed_lower import FixedNode

        for _ in range(8):
            saved = self.c.graph
            sg = self.scratch_graph_cls("_scratch")
            self.c.graph = sg
            try:
                ph = {}
                for lf in leaves:
                    if lf.kind == "const":
                        ph[lf.index] = sg.const(lf.node.attrs["value"])
                    else:
                        ph[lf.index] = sg.reg(lf.name, lf.node.lo, lf.node.hi, 0)
                head = self._build_head(entry, assigned, leaves, lambda lf: ph[lf.index])
                cond, exits = self._iterate(head)
                _, next_env, _, _ = self._combine(head, cond, exits, self.loop)
                changed = False
                for lf in state:
                    v = self._raw_leaf(next_env, lf, where) if next_env is not None else None
                    nf = v.frac if isinstance(v, FixedNode) else None
                    cur = self.frac.get(lf.index)
                    if nf is not None and (cur is None or nf > cur):
                        self.frac[lf.index] = nf
                        changed = True
            finally:
                self.c.graph = saved
            if not changed:
                return
            for lf in state:  # rescale the initial value to the register's format
                f = self.frac.get(lf.index)
                if f is not None:
                    lf.node = self.g.op("shl", lf.node, k=f - lf.init_frac)
                    lf.init_frac = f
        raise self.error("cannot settle the fixed-point formats of the stream registers", where)

    def lower_stream(self, pre, loop, post):
        from .fixed_lower import FixedNode, FloatConst

        g = self.g
        exits: list = []
        self.allow_yield = False
        env, _ = self.lower_stmts(pre, {}, g.const(1), exits)
        if exits:
            raise self.error("return before the stream loop is not supported", self.fdef)
        self.allow_yield = True
        self.loop = loop
        entry = dict(env)
        assigned = _assigned_names(loop.body) | _assigned_names([ast.Assign(targets=[loop.target], value=ast.Constant(0))])

        class Leaf(_Leaf):
            __slots__ = ("init_frac",)

        leaves: list = []

        def flatten(name, value, path):
            if isinstance(value, self.Seq):
                for i, item in enumerate(value.items):
                    flatten(name, item, path + (i,))
                return
            if isinstance(value, FloatConst):
                if name not in assigned:    # a literal the loop only reads, e.g. `scale = 0.5`
                    return
                raise self.error(f"{name!r}: a Python float has no hardware format; use a fixed-point type, e.g. "
                                 f"SFixed[4, 12]({value.value}), or a float, e.g. Float32({value.value})", loop)
            frac = value.frac if isinstance(value, FixedNode) else None
            fl_value = value if isinstance(value, FloatNode) else None
            node = value.node if isinstance(value, (FixedNode, FloatNode)) else value
            kind = "state" if name in assigned else ("const" if node.is_const else "pass")
            lf = Leaf(name, path, node, kind, fl_value)
            lf.init_frac = frac or 0
            leaves.append(lf)
            if frac is not None:
                self.frac[len(leaves) - 1] = frac

        for name, value in entry.items():
            if not isinstance(value, self.Undefined):
                flatten(name, value, ())
        for i, lf in enumerate(leaves):
            lf.index = i
        state = [lf for lf in leaves if lf.kind == "state"]
        self._discover_fractions(leaves, state, entry, assigned, loop)
        init = {lf.index: (lf.node.lo, lf.node.hi) for lf in state}
        # a shift register of n entries needs n rounds to propagate a range to its end
        self.ascend_rounds = max(self.min_rounds, len(state) + 8)
        try:
            R, _, _ = self.analyze(leaves, state, init, {}, None, entry, assigned)
        except CarryMore as more:
            raise self.error(f"the stream loop modifies {', '.join(sorted(more.names))} in place through a helper "
                             "call or an alias; modify the list directly in the loop body", loop) from None

        # final lowering: registers are inputs of the step graph
        regs = {}
        state_regs = []
        names = set()
        for lf in state:
            lo, hi = R[lf.index]
            rname = _reg_name(lf)
            while rname in names:
                rname += "_"
            names.add(rname)
            node = g.input(f"s_{rname}", type_for_range(lo, hi))
            node.lo, node.hi, node.src = lo, hi, self.c.here(loop)
            regs[lf.index] = node
            if not lf.node.is_const:
                raise self.error(f"the initial value of {lf.name!r} must be a constant", loop)
            state_regs.append((StateReg(rname, node, lf.node.attrs["value"], self.frac.get(lf.index)), lf))
        head = self._build_head(entry, assigned, leaves, lambda lf: regs.get(lf.index, lf.node))
        self.c.modified.clear()
        cond, body_exits = self._iterate(head)
        try:
            self.check_carried(entry, assigned)
        except CarryMore as more:
            raise self.error(f"the stream loop modifies {', '.join(sorted(more.names))} in place through a helper "
                             "call or an alias; modify the list directly in the loop body", loop) from None
        body_yields = self.yields
        with self.c.at(loop):     # merging the paths through the body implements the loop
            _, next_env, _, _ = self._combine(head, cond, body_exits, loop)
            nexts = [self._leaf_of(next_env, lf, loop) if next_env is not None else r.node for r, lf in state_regs]
        for (r, lf), nxt in zip(state_regs, nexts):
            if not (r.lo <= nxt.lo and nxt.hi <= r.hi):
                raise AssertionError(f"internal error: range of {lf.name} not invariant")
            r.next = nxt
        # code after the loop: runs once, at the end of the stream, on the registers' values
        self.yields = []
        env = dict(head)
        exits = []
        self.loop = None
        env, _ = self.lower_stmts(post, env, g.const(1), exits)
        if exits:
            raise self.error("return is not supported after the stream loop", self.fdef)
        flush_yields = self.yields
        return [r for r, _ in state_regs], body_yields, flush_yields


def _elem_spec(c, ann, fdef, what):
    if not isinstance(ann, StreamType):
        raise c.error(f"the {what} of a stream function must be annotated Stream[T] (T: UInt[N], SInt[N], "
                      "SFixed[i, f], UFixed[i, f] or a tuple of them)", fdef)
    spec, is_tuple = c._output_spec(ann.elem, fdef)
    if any(length is not None for length, _ in spec):
        raise c.error(f"stream {what} elements may not contain arrays (use a tuple)", fdef)
    return [t for _, t in spec], is_tuple


def compile_stream(c, fdef: ast.FunctionDef, top: str, annotations: dict, min_rounds: int = 16) -> StreamGraph:
    """Compile a generator over a Stream[T] parameter (see the module docstring)."""
    from . import fixed as fx
    from .fixed_lower import FixedNode
    from .float_lower import FloatNode
    from .floats import FloatType
    from .frontend import Seq

    params = fdef.args.args
    if len(params) != 1:
        raise c.error("a stream function takes exactly one parameter, the input stream (Stream[T])", fdef)
    pname = params[0].arg
    in_types, in_tuple = _elem_spec(c, annotations.get(pname), fdef, f"parameter {pname!r}")
    if "return" not in annotations:
        raise c.error("a stream function needs a return annotation Stream[T]", fdef)
    out_spec_types, out_tuple = _elem_spec(c, annotations["return"], fdef, "result")
    out_spec = [(None, t) for t in out_spec_types]

    # structure: <init> ; for x in <param>: <body> ; <after>
    loops = [i for i, s in enumerate(fdef.body) if isinstance(s, ast.For) and isinstance(s.iter, ast.Name)
             and s.iter.id == pname]
    if len(loops) != 1:
        raise c.error(f"a stream function consumes its input with exactly one top-level loop "
                      f"`for x in {pname}:`", fdef)
    k = loops[0]
    loop = fdef.body[k]
    if loop.orelse:
        raise c.error("for/else is not supported on the stream loop; put the end-of-stream code after the loop",
                      loop)
    pre, post = fdef.body[:k], fdef.body[k + 1:]
    for n in ast.walk(fdef):
        if isinstance(n, ast.Name) and n.id == pname and n is not loop.iter:
            raise c.error(f"the input stream {pname!r} can only be consumed by the loop `for x in {pname}:`", n)

    step = StepGraph(f"{top}_step")
    step.in_formats, step.out_formats = [], []
    c.graph = step
    g = step
    # element fields: the step graph's inputs (the same port values every iteration)
    base = [pname] if len(in_types) == 1 and not in_tuple else [f"{pname}_{i}" for i in range(len(in_types))]
    elem_nodes, elem_values, in_formats = [], [], []
    for name, t in zip(base, in_types):
        if isinstance(t, FloatType):
            node = g.input(name, t.raw_type)
            elem_values.append(FloatNode(node, t))
            in_formats.append(t)
        elif isinstance(t, fx.FixedType):
            node = g.input(name, t.raw_type)
            elem_values.append(FixedNode(node, t.frac_bits))
            in_formats.append(t)
        else:
            node = g.input(name, t)
            elem_values.append(node)
            in_formats.append(None)
        elem_nodes.append(node)

    def elem_maker(graph):
        if graph is step:
            vals = elem_values
        else:  # scratch round of the range analysis: placeholders with the full field ranges
            vals = []
            for name, t in zip(base, in_types):
                raw = t.raw_type if isinstance(t, (fx.FixedType, FloatType)) else t
                r = graph.reg(name, raw.min, raw.max, 0)
                vals.append(FixedNode(r, t.frac_bits) if isinstance(t, fx.FixedType) else
                            FloatNode(r, t) if isinstance(t, FloatType) else r)
        return Seq(list(vals), kind="tuple") if in_tuple else vals[0]

    lowering = _StreamLowering(c, fdef, step, elem_maker, out_spec)
    lowering.min_rounds = min_rounds
    try:
        regs, body, flush = lowering.lower_stream(pre, loop, post)
    finally:
        c.on_yield = None

    eos = g.input("eos", UInt[1])
    neos = g.op("eq", eos, g.const(0))
    slots = []
    for pred, vals, line in body:
        p = lowering._and(neos, pred)
        if not (p.is_const and not p.attrs["value"]):
            slots.append(Slot("body", p, vals, line))
    for pred, vals, line in flush:
        p = lowering._and(eos, pred)
        if not (p.is_const and not p.attrs["value"]):
            slots.append(Slot("flush", p, vals, line))
    slots.append(Slot("end", eos, [], None))
    # port order of the step graph: end flag, registers, element fields
    step.inputs = [eos] + [r.node for r in regs] + elem_nodes

    sg = StreamGraph(top)
    sg.step = step
    sg.eos = eos
    sg.state = regs
    sg.slots = slots
    sg.inputs = elem_nodes
    sg.elem_is_tuple = in_tuple
    sg.loop_line = loop.lineno
    sg.in_formats = in_formats
    sg.out_formats = [t if isinstance(t, (fx.FixedType, FloatType)) else None for t in out_spec_types]
    out_names = ["result"] if len(out_spec_types) == 1 and not out_tuple else \
        [f"result_{i}" for i in range(len(out_spec_types))]
    for name, t in zip(out_names, out_spec_types):
        sg.add_output(name, g.const(0), t.raw_type if isinstance(t, (fx.FixedType, FloatType)) else t)
    sg.out_is_tuple = out_tuple
    sg.arg_shapes = None
    sg.out_shapes = None
    sg.warnings = list(dict.fromkeys(step.warnings))
    _build_views(sg)
    return sg


def _build_views(sg: StreamGraph):
    """The two combinational graphs the hardware is built from (they share the step graph's nodes)."""
    step = sg.step
    nxt = Graph(f"{sg.name}_next")
    nxt.nodes, nxt._cse = step.nodes, step._cse
    nxt.inputs = [r.node for r in sg.state] + list(sg.inputs)
    for r in sg.state:
        nxt.add_output(f"n_{r.name}", r.next, r.type)
    y = Graph(f"{sg.name}_yield")
    y.nodes, y._cse = step.nodes, step._cse
    y.inputs = [sg.eos] + [r.node for r in sg.state] + list(sg.inputs)
    out_types = [t for _, _, t in sg.outputs]
    for k, s in enumerate(sg.slots):
        y.add_output(f"y{k}_valid", s.pred, UInt[1])
        for (oname, _, _), v, t in zip(sg.outputs, s.values, out_types):
            y.add_output(f"y{k}_{oname}", v, t)
    sg.next_graph, sg.yield_graph = nxt, y


# ---------------------------------------------------------------------------------------------
# Verilog
# ---------------------------------------------------------------------------------------------
def state_register_lines(sg: StreamGraph, reg_names: dict, nxt_names: dict, input_exprs: list[str], reset: str,
                         enable: str | None = None, reset_comment: str = "reset", multi: bool = False) -> list[str]:
    """The registers of a stream design (and of a cycle-level design, siliconize/cycle.py): declarations, the
    `<name>_next_comb` instance fed with `input_exprs` for the element fields, and the always block (loaded
    when `enable`, always if None; initial values when `reset`).  `multi`: no instance, the next values come from
    the wires `nxt_names` (the multi-cycle datapath)."""
    from .verilog import VerilogEmitter, decl, port_names, signed_literal

    nin, nout = port_names(sg.next_graph)
    L = ["    // registers: the variables the loop carries from one element to the next"]
    for r in sg.state:
        L.append(f"    reg  {decl(r.type)} {reg_names[r.name]};  // {r.type} in [{r.lo}, {r.hi}], initially {r.init}"
                 + VerilogEmitter.note(reg_names[r.name], r.node))
        L.append(f"    wire {decl(r.type)} {nxt_names[r.name]};")
    conns = [f".{p}({reg_names[r.name]})" for p, r in zip(nin, sg.state)]
    conns += [f".{p}({n})" for p, n in zip(nin[len(sg.state):], input_exprs)]
    conns += [f".{p}({nxt_names[r.name]})" for p, r in zip(nout, sg.state)]
    if not multi:
        L.append(f"    {sg.name}_next_comb u_next ({', '.join(conns)});")
    L.append("    always @(posedge clk) begin")
    L.append(f"        if ({reset}) begin  // {reset_comment}")
    for r in sg.state:
        L.append(f"            {reg_names[r.name]} <= {signed_literal(r.init)};")
    L.append(f"        end else{f' if ({enable})' if enable else ''} begin")
    for r in sg.state:
        L.append(f"            {reg_names[r.name]} <= {nxt_names[r.name]};"
                 + VerilogEmitter.note(reg_names[r.name], r.next, r.node))
    L.append("        end")
    L.append("    end")
    return L


@srcmap.emitter
def emit_stream(sg: StreamGraph, source: str = "", clock_mhz: float | None = None, family: str | None = None,
                margin: float | None = None):
    """(Verilog text, yield-datapath pipeline Plan or None) for a stream design."""
    from . import __version__
    from .verilog import RESERVED_PORTS, VerilogEmitter, Namer, decl, port_names, signed_literal

    clock_mhz = clock_mhz if clock_mhz is not None else sg.clock
    family = family or sg.family
    in_names, out_names = port_names(sg)
    parts = []
    multi = multicycle(sg, clock_mhz, family)
    fplan = None
    if clock_mhz:
        fplan, plan = datapath_plans(sg, clock_mhz, family, source, margin)
        ygraph = plan.graph
        ytext = plan.verilog()
    else:
        plan, ygraph = None, sg.yield_graph
        ytext = VerilogEmitter(ygraph, source).emit()
    sg.update_plan = plan if multi else None
    sg.front_plan = fplan
    yin, yout = port_names(ygraph)

    head = [f"// Generated by siliconize {__version__} from {source or sg.name}",
            "// Do not edit by hand: change the Python source and recompile.", ""]
    parts.append("\n".join(head))
    if sg.state and not multi:
        em = VerilogEmitter(sg.next_graph, source)
        parts.append("`default_nettype none\n// Register update of one stream element (must fit one clock cycle).\n"
                     + "\n".join(em.emit_comb()) + "\n`default_nettype wire\n")
    if fplan:
        parts.append(fplan.verilog())
    parts.append(ytext)

    # -- the stream top level -------------------------------------------------------------------
    nm = Namer(set(in_names) | set(out_names) | RESERVED_PORTS)
    take, y_valid, y_ready = nm.fresh("take"), nm.fresh("y_valid"), nm.fresh("y_ready")
    sent, pend, hd, last = nm.fresh("sent_q"), nm.fresh("pend"), nm.fresh("head"), nm.fresh("last")
    K = len(sg.slots)
    reg_names = {r.name: nm.fresh(r.name) for r in sg.state}
    nxt_names = {r.name: nm.fresh(r.name.removesuffix("_q") + "_n") for r in sg.state}
    slot_valid = [nm.fresh(f"y{k}_valid") for k in range(K)]
    slot_vals = [[nm.fresh(f"y{k}_{o}") for o in out_names] if s.kind != "end" else []
                 for k, s in enumerate(sg.slots)]
    in_types = [n.attrs["type"] for n in sg.inputs]
    out_types = [t for _, _, t in sg.outputs]

    ports = ["    input  wire clk", "    input  wire rst", "    input  wire in_valid", "    output wire in_ready",
             "    input  wire in_end"]
    ports += [f"    input  wire {decl(t)} {n}" for n, t in zip(in_names, in_types)]
    ports += ["    output wire out_valid", "    input  wire out_ready", "    output wire out_end"]
    ports += [f"    output reg  {decl(t)} {n}" for n, t in zip(out_names, out_types)]
    L = [f"// Stream top level of `{sg.name}` (siliconize/stream.py): one element per handshake; in_end marks the",
         "// end of the input stream, out_end the end of its outputs. The yields of one element are computed",
         f"// by `{sg.name}_yield` and sent in program order, one per cycle (output back-pressure: out_ready).",
         "`default_nettype none",
         "/* verilator lint_off WIDTHTRUNC */",
         "/* verilator lint_off WIDTHEXPAND */",
         f"module {sg.module} ("]
    L += [p + ("," if i < len(ports) - 1 else "") for i, p in enumerate(ports)]
    L.append(");")
    y_in_valid, y_in_ready = "in_valid", "in_ready"
    ysrc = ["in_end"] + [reg_names[r.name] for r in sg.state] + in_names
    if multi:
        # A recurrence longer than the clock: the update is computed by the pipelined datapath (with the yields) one
        # element at a time, `plan.latency` cycles each (the initiation interval); the stream accepts the next
        # element after the registers took their new values (the end marker loads the initial values).
        busy, loaded = nm.fresh("busy"), nm.fresh("loaded")
        y_in_valid, y_in_ready = nm.fresh("y_in_valid"), nm.fresh("y_in_ready")
        f_valid = "in_valid"
        if fplan:    # the work independent of the registers runs ahead, one element per cycle (stalls with the loop)
            f_valid, f_ready = nm.fresh("f_valid"), nm.fresh("f_ready")
            bnd = [nm.fresh(f"f{i}") for i in range(len(fplan.graph.outputs))]
            L.append(f"    // front pipeline ({fplan.latency} cycles, one element per cycle): the part of the update that does")
            L.append("    // not read the registers; its results enter the recurrence below")
            L.append(f"    wire {f_valid}, {f_ready};")
            L += [f"    wire {decl(t)} {b};" for b, (_, _, t) in zip(bnd, fplan.graph.outputs)]
            fin, fout = port_names(fplan.graph)
            conns = [".clk(clk)", ".rst(rst)", ".in_valid(in_valid)", ".in_ready(in_ready)"]
            conns += [f".{p}({v})" for p, v in zip(fin, ["in_end"] + in_names)]
            conns += [f".out_valid({f_valid})", f".out_ready({f_ready})"]
            conns += [f".{p}({v})" for p, v in zip(fout, bnd)]
            L.append(f"    {fplan.graph.module} u_front ({', '.join(conns)});")
            ysrc = [reg_names[r.name] for r in sg.state] + bnd
        else:
            f_ready = "in_ready"
        L.append(f"    // register update in {plan.latency} cycles per element (initiation interval {plan.latency})")
        L.append(f"    reg  {busy};  // an element is inside the datapath: its registers are not loaded yet")
        L.append(f"    wire {y_in_valid} = {f_valid} && !{busy};")
        L.append(f"    wire {y_in_ready};")
        L.append(f"    assign {f_ready} = {y_in_ready} && !{busy};")
        L.append(f"    wire {take} = {f_valid} && {f_ready};")
        L.append(f"    wire {loaded};  // the datapath's result of the element is here (registers load now)")
        L.append("    always @(posedge clk) begin")
        L.append(f"        if (rst) {busy} <= 1'b0;")
        L.append(f"        else if ({take}) {busy} <= 1'b1;")
        L.append(f"        else if ({loaded}) {busy} <= 1'b0;")
        L.append("    end")
        L += state_register_lines(sg, reg_names, nxt_names, in_names, "rst", loaded, "reset", multi=True)
    elif sg.state:
        L.append(f"    wire {take} = in_valid && in_ready;")
        L += state_register_lines(sg, reg_names, nxt_names, in_names, f"rst || ({take} && in_end)",
                                  f"{take}", "reset, and after every end of stream")
    L.append("")
    L.append("    // the yield datapath: the outputs of one element (or of the end of the stream)")
    L.append(f"    wire {y_valid}, {y_ready};")
    for k, s in enumerate(sg.slots):
        L.append(f"    wire {slot_valid[k]};")
        for v, t in zip(slot_vals[k], out_types):
            L.append(f"    wire {decl(t)} {v};")
    conns = [".clk(clk)", ".rst(rst)", f".in_valid({y_in_valid})", f".in_ready({y_in_ready})"]
    conns += [f".{p}({v})" for p, v in zip(yin, ysrc)]
    conns += [f".out_valid({y_valid})", f".out_ready({y_ready})"]
    ydst = []
    for k, s in enumerate(sg.slots):
        ydst.append(slot_valid[k])
        ydst += slot_vals[k]
    if multi:
        ydst += [nxt_names[r.name] for r in sg.state]
    conns += [f".{p}({v})" for p, v in zip(yout, ydst)]
    L.append(f"    {sg.name}_yield u_yield ({', '.join(conns)});")
    if multi:
        L.append(f"    assign {loaded} = {y_valid} && {y_ready};")
    L.append("")
    L.append(f"    // serializer: send the yielding slots in order, one per cycle; slot {K - 1} is the end marker")
    L.append(f"    reg  [{K - 1}:0] {sent};  // slots of the current element already sent")
    L.append(f"    wire [{K - 1}:0] {pend} = {{{', '.join(reversed(slot_valid))}}} & ~{sent};")
    # Flat logic, no K-deep if/else chains: Yosys (the WebAssembly build) runs out of stack on those
    # once a design has about 70 slots (a UART/I2C waveform per byte).
    L.append(f"    wire [{K - 1}:0] {hd};            // the first pending slot (one-hot)")
    L.append(f"    assign {hd}[0] = {pend}[0];")
    for k in range(1, K):
        L.append(f"    assign {hd}[{k}] = {pend}[{k}] && {pend}[{k - 1}:0] == {k}'d0;")
    L.append(f"    wire {last} = ({pend} & ~{hd}) == {K}'d0;  // the head is the last pending slot")
    L.append(f"    assign out_valid = {y_valid} && {pend} != {K}'d0;")
    L.append(f"    assign out_end   = {hd}[{K - 1}];")
    L.append(f"    assign {y_ready} = !{y_valid} || {pend} == {K}'d0 || ({last} && out_ready);")
    L.append("    always @(posedge clk) begin")
    L.append(f"        if (rst || ({y_valid} && {y_ready})) {sent} <= {K}'d0;")
    L.append(f"        else if (out_valid && out_ready) {sent} <= {sent} | {hd};")
    L.append("    end")
    slots = [(k, vals) for k, (s_, vals) in enumerate(zip(sg.slots, slot_vals)) if s_.kind != "end"]
    for i, (o, t) in enumerate(zip(out_names, out_types)):     # the head slot's value: one-hot AND-OR, balanced
        terms = [f"({hd}[{k}] ? {vals[i]} : {t.width}'d0)" for k, vals in slots]
        while len(terms) > 1:
            terms = [f"({terms[j]} | {terms[j + 1]})" if j + 1 < len(terms) else terms[j] for j in range(0, len(terms), 2)]
        L.append(f"    always @(*) {o} = {terms[0] if terms else str(t.width) + chr(39) + 'd0'};")
    L.append("endmodule")
    L.append("/* verilator lint_on WIDTHEXPAND */")
    L.append("/* verilator lint_on WIDTHTRUNC */")
    L.append("`default_nettype wire")
    parts.append("\n".join(L) + "\n")
    return "\n".join(parts), plan


def multicycle(sg: StreamGraph, clock_mhz: float | None, family: str) -> bool:
    """True when the register update (the loop-carried dependency) does not fit one clock period: the design then
    takes several cycles per element (an initiation interval > 1), see :func:`datapath_graph`."""
    from . import timing

    if not (sg.state and clock_mhz):
        return False
    fam = timing.family(family)
    return next_state_delay(sg, family) + fam.reg_overhead + fam.input_delay > 1000.0 / clock_mhz


def datapath_graph(sg: StreamGraph, multi: bool) -> Graph:
    """The graph the pipeliner cuts: the yield datapath, or, in a multi-cycle design, the yield datapath with the
    next register values as extra outputs (``n_<reg>``: the initial value for the end marker).  A recurrence cannot
    overlap itself, so one element is inside at a time and the yields and the update share every operation (the
    update is not a second copy of a float adder); the initiation interval is the pipeline's latency."""
    if not multi:
        return sg.yield_graph
    if sg._merged is None:
        step = sg.step
        g = Graph(f"{sg.name}_yield")
        g.nodes, g._cse = step.nodes, step._cse
        g.inputs, g.outputs = list(sg.yield_graph.inputs), list(sg.yield_graph.outputs)
        for r in sg.state:
            g.add_output(f"n_{r.name}", step.op("mux", sg.eos, step.const(r.init), r.next), r.type)
        sg._merged = g
    return sg._merged


def split_datapath(sg: StreamGraph):
    """(front graph or None, recurrence graph, boundary nodes) of a multi-cycle design.

    The registers' cone is the part of the merged datapath (:func:`datapath_graph`) that reads them: the recurrence.
    Everything else (a product of the element and a constant, the conversion of the element, a yield that depends on
    the input only) does not have to wait for the previous element, so it is cut out into a *front* graph that
    pipelines at one element per cycle.  Its outputs, the `boundary` nodes, become the inputs of the recurrence graph
    (after the registers), which is then all the initiation interval has to cover.  Wiring (casts, constant shifts)
    stays with its consumer.  No front graph (None) when there is no such work."""
    if sg._split is None:
        from . import timing

        merged = datapath_graph(sg, True)
        order = merged.live_nodes()
        regs = {r.node.id for r in sg.state}
        dep = set(regs)
        for n in order:
            if any(a.id in dep for a in n.args):
                dep.add(n.id)
        free = [n for n in order if n.id not in dep and n.op not in ("input", "const", "reg")]
        front = {n.id for n in free if timing.op_delay(n, sg.family) > 0}     # real work
        for n in reversed(free):                                              # and the wiring it needs
            if n.id in front:
                front.update(a.id for a in n.args if a.id not in dep and a.op not in ("input", "const"))
        if not front:
            sg._split = (None, merged, [])
        else:
            back = Graph(f"{sg.name}_yield")
            env, bnd = {}, []

            for r in sg.state:
                m = back._new(r.node.op, [], r.node.lo, r.node.hi, dict(r.node.attrs), src=r.node.src)
                m.name = r.node.name
                back.inputs.append(m)
                env[r.node.id] = m

            def ref(n):
                if n.id not in env:
                    if n.is_const:
                        env[n.id] = back.const(n.attrs["value"])
                    else:        # computed ahead (or an element field): an input of the recurrence graph
                        m = back.input(f"f{len(bnd)}", n.type)
                        m.lo, m.hi = n.lo, n.hi
                        bnd.append(n)
                        env[n.id] = m
                return env[n.id]

            for n in order:
                if n.id in front or n.op in ("input", "const", "reg"):
                    continue
                m = back._new(n.op, [ref(a) for a in n.args], n.lo, n.hi, dict(n.attrs), src=n.src)
                m.name, env[n.id] = n.name, m
            for name, node, t in merged.outputs:
                back.add_output(name, ref(node), t)
            fg = Graph(f"{sg.name}_front")
            fg.nodes, fg._cse = merged.nodes, merged._cse
            fg.inputs = [n for n in merged.inputs if n.id not in regs]
            for i, n in enumerate(bnd):
                fg.add_output(f"f{i}", n, n.type)
            sg._split = (fg, back, bnd)
    return sg._split


def datapath_plans(sg: StreamGraph, clock_mhz: float, family: str, source: str = "", margin: float | None = None):
    """(front Plan or None, Plan of the yield datapath) for the clock.  A multi-cycle design takes the recurrence
    graph's plan (its latency is the initiation interval) behind the front pipeline, when that makes the interval
    shorter than pipelining the whole merged datapath."""
    from .pipeline import DEFAULT_MARGIN, pipeline

    margin = DEFAULT_MARGIN if margin is None else margin

    def plan(g):
        return pipeline(g, clock_mhz, family, source, margin=margin)

    multi = multicycle(sg, clock_mhz, family)
    whole = plan(datapath_graph(sg, multi))
    if multi:
        front, back, _ = split_datapath(sg)
        if front is not None:
            back_plan = plan(back)
            if back_plan.latency < whole.latency:
                return plan(front), back_plan
    return None, whole


def yield_latency(sg: StreamGraph) -> int:
    """Cycles from an accepted element to its yields."""
    if not sg.clock:
        return 1
    front, plan = datapath_plans(sg, sg.clock, sg.family, sg.name)
    return plan.latency + (front.latency if front else 0)


def next_state_delay(sg: StreamGraph, family: str = "spartan6") -> float:
    """Estimated delay (ns) of the register update, which must fit one clock period."""
    from . import timing

    if not sg.state:
        return 0.0
    return timing.critical_path(sg.next_graph, timing.family(family))


# ---------------------------------------------------------------------------------------------
# Golden streams from Python
# ---------------------------------------------------------------------------------------------
def to_python_element(sg: StreamGraph, raw: tuple):
    from .fixed import to_python_args

    vals = to_python_args(sg, raw)
    return tuple(vals) if sg.elem_is_tuple else vals[0]


def from_python_output(sg: StreamGraph, value) -> tuple[int, ...]:
    from .testbench import raw_outputs

    parts = tuple(value) if sg.out_is_tuple else (value,)
    if len(parts) != len(sg.outputs):
        raise ValueError(f"{sg.name} yielded {len(parts)} value(s), expected {len(sg.outputs)}")
    return raw_outputs(sg, parts)


def python_stream(fn, sg: StreamGraph, elements) -> list[tuple[int, ...]]:
    """Run the original generator over one stream of raw elements; raw output elements."""
    gen = fn(iter([to_python_element(sg, tuple(e)) for e in elements]))
    return [from_python_output(sg, v) for v in gen]


def stream_inputs(sg: StreamGraph, count: int = 600, seed: int = 1) -> list[list[tuple[int, ...]]]:
    """Test streams: an empty one, corner values, runs of repeated values, and random elements."""
    from .testbench import _corners

    from .fixed import port_formats
    from .floats import FloatType, corner_patterns, random_pattern

    rng = random.Random(seed)
    types = [n.attrs["type"] for n in sg.inputs]
    floats = [f if isinstance(f, FloatType) else None for f in port_formats(sg)[0]]   # float fields: valid patterns
    corners = [corner_patterns(f) if f else _corners(t) for f, t in zip(floats, types)]

    def rand():
        return tuple(random_pattern(f, rng) if f else rng.randint(t.min, t.max) for f, t in zip(floats, types))

    streams = [[], [rand()]]
    streams.append([tuple(rng.choice(c) for c in corners) for _ in range(40)])
    runs = []
    while len(runs) < count // 3:
        e = rand() if rng.random() < 0.7 else tuple(rng.choice(c) for c in corners)
        runs += [e] * rng.choice([1, 1, 2, 3, 5, 8, 13, 40])
    streams.append(runs[: count // 3])
    streams.append([rand() for _ in range(count - sum(len(s) for s in streams))])
    streams.append([rand() for _ in range(rng.randint(2, 9))])
    return streams


def example_streams(module, sg: StreamGraph) -> list[list[tuple[int, ...]]]:
    """The test streams the program provides for this design: ``STREAM_EXAMPLES = {"top": [stream, ...]}`` in
    the module, each stream a list of elements (an int, or a tuple of ints for a tuple element; raw values
    for fixed point).  A protocol decoder needs real frames, which random samples almost never contain.
    They are run (RTL, board simulation, the real board) in addition to the generated streams."""
    given = getattr(module, "STREAM_EXAMPLES", {}).get(sg.name, [])
    types = [n.attrs["type"] for n in sg.inputs]
    streams = []
    for st in given:
        elems = [tuple(e) if isinstance(e, (tuple, list)) else (e,) for e in st]
        for e in elems:
            if len(e) != len(types) or not all(t.fits(v) for t, v in zip(types, e)):
                raise ValueError(f"STREAM_EXAMPLES[{sg.name!r}]: element {e!r} does not fit the input "
                                 f"({', '.join(str(t) for t in types)})")
        streams.append(elems)
    return streams


def stream_vectors(sg: StreamGraph, streams, outputs) -> tuple[str, str, int, int]:
    """($readmemh text of the input transfers, of the expected output transfers, counts). Each
    transfer is {end flag, fields...}, packed MSB first."""
    in_types = [n.attrs["type"] for n in sg.inputs]
    out_types = [t for _, _, t in sg.outputs]

    iw = 1 + sum(t.width for t in in_types)
    ow = 1 + sum(t.width for t in out_types)
    ins, outs = [], []
    for s, o in zip(streams, outputs):
        ins += [pack_fields(e, in_types) for e in s] + [pack_fields([0] * len(in_types), in_types, 1)]
        outs += [pack_fields(e, out_types) for e in o] + [pack_fields([0] * len(out_types), out_types, 1)]
    fi = "\n".join(f"{w:0{(iw + 3) // 4}x}" for w in ins) + "\n"
    fo = "\n".join(f"{w:0{(ow + 3) // 4}x}" for w in outs) + "\n"
    return fi, fo, len(ins), len(outs)


def emit_stream_testbench(sg: StreamGraph, n_in: int, n_out: int, in_file: str, out_file: str,
                          stall: float | None = None, gap: float | None = None, seed: int = 1) -> str:
    """Self-checking testbench of a stream design: drives the input transfers (elements and end
    markers) with random gaps, takes the outputs with random out_ready stalls, checks that a
    waiting output stays unchanged, and compares every output transfer (end markers included)
    with the Python generator's outputs."""
    from .testbench import GAP, STALL, _threshold, consumer_lines, driver_lines
    from .verilog import decl, port_names

    stall = STALL if stall is None else stall
    gap = GAP if gap is None else gap
    in_names, out_names = port_names(sg)
    in_types = [n.attrs["type"] for n in sg.inputs]
    out_types = [t for _, _, t in sg.outputs]
    iw = 1 + sum(t.width for t in in_types)
    ow = 1 + sum(t.width for t in out_types)

    def slices(types, total):
        return [f"[{hi}:{lo}]" for hi, lo in field_slices([t.width for t in types], total - 2)]

    isl, osl = slices(in_types, iw), slices(out_types, ow)
    name = sg.module
    L = [f"// Self-checking stream testbench for `{name}`, generated by siliconize: expected outputs from running",
         "// the Python generator. out_ready / in_valid are pulled low at random; waiting outputs must not change.",
         "`timescale 1ns/1ps", "`default_nettype none", f"module tb_{name};",
         f"    localparam integer NI = {n_in}, NO = {n_out};",
         f"    localparam [8:0] STALL = 9'd{_threshold(stall)}, GAP = 9'd{_threshold(gap)};",
         f"    reg [{iw - 1}:0] ivec [0:NI-1];", f"    reg [{ow - 1}:0] ovec [0:NO-1];",
         "    reg clk = 1'b0, rst = 1'b1, in_valid = 1'b0, in_end = 1'b0, out_ready = 1'b0;"]
    for n, t in zip(in_names, in_types):
        L.append(f"    reg  {decl(t)} {n} = 0;")
    L.append("    wire in_ready, out_valid, out_end;")
    for n, t in zip(out_names, out_types):
        L.append(f"    wire {decl(t)} {n};")
        L.append(f"    reg  {decl(t)} held_{n};")
    conns = [".clk(clk)", ".rst(rst)", ".in_valid(in_valid)", ".in_ready(in_ready)", ".in_end(in_end)"]
    conns += [f".{n}({n})" for n in in_names]
    conns += [".out_valid(out_valid)", ".out_ready(out_ready)", ".out_end(out_end)"]
    conns += [f".{n}({n})" for n in out_names]
    L.append(f"    {name} dut ({', '.join(conns)});")
    L.append("    always #5 clk = ~clk;")
    L.append("    integer sent = 0, got = 0, errors = 0, quiet = 0, after = 0;")
    L.append("    reg taken, holding = 1'b0, held_out_end;")
    L.append(f"    reg [31:0] rnd_in = 32'd{(0x2545F491 * seed) & 0xFFFFFFFF or 1}, "
             f"rnd_out = 32'd{(0x9E3779B9 * seed) & 0xFFFFFFFF or 1};")
    L.append(f"    reg [{ow - 1}:0] want;")
    reads = [f"$readmemh(\"{in_file}\", ivec);", f"$readmemh(\"{out_file}\", ovec);"]
    assigns = [f"in_end = ivec[sent][{iw - 1}];"] + [f"{n} = ivec[sent]{s};" for n, s in zip(in_names, isl)]
    L += driver_lines(reads, "NI", assigns)
    L += consumer_lines(out_names + ["out_end"], "got")
    L.append("            holding = 1'b0;")
    L.append("            quiet = 0;")
    L.append("            if (got >= NO) begin")
    L.append("                errors = errors + 1;")
    L.append("                if (errors <= 10) $display(\"FAIL: extra output after the last expected one\");")
    L.append("            end else begin")
    L.append("                want = ovec[got];")
    mism = " || ".join(f"({n} !== want{s})" for n, s in zip(out_names, osl))
    fmt = " ".join(f"{n}=%0d (expected %0d)" for n in out_names)
    args = ", ".join(x for n, s in zip(out_names, osl) for x in (n, f"want{s}"))
    L.append(f"                if (out_end !== want[{ow - 1}] || (!out_end && ({mism}))) begin")
    L.append("                    errors = errors + 1;")
    L.append(f"                    if (errors <= 10) $display(\"MISMATCH output #%0d: end=%0d (expected %0d) {fmt}\", "
             f"got, out_end, want[{ow - 1}], {args});")
    L.append("                end")
    L.append("            end")
    L.append("            got = got + 1;")
    L.append("        end else quiet = quiet + 1;")
    L.append("        if (got >= NO && sent >= NI) after = after + 1;")
    L.append("        if (after > 64) begin  // no extra output may follow the last end marker")
    L.append("            if (errors == 0) $display(\"PASS: all %0d output transfers (%0d input transfers) matched the "
             "Python generator\", NO, NI);")
    L.append("            else $display(\"FAIL: %0d mismatches\", errors);")
    L.append("            $finish;")
    L.append("        end")
    L.append("        if (quiet > 100000) begin")
    L.append("            $display(\"FAIL: timeout after %0d of %0d outputs (%0d of %0d inputs sent)\", got, NO, sent, NI);")
    L.append("            $finish;")
    L.append("        end")
    L.append("    end")
    L.append("endmodule")
    L.append("`default_nettype wire")
    return "\n".join(L) + "\n"


__all__ = ["Stream", "StreamType", "StreamGraph", "compile_stream", "emit_stream", "python_stream",
           "stream_inputs", "stream_vectors", "emit_stream_testbench", "is_stream_function"]
