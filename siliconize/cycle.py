# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Cycle-level generators and pin ports.

A cycle-level design is a Python generator whose parameters are *pins* and whose every ``yield``
is exactly one clock cycle::

    def uart_tx(send: In[UInt[1]], data: In[UInt[8]], tx: Out[UInt[1], 1], busy: Out[UInt[1]]):
        div = clock_hz() // BAUD                  # computed at compile time from the board's clock
        while True:
            yield                                 # one idle cycle
            if send.value == 1:
                ...
                tx.value = 0                      # drive the pin (visible from the next cycle)
                for t in range(div):
                    yield                         # `div` clock cycles

Pins (all values are ints; ``p.value`` reads or writes one):

``In[T]``         an input pin; ``p.value`` is its value in the current cycle.
``Out[T]``        an output pin that holds its value (``Out[T, init]``: the value after reset, default 0);
                  ``p.value = v`` takes effect in the *next* cycle (an output register, like a
                  non-blocking assignment), so an output never depends combinationally on an input.
                  Reading ``p.value`` gives the value it has now.
``OpenDrain``     one open-drain pin (I2C's SDA / SCL).  ``p.value = 0`` pulls the line low,
                  ``p.value = 1`` releases it; reading gives the *line*, which is low when this design
                  or anything else on the line pulls it low and high (the pull-up) otherwise.  In
                  hardware the pin is tri-stated at the board top level (``drive 0 or 'z``), the pull-up
                  is a constraint of the board; the compiled design itself has plain ``_i`` / ``_low`` ports.

Semantics, the same in Python (the golden model, :func:`run_cycles`) and in hardware:

* After reset the code up to the first ``yield`` runs in cycle 0; each ``yield`` ends a cycle and the
  next cycle continues right after it.  Cycle k reads the inputs of cycle k and the outputs it sees are
  the registered outputs written in cycle k-1 (or the reset value).  Code that is not a ``yield`` takes
  no time, so a ``for``/``while`` loop that contains no ``yield`` on some path is rejected.
* Falling off the end (or ``return``) halts the design: its outputs keep their last values.
* Plain statements at the start of the function that read no pin (``div = clock_hz() // BAUD``) are
  compile-time constants (or the initial values of registers).  ``clock_hz()`` is the board's clock
  (default 50 MHz); the baud rate etc. are ordinary constants of the program.

Hardware: the generator is rewritten to a state machine (one program counter, one activation flag per
basic block, variables become registers whose widths come from the usual range analysis) and compiled
as a stream function with one element per clock (siliconize/stream.py), so all the machinery of the stream
back ends (range analysis, Verilog, XST/Yosys netlist checks) is reused.  Every variable assigned in
the program is a register that starts at 0.

Restrictions: ``yield`` only as a statement without value, inside ``if`` / ``while`` / ``for i in
range(...)`` (the bounds of a ``for`` containing a ``yield`` must be compile-time constants);
``yield from`` and ``try``/``with`` are not supported.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import inspect
import random
import textwrap
from pathlib import Path

from . import ir, srcmap
from .types import HWType, UInt, field_slices, pack_fields
from .verilog import verilog_name


# ---------------------------------------------------------------------------------------------
# Pin annotations
# ---------------------------------------------------------------------------------------------
class PinType:
    """The annotation of one pin parameter."""

    def __init__(self, kind: str, typ: HWType, init: int = 0):
        if not isinstance(typ, HWType):
            raise TypeError(f"a pin needs a hardware type such as UInt[8], got {typ!r}")
        if not typ.fits(init):
            raise ValueError(f"the initial value {init} does not fit {typ}")
        self.kind, self.typ, self.init = kind, typ, init

    def __repr__(self):
        return {"in": f"In[{self.typ!r}, {self.init}]", "out": f"Out[{self.typ!r}, {self.init}]",
                "od": "OpenDrain"}[self.kind]

    @property
    def synchronised(self) -> bool:
        """Does the value pass through the two-flip-flop synchroniser (every pin from outside the FPGA)?"""
        return self.kind in ("in", "od")


class In:
    """``In[T]`` / ``In[T, init]``: an input pin (``init``: its value before the first real sample, e.g. 1 for a
    UART line that idles high)."""

    def __class_getitem__(cls, spec):
        typ, init = spec if isinstance(spec, tuple) else (spec, 0)
        return PinType("in", typ, init)


class Out:
    """``Out[T]`` / ``Out[T, init]``: a registered output pin (``init``: the value after reset)."""

    def __class_getitem__(cls, spec):
        typ, init = spec if isinstance(spec, tuple) else (spec, 0)
        return PinType("out", typ, init)


OpenDrain = PinType("od", UInt[1], 1)       # annotation: ``sda: OpenDrain``


_CLOCK_HZ = 50_000_000


def clock_hz() -> int:
    """The clock frequency in Hz: the board's (default 50 MHz) when compiled, ``run_cycles(clock_hz=)`` in Python."""
    return _CLOCK_HZ


@contextlib.contextmanager
def clocked(hz: int | None):
    """Run Python code of a design with ``clock_hz()`` = `hz` (None: leave it)."""
    global _CLOCK_HZ
    saved, _CLOCK_HZ = _CLOCK_HZ, hz or _CLOCK_HZ
    try:
        yield
    finally:
        _CLOCK_HZ = saved


def pin_specs(fn) -> list[tuple[str, PinType]]:
    """[(parameter name, PinType)] of a cycle-level generator function."""
    import inspect

    ann = inspect.get_annotations(fn, eval_str=True)
    params = list(inspect.signature(fn).parameters)
    specs = []
    for p in params:
        if not isinstance(ann.get(p), PinType):
            raise TypeError(f"{fn.__name__}: parameter {p!r} is not a pin (annotate it In[T], Out[T] or OpenDrain)")
        specs.append((p, ann[p]))
    return specs


def is_cycle_function(fdef: ast.FunctionDef, annotations: dict) -> bool:
    return any(isinstance(annotations.get(a.arg), PinType) for a in fdef.args.args)


def input_pins(specs):
    """The pins that carry an input value each cycle: In pins and the line level of open-drain pins."""
    return [(n, t) for n, t in specs if t.kind in ("in", "od")]


def output_pins(specs):
    """The pins with an output register: Out pins and the drive value of open-drain pins."""
    return [(n, t) for n, t in specs if t.kind in ("out", "od")]


# ---------------------------------------------------------------------------------------------
# The Python model
# ---------------------------------------------------------------------------------------------
class Pin:
    """What the generator receives for one pin parameter when it runs in Python."""

    def __init__(self, name: str, spec: PinType):
        self.name, self.spec = name, spec
        self.drive = spec.init            # the registered output (Out) / the drive value (open drain)
        self.pending = spec.init          # written this cycle, visible from the next one
        self.seen = spec.init             # input pins: the value now (the pin's level two cycles ago)

    @property
    def value(self):
        k = self.spec.kind
        return self.drive if k == "out" else self.seen

    @value.setter
    def value(self, v):
        if self.spec.kind == "in":
            raise AttributeError(f"{self.name} is an input pin: it cannot be written")
        v = int(v)
        if not self.spec.typ.fits(v):
            raise ValueError(f"{v} does not fit pin {self.name}: {self.spec.typ}")
        self.pending = v


class CycleSim:
    """The golden model, one clock cycle per :meth:`step` (so a test can close a loop with a model of
    whatever is connected to the pins).

    Input pins reach the design through the two flip-flops of a synchroniser (every pin comes from outside
    the FPGA): in cycle k the design sees the pin's level of cycle k-2 (before that, the pin's ``init``).  An
    open-drain pin's level is the AND of its own drive and what the other devices on the line give it.

    `fn` may also be a system of concurrent processes (siliconize/procs.py): every process advances one ``yield`` per
    cycle, then the channels take the clock edge.  ``trace=True`` records, per cycle, what each process's
    compiled core sees and outputs (:attr:`trace`: [[(input row, output row) per process] per cycle])."""

    def __init__(self, fn, clock_hz: float | None = None, trace: bool = False):
        self.fn, self.hz = fn, int(clock_hz) if clock_hz else None
        self.specs = pin_specs(fn)
        self.ins, self.outs = input_pins(self.specs), output_pins(self.specs)
        self.pins = {n: Pin(n, t) for n, t in self.specs}
        self.hist = {n: [t.init, t.init] for n, t in self.ins}        # the synchroniser: levels of k-2, k-1
        self.procs = None               # [(generator or None once it halted, its function, {parameter: pin})]
        self.channels = []
        self.trace = [] if trace else None

    def _run(self):
        from . import procs

        with clocked(self.hz):
            if self.procs is None:
                made = self.fn(*[self.pins[n] for n, _ in self.specs])
                if inspect.isgenerator(made):
                    self.procs = [(made, self.fn, self.pins)]
                else:
                    self.procs = procs.elaborate(made, self.fn.__name__)
                    self.channels = procs.channels_of(self.procs)
            if self.trace is not None:
                self.trace.append([procs.core_row(f, bound) for _, f, bound in self.procs])
            for i, (gen, f, bound) in enumerate(self.procs):
                if gen is not None:
                    try:
                        next(gen)
                    except StopIteration:
                        self.procs[i] = (None, f, bound)
            for ch in self.channels:
                ch.clock()

    def outputs(self) -> tuple[int, ...]:
        """The output pins' values during the coming cycle (what `step` will return), to wire designs together."""
        return tuple(self.pins[n].drive for n, _ in self.outs)

    def step(self, row) -> tuple[int, ...]:
        """One clock cycle with input row `row` (one value per input pin, in parameter order: an ``In`` pin's
        level, or for an open-drain pin the level the *other* devices give the line: 1 = released, 0 = low).
        Returns the output pins' values during this cycle (an open-drain pin: its drive value, 1 = released)."""
        row = tuple(row)
        if len(row) != len(self.ins):
            raise ValueError(f"{self.fn.__name__} has {len(self.ins)} input pin(s) "
                             f"({', '.join(n for n, _ in self.ins)}), got {len(row)} value(s) in a cycle")
        outs = self.outputs()
        for (n, t), v in zip(self.ins, row):
            if not t.typ.fits(v):
                raise ValueError(f"{v} does not fit input pin {n}: {t.typ}")
            self.pins[n].seen = self.hist[n][0]
        self._run()
        for (n, t), v in zip(self.ins, row):
            level = v if t.kind == "in" else v & self.pins[n].drive      # open drain: the wired AND
            self.hist[n] = [self.hist[n][1], level]
        for n, _ in self.outs:
            self.pins[n].drive = self.pins[n].pending
        return outs


def core_rows(specs, rows, outs) -> list[tuple[int, ...]]:
    """The element stream the compiled core (``graph.run_stream``) sees for input `rows`: every input pin delayed
    by the synchroniser (open drain: the line, the AND with the design's own drive, taken from the model's
    output rows `outs`)."""
    ins, out_names = input_pins(specs), [n for n, _ in output_pins(specs)]
    cols = []
    for j, (n, t) in enumerate(ins):
        col = [r[j] if t.kind == "in" else r[j] & o[out_names.index(n)] for r, o in zip(rows, outs)]
        cols.append([t.init, t.init] + col)
    return [tuple(c[k] for c in cols) or (0,) for k in range(len(rows))]


def run_cycles(fn, inputs, clock_hz: float | None = None) -> list[tuple[int, ...]]:
    """The golden model: run the generator `fn` for ``len(inputs)`` clock cycles (see :class:`CycleSim`);
    one output row per cycle."""
    sim = CycleSim(fn, clock_hz)
    return [sim.step(row) for row in inputs]


# ---------------------------------------------------------------------------------------------
# Generator -> state machine (a rewrite of the AST into a stream function)
# ---------------------------------------------------------------------------------------------
class _Block:
    def __init__(self, bid: int):
        self.id = bid
        self.stmts: list[ast.stmt] = []
        self.term = None      # ("goto", b) | ("branch", cond, bt, bf) | ("yield", b) (also: halt)
        self.line = 0
        self.pinned = False   # never merged into its predecessor (a loop's test block must have no statements)


def _has(node, types) -> bool:
    return any(isinstance(n, types) for n in ast.walk(node) if not isinstance(n, (ast.FunctionDef, ast.Lambda)))


def _complex(stmt) -> bool:
    """Does the statement need control-flow splitting (a yield or a jump inside)?"""
    return _has(stmt, (ast.Yield, ast.YieldFrom, ast.Break, ast.Continue, ast.Return))


class _Cfg:
    """The control-flow graph of the statements after the prelude: basic blocks that end in a ``yield``
    (the cycle boundary), a jump or a two-way branch."""

    def __init__(self, c, consts: dict, pins_for):
        self.c = c
        self.consts = consts
        self.pins_for = pins_for        # alias dict -> the _Pins transformer for an inlined helper
        self.blocks: list[_Block] = []
        self.counters = 0
        self.inlines = 0
        self.returns: list = []         # (exit block, result variable) of the helpers being inlined
        self.calling: list[str] = []
        self.scopes: list[dict] = [vars(c.module)]

    def new(self, line=0) -> _Block:
        b = _Block(len(self.blocks))
        b.line = line
        self.blocks.append(b)
        return b

    def try_const(self, expr, extra=None):
        """The int value of a compile-time constant expression, else None."""
        try:
            v = eval(compile(ast.fix_missing_locations(ast.Expression(copy.deepcopy(expr))), "<constant>", "eval"),
                     {**self.consts, **(extra or {})})
        except Exception:  # noqa: BLE001
            return None
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    def helper(self, name: str):
        """(the FunctionDef, the globals of its module) of a generator function of this file or imported by it."""
        scope = self.scopes[-1]                 # the globals of the function being inlined (the program's, at first)
        fdef = self.c.functions.get(name) if scope is vars(self.c.module) else None
        if fdef is not None:
            return fdef, scope
        fn = scope.get(name)
        if not inspect.isgeneratorfunction(fn):
            return None, {}
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        ast.increment_lineno(tree, fn.__code__.co_firstlineno - 1)     # the lines of its own file
        tree.body[0].src_file = Path(inspect.getsourcefile(fn)).name
        return tree.body[0], fn.__globals__

    def const_int(self, expr, where) -> int:
        v = self.try_const(expr)
        if v is None:
            raise self.c.error("the bounds of a `for` loop that contains a yield must be compile-time constants "
                               "(literals, module constants, values computed before the first statement that reads "
                               "a pin)", where)
        return v

    def lower(self, stmts, cur: _Block | None, loop) -> _Block | None:
        """Append `stmts` to the open block `cur`; returns the open block after them (None: control left)."""
        for s in stmts:
            if cur is None:
                return None
            cur = self.stmt(s, cur, loop)
        return cur

    def stmt(self, s, cur, loop):
        c = self.c
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Yield):
            if s.value.value is not None:
                raise c.error("a cycle-level `yield` has no value: write pin.value = ... before it", s)
            nxt = self.new(s.lineno)
            cur.term = ("yield", nxt)
            return nxt
        if isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)):
            return cur
        call = _yield_from(s)
        if call is not None:
            return self.inline(*call, cur, s)
        if isinstance(s, ast.Return):
            if self.returns:                       # `return` of an inlined helper
                exit_, var = self.returns[-1]
                if s.value is not None:
                    cur.stmts.append(_mk(ast.Assign(targets=[ast.Name(var, ast.Store())], value=s.value), s))
                cur.term = ("goto", exit_)
                return None
            if s.value is not None:
                raise c.error("a cycle-level generator returns nothing", s)
            halt = self.new(s.lineno)
            cur.term = ("goto", halt)
            halt.term = ("yield", halt)
            return None
        if isinstance(s, ast.Break) or isinstance(s, ast.Continue):
            if loop is None:
                raise c.error(f"`{type(s).__name__.lower()}` outside a loop", s)
            cur.term = ("goto", loop[0] if isinstance(s, ast.Break) else loop[1])
            return None
        if not _complex(s):
            cur.stmts.append(s)
            return cur
        if isinstance(s, ast.If):
            bt, bf, join = self.new(s.lineno), self.new(s.lineno), self.new(s.lineno)
            cur.term = ("branch", s.test, bt, bf)
            for body, entry in ((s.body, bt), (s.orelse, bf)):
                end = self.lower(body, entry, loop)
                if end is not None:
                    end.term = ("goto", join)
            return join
        if isinstance(s, ast.While):
            if s.orelse:
                raise c.error("while/else is not supported in a cycle-level generator", s)
            head, body, exit_ = self.new(s.lineno), self.new(s.lineno), self.new(s.lineno)
            cur.term = ("goto", head)
            if isinstance(s.test, ast.Constant) and s.test.value:
                head.term = ("goto", body)
            else:
                head.term = ("branch", s.test, body, exit_)
            end = self.lower(s.body, body, (exit_, head))
            if end is not None:
                end.term = ("goto", head)
            return exit_
        if isinstance(s, ast.For):
            return self.for_range(s, cur)
        raise c.error(f"{type(s).__name__} containing a yield is not supported in a cycle-level generator "
                      "(use if / while / for ... in range(...))", s)

    def inline(self, call: ast.Call, target, cur: _Block, where):
        """`[x =] yield from helper(args)`: the helper's body is expanded here, its variables renamed.  An argument
        that is a pin is aliased to it, a compile-time constant replaces the parameter, anything else is copied
        into a variable first."""
        c = self.c
        fdef, glob = self.helper(call.func.id)
        if fdef is None or not _has(fdef, (ast.Yield, ast.YieldFrom)):
            raise c.error(f"`yield from {call.func.id}(...)`: that is not a generator function", where)
        if call.func.id in self.calling:
            raise c.error(f"{call.func.id} calls itself: recursion cannot become hardware", where)
        a = fdef.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.defaults or len(a.args) != len(call.args):
            raise c.error(f"`yield from {fdef.name}(...)` needs exactly {len(a.args)} plain argument(s)", where)
        self.inlines += 1
        tag = f"cy_h{self.inlines}_"
        body = [st for st in copy.deepcopy(fdef.body) if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant))]
        stored = set(_stored_names(body))
        alias, mapping = {}, {}
        for p, arg in zip([x.arg for x in a.args], call.args):
            value = self.try_const(arg) if p not in stored else None
            if isinstance(arg, ast.Name) and arg.id in self.pins_for({}).kinds:
                alias[p] = arg.id
            elif value is not None:
                mapping[p] = ast.Constant(value)
            else:
                cur.stmts.append(_mk(ast.Assign(targets=[ast.Name(tag + p, ast.Store())], value=arg), where))
                mapping[p] = ast.Name(tag + p)
        for n in stored:
            mapping.setdefault(n, ast.Name(tag + n))
        pins = self.pins_for(alias)
        body = [pins.visit(_Rename(mapping).visit(st)) for st in body]
        # the integer constants of the helper's own module (it may come from another file) become literals
        used = {n.id for st in body for n in ast.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        consts = {k: glob[k] for k in used if isinstance(glob.get(k), int) and not isinstance(glob.get(k), bool)}
        if consts:
            rename = _Rename({k: ast.Constant(v) for k, v in consts.items()})
            body = [rename.visit(st) for st in body]
        # like the program's own prelude: leading `name = <constant>` statements are compile-time constants
        fold: dict = {}
        while body and isinstance(body[0], ast.Assign) and len(body[0].targets) == 1 \
                and isinstance(body[0].targets[0], ast.Name) and not _touches_pins(body[0]):     # (`pin.value = 1` is not one)
            name = body[0].targets[0].id
            v = self.try_const(body[0].value, fold)
            if v is None or name in _stored_names(body[1:]):
                break
            fold[name] = v
            body.pop(0)
        if fold:
            rename = _Rename({k: ast.Constant(v) for k, v in fold.items()})
            body = [rename.visit(st) for st in body]
        # the helper's code implements its own lines and the call (Compiler.here reads `src_refs`)
        file, call_src = getattr(fdef, "src_file", c.path.name), c.here(where)
        for st in body:
            for n in ast.walk(st):
                if getattr(n, "lineno", None) is not None:
                    n.src_refs = ir.merge_src(call_src, ((file, n.lineno),))
        exit_, var = self.new(where.lineno), tag + "ret"
        self.returns.append((exit_, var))
        self.calling.append(call.func.id)
        self.scopes.append(glob)
        end = self.lower(body, cur, None)
        self.scopes.pop()
        self.calling.pop()
        self.returns.pop()
        if end is not None:
            end.term = ("goto", exit_)
        if target is not None:
            exit_.stmts.append(_mk(ast.Assign(targets=[target], value=_name(var)), where))
        return exit_

    def for_range(self, s: ast.For, cur: _Block):
        c = self.c
        it = s.iter
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                and 1 <= len(it.args) <= 3 and not it.keywords) or s.orelse:
            raise c.error("a `for` loop with a yield must be `for name in range(...)`", s)
        vals = [self.const_int(a, s) for a in it.args]
        start, stop, step = (0, vals[0], 1) if len(vals) == 1 else (vals[0], vals[1], vals[2] if len(vals) == 3 else 1)
        if step == 0:
            raise c.error("range() step must not be zero", s)
        r = range(start, stop, step)
        if not r:                       # an empty loop: nothing to do (and no path around its body)
            return cur
        self.counters += 1
        ctr = f"cy_for{self.counters}"            # one counter per loop (a variable shared by several loops would
        #                                           defeat the range analysis); the loop variable is a copy
        body, step_b, inc, exit_ = (self.new(s.lineno) for _ in range(4))
        step_b.pinned = True
        cur.stmts.append(_mk(ast.Assign(targets=[ast.Name(ctr, ast.Store())], value=ast.Constant(start)), s))
        cur.term = ("goto", body)       # at least one iteration: the first test is not needed
        body.stmts.append(_mk(ast.Assign(targets=[copy.deepcopy(s.target)], value=ast.Name(ctr, ast.Load())), s))
        end = self.lower(s.body, body, (exit_, step_b))
        if end is not None:
            end.term = ("goto", step_b)
        # another iteration follows if ctr + step is still in the range; the increment happens only then, which
        # is the visibly bounded counter form (`if ctr < k: ctr += step`) that the range analysis proves
        test = ast.Compare(left=ast.Name(ctr, ast.Load()), ops=[ast.Lt() if step > 0 else ast.Gt()],
                           comparators=[ast.Constant(stop - step)])
        step_b.term = ("branch", _mk(test, s), inc, exit_)
        inc.stmts.append(_mk(ast.Assign(targets=[ast.Name(ctr, ast.Store())], value=ast.BinOp(
            ast.Name(ctr, ast.Load()), ast.Add(), ast.Constant(step))), s))
        inc.term = ("goto", body)
        return exit_


def _mk(node, like):
    if hasattr(like, "src_refs"):
        node.src_refs = like.src_refs
    return ast.copy_location(node, like)


def _yield_from(s):
    """(call, target name or None) if the statement is `yield from f(...)` or `x = yield from f(...)`."""
    if isinstance(s, ast.Expr) and isinstance(s.value, ast.YieldFrom):
        return s.value.value, None
    if isinstance(s, ast.Assign) and isinstance(s.value, ast.YieldFrom) and len(s.targets) == 1 \
            and isinstance(s.targets[0], ast.Name):
        return s.value.value, s.targets[0]
    return None


def _successors(b: _Block, yields: bool = True):
    t = b.term
    if t is None:
        return []
    if t[0] == "goto":
        return [t[1]]
    if t[0] == "branch":
        return [t[2], t[3]]
    return [t[1]] if yields else []


def _simplify(blocks: list[_Block]) -> list[_Block]:
    """The reachable blocks, with a block merged into its only predecessor when that ends in a plain jump."""
    reach, stack = {}, [blocks[0]]
    while stack:
        b = stack.pop()
        if b.id not in reach:
            reach[b.id] = b
            stack.extend(_successors(b))
    changed = True
    while changed:
        changed = False
        preds: dict[int, int] = {}
        resume: set[int] = {0}
        for b in reach.values():
            for s in _successors(b):
                preds[s.id] = preds.get(s.id, 0) + 1
            if b.term[0] == "yield":
                resume.add(b.term[1].id)
        for b in list(reach.values()):
            if b.id in reach and b.term[0] == "goto":
                t = b.term[1]
                if t is not b and preds.get(t.id) == 1 and t.id not in resume and not t.pinned:
                    b.stmts += t.stmts
                    b.term = t.term
                    del reach[t.id]
                    changed = True
                    break
    return list(reach.values())


def _topological(blocks: list[_Block], c, fdef) -> list[_Block]:
    """Order in which the blocks run within one cycle (edges that do not cross a yield); a cycle in that
    graph is a loop that can spin without ever waiting for a clock."""
    by_id = {b.id: b for b in blocks}
    state: dict[int, int] = {}
    order: list[_Block] = []

    def visit(b):
        state[b.id] = 1
        for s in _successors(b, yields=False):
            if state.get(s.id) == 1:
                line = next((x.line for x in (b, s) if x.line), fdef.lineno)
                raise c.error("a loop without a `yield` on some path through its body: every iteration of a "
                              "loop must wait for at least one clock cycle (add a `yield`)",
                              ast.Pass(lineno=line, col_offset=0, end_lineno=line, end_col_offset=0))
            if s.id not in state:
                visit(by_id[s.id])
        state[b.id] = 2
        order.append(b)

    import sys

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10 * len(blocks) + 1000))
    try:
        for b in blocks:
            if b.id not in state:
                visit(b)
    finally:
        sys.setrecursionlimit(old)
    return order[::-1]


class _Pins(ast.NodeTransformer):
    """Pin accesses become plain variables: reads of ``p.value`` -> the input / the output register,
    writes -> the pending value; ``clock_hz()`` -> the clock as a constant.  `alias` maps the parameter names of
    an inlined helper to the pins that were passed for them."""

    def __init__(self, c, specs, hz, alias=None):
        self.c, self.hz = c, hz
        self.kinds = {n: t.kind for n, t in specs}
        self.alias = alias or {}

    def _actual(self, name):
        return self.alias.get(name, name)

    def _is_pin(self, name):
        return self._actual(name) in self.kinds

    def _pin(self, node):
        if isinstance(node, ast.Attribute) and node.attr == "value" and isinstance(node.value, ast.Name) \
                and self._is_pin(node.value.id):
            return self._actual(node.value.id)
        return None

    def visit_Attribute(self, node):
        p = self._pin(node)
        if p is None:
            self.generic_visit(node)
            return node
        kind = self.kinds[p]
        if isinstance(node.ctx, ast.Store):
            if kind == "in":
                raise self.c.error(f"{p} is an input pin: it cannot be written", node)
            return _mk(ast.Name(f"cy_n_{p}", ast.Store()), node)
        return _mk(ast.Name(f"cy_i_{p}" if kind != "out" else f"cy_o_{p}", ast.Load()), node)

    def visit_Name(self, node):
        if self._is_pin(node.id):
            raise self.c.error(f"pin {node.id!r} can only be used as {node.id}.value (or passed to a helper "
                               "generator: `yield from helper(pin)`)", node)
        return node

    def visit_AugAssign(self, node):
        p = self._pin(node.target)
        if p is None:
            return self.generic_visit(node)
        if self.kinds[p] == "in":
            raise self.c.error(f"{p} is an input pin: it cannot be written", node)
        read = ast.Name(f"cy_i_{p}" if self.kinds[p] == "od" else f"cy_o_{p}", ast.Load())
        return _mk(ast.Assign(targets=[_mk(ast.Name(f"cy_n_{p}", ast.Store()), node)],
                              value=_mk(ast.BinOp(read, node.op, self.visit(node.value)), node)), node)

    def visit_YieldFrom(self, node):
        call = node.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.keywords):
            raise self.c.error("`yield from` calls a generator function of this file: `yield from helper(a, b)`", node)
        # a pin passed on is renamed to the real pin; the other arguments are ordinary expressions
        args = [_mk(ast.Name(self._actual(a.id), ast.Load()), a) if isinstance(a, ast.Name) and self._is_pin(a.id)
                else self.visit(a) for a in call.args]
        return _mk(ast.YieldFrom(_mk(ast.Call(call.func, args, []), call)), node)

    def visit_Call(self, node):
        f = node.func
        if (isinstance(f, ast.Name) and f.id == "clock_hz") or (isinstance(f, ast.Attribute) and f.attr == "clock_hz"):
            if node.args or node.keywords:
                raise self.c.error("clock_hz() takes no arguments", node)
            return _mk(ast.Constant(self.hz), node)
        return self.generic_visit(node)


class _Rename(ast.NodeTransformer):
    """Rename the local variables of an inlined helper (and put constant arguments in place of its parameters)."""

    def __init__(self, mapping: dict):
        self.mapping = mapping

    def visit_Name(self, node):
        r = self.mapping.get(node.id)
        if r is None:
            return node
        return _mk(ast.Name(r.id, node.ctx) if isinstance(r, ast.Name) else copy.copy(r), node)


def _reads_pins(node) -> bool:
    return any(isinstance(n, ast.Name) and n.id.startswith("cy_") for n in ast.walk(node))


def _touches_pins(node) -> bool:
    """Reads or writes a pin (the renamed locals of an inlined helper start with ``cy_h`` and are not pins)."""
    return any(isinstance(n, ast.Name) and n.id.startswith(("cy_i_", "cy_o_", "cy_n_")) for n in ast.walk(node))


def _stored_names(stmts) -> list[str]:
    names: list[str] = []
    for s in stmts:
        for n in ast.walk(s):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in names:
                names.append(n.id)
    return names


def _name(n, ctx=None):
    return ast.Name(n, ctx or ast.Load())


def _assign(name, value, like):
    return _mk(ast.Assign(targets=[_name(name, ast.Store())], value=value), like)


def _tuple_of(items):
    return items[0] if len(items) == 1 else ast.Tuple(elts=items, ctx=ast.Load())


def transform(c, fdef: ast.FunctionDef, top: str, specs, clock_hz_: int):
    """The cycle-level generator `fdef` as a stream function ``<top>_core(cy_in: Stream[...]) -> Stream[...]``
    (its AST), plus the annotations to compile it with."""
    from .stream import Stream

    for n in ast.walk(fdef):
        if isinstance(n, ast.Name) and n.id.startswith("cy_"):
            raise c.error("names starting with `cy_` are reserved for the compiler", n)
    pins_for = lambda alias: _Pins(c, specs, clock_hz_, alias)  # noqa: E731
    body = [pins_for({}).visit(copy.deepcopy(s)) for s in fdef.body]
    if not any(_has(s, (ast.Yield, ast.YieldFrom)) for s in body):
        raise c.error("a cycle-level generator needs at least one `yield` (one per clock cycle)", fdef)
    for s in body:
        if _has(s, (ast.Try, ast.With, ast.Lambda)):
            bad = next(n for n in ast.walk(s) if isinstance(n, (ast.Try, ast.With, ast.Lambda)))
            raise c.error(f"{type(bad).__name__} is not supported in a cycle-level generator", bad)
    # prelude: leading plain statements that read no pin (compile-time constants / initial values)
    k = 0
    while k < len(body) and isinstance(body[k], (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Pass, ast.Expr)) \
            and not _reads_pins(body[k]) and not _has(body[k], (ast.Yield, ast.YieldFrom)):
        k += 1
    prelude, rest = body[:k], body[k:]
    consts = _prelude_constants(c, prelude, rest)
    cfg = _Cfg(c, consts, pins_for)
    entry = cfg.new(fdef.lineno)
    end = cfg.lower(rest, entry, None)
    if end is not None:            # falling off the end halts the design
        halt = cfg.new(fdef.body[-1].lineno)
        end.term = ("goto", halt)
        halt.term = ("yield", halt)
    blocks = _simplify(cfg.blocks)
    order = _topological(blocks, c, fdef)
    index = {b.id: i for i, b in enumerate(sorted(blocks, key=lambda b: b.id))}

    ins, outs = input_pins(specs), output_pins(specs)
    like = fdef
    names_prelude = set(_stored_names(prelude))
    state_vars = [n for n in _stored_names([s for b in blocks for s in b.stmts])
                  if n not in names_prelude and not n.startswith("cy_n_")]
    pre = list(prelude)
    pre.append(_assign("cy_pc", ast.Constant(index[entry.id]), like))
    for n, t in outs:
        pre.append(_assign(f"cy_o_{n}", ast.Constant(t.init), like))
    pre += [_assign(n, ast.Constant(0), like) for n in state_vars]      # every variable is a register, 0 at reset

    loop_body: list = [_mk(ast.Expr(ast.Yield(_tuple_of([_name(f"cy_o_{n}") for n, _ in outs]))), like)]
    loop_body += [_assign(f"cy_n_{n}", _name(f"cy_o_{n}"), like) for n, _ in outs]
    loop_body.append(_assign("cy_pcn", _name("cy_pc"), like))
    # activation of every block: resumed at its cycle start, or reached by a jump from an active block; the two
    # edges of a branch are computed together, right after the block, from the values its statements left
    incoming: dict[int, list] = {b.id: [] for b in blocks}
    resume = {entry.id} | {b.term[1].id for b in blocks if b.term[0] == "yield"}
    for b in blocks:
        i = index[b.id]
        t = b.term
        if t[0] == "goto":
            incoming[t[1].id].append(_name(f"cy_a{i}"))
        elif t[0] == "branch":
            incoming[t[2].id].append(_name(f"cy_et{i}"))
            incoming[t[3].id].append(_name(f"cy_ef{i}"))
    for b in order:
        i = index[b.id]
        terms = list(incoming[b.id])
        if b.id in resume:
            terms.insert(0, ast.Compare(_name("cy_pc"), [ast.Eq()], [ast.Constant(i)]))
        act = terms[0] if len(terms) == 1 else ast.BoolOp(ast.Or(), terms)
        loop_body.append(_assign(f"cy_a{i}", _mk(act, like), like))
        inner = list(b.stmts)
        t = b.term
        if t[0] == "yield":
            inner.append(_assign("cy_pcn", ast.Constant(index[t[1].id]), like))
        if inner:
            loop_body.append(_mk(ast.If(test=_name(f"cy_a{i}"), body=inner, orelse=[]), b.stmts[0] if b.stmts else like))
        if t[0] == "branch":     # (as a conjunction with the flag, so that the range analysis sees the guard)
            cond = t[1]
            loop_body.append(_assign(f"cy_et{i}", ast.BoolOp(ast.And(), [_name(f"cy_a{i}"), copy.deepcopy(cond)]), cond))
            loop_body.append(_assign(f"cy_ef{i}", ast.BoolOp(ast.And(), [
                _name(f"cy_a{i}"), ast.UnaryOp(ast.Not(), copy.deepcopy(cond))]), cond))
    loop_body.append(_assign("cy_pc", _name("cy_pcn"), like))
    loop_body += [_assign(f"cy_o_{n}", _name(f"cy_n_{n}"), like) for n, _ in outs]

    targets = [_name(f"cy_i_{n}", ast.Store()) for n, _ in ins] or [_name("cy_none", ast.Store())]
    target = targets[0] if len(targets) == 1 else ast.Tuple(elts=targets, ctx=ast.Store())
    loop = _mk(ast.For(target=target, iter=_name("cy_in"), body=loop_body, orelse=[]), like)
    core = ast.FunctionDef(name=f"{top}_core", args=ast.arguments(posonlyargs=[], args=[ast.arg("cy_in")],
                                                                   kwonlyargs=[], kw_defaults=[], defaults=[]),
                           body=pre + [loop], decorator_list=[], returns=None)
    ast.copy_location(core, fdef)
    _inherit_src_refs(core)
    ast.fix_missing_locations(core)
    elem_in = tuple(t.typ for _, t in ins) or (UInt[1],)
    elem_out = tuple(t.typ for _, t in outs)
    if not elem_out:
        raise c.error("a cycle-level design needs at least one output pin", fdef)
    ann = {"cy_in": Stream[elem_in[0] if len(elem_in) == 1 else tuple[elem_in]],
           "return": Stream[elem_out[0] if len(elem_out) == 1 else tuple[elem_out]]}
    return core, ann


def _inherit_src_refs(node, refs=None):
    """Nodes built without a location inside code with `src_refs` (an inlined helper) implement the same lines (as
    `ast.fix_missing_locations` gives them its line numbers)."""
    if isinstance(node, (ast.expr_context, ast.operator, ast.boolop, ast.unaryop, ast.cmpop)):
        return                         # (shared singletons, never lowered on their own)
    if getattr(node, "lineno", None) is None and refs is not None and not hasattr(node, "src_refs"):
        node.src_refs = refs
    refs = getattr(node, "src_refs", None) if getattr(node, "lineno", None) is not None else refs
    for child in ast.iter_child_nodes(node):
        _inherit_src_refs(child, refs)


def _prelude_constants(c, prelude, rest) -> dict:
    """The module's globals plus the prelude's variables that nothing changes later: the compile-time constants
    (bounds of ``for`` loops, arguments of helpers)."""
    env = dict(vars(c.module))
    changed = set(_stored_names(rest))
    try:
        exec(compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(prelude), type_ignores=[])),
                     "<prelude>", "exec"), env)
    except Exception:  # noqa: BLE001 - not evaluable here: the frontend reports the real problem
        pass
    return {k: v for k, v in env.items() if k not in changed}


# ---------------------------------------------------------------------------------------------
# The compiled design
# ---------------------------------------------------------------------------------------------
def make_graph(sg, top: str, specs, clock_hz_: int):
    """Wrap the compiled stream core `sg` as a cycle-level design (see :class:`CycleGraph`)."""
    from .stream import StreamGraph

    class CycleGraph(StreamGraph):
        is_cycle = True

        @property
        def clock(self):                 # never pipelined: the outputs are registers, a cycle is a cycle
            return None

        @clock.setter
        def clock(self, _value):
            pass

    g = CycleGraph.__new__(CycleGraph)
    g.__dict__.update(sg.__dict__)
    g.top, g.specs, g.clock_hz = top, specs, clock_hz_
    return g


def compile_cycle(c, fdef: ast.FunctionDef, top: str, annotations: dict, clock_mhz: float | None):
    from .stream import compile_stream

    specs = []
    for a in fdef.args.args:
        if not isinstance(annotations.get(a.arg), PinType):
            raise c.error(f"parameter {a.arg!r} of a cycle-level generator must be a pin: In[T], Out[T] or OpenDrain", a)
        specs.append((a.arg, annotations[a.arg]))
    if "return" in annotations:
        raise c.error("a cycle-level generator has no return annotation", fdef)
    hz = int(round((clock_mhz or 50.0) * 1e6))
    if not _has(fdef, (ast.Yield, ast.YieldFrom)) and any(isinstance(n, ast.Return) and n.value is not None
                                                          for n in ast.walk(fdef)):
        from .procs import compile_system           # no yield, returns its processes: concurrent processes

        return compile_system(c, fdef, top, specs, clock_mhz, hz)
    core, ann = transform(c, fdef, top, specs, hz)
    sg = compile_stream(c, core, f"{top}_core", ann, min_rounds=64)    # (counters of state machines)
    g = make_graph(sg, top, specs, hz)
    check_output_ranges(c, g, fdef)
    return g


# ---------------------------------------------------------------------------------------------
# Verilog: the pin top level, a testbench from the Python model
# ---------------------------------------------------------------------------------------------
def pname(n: str) -> str:
    """The Verilog port name of a plain pin (a name that is a reserved word gets an underscore)."""
    return verilog_name(n)


def pin_ports(specs):
    """[(Verilog port name, direction, HWType, spec name)] of the design's top level."""
    ports = []
    for n, t in specs:
        if t.kind == "in":
            ports.append((pname(n), "input", t.typ, n))
        elif t.kind == "out":
            ports.append((pname(n), "output", t.typ, n))
        else:
            ports.append((f"{n}_i", "input", t.typ, n))
            ports.append((f"{n}_low", "output", t.typ, n))
    return ports


def output_source(g, i: int):
    """What drives output pin number `i` (of output_pins): ("const", value) or ("reg", the StateReg)."""
    v = g.slots[0].values[i]
    if v.is_const:
        return "const", v.attrs["value"]
    for r in g.state:
        if r.node is v:
            return "reg", r
    raise AssertionError(f"internal error: output {i} of {g.top} is not a register")


def top_ports(specs) -> list[tuple[str, str, HWType | None]]:
    """[(Verilog port name, direction, HWType or None)] of the pin top level: ``clk``, ``rst``, then the pins."""
    return [("clk", "input", None), ("rst", "input", None)] + [(n, d, t) for n, d, t, _ in pin_ports(specs)]


def port_decls(ports) -> list[str]:
    from .verilog import decl

    return [f"    {d:<6} wire {decl(t) + ' ' if t else ''}{n}" for n, d, t in ports]


@srcmap.emitter
def emit_cycle(g, source: str = "", internal=frozenset()) -> str:
    """Verilog of a cycle-level design: the combinational register update `<top>_core_next_comb` and the pin
    top level `<top>` with ports ``clk, rst`` and one port per pin (an open-drain pin ``p``: input ``p_i``, the
    line level, and output ``p_low``, 1 = pull the line low).  Every output is a register: the design's
    outputs never depend combinationally on its inputs.  The input pins in `internal` come from another process
    of the same design (siliconize/procs.py): same clock, so no synchroniser.  A system of processes: see procs.py."""
    if getattr(g, "processes", None) is not None:
        from .procs import emit_system

        return emit_system(g, source)
    from . import __version__
    from .stream import state_register_lines
    from .verilog import Namer, VerilogEmitter, decl, signed_literal

    ins, outs = input_pins(g.specs), output_pins(g.specs)
    ports = top_ports(g.specs)
    nm = Namer([n for n, _, _ in ports] + [f"{n}_{x}" for n, _ in ins for x in ("meta", "sync")])
    head = f"// Generated by siliconize {__version__} from {source or g.top}\n" \
           "// Do not edit by hand: change the Python source and recompile.\n"
    parts = [head]
    if g.state:
        em = VerilogEmitter(g.next_graph, source)
        parts.append("`default_nettype none\n// Register update of one clock cycle (must fit one clock period).\n"
                     + "\n".join(em.emit_comb()) + "\n`default_nettype wire\n")
    decls = port_decls(ports)
    srcs = [pname(n) if n in internal else f"{n}_sync" for n, _ in ins] or ["1'b0"]      # (no input pin: a dummy field)
    reg_names = {r.name: nm.fresh(r.name) for r in g.state}
    nxt_names = {r.name: nm.fresh(r.name.removesuffix("_q") + "_n") for r in g.state}
    L = [f"// Pin top level of the cycle-level design `{g.top}` (siliconize/cycle.py): one clock cycle per `yield`;",
         "// outputs are registers, an open-drain pin is split into its line input (_i) and its pull-low output (_low).",
         "`default_nettype none",
         "/* verilator lint_off WIDTHTRUNC */",
         "/* verilator lint_off WIDTHEXPAND */",
         f"module {verilog_name(g.top)} (", ",\n".join(decls), ");"]
    for n, t in [(n, t) for n, t in ins if n not in internal]:   # from outside: two flip-flops against metastability
        raw = pname(n) if t.kind == "in" else f"{n}_i"
        L += [f"    // {n}: two-flip-flop synchroniser (the design sees the level of two cycles ago)",
              f"    reg  {decl(t.typ)} {n}_meta, {n}_sync;",
              "    always @(posedge clk) begin",
              "        if (rst) begin",
              f"            {n}_meta <= {signed_literal(t.init)};",
              f"            {n}_sync <= {signed_literal(t.init)};",
              "        end else begin",
              f"            {n}_meta <= {raw};",
              f"            {n}_sync <= {n}_meta;",
              "        end",
              "    end"]
    if g.state:
        L += state_register_lines(g, reg_names, nxt_names, srcs, "rst")
    for i, (n, t) in enumerate(outs):
        kind, v = output_source(g, i)
        val = signed_literal(v) if kind == "const" else reg_names[v.name]
        if t.kind == "out":
            L.append(f"    assign {pname(n)} = {val};")
        else:
            L.append(f"    assign {n}_low = ~{val};")
    L += ["endmodule", "/* verilator lint_on WIDTHEXPAND */", "/* verilator lint_on WIDTHTRUNC */",
          "`default_nettype wire"]
    parts.append("\n".join(L) + "\n")
    return "\n".join(parts)


def check_output_ranges(c, g, fdef):
    """Every output register's proven range must lie inside its pin's type (the Python model raises otherwise)."""
    for i, (n, t) in enumerate(output_pins(g.specs)):
        v = g.slots[0].values[i]
        if not (t.typ.min <= v.lo and v.hi <= t.typ.max):
            raise c.error(f"the value written to pin {n!r} can reach [{v.lo}, {v.hi}], outside {t.typ}: "
                          "reduce it explicitly (e.g. `& 255`, `% 10`) or widen the pin type", fdef)


def cycle_inputs(g, count: int = 2000, seed: int = 1, favourites: dict | None = None) -> list[tuple[int, ...]]:
    """Random per-cycle input rows that change slowly (a new value every few cycles, like a real signal), so
    that protocols see several cycles of the same input.  `favourites` ({bit width: values}) are also drawn
    for the inputs of that width (siliconize/stimulus.py: the addresses of the I2C targets on the bus)."""
    rng = random.Random(seed)
    ins = input_pins(g.specs)
    rows, cur, hold = [], [0] * len(ins), [0] * len(ins)
    for _ in range(count):
        for i, (_, t) in enumerate(ins):
            if hold[i] == 0:
                cur[i] = rng.choice([t.typ.min, t.typ.max, 0, 1 if t.typ.max > 0 else 0, rng.randint(t.typ.min, t.typ.max),
                                     *(favourites or {}).get(t.typ.width, [])])
                hold[i] = rng.choice([1, 2, 5, 17, 60, 200])
            hold[i] -= 1
        rows.append(tuple(cur))
    return rows


def cycle_vectors(g, inputs, outputs) -> tuple[str, str]:
    """($readmemh text of the input rows, of the expected output rows), one per clock cycle."""
    it = [t.typ for _, t in input_pins(g.specs)] or [UInt[1]]
    ot = [t.typ for _, t in output_pins(g.specs)]

    def hexs(rows, types):
        w = (sum(t.width for t in types) + 3) // 4
        return "\n".join(f"{pack_fields(r if r else (0,), types):0{w}x}" for r in rows) + "\n"

    return hexs(inputs, it), hexs(outputs, ot)


def emit_cycle_testbench(g, n: int, in_file: str, out_file: str) -> str:
    """Self-checking testbench: after reset it applies one input row per clock cycle and compares every
    output of the design with the Python model's, in every cycle (open-drain lines resolve like Python:
    the line is low when the design or the testbench's `ext_` side pulls it low)."""
    from .verilog import decl

    ins, outs = input_pins(g.specs), output_pins(g.specs)
    it = [t.typ for _, t in ins] or [UInt[1]]
    ot = [t.typ for _, t in outs]
    iw, ow = sum(t.width for t in it), sum(t.width for t in ot)
    islices = [f"[{hi}:{lo}]" for hi, lo in field_slices([t.width for t in it], iw - 1)]
    oslices = [f"[{hi}:{lo}]" for hi, lo in field_slices([t.width for t in ot], ow - 1)]
    top = verilog_name(g.top)
    L = [f"// Self-checking testbench of the cycle-level design `{top}`, generated by siliconize: the expected outputs come",
         "// from running the Python generator for the same inputs, cycle by cycle.",
         "`timescale 1ns/1ps", "`default_nettype none", f"module tb_{top};",
         f"    localparam integer N = {n};",
         f"    reg [{iw - 1}:0] ivec [0:N-1];", f"    reg [{ow - 1}:0] ovec [0:N-1];",
         "    reg clk = 1'b0, rst = 1'b1;"]
    conns = [".clk(clk)", ".rst(rst)"]
    drives = []
    for (n_, t), sl in zip(ins, islices):
        if t.kind == "in":
            L.append(f"    reg  {decl(t.typ)} {pname(n_)} = 0;")
            conns.append(f".{pname(n_)}({pname(n_)})")
            drives.append(f"{pname(n_)} = ivec[k]{sl};")
        else:
            L.append(f"    reg  ext_{n_} = 1'b1;                  // the other devices on the open-drain line: 1 = released")
            L.append(f"    wire {n_}_low;")
            L.append(f"    wire {n_}_line = ~{n_}_low & ext_{n_};  // the line: the pull-up wins only if nobody pulls low")
            conns += [f".{n_}_i({n_}_line)", f".{n_}_low({n_}_low)"]
            drives.append(f"ext_{n_} = ivec[k]{sl};")
    for n_, t in g.specs:
        if t.kind == "out":
            L.append(f"    wire {decl(t.typ)} {pname(n_)};")
            conns.append(f".{pname(n_)}({pname(n_)})")
    L.append(f"    {top} dut ({', '.join(conns)});")
    L.append("    always #5 clk = ~clk;")
    L += ["    integer k, errors = 0;",
          f"    reg [{ow - 1}:0] want;",
          "    initial begin",
          f"        $readmemh(\"{in_file}\", ivec);", f"        $readmemh(\"{out_file}\", ovec);",
          "        repeat (20) @(negedge clk);  // > 100 ns: lets vendor netlists finish their global reset (GSR)",
          "        rst = 1'b0;",
          "        for (k = 0; k < N; k = k + 1) begin",
          "            " + "\n            ".join(drives) if drives else "            // (no inputs)",
          "            #4;                        // just before the clock edge that ends cycle k",
          "            want = ovec[k];"]
    for (n_, t), sl in zip(outs, oslices):
        got = pname(n_) if t.kind == "out" else f"~{n_}_low"
        L.append(f"            if ({got} !== want{sl}) begin")
        L.append("                errors = errors + 1;")
        L.append(f"                if (errors <= 10) $display(\"MISMATCH cycle %0d: {n_}=%0d (expected %0d)\", k, {got}, want{sl});")
        L.append("            end")
    L += ["            @(negedge clk);",
          "        end",
          "        if (errors == 0) $display(\"PASS: all %0d cycles matched the Python model\", N);",
          "        else $display(\"FAIL: %0d mismatches\", errors);",
          "        $finish;",
          "    end", "endmodule", "`default_nettype wire"]
    return "\n".join(L) + "\n"


__all__ = ["In", "Out", "OpenDrain", "clock_hz", "run_cycles", "PinType", "compile_cycle", "emit_cycle",
           "emit_cycle_testbench", "cycle_inputs", "cycle_vectors", "is_cycle_function"]
