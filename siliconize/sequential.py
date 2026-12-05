# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Multi-cycle designs: hardware loops become a finite-state machine.

A function whose top-level body contains a *hardware loop* (a ``while`` loop,
a ``for i in range(...)`` whose bounds are not compile-time constants, or a
``for ... in range(...)`` that uses ``break``/``continue``) is compiled to an
FSM instead of a pure datapath:

* The function body is split at its top-level hardware loops into
  *segments* (straight-line code, lowered to combinational logic by the
  ordinary frontend) and *loops*.  Each loop gets one FSM state and its own
  registers: every variable that the loop body assigns ("loop-carried") plus
  every value the loop reads that comes from the input ports (ports are only
  valid on the accepting cycle).  Everything else - constants and values
  computed from registers of earlier loops, which hold still - is used
  directly.
* **One loop iteration per clock cycle.**  The loop condition and the whole
  body (if/else, unrolled inner loops, inlined calls, ``break``,
  ``continue``, ``return``) are one combinational block; at the clock edge
  the registers either take the next-iteration values or the FSM leaves the
  loop.  Leaving runs the following segment combinationally in the same
  edge: it loads the next loop's registers, or the output registers.
* A helper function with hardware loops at *its* top level, called as a whole statement of the compiled
  function (``f(...)``, ``y = f(...)``, ``return f(...)``; also from another such helper), is inlined at
  that point: its statements are lowered in a fresh variable scope as part of the same FSM, exactly as
  if they were written in the compiled function.  The helper may ``return`` only as its last statement
  (the other placements are errors).  Lists it modifies are written back to the caller.
* A list modified in place inside a loop body, through a helper call or an alias, must be carried by
  the loop like an assigned variable: the loop is lowered again carrying it (``CarryMore``).
* Handshake (the contract in ``verilog.py``): ``in_ready`` is high only in
  the idle state with no result waiting (``!out_valid || out_ready``);
  ``out_valid`` rises with the result and stays high (results held) until
  ``out_ready`` takes it, for one cycle if ``out_ready`` is high.  Latency is
  data-dependent: ``1 + sum over loops of (iterations + 1)`` cycles.

Register widths.  A loop-carried variable needs one fixed width, so its range
over *all* iterations is computed soundly (Python never wraps, so neither may
the hardware):

1. Iterate the range analysis of one loop iteration (union with the previous
   ranges) until it reaches a fixed point.  Inside the body the loop
   condition is assumed (``while x:`` proves ``x != 0``), and branch
   conditions such as ``a > b`` refine ``a - b`` (so subtraction GCD stays
   8 bits).
2. If that does not converge, widen the growing bounds to "infinity" and
   narrow again (finds bounds such as ``while i < n: i += 1``).
3. ``for`` loops over ``range`` have a bounded trip count T: the ranges after
   at most T iterations are exact (iterated, or for accumulators such as
   ``acc += x*w`` and ``count += 1`` computed as ``init + T*step``; an accumulator that restarts under a
   condition, ``acc = bias``, as hull(init, restarts) + T*step; a register that only holds or copies bounded
   accumulators, e.g. a clamped result written once per row, by iterating from its start value).  For
   ``while`` loops the other loop variables' state space bounds T (an FSM
   that repeats a state never terminates - in Python either).
4. Otherwise compilation fails with an error that asks for an explicit
   width, ``x = UInt[16](...)`` (which wraps identically in Python), or a
   bounded loop ``for _ in range(N): ... break``.

Termination.  Python loops may run forever; so does the hardware, for the same
inputs.  The compiler derives a latency bound from the trip-count / state-space
argument above (``SeqGraph.max_latency``); the testbench watchdog uses it.
"""

from __future__ import annotations

import ast

from . import ir, srcmap
from .fixed_lower import FloatConst
from .float_lower import FloatNode
from .ir import COMPARE_OPS, Node, evaluate
from .np_lower import NpArray, NpScalar, dtype_name, hw_of
from .types import ceil_div
from .verilog import VerilogEmitter, decl, is_mac_sum

ASCEND_ROUNDS = 16        # plain fixed-point rounds before widening (more for a large state, up to ASCEND_LIMIT)
ASCEND_LIMIT = 96
NARROW_ROUNDS = 32        # narrowing rounds after widening
EXACT_TRIP_LIMIT = 1024   # bounded loops up to this trip count get exact per-iteration ranges
MAX_TRIPS = 1 << 32       # larger trip-count bounds are rejected (would give silly widths)
BIG = 1 << 512            # "infinity" for widening
HIDDEN_COUNTER, HIDDEN_STOP = "$k", "$stop"
CALLER = "$caller"        # prefix of the leaves that carry the variables of the callers of an inlined helper


class CarryMore(Exception):
    """The loop body modified lists in place that the loop does not carry yet (through a helper call or an alias);
    the loop is lowered again carrying `names`."""

    def __init__(self, names):
        self.names = frozenset(names)


_FLIP = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le", "eq": "eq", "ne": "ne"}
_NEGATE = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}


# ---------------------------------------------------------------------------
# IR
# ---------------------------------------------------------------------------
class Stage:
    """One hardware loop = one FSM state."""

    def __init__(self, index: int, line: int, kind: str):
        self.index = index
        self.line = line
        self.kind = kind              # "while" or "for"
        self.regs: list[Node] = []    # 'reg' nodes read in this state
        self.next: list[Node] = []    # value loaded into each register when the loop continues
        self.is_state: list[bool] = []  # loop-carried (True) or a latched loop-invariant value (False)
        self.paths: list[tuple[str, tuple]] = []  # per register: the variable it came from and its list indices
        self.writes: list[Node] = []   # RAM writes of one iteration (siliconize.memory; empty for plain loops)
        self.stay: Node | None = None   # 1: run another iteration
        self.trip_bound: int | None = None  # proven bound on iterations (None: use the state space)
        self.notes: list[str] = []

    @property
    def max_trips(self) -> int:
        if self.trip_bound is not None:
            return self.trip_bound
        n = 1
        for r, s in zip(self.regs, self.is_state):
            if s:
                n *= r.hi - r.lo + 1
        return n


class Transition:
    """Leaving the idle state (index 0) or stage ``index - 1``."""

    def __init__(self, ret: Node, outputs: list[Node] | None, init: list[Node] | None):
        self.ret = ret            # 1: the function returns now with `outputs`
        self.outputs = outputs    # flat output values (None if it never returns here)
        self.init = init          # else: initial register values of the next stage


class SeqGraph(ir.Graph):
    """Graph of a multi-cycle design: nodes plus FSM structure (stages and transitions)."""

    def __init__(self, name: str):
        super().__init__(name)
        self.stages: list[Stage] = []
        self.transitions: list[Transition] = []
        self._live: list[Node] | None = None

    # -- construction ----------------------------------------------------
    def reg(self, name: str, lo: int, hi: int, stage: int) -> Node:
        node = self._new("reg", [], lo, hi, {"stage": stage})
        node.name = name
        return node

    def assume(self, node: Node, lo: int, hi: int) -> Node:
        """``node`` restricted to [lo, hi]: only used where a condition proves it (e.g. inside the loop body)."""
        lo, hi = max(lo, node.lo), min(hi, node.hi)
        if node.is_const or lo > hi or (lo, hi) == (node.lo, node.hi):
            return node
        if lo == hi:
            return self.const(lo)
        key = ("assume", node.id, lo, hi)
        if key not in self._cse:
            self._cse[key] = self._new("assume", [node], lo, hi, {})
        return self._cse[key]

    def op(self, op: str, *args: Node, **attrs) -> Node:
        node = super().op(op, *args, **attrs)
        if op == "mux" and node.op == "mux":
            c, x, y = node.args
            ranges = []
            for v, taken in ((x, True), (y, False)):
                r = ir._refine(c, v, taken)
                if r is None:
                    continue
                r2 = _relational(c, v, taken)
                if r2 is not None:
                    r = (max(r[0], r2[0]), min(r[1], r2[1]))
                if r[0] <= r[1]:
                    ranges.append(r)
            if ranges:
                lo = max(node.lo, min(r[0] for r in ranges))
                hi = min(node.hi, max(r[1] for r in ranges))
                if lo == hi:
                    return self.const(lo)
                if lo <= hi:
                    node.lo, node.hi = lo, hi
        return node

    # -- analysis ----------------------------------------------------------
    def roots(self) -> list[Node]:
        out = []
        for s in self.stages:
            out.append(s.stay)
            out += s.next
            out += s.writes
        for t in self.transitions:
            out.append(t.ret)
            out += t.outputs or []
            out += t.init or []
        return out

    def prune(self):
        """Drop registers that nothing observable reads (and the logic only they used)."""
        reg_pos = {}
        for k, s in enumerate(self.stages):
            for i, r in enumerate(s.regs):
                reg_pos[r.id] = (k, i)
        seen: set[int] = set()
        live_regs: set[int] = set()
        frontier = [s.stay for s in self.stages]
        for t in self.transitions:
            frontier += [t.ret] + (t.outputs or [])
        while frontier:
            stack = frontier
            frontier = []
            while stack:
                n = stack.pop()
                if n.id in seen:
                    continue
                seen.add(n.id)
                if n.op == "reg" and n.id in reg_pos and n.id not in live_regs:
                    live_regs.add(n.id)
                    k, i = reg_pos[n.id]
                    frontier += [self.stages[k].next[i], self.transitions[k].init[i]]
                stack.extend(n.args)
        for k, s in enumerate(self.stages):
            keep = [i for i, r in enumerate(s.regs) if r.id in live_regs]
            s.regs = [s.regs[i] for i in keep]
            s.next = [s.next[i] for i in keep]
            s.is_state = [s.is_state[i] for i in keep]
            s.paths = [s.paths[i] for i in keep]
            t = self.transitions[k]
            t.init = [t.init[i] for i in keep]
        self._live = None

    def live_nodes(self) -> list[Node]:
        if not self.stages:
            return super().live_nodes()
        if self._live is None:
            live: set[int] = set()
            stack = list(self.roots())
            while stack:
                n = stack.pop()
                if n.id in live:
                    continue
                live.add(n.id)
                stack.extend(n.args)
            self._live = [n for n in self.nodes if n.id in live]
        return self._live

    @property
    def max_latency(self) -> int:
        """Proven bound on the cycles from an accepted input to its result (for terminating inputs)."""
        return 1 + sum(s.max_trips + 1 for s in self.stages)

    # -- reference model ---------------------------------------------------
    def _cones(self):
        if getattr(self, "_cone_cache", None) is None:
            def cone(roots):
                seen: set[int] = set()
                stack = [r for r in roots if r is not None]
                while stack:
                    n = stack.pop()
                    if n.id in seen:
                        continue
                    seen.add(n.id)
                    stack.extend(n.args)
                return [n for n in self.nodes if n.id in seen]

            def leave(t):
                return [t.ret] + (t.outputs or []) + (t.init or [])

            idle = cone(leave(self.transitions[0]))
            stages = [cone([s.stay] + s.next + leave(self.transitions[k + 1])) for k, s in enumerate(self.stages)]
            self._cone_cache = (idle, stages)
        return self._cone_cache

    @staticmethod
    def _eval(nodes, vals):
        for n in nodes:
            op = n.op
            if op in ("input", "reg"):
                continue
            if op == "assume":
                vals[n.id] = vals[n.args[0].id]
            else:
                vals[n.id] = evaluate(op, [vals[a.id] for a in n.args], n.attrs)

    def run(self, *args: int, max_cycles: int | None = None):
        """Cycle-accurate model of the generated FSM: returns (results, latency in cycles)."""
        if not self.stages:
            return super().interpret(*args), 1
        if len(args) != len(self.inputs):
            raise TypeError(f"{self.name} expects {len(self.inputs)} arguments")
        limit = max_cycles if max_cycles is not None else min(self.max_latency, 50_000_000)
        vals: dict[int, int] = {}
        for node, v in zip(self.inputs, args):
            if not node.attrs["type"].fits(v):
                raise ValueError(f"{v} does not fit input {node.name}: {node.attrs['type']}")
            vals[node.id] = v
        idle_cone, stage_cones = self._cones()
        self._eval(idle_cone, vals)
        cycles = 1
        k = -1
        while True:
            t = self.transitions[k + 1]
            if vals[t.ret.id]:
                results = [ty.wrap(vals[n.id]) for n, (_, _, ty) in zip(t.outputs, self.outputs)]
                return (results[0] if len(results) == 1 else tuple(results)), cycles
            k += 1
            stage = self.stages[k]
            self._load(stage, t.init, vals)
            while True:
                self._eval(stage_cones[k], vals)
                cycles += 1
                if not vals[stage.stay.id]:
                    break
                if cycles > limit:
                    raise RuntimeError(f"{self.name}{args}: loop at line {stage.line} did not finish within {limit} cycles")
                self._load(stage, stage.next, vals)

    def stream(self, inputs, out_ready=None) -> list[tuple[int, int, object]]:
        """Cycle-accurate model of the handshake with an input offered on every cycle and the
        consumer's ``out_ready`` per cycle (None: always 1; a function of the cycle; a sequence).
        Returns ``(accept cycle, transfer cycle, result)`` per input (see ScheduledGraph.stream)."""
        ready = ready_function(out_ready)
        out, c = [], 0
        for a in inputs:
            res, lat = self.run(*a)
            t = c + lat
            while not ready(t):
                t += 1
            out.append((c, t, res))
            c = t
        return out

    @staticmethod
    def _load(stage, values, vals):
        new = [vals[v.id] for v in values]
        for r, v in zip(stage.regs, new):
            if not r.lo <= v <= r.hi:  # self-check of the range analysis
                raise AssertionError(f"internal error: register {r.name} = {v} outside its proven range [{r.lo}, {r.hi}]")
            vals[r.id] = v

    def interpret(self, *args: int):
        return self.run(*args)[0]

    def dump(self) -> str:
        if not self.stages:
            return super().dump()
        lines = [f"fsm {self.name}: {len(self.stages)} loop state(s), latency <= {self.max_latency} cycles"]
        lines += [f"  {n!r}" for n in self.live_nodes()]
        for k, s in enumerate(self.stages):
            lines.append(f"  state LOOP{k + 1} ({s.kind} loop, line {s.line}, at most {s.max_trips} iterations): "
                         f"stay while n{s.stay.id}")
            for r, nx, init in zip(s.regs, s.next, self.transitions[k].init):
                lines.append(f"    reg {r.name}: {r.type} in [{r.lo}, {r.hi}]  init n{init.id}  next n{nx.id}")
            lines += [f"    note: {note}" for note in s.notes]
        for k, t in enumerate(self.transitions):
            where = "idle" if k == 0 else f"LOOP{k}"
            if t.outputs:
                outs = ", ".join(f"n{n.id}" for n in t.outputs)
                lines.append(f"  leave {where}: return ({outs}) if n{t.ret.id}")
        return "\n".join(lines)


def ready_function(out_ready):
    """The consumer's out_ready per cycle: None (always 1), a function of the cycle, or a sequence."""
    if out_ready is None:
        return lambda c: True
    if callable(out_ready):
        return out_ready
    seq = list(out_ready)
    return lambda c: bool(seq[c]) if c < len(seq) else True


def _relational(cond: Node, v: Node, taken: bool):
    """Range of `v` on the path where `cond == taken`, for comparisons between two variables.

    `a - b` under `a > b` is >= 1; `a` under `a < b` is <= b.hi - 1; and so on.
    """
    if cond.op not in COMPARE_OPS:
        return None
    p, q = cond.args
    op = cond.op if taken else _NEGATE[cond.op]
    if v.op == "sub" and {v.args[0].id, v.args[1].id} == {p.id, q.id} and p is not q:
        rel = op if v.args[0] is p else _FLIP[op]  # relation between v.args[0] and v.args[1]
        lo, hi = v.lo, v.hi
        if rel == "gt":
            lo = max(lo, 1)
        elif rel == "ge":
            lo = max(lo, 0)
        elif rel == "lt":
            hi = min(hi, -1)
        elif rel == "le":
            hi = min(hi, 0)
        elif rel == "eq":
            lo, hi = max(lo, 0), min(hi, 0)
        return lo, hi
    if v is p:
        return _narrow(p, op, q)
    if v is q:
        return _narrow(q, _FLIP[op], p)
    return None


def _narrow(p: Node, op: str, q: Node):
    """Range of p given `p OP q` (q anywhere in its range)."""
    lo, hi = p.lo, p.hi
    if op == "lt":
        hi = min(hi, q.hi - 1)
    elif op == "le":
        hi = min(hi, q.hi)
    elif op == "gt":
        lo = max(lo, q.lo + 1)
    elif op == "ge":
        lo = max(lo, q.lo)
    elif op == "eq":
        lo, hi = max(lo, q.lo), min(hi, q.hi)
    elif op == "ne" and q.lo == q.hi:
        if lo == q.lo:
            lo += 1
        if hi == q.lo:
            hi -= 1
    return lo, hi


# ---------------------------------------------------------------------------
# Frontend: lowering of functions with hardware loops
# ---------------------------------------------------------------------------
def may_be_sequential(fdef: ast.FunctionDef, functions: dict | None = None, seen: tuple = ()) -> bool:
    """Might `fdef` contain a hardware loop: at its top level, or in a helper it calls as a top-level statement?"""
    if any(isinstance(s, (ast.While, ast.For)) for s in fdef.body):
        return True
    return any(helper is not None and helper.name not in seen and may_be_sequential(helper, functions,
                                                                                      seen + (fdef.name,))
               for helper in (_called_helper(s, functions or {}) for s in fdef.body))


def _called_helper(stmt, functions: dict, env: dict | None = None) -> ast.FunctionDef | None:
    """The user function a statement calls as its whole value (`f(...)`, `y = f(...)`, `return f(...)`)."""
    value = stmt.value if isinstance(stmt, (ast.Expr, ast.Assign, ast.Return)) else None
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id not in (env or {}):
        return functions.get(value.func.id)
    return None


def _walk_no_loops(stmts):
    """AST nodes of `stmts`, not descending into nested loops or function definitions."""
    stack = list(stmts)
    while stack:
        n = stack.pop()
        yield n
        for child in ast.iter_child_nodes(n):
            if not isinstance(child, (ast.For, ast.While, ast.FunctionDef, ast.Lambda)):
                stack.append(child)
            else:
                yield child  # the loop itself, but not its body


def _has_loop_exit(stmts) -> bool:
    return any(isinstance(n, (ast.Break, ast.Continue)) for n in _walk_no_loops(stmts))


def contains_return(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Return) for n in ast.walk(node))


def _has_exit(stmt) -> bool:
    return contains_return(stmt) or _has_loop_exit([stmt])


def _base_name(node) -> str | None:
    """The variable an element store like `xs[i][j] = v` modifies (None if it isn't a plain name)."""
    while isinstance(node, ast.Subscript):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _assigned_names(stmts) -> set[str]:
    """Variables a block changes: plain assignments, element stores (`xs[i] = v`, `xs[i] += v`),
    and `.append`. A variable the loop changes must be carried by the loop, or its changes are lost."""
    names = set()
    for s in stmts:
        # the variables of a comprehension are local to it, not something the loop changes
        local = {id(t) for c in ast.walk(s) if isinstance(c, (ast.ListComp, ast.GeneratorExp))
                 for g in c.generators for t in ast.walk(g.target)}
        for n in ast.walk(s):
            if id(n) in local:
                continue
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                names.add(n.id)
            elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store):
                base = _base_name(n)
                if base is not None:
                    names.add(base)
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "append"
                  and isinstance(n.func.value, ast.Name)):
                names.add(n.func.value.id)
    return names


def _has_exit_or_return(loop: ast.For) -> bool:
    return _has_loop_exit(loop.body) or any(contains_return(st) for st in loop.body)


def _is_range_call(e, env) -> bool:
    return isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "range" and "range" not in env


class _Leaf:
    __slots__ = ("name", "path", "node", "kind", "index", "float", "np")

    def __init__(self, name, path, node, kind, float=None, np=None):
        self.name, self.path, self.node, self.kind = name, path, node, kind
        self.index = -1
        self.float = float      # a float value: the FloatNode it was (its bit pattern is `node`)
        self.np = np            # a NumPy integer value (a scalar, or one element of an array): its dtype


class _Lowering:
    def __init__(self, compiler, fdef, graph: SeqGraph):
        from .frontend import Seq, Undefined

        self.c = compiler
        self.fdef = fdef
        self.g = graph
        self.Seq, self.Undefined = Seq, Undefined
        self.saw_loop = False
        self.saw_helper_loop = False  # a helper with a hardware loop was inlined (errors there are not retried)
        self.saw_skip = False  # a `while <false>:` loop (never runs): the plain frontend rejects `while`
        self.loop_depth = 0
        self._input_dep: dict[int, bool] = {}

    def error(self, msg, node):
        return self.c.error(msg, node)

    # -- small boolean helpers (operate on compiler.graph) -------------------
    @property
    def cg(self):
        return self.c.graph

    def _and(self, a, b):
        if a.is_const:
            return b if a.attrs["value"] else a
        if b.is_const:
            return a if b.attrs["value"] else b
        return self.cg.op("and", a, b)

    def _or(self, a, b):
        if a.is_const:
            return a if a.attrs["value"] else b
        if b.is_const:
            return b if b.attrs["value"] else a
        return self.cg.op("or", a, b)

    def _not(self, a):
        return self.cg.op("eq", a, self.cg.const(0))

    def _any(self, preds):
        r = self.cg.const(0)
        for p in preds:
            r = self._or(r, p)
        return r

    def _chain(self, items, where):
        """items: [(pred, value)] with mutually exclusive preds; the last one is the default."""
        value = items[-1][1]
        for p, v in reversed(items[:-1]):
            value = self.c.select(p, v, value, where)
        return value

    def _chain_envs(self, items, where):
        env = items[-1][1]
        for p, e in reversed(items[:-1]):
            env = self.c.merge_envs(p, e, env, where)
        return env

    # -- statements with exits (return / break / continue) --------------------
    def lower_stmts(self, stmts, env, alive, exits):
        """Predicated lowering. Returns (env, alive) for falling through, or (None, 0) if every path exited.

        `exits` collects (predicate, kind, payload) with kind in return/break/continue.
        """
        c = self.c
        for s in stmts:
            with c.at(s):
                if isinstance(s, ast.Return):
                    if s.value is None:
                        raise self.error("hardware functions must return a value", s)
                    c.mark_statement(s)
                    exits.append((alive, "return", c.lower_expr(s.value, env)))
                    return None, self.cg.const(0)
                if isinstance(s, (ast.Break, ast.Continue)):
                    if not self.loop_depth:
                        raise self.error(f"{type(s).__name__.lower()} outside a loop", s)
                    exits.append((alive, type(s).__name__.lower(), dict(env)))
                    return None, self.cg.const(0)
                self.alive = alive   # path predicate of the statements lowered next (stream yields use it)
                if isinstance(s, ast.If) and _has_exit(s):
                    cond = c.truthy(c.lower_expr(s.test, env), s.test)
                    if cond.is_const:
                        env, alive = self.lower_stmts(s.body if cond.attrs["value"] else s.orelse, env, alive, exits)
                        if env is None:
                            return None, alive
                        continue
                    env_t, alive_t = self.lower_stmts(s.body, dict(env), self._and(alive, cond), exits)
                    env_e, alive_e = self.lower_stmts(s.orelse, dict(env), self._and(alive, self._not(cond)), exits)
                    if env_t is None and env_e is None:
                        return None, self.cg.const(0)
                    if env_t is None:
                        env, alive = env_e, alive_e
                    elif env_e is None:
                        env, alive = env_t, alive_t
                    else:
                        env, alive = c.merge_envs(cond, env_t, env_e, s), self._or(alive_t, alive_e)
                    continue
                if isinstance(s, ast.If):
                    c.lower_if(s, [], env)
                    continue
                if self.loop_depth and isinstance(s, ast.For) and _is_range_call(s.iter, env):
                    bounds = [c.as_node(c.lower_expr(a, env), a) for a in s.iter.args]
                    if not all(b.is_const for b in bounds):
                        raise self.error("nested hardware loops are not supported: a loop inside a hardware loop is "
                                         "unrolled and needs compile-time constant bounds", s)
                c.lower_stmt(s, env)
        return env, alive

    # -- top level -------------------------------------------------------------
    def run(self, env, out_spec):
        g = self.g
        env, alive, exits = self.run_stmts(self.fdef.body, env, g.const(1), [])
        if not self.saw_loop and not self.saw_skip:
            return None
        if env is not None:
            raise self.error(f"function {self.fdef.name!r} can finish without returning a value", self.fdef)
        value = self._chain([(p, v) for p, _, v in exits], self.fdef)
        if not self.saw_loop:  # purely combinational after all
            for name, node, ty in self.c.flatten_outputs(value, out_spec, self.fdef):
                g.add_output(name, node, ty)
            return g
        g.transitions.append(Transition(g.const(1), value, None))
        # flatten return values into output ports
        for t in g.transitions:
            if t.outputs is None:
                continue
            ports = self.c.flatten_outputs(t.outputs, out_spec, self.fdef)
            t.outputs = [n for _, n, _ in ports]
            if not g.outputs:
                for name, node, ty in ports:
                    g.add_output(name, node, ty)
        if not g.outputs:  # cannot happen: the final transition always returns
            raise self.error("function never returns", self.fdef)
        return g

    def run_stmts(self, stmts, env, alive, exits):
        """Lower the statements of a function body that may hold hardware loops (each becomes a stage).
        Returns (env, alive, exits); env is None after a path-complete return."""
        g = self.g
        for s in stmts:
            if env is None:
                break  # unreachable code after a return
            with self.c.at(s):
                env, alive, exits = self.run_stmt(s, env, alive, exits)
        return env, alive, exits

    def run_stmt(self, s, env, alive, exits):
        g = self.g
        helper = self.loop_helper(s, env)
        if helper is not None:
            return self.run_helper(s, helper, env, alive, exits)
        kind = self.hw_loop_kind(s, env)
        if kind == "skip":
            self.saw_skip = True
            return env, alive, exits
        if kind is None:
            env, alive = self.lower_stmts([s], env, alive, exits)
            return env, alive, exits
        self.saw_loop = True
        ret, value = self._returns(exits, s)
        stage, init, env, loop_rets = self.lower_loop(s, env, kind)
        self.g.transitions.append(Transition(ret, value, init))
        exits = [(p, "return", v) for p, v in loop_rets]
        alive = self._not(self._any([p for p, _ in loop_rets])) if loop_rets else g.const(1)
        return env, alive, exits

    # -- helpers that contain hardware loops -----------------------------------
    def loop_helper(self, s, env):
        """(function, its parameter environment) if `s` calls a helper with a hardware loop as a whole statement
        at this level (`f(...)`, `y = f(...)`, `return f(...)`); the helper's body then becomes part of this FSM."""
        c = self.c
        fdef = _called_helper(s, c.functions, env)
        if fdef is None or s.value.keywords or not may_be_sequential(fdef, c.functions):
            return None
        callee_env = c.bind_arguments(fdef, [c.lower_expr(a, env) for a in s.value.args], s.value)
        return (fdef, callee_env) if self.has_hw_loop(fdef, callee_env) else None

    def has_hw_loop(self, fdef, env) -> bool:
        """Does a top-level statement of `fdef` (parameters bound in `env`) turn into a hardware loop?"""
        from .frontend import CompileError

        for s in fdef.body:
            if isinstance(s, ast.While):
                return True
            try:
                if isinstance(s, ast.For) and self.hw_loop_kind(s, env) == "for":
                    return True
            except CompileError:
                pass  # a bound that depends on a local variable: decided when the helper is lowered
            helper = _called_helper(s, self.c.functions)
            if helper is not None and helper is not fdef and any(
                    isinstance(h, ast.While) or (isinstance(h, ast.For) and _has_exit_or_return(h))
                    for h in helper.body):
                return True
        return False

    def run_helper(self, s, helper, env, alive, exits):
        """`s` calls a helper with hardware loops: lower its body here, then give its value to the statement."""
        from .frontend import NO_VALUE

        value, alive, exits = self.helper_value(helper, s.value, env, alive, exits)
        if isinstance(s, ast.Return):
            if value is NO_VALUE:
                raise self.error(f"{helper[0].name}() returns no value (it has no `return`)", s.value)
            exits.append((alive, "return", value))
            return None, self.cg.const(0), exits
        if isinstance(s, ast.Assign):
            if value is NO_VALUE:
                raise self.error(f"{helper[0].name}() returns no value (it has no `return`)", s.value)
            for target in s.targets:
                self.c.assign(target, value, env)
        return env, alive, exits

    def helper_value(self, helper, call, env, alive, exits):
        """Inline a helper with hardware loops: its statements are lowered here, in a fresh variable scope,
        so the loops become stages of the same FSM as if they were written in the compiled function.
        Returns (the value it returns, alive, exits)."""
        from .frontend import MAX_INLINE_DEPTH, NO_VALUE, list_nodes

        c = self.c
        fdef, callee_env = helper
        self.saw_helper_loop = True
        ret = fdef.body[-1] if isinstance(fdef.body[-1], ast.Return) else None
        stmts = fdef.body[:-1] if ret is not None else fdef.body
        for st in stmts:
            if contains_return(st):
                raise self.error(f"{fdef.name}() has a hardware loop, so it may only `return` as its last statement",
                                 st)
        if c._depth >= MAX_INLINE_DEPTH:
            raise self.error("call depth limit reached (recursion is not synthesizable)", call)
        sent = [n for v in callee_env.values() for n in list_nodes(v)]
        c._depth += 1
        c._caller_envs.append(env)
        calls, c._calls = c._calls, c.here(call)   # the helper's nodes also implement the call
        try:
            cenv, alive, exits = self.run_stmts(stmts, callee_env, alive, exits)
            value = NO_VALUE
            if ret is not None:
                nested = self.loop_helper(ret, cenv)  # `return other_helper_with_a_loop(...)`
                if nested is not None:
                    value, alive, exits = self.helper_value(nested, ret.value, cenv, alive, exits)
                else:
                    c.mark_statement(ret)
                    value = c.lower_expr(ret.value, cenv)
        finally:
            c._depth -= 1
            c._caller_envs.pop()
            c._calls = calls
        c.write_back(sent, cenv, env, call, stmt_level=True)
        return value, alive, exits

    def _returns(self, exits, where):
        """Return flag and value of a transition from its collected return exits."""
        if not exits:
            return self.g.const(0), None
        ret = self._any([p for p, _, _ in exits])
        return ret, self._chain([(p, v) for p, _, v in exits], where)

    def hw_loop_kind(self, s, env):
        c = self.c
        if isinstance(s, ast.While):
            if s.orelse:
                raise self.error("while/else is not supported", s)
            cond = c.truthy(c.lower_expr(s.test, env), s.test)
            if cond.is_const and not cond.attrs["value"]:
                return "skip"
            return "while"
        if isinstance(s, ast.For):
            if s.orelse:
                raise self.error("for/else is not supported", s)
            if not _is_range_call(s.iter, env):
                if _has_loop_exit(s.body):
                    raise self.error("break/continue are only supported in loops over range(...)", s)
                return None
            bounds = [c.as_node(c.lower_expr(a, env), a) for a in s.iter.args]
            has_return = any(contains_return(st) for st in s.body)
            if _has_loop_exit(s.body) or has_return or not all(b.is_const for b in bounds):
                return "for"
        return None

    # -- one hardware loop -----------------------------------------------------
    def lower_loop(self, s, env, kind, carry: frozenset = frozenset()):
        c, g = self.c, self.g
        index = len(g.stages)
        stage = Stage(index, s.lineno, kind)
        # The variables of the functions that called this helper (the loop is in an inlined helper) are not visible
        # in the loop, but they must survive it like the loop's own invariants: an input port read after the
        # accepting cycle is stale. They are latched as extra leaves and handed back to the callers' scopes.
        outer = {f"{CALLER}{d}.{name}": v for d, frame in enumerate(self.c._caller_envs) for name, v in frame.items()}
        entry = dict(env)
        assigned = _assigned_names(s.body) | carry
        fixed: dict[str, tuple[int, int]] = {}
        if kind == "for":
            if not isinstance(s.target, ast.Name):
                raise self.error("the variable of a hardware for loop must be a plain name", s.target)
            args = s.iter.args
            if not 1 <= len(args) <= 3 or s.iter.keywords:
                raise self.error("range() takes 1 to 3 arguments", s.iter)
            nodes = [c.as_node(c.lower_expr(a, env), a) for a in args]
            start, stop, step = (g.const(0), nodes[0], g.const(1)) if len(nodes) == 1 else \
                (nodes[0], nodes[1], nodes[2] if len(nodes) == 3 else g.const(1))
            if not step.is_const or step.attrs["value"] == 0:
                raise self.error("the step of a hardware range() loop must be a non-zero constant", s.iter)
            st = step.attrs["value"]
            if st > 0:
                klo, khi = start.lo, max(start.hi, stop.hi - 1 + st)
                trips = max(0, ceil_div(stop.hi - start.lo, st))
            else:
                klo, khi = min(start.lo, stop.lo + 1 + st), start.hi
                trips = max(0, ceil_div(start.hi - stop.lo, -st))
            entry[HIDDEN_COUNTER] = start
            entry[HIDDEN_STOP] = stop
            fixed[HIDDEN_COUNTER] = (klo, khi)
            assigned |= {s.target.id, HIDDEN_COUNTER}
            stage.trip_bound = trips
            self.step = st
            self.last_counter = start.attrs["value"] + (trips - 1) * st if start.is_const and stop.is_const and trips else None
        else:
            trips = None
            self.last_counter = None
        self.loop = s

        # classify every value the loop can see
        leaves: list[_Leaf] = []

        def add(name, path, node, fl=None, nd=None):
            if name in assigned:
                k = "state"
            elif node.is_const:
                k = "const"
            elif index == 0 or self._depends_on_input(node):
                k = "latch"
            else:
                k = "pass"
            if nd is not None and k == "state":     # a NumPy value wraps in its dtype: that is the register's range
                fixed[name] = (hw_of(nd).min, hw_of(nd).max)
            if fl is not None and k == "state":     # a float is an opaque bit pattern: the register holds every pattern
                fixed[name] = (0, max(fixed.get(name, (0, 0))[1], (1 << fl.ftype.width) - 1))
            leaves.append(_Leaf(name, path, node, k, fl, nd))

        def flatten(name, value, path):
            if isinstance(value, self.Seq):
                for i, item in enumerate(value.items):
                    flatten(name, item, path + (i,))
                return
            if isinstance(value, (NpScalar, NpArray)):
                nd = value.dtype
                if nd is None:
                    raise self.error(f"{name.lstrip('$')!r} is a NumPy value of more than one possible type before the "
                                     "loop: give it one type, e.g. np.int8(...)", s)
                if nd.kind == "f":
                    raise self.error(f"{name.lstrip('$')!r}: NumPy float values in hardware loops are not supported; "
                                     "use Float32(...) or an integer", s)
                for i, item in enumerate(value.items if isinstance(value, NpArray) else [value.node]):
                    add(name, path + ((i,) if isinstance(value, NpArray) else ()), item, None, nd)
                return
            if isinstance(value, FloatConst):   # a Python float literal: no format to hold in a register
                if name in assigned:
                    raise self.error(f"the loop assigns {name.lstrip('$')!r}, which holds a Python float literal "
                                     "before it: start from a typed value, e.g. Float32(0.0)", s)
                return
            fl = value if isinstance(value, FloatNode) else None
            add(name, path, fl.node if fl else value, fl)

        for name, value in {**entry, **outer}.items():
            if not isinstance(value, self.Undefined):
                flatten(name, value, ())
        for i, leaf in enumerate(leaves):
            leaf.index = i
        state = [lf for lf in leaves if lf.kind == "state"]
        init = {lf.index: (lf.node.lo, lf.node.hi) for lf in state}
        for lf in state:
            if lf.name in fixed:
                init[lf.index] = fixed[lf.name]

        try:
            R, how, trip_bound = self.analyze(leaves, state, init, fixed, trips, entry, assigned)
        except CarryMore as more:  # a helper (or an alias) modified a list the loop does not carry yet
            return self.lower_loop(s, env, kind, carry | more.names)
        if trip_bound is not None:
            stage.trip_bound = trip_bound if stage.trip_bound is None else min(stage.trip_bound, trip_bound)

        # final lowering with real registers
        regs: dict[int, Node] = {}
        latched: dict[int, Node] = {}
        reg_list = []
        for lf in leaves:
            if lf.kind == "state":
                lo, hi = R[lf.index]
                regs[lf.index] = r = g.reg(_reg_name(lf), lo, hi, index)
                reg_list.append((r, lf, True))
            elif lf.kind == "latch":
                if lf.node.id not in latched:
                    latched[lf.node.id] = r = g.reg(_reg_name(lf), lf.node.lo, lf.node.hi, index)
                    reg_list.append((r, lf, False))
                regs[lf.index] = latched[lf.node.id]
        value_of = lambda lf: regs.get(lf.index, lf.node)  # noqa: E731
        head = self._build_head(entry, assigned, leaves, value_of)
        outer_after = self._build_head(outer, (), leaves, value_of, keep_kind=True)
        self.c.modified.clear()
        cond, body_exits = self._iterate(head)
        try:
            self.check_carried(entry, assigned)
        except CarryMore as more:  # (the analysis may not have lowered the body at all)
            return self.lower_loop(s, env, kind, carry | more.names)
        stay, next_env, exit_env, loop_rets = self._combine(head, cond, body_exits, s)
        stage.stay = stay
        for r, lf, is_state in reg_list:
            if is_state:
                nxt = self._leaf_of(next_env, lf, s) if next_env is not None else r
                if not (r.lo <= nxt.lo and nxt.hi <= r.hi):
                    if _show(lf) not in how and lf.name not in fixed:
                        raise AssertionError(f"internal error: range of {lf.name} not invariant")
                    nxt = g.op("cast", nxt, type=r.type)
            else:
                nxt = r
            stage.regs.append(r)
            stage.next.append(nxt)
            stage.is_state.append(is_state)
            stage.paths.append((lf.name, lf.path))
        for name, why in sorted(how.items()):
            stage.notes.append(f"{name}: {why}")
        g.stages.append(stage)
        init_values = [lf.node for _, lf, _ in reg_list]
        for name in (HIDDEN_COUNTER, HIDDEN_STOP):
            exit_env.pop(name, None)
        for key, value in outer_after.items():  # the callers' variables, as latched by this loop
            d, name = key[len(CALLER):].split(".", 1)
            self.c._caller_envs[int(d)][name] = value
        return stage, init_values, exit_env, loop_rets

    def check_carried(self, entry, assigned):
        """Lists the body modified in place (through a helper call or an alias) must be carried by the loop,
        or the changes would be silently dropped: lower the loop again carrying them (`CarryMore`)."""
        from .frontend import list_nodes

        missed = {name for name, v in entry.items() if name not in assigned
                  and any(n.prov & self.c.modified for n in list_nodes(v))}
        if missed:
            raise CarryMore(missed)

    def _depends_on_input(self, node) -> bool:
        memo = self._input_dep
        stack = [node]
        order = []
        seen = set()            # (a node reached along several paths is visited once: shared logic such as a lookup table)
        while stack:
            n = stack.pop()
            if n.id in memo or n.id in seen:
                continue
            seen.add(n.id)
            order.append(n)
            stack.extend(a for a in n.args if a.id not in memo and a.id not in seen)
        for n in sorted(order, key=lambda n: n.id):
            if n.id not in memo:
                memo[n.id] = n.op == "input" or any(memo.get(a.id, False) for a in n.args)
        return memo[node.id]

    def _build_head(self, entry, assigned, leaves, leaf_value, keep_kind=False):
        """The environment at the top of an iteration (`keep_kind`: tuples stay tuples)."""
        head = {}
        by_name: dict[str, list[_Leaf]] = {}
        for lf in leaves:
            by_name.setdefault(lf.name, []).append(lf)

        def rebuild(value, name, path, it):
            if isinstance(value, self.Seq):
                return self.Seq([rebuild(v, name, path + (i,), it) for i, v in enumerate(value.items)],
                                value.kind if keep_kind else "list", value.prov)
            if isinstance(value, FloatConst):
                return value
            if isinstance(value, NpArray):
                items = [leaf_value(next(it)) for _ in value.items]
                return NpArray(value.shape, value.dtype, items, value.prov)
            lf = next(it)
            node = leaf_value(lf)
            if lf.np is not None:
                return NpScalar(node, [lf.np])
            return FloatNode(node, lf.float.ftype, lf.float.ambiguous) if lf.float else node

        for name, value in entry.items():
            if isinstance(value, self.Undefined):
                head[name] = value
            else:
                head[name] = rebuild(value, name, (), iter(by_name.get(name, ())))
        for name in assigned:
            if name not in head:
                head[name] = self.Undefined(name)
        return head

    def _iterate(self, head):
        """Lower one iteration: (condition, exits) - exits are (pred, kind, payload) relative to the body."""
        c, s = self.c, self.loop
        env = dict(head)
        g = self.cg
        if isinstance(s, ast.While):
            cond = c.truthy(c.lower_expr(s.test, env), s.test)
        else:
            cond = g.op("lt" if self.step > 0 else "gt", env[HIDDEN_COUNTER], env[HIDDEN_STOP])
        env = self._refine(env, cond)
        if isinstance(s, ast.For):
            k = env[HIDDEN_COUNTER]
            c.assign(s.target, k, env)
            env[HIDDEN_COUNTER] = g.op("add", k, g.const(self.step))
        exits: list = []
        self.loop_depth += 1
        try:
            end_env, alive = self.lower_stmts(s.body, env, g.const(1), exits)
        finally:
            self.loop_depth -= 1
        if end_env is not None:
            exits.append((alive, "continue", end_env))
        return cond, exits

    def _refine(self, env, cond):
        """Inside the body the loop condition holds: narrow the variables it compares."""
        g = self.cg
        bounds: dict[int, list] = {}
        nodes: dict[int, Node] = {}

        def fact(p, lo, hi):
            b = bounds.setdefault(p.id, [p.lo, p.hi])
            nodes[p.id] = p
            b[0], b[1] = max(b[0], lo), min(b[1], hi)

        def walk(cn):
            if cn.op == "and" and all(a.is_bool for a in cn.args):
                for a in cn.args:
                    walk(a)
            elif cn.op == "mux" and cn.is_bool and cn.args[2] is cn.args[0] and cn.args[1].is_bool:
                walk(cn.args[0])      # `a and b` is mux(a, b, a): both hold
                walk(cn.args[1])
            elif cn.op in COMPARE_OPS:
                p, q = cn.args
                fact(p, *_narrow(p, cn.op, q))
                fact(q, *_narrow(q, _FLIP[cn.op], p))
            elif cn.is_bool:
                fact(cn, 1, 1)

        walk(cond)
        if not bounds:
            return env
        repl = {i: g.assume(nodes[i], lo, hi) for i, (lo, hi) in bounds.items()}

        def sub(v):
            if isinstance(v, self.Seq):
                return self.Seq([sub(x) for x in v.items], "list", v.prov)
            if isinstance(v, Node):
                return repl.get(v.id, v)
            return v

        return {k: sub(v) for k, v in env.items()}

    def _combine(self, head, cond, exits, where):
        conts = [(p, e) for p, k, e in exits if k == "continue"]
        brks = [(p, e) for p, k, e in exits if k == "break"]
        rets = [(p, v) for p, k, v in exits if k == "return"]
        stay = self._and(cond, self._any([p for p, _ in conts])) if conts else self.cg.const(0)
        next_env = self._chain_envs(conts, where) if conts else None
        exit_env = dict(head)
        for p, e in brks:
            exit_env = self.c.merge_envs(self._and(cond, p), e, exit_env, where)
        # A counted loop whose break is certain in its last iteration never ends by exhausting its range, so
        # the exit values are that break's: without the multiplexer with the carried registers, which keeps
        # the old value of every list element alive until the exit. Except for multiply-accumulate sums:
        # the scheduler turns their multiplexer into a read of the register (see scheduling._exit_reads).
        sure = next((e for p, e in brks if self._true_at_last(p, head)), None)
        if sure is not None:
            certain = dict(sure)
            for p, e in brks:
                if e is not sure:
                    certain = self.c.merge_envs(self._and(cond, p), e, certain, where)
            exit_env = {k: self._pick(v, exit_env[k]) for k, v in certain.items()}
        loop_rets = [(self._and(cond, p), v) for p, v in rets]
        return stay, next_env, exit_env, loop_rets

    def _pick(self, certain, general):
        """`certain` (the exit value of a loop that always breaks), except multiply-accumulate sums: `general`."""
        if isinstance(certain, self.Seq):
            if not isinstance(general, self.Seq) or len(general.items) != len(certain.items):
                return certain
            return self.Seq([self._pick(c, g) for c, g in zip(certain.items, general.items)], certain.kind, certain.prov)
        if isinstance(certain, Node):
            n = certain
            while n.op in ("cast", "assume"):
                n = n.args[0]
            return general if is_mac_sum(n) and isinstance(general, Node) else certain
        return certain

    def _true_at_last(self, p: Node, head) -> bool:
        """Is the break predicate `p` true in the last iteration of a counted loop, whatever the other
        variables hold (it depends on the loop counter only)?"""
        k = self.last_counter
        counter = head.get(HIDDEN_COUNTER)
        if k is None or counter is None:
            return False
        memo: dict[int, int | None] = {}

        def value(n: Node):
            if n.id not in memo:
                if n.id == counter.id:
                    v = k
                elif n.op == "assume":
                    v = value(n.args[0])
                elif n.is_const:
                    v = n.attrs["value"]
                elif n.op in ("reg", "input", "memrd") or not n.args:
                    v = None
                else:
                    vals = [value(a) for a in n.args]
                    v = None if None in vals else evaluate(n.op, vals, n.attrs)
                memo[n.id] = v
            return memo[n.id]

        try:
            return bool(value(p))
        except ValueError:
            return False

    def _check_shapes(self, entry, next_env, assigned):
        def shape(v):
            return tuple(shape(x) for x in v.items) if isinstance(v, self.Seq) else None

        for name, value in entry.items():
            if name in assigned and isinstance(value, NpArray) and name in next_env \
                    and isinstance(next_env[name], NpArray) and next_env[name].shape != value.shape:
                raise self.error(f"array {name!r} changes shape inside a hardware loop", self.loop)
            if name in assigned and isinstance(value, self.Seq) and name in next_env \
                    and not isinstance(next_env[name], self.Undefined) and shape(next_env[name]) != shape(value):
                raise self.error(f"list {name!r} changes length or shape inside a hardware loop", self.loop)

    def float_leaf(self, v, lf, where):
        """The next value of a register as a bit pattern: a float register keeps its format; None for a register that
        holds neither (an integer)."""
        shown = lf.name.lstrip("$")
        if lf.float:
            if not isinstance(v, (FloatNode, FloatConst)) and not (isinstance(v, Node) and v.is_const):
                raise self.error(f"{shown!r} is a {lf.float.ftype} before the loop but another kind of value in it",
                                 where)
            if isinstance(v, FloatNode) and not v.ftype.same_format(lf.float.ftype):
                raise self.error(f"{shown!r} is a {lf.float.ftype} before the loop but a {v.ftype} in it: convert "
                                 f"explicitly, e.g. {lf.float.ftype.plain()}(...)", where)
            return self.c.fl_to(v, lf.float.ftype, where)
        if isinstance(v, FloatNode):
            raise self.error(f"{shown!r} is an integer before the loop but a float in it: start from a typed float "
                             "value, e.g. Float32(0.0)", where)
        return None

    def _np_next(self, v, lf, shown, where):
        """The next value of a register that holds a NumPy integer: it must still have the dtype it had before the loop."""
        if v.dtype != lf.np:
            raise self.error(f"{shown!r} is np.{dtype_name(lf.np)} before the loop but {self._np_what(v)} in it: NumPy "
                             f"would change its type in the loop; convert it back, e.g. np.{dtype_name(lf.np)}(...)", where)
        return v.node

    @staticmethod
    def _np_what(v):
        return f"np.{dtype_name(v.dtype)}" if v.dtype is not None else "a value of more than one type"

    def _leaf_of(self, env, lf, where):
        v = env.get(lf.name)
        shown = lf.name.lstrip("$")
        if v is None or isinstance(v, self.Undefined):
            raise self.error(f"variable {shown!r} is not assigned on every path through the loop body", where)
        in_array = False
        for i in lf.path:
            if isinstance(v, NpArray) and lf.np is not None and v.dtype == lf.np and i < len(v.items):
                v, in_array = v.items[i], True
                continue
            if not isinstance(v, self.Seq) or i >= len(v.items):
                raise self.error(f"{'list' if not isinstance(v, NpArray) else 'array'} {shown!r} changes length, shape "
                                 "or type inside a hardware loop", where)
            v = v.items[i]
        if isinstance(v, self.Seq):
            raise self.error(f"{shown!r} changes from a number to a list inside a hardware loop", where)
        if lf.np is not None:
            if isinstance(v, NpScalar):
                return self._np_next(v, lf, shown, where)
            if not in_array:
                raise self.error(f"{shown!r} is np.{dtype_name(lf.np)} before the loop but a Python number or another kind "
                                 "of value in it; keep it a NumPy value", where)
            return v
        if isinstance(v, (NpScalar, NpArray)):
            raise self.error(f"{shown!r} is a Python number before the loop but a NumPy value in it: start from a "
                             "NumPy value, e.g. np.int8(0)", where)
        float_node = self.float_leaf(v, lf, where)
        if float_node is not None:
            return float_node
        return self.c.as_node(v, where)

    # -- register ranges ---------------------------------------------------------
    def _round(self, leaves, state, R, entry, assigned):
        """Lower one iteration in a scratch graph with registers at ranges R; returns next-value info."""
        saved = self.c.graph
        sg = getattr(self, "scratch_graph_cls", SeqGraph)("_scratch")
        self.c.graph = sg
        try:
            placeholders: dict[int, Node] = {}
            shared: dict[int, Node] = {}
            for lf in leaves:
                if lf.kind == "const":
                    placeholders[lf.index] = sg.const(lf.node.attrs["value"])
                elif lf.kind == "state":
                    placeholders[lf.index] = sg.reg(lf.name, *R[lf.index], 0)
                else:
                    if lf.node.id not in shared:
                        shared[lf.node.id] = sg.reg(lf.name, lf.node.lo, lf.node.hi, 0)
                    placeholders[lf.index] = shared[lf.node.id]
            head = self._build_head(entry, assigned, leaves, lambda lf: placeholders[lf.index])
            self.c.modified.clear()
            cond, exits = self._iterate(head)
            self.check_carried(entry, assigned)
            stay, next_env, _, _ = self._combine(head, cond, exits, self.loop)
            if next_env is not None:
                self._check_shapes(entry, next_env, assigned)
            nxt = {}
            for lf in state:
                nxt[lf.index] = self._leaf_of(next_env, lf, self.loop) if next_env is not None else placeholders[lf.index]
            return {"graph": sg, "regs": placeholders, "next": nxt, "stay": stay}
        finally:
            self.c.graph = saved

    def analyze(self, leaves, state, init, fixed, trips, entry, assigned):
        """Sound per-register ranges over all iterations. Returns (ranges, {name: how bounded}, trip bound)."""
        fixed_idx = {lf.index for lf in state if lf.name in fixed}
        free = [lf for lf in state if lf.index not in fixed_idx]
        R = dict(init)

        def step(R):
            info = self._round(leaves, state, R, entry, assigned)
            return info, {i: (n.lo, n.hi) for i, n in info["next"].items()}

        def grown(R, N, base):
            out = dict(R)
            for lf in free:
                lo, hi = N[lf.index]
                b = base[lf.index]
                out[lf.index] = (min(b[0], lo), max(b[1], hi))
            return out

        show = _show

        exact = trips is not None and trips <= EXACT_TRIP_LIMIT
        # (a list element is first written when a counter reaches its index, one round per element: the rounds follow
        # the size of the state, so that the registers behind a long list do not start growing at the very end and
        # get widened; a loop whose accumulators never settle ends the rounds by widening as before)
        # (a float register is fixed to its whole range, but it is still a register the rounds must be sized for: the
        # counters that index a float list climb one step per round, however long the list is)
        sized = len(free) + sum(1 for lf in state if lf.index in fixed_idx and lf.float)
        rounds = trips if exact else getattr(self, "ascend_rounds", min(max(ASCEND_ROUNDS, sized + 8), ASCEND_LIMIT))
        prev = R
        for _ in range(max(rounds, 1) if free else 0):
            _, N = step(R)
            R2 = grown(R, N, R)
            if R2 == R:
                return R, {}, None
            prev, R = R, R2
        if not free:
            return R, {}, None
        if exact:
            return R, {show(lf): f"bounded by the loop's {trips} iterations"
                       for lf in free if not _inside(step(R)[1][lf.index], R[lf.index])}, None

        if getattr(self, "threshold_widening", False):   # stream loops (siliconize.stream)
            Rt = _threshold_widen(step, prev, R, free)
            if Rt is not None:
                return Rt, {}, None

        # widening: push the growing bounds to "infinity", then narrow
        Rw = dict(R)
        for lf in free:
            (plo, phi), (lo, hi) = prev[lf.index], R[lf.index]
            Rw[lf.index] = (-BIG if lo < plo else lo, BIG if hi > phi else hi)
        _, N = step(Rw)
        unbounded = {lf.index for lf in free if not _inside(N[lf.index], Rw[lf.index])}
        R = Rw
        for _ in range(NARROW_ROUNDS):
            info, N = step(R)
            R2 = dict(R)
            for lf in free:
                if lf.index not in unbounded:
                    a, b = init[lf.index], _assigned_range(info["next"][lf.index], info["regs"][lf.index]) or N[lf.index]
                    R2[lf.index] = (min(a[0], b[0]), max(a[1], b[1]))
            if R2 == R:
                break
            R = R2
        unbounded |= {lf.index for lf in free if abs(R[lf.index][0]) >= BIG // 2 or abs(R[lf.index][1]) >= BIG // 2}
        if not unbounded:
            return R, {}, None

        # accumulators: x = x + d (d independent of the unbounded variables), bounded by the trip count
        U = {lf.index for lf in free if lf.index in unbounded}
        for lf in free:
            if lf.index in U:
                R[lf.index] = (-BIG, BIG)
        info, N = step(R)
        regs = info["regs"]
        u_ids = {regs[i].id for i in U}
        deps = _dependencies(info["graph"])
        by_reg = {regs[i].id: lf for lf in free for i in [lf.index] if lf.index in U}

        def fail(reason, culprit=None, ids=()):
            culprit = culprit or next((by_reg[i] for i in sorted(ids) if i in by_reg), None) or \
                next(lf for lf in free if lf.index in U)
            loop = "for _ in range(N): ... break"
            return self.error(
                f"cannot bound the value range of loop variable {show(culprit)!r} ({reason}). "
                f"Give it a fixed width with an explicit wrap, e.g. {culprit.name} = UInt[16](...) or "
                f"SInt[16](...) (it wraps identically in Python), or bound the loop: {loop}", self.loop)

        for lf in state:
            # (a counted loop's trip bound is its own: a bounded register may then depend on an accumulator, e.g. a
            # clamped result; a while loop's bound is the state space of the bounded registers, which must not)
            if trips is None and lf.index not in U and deps[info["next"][lf.index].id] & u_ids:
                raise fail(f"it feeds the update of {show(lf)!r}", ids=deps[info["next"][lf.index].id] & u_ids)
        T = trips
        if T is None and getattr(self, "unbounded_iterations", False):
            raise fail("a stream has no bound on its length, so it can grow without limit")
        if T is None:
            if deps[info["stay"].id] & u_ids:
                raise fail("the loop condition depends on it and the iteration count is unknown",
                           ids=deps[info["stay"].id] & u_ids)
            T = 1
            for lf in state:
                if lf.index not in U:
                    lo, hi = R[lf.index]
                    T *= hi - lo + 1
        if T > MAX_TRIPS:
            raise fail(f"the loop may run up to {T} times")
        how = {}
        derived = []
        for lf in free:
            if lf.index not in U:
                continue
            d = _delta(info["next"][lf.index], regs[lf.index].id, u_ids, deps)
            if d is None:
                derived.append(lf)
                continue
            a = init[lf.index]
            if d[2] is not None:                 # restarts: the value is a restart value plus at most T increments
                a = (min(a[0], d[2][0]), max(a[1], d[2][1]))
            R[lf.index] = (a[0] + min(0, T * d[0]), a[1] + max(0, T * d[1]))
            how[show(lf)] = f"accumulator, step in [{d[0]}, {d[1]}], at most {T} iterations"
        if derived:
            # Registers that only hold or copy values computed from the accumulators (a result list written once
            # per row): with the accumulators bounded, the range from their start values up is a fixed point.
            for lf in derived:
                R[lf.index] = init[lf.index]
            for _ in range(ASCEND_LIMIT):
                _, N = step(R)
                R2 = dict(R)
                for lf in derived:
                    R2[lf.index] = (min(R[lf.index][0], N[lf.index][0]), max(R[lf.index][1], N[lf.index][1]))
                if R2 == R:
                    break
                R = R2
            else:
                raise fail("it is not a simple accumulator x = x + d", culprit=derived[0])
            for lf in derived:
                how[show(lf)] = "holds or copies bounded accumulators"
        return R, how, (T if trips is None else None)


def _assigned_range(node, reg):
    """Range of the values a register is *assigned*: its next value `node` without the branches that hold it (``if c:
    x = f(...)`` is ``mux(c, f, x)``, and the hold branch is `x` itself). The register is its start value or one of
    those assigned values at every iteration, so it stays in the hull of the two, even where the widened range of `x`
    itself is unbounded (a clamped counter that only counts up while a condition holds). A mux with no hold branch is
    taken whole (its range is tighter than its arms'). None: nothing is assigned."""
    if node is reg:
        return None
    if node.op == "mux" and (node.args[1] is reg or node.args[2] is reg):
        return _assigned_range(node.args[2 if node.args[1] is reg else 1], reg)
    return node.lo, node.hi


def _threshold_widen(step, prev, R, free, tries: int | None = None):
    """Widening with thresholds: move each growing bound to the next constant the loop compares
    against (`count == 255`, `col < W - 1`, ...) and keep it if one iteration maps the ranges into
    themselves (then they hold for every iteration, by induction). None if no threshold works."""
    info, _ = step(R)
    ks = set()
    for n in info["graph"].nodes:
        if n.op in COMPARE_OPS:
            for a in n.args:
                if a.is_const:
                    v = a.attrs["value"]
                    ks |= {v - 1, v, v + 1}
    ts = sorted(ks)
    # each round moves a growing bound to the next threshold: a counter can pass every constant the design
    # compares against (a state machine with many states compares `pc == k` for every k) before it reaches its own
    tries = tries or max(12, len(ts) + 4)
    Rt = dict(R)

    def up(v):
        return next((t for t in ts if t >= v), None)

    def down(v):
        return next((t for t in reversed(ts) if t <= v), None)

    grow = {}
    for lf in free:
        (plo, phi), (lo, hi) = prev[lf.index], R[lf.index]
        grow[lf.index] = (lo < plo, hi > phi)
    for _ in range(tries):
        for lf in free:
            lo, hi = Rt[lf.index]
            g_lo, g_hi = grow[lf.index]
            if g_lo:
                lo = down(lo)
            if g_hi:
                hi = up(hi)
            if lo is None or hi is None:
                return None
            Rt[lf.index] = (lo, hi)
        _, N = step(Rt)
        bad = [lf for lf in free if not _inside(N[lf.index], Rt[lf.index])]
        if not bad:
            return Rt
        grow = {lf.index: (N[lf.index][0] < Rt[lf.index][0], N[lf.index][1] > Rt[lf.index][1]) for lf in free}
        for lf in free:  # the next threshold beyond the violation
            lo, hi = Rt[lf.index]
            nlo, nhi = N[lf.index]
            Rt[lf.index] = (min(lo, nlo), max(hi, nhi))
    return None


def _show(lf) -> str:
    return lf.name + "".join(f"[{i}]" for i in lf.path)


def _inside(r, outer) -> bool:
    return outer[0] <= r[0] and r[1] <= outer[1]


def _dependencies(graph) -> dict[int, frozenset]:
    deps: dict[int, frozenset] = {}
    for n in graph.nodes:
        if n.op == "reg":
            deps[n.id] = frozenset([n.id])
        elif not n.args:
            deps[n.id] = frozenset()
        else:
            s = frozenset()
            for a in n.args:
                s |= deps[a.id]
            deps[n.id] = s
    return deps


def _delta(n: Node, reg_id: int, u_ids, deps):
    """(dlo, dhi, restart) for a register's next value `n`: it is the register plus an increment in [dlo, dhi]
    that does not depend on any unbounded register, or (a branch of a mux) a restart value that does not depend
    on the register at all; `restart` is the hull (lo, hi) of those restart values, None if there are none.
    None if `n` has another form."""
    if n.id == reg_id:
        return (0, 0, None)
    if n.op == "assume":
        return _delta(n.args[0], reg_id, u_ids, deps)
    if n.op in ("add", "sub"):
        a, b = n.args
        if reg_id in deps[a.id] and not deps[b.id] & u_ids:
            d = _delta(a, reg_id, u_ids, deps)
            if d is None:
                return None
            return (d[0] + b.lo, d[1] + b.hi, d[2]) if n.op == "add" else (d[0] - b.hi, d[1] - b.lo, d[2])
        if n.op == "add" and reg_id in deps[b.id] and not deps[a.id] & u_ids:
            d = _delta(b, reg_id, u_ids, deps)
            return None if d is None else (d[0] + a.lo, d[1] + a.hi, d[2])
        return None
    if n.op == "mux":
        parts = []
        for branch in n.args[1:]:
            if reg_id not in deps[branch.id] and not deps[branch.id] & u_ids:
                parts.append((0, 0, (branch.lo, branch.hi)))      # a restart: acc = bias on the next row
                continue
            d = _delta(branch, reg_id, u_ids, deps)
            if d is None:
                return None
            parts.append(d)
        starts = [p[2] for p in parts if p[2] is not None]
        restart = (min(r[0] for r in starts), max(r[1] for r in starts)) if starts else None
        return (min(p[0] for p in parts), max(p[1] for p in parts), restart)
    return None


def _reg_name(lf) -> str:
    base = {HIDDEN_COUNTER: "iter", HIDDEN_STOP: "iter_end"}.get(lf.name, lf.name).rsplit(".", 1)[-1]  # a caller's variable: its name
    return base + "".join(f"_{i}" for i in lf.path) + "_q"


def compile_function(compiler, fdef, top, arg_types, out_spec, out_is_tuple):
    """Compile a function with hardware loops to a SeqGraph; None if it has none (plain datapath)."""
    from .frontend import CompileError

    g, env = compiler.new_graph(top, arg_types, out_spec, out_is_tuple, cls=SeqGraph)
    lowering = _Lowering(compiler, fdef, g)
    try:
        result = lowering.run(env, out_spec)
    except CompileError:
        if not lowering.saw_loop and not lowering.saw_helper_loop and not any(
                isinstance(s, ast.While) for s in fdef.body):
            return None  # let the ordinary frontend report it
        raise
    if result is None:
        return None
    if g.stages:
        g.prune()
        _check_no_stale_inputs(g)
    g.warnings = list(dict.fromkeys(g.warnings))
    return g


def _check_no_stale_inputs(g: SeqGraph) -> None:
    """Input ports are valid only on the accepting cycle (leaving the idle state): every later cycle must read
    their latched copies. A loop (or a later transition) reading an input port would see the next call's
    arguments, which no single-call model of the design can notice, so it is checked structurally."""
    roots = [r for s in g.stages for r in [s.stay, *s.next]]
    for t in g.transitions[1:]:
        roots += [t.ret, *(t.outputs or []), *(t.init or [])]
    seen, stack = set(), list(roots)
    while stack:
        n = stack.pop()
        if n.id in seen:
            continue
        seen.add(n.id)
        if n.op == "input":
            raise AssertionError(f"internal error: input {n.name} is read after the accepting cycle (not latched)")
        stack.extend(n.args)


# ---------------------------------------------------------------------------
# Verilog
# ---------------------------------------------------------------------------
def _fsm_literal(value: int) -> str:
    """A sized *signed* Verilog literal holding exactly `value`."""
    if value >= 0:
        return f"{value.bit_length() + 1}'sd{value}"
    return f"(-{(-value).bit_length() + 1}'sd{-value})"


class FsmEmitter(VerilogEmitter):
    """Verilog-2001 for a SeqGraph.

    Emission rule (portable across XST/Vivado/Quartus/...): every wire and register is
    declared with its true signedness, every arithmetic/compare/mux operand is a *signed
    operand expression* (`sop`), and all widening is left to Verilog's context extension.
    Sign extension is never written by hand (XST mis-merges replicated sign bits into DSPs).
    """

    literal = staticmethod(_fsm_literal)

    def __init__(self, graph: SeqGraph, source: str = ""):
        self.state_names = ["S_IDLE"] + [f"S_LOOP{k + 1}" for k in range(len(graph.stages))]
        super().__init__(graph, source, ["state", *self.state_names])
        self.sw = max(1, len(graph.stages).bit_length())

    def emit_m2(self, n: Node) -> list[str]:
        # The table, divider and shift operations (tables, dividers, variable shifts) have always been written with the datapath
        # emitter's literal format; kept so generated files stay byte-identical (unifying the two formats
        # would be an output change).
        self.literal = VerilogEmitter.literal
        try:
            return super().emit_m2(n)
        finally:
            del self.literal

    def emit(self) -> str:
        from . import __version__

        g = self.g
        L = [f"// Generated by siliconize {__version__} from {self.source or g.name}",
             "// Do not edit by hand: change the Python source and recompile.",
             "`default_nettype none", ""]
        L.append(f"// Multi-cycle top level of `{g.name}`: an FSM with {len(g.stages)} hardware loop state(s),")
        L.append("// one loop iteration per clock cycle. in_ready is high only when idle and no result is waiting;")
        L.append("// out_valid stays high (results held) until out_ready takes the result.")
        L.append(f"// Latency: 1 + sum(iterations + 1) cycles, at most {g.max_latency}.")
        L.append("/* verilator lint_off UNUSEDSIGNAL */")
        L.append("/* verilator lint_off WIDTHEXPAND */")
        L.append("/* verilator lint_off WIDTHTRUNC */")
        ports = ["    input  wire clk", "    input  wire rst", "    input  wire in_valid", "    output wire in_ready"]
        ports += [f"    input  wire {decl(n.attrs['type'])} {name}" for n, name in zip(g.inputs, self.in_names)]
        ports += ["    output reg  out_valid", "    input  wire out_ready"]
        ports += [f"    output reg  {decl(t)} {name}" for (_, _, t), name in zip(g.outputs, self.out_names)]
        L.append(f"module {g.module} (")
        L += [p + ("," if i < len(ports) - 1 else "") for i, p in enumerate(ports)]
        L.append(");")
        for k, name in enumerate(self.state_names):
            what = "waiting for an input" if k == 0 else f"{g.stages[k - 1].kind} loop at line {g.stages[k - 1].line}"
            L.append(f"    localparam [{self.sw - 1}:0] {name} = {self.sw}'d{k};  // {what}")
        L.append(f"    reg [{self.sw - 1}:0] state;")
        L.append("")
        for k, s in enumerate(g.stages):
            for r, is_state in zip(s.regs, s.is_state):
                kind = "loop-carried" if is_state else "latched input value"
                L.append(f"    reg {decl(r.type)} {self.names[r.id]};  // {self.state_names[k + 1]} {kind}, "
                         f"{r.type} in [{r.lo}, {r.hi}]" + self.note(self.names[r.id], r))
        L.append("")
        for n in self.live:
            if n.op in ("input", "const", "reg"):
                continue
            if n.op in ir.M2_OPS:  # division, variable shifts, run-time indexing: the datapath emitter's code
                L += ["    " + x for x in self.emit_m2(n)]
                continue
            L.append(f"    {self.mac_guard(n)}wire {decl(n.type)} {self.names[n.id]} = {self.expr(n)};  "
                     f"// {n.type} in [{n.lo}, {n.hi}]" + self.note(self.names[n.id], n))
        L.append("")
        L.append("    assign in_ready = (state == S_IDLE) && (!out_valid || out_ready);")
        L.append("")
        # control: state and out_valid (reset)
        L.append("    always @(posedge clk) begin")
        L.append("        if (rst) begin")
        L.append("            state     <= S_IDLE;")
        L.append("            out_valid <= 1'b0;")
        L.append("        end else begin")
        L.append("            if (out_ready) out_valid <= 1'b0;  // the result is taken")
        L.append("            case (state)")
        L.append("                S_IDLE: if (in_valid && in_ready) begin")
        L += self._leave(0, control=True, ind=" " * 20)
        L.append("                end")
        for k, s in enumerate(g.stages):
            L.append(f"                {self.state_names[k + 1]}: if (!{self.cond(s.stay)}) begin")
            L += self._leave(k + 1, control=True, ind=" " * 20)
            L.append("                end")
        L.append("                default: state <= S_IDLE;")
        L.append("            endcase")
        L.append("        end")
        L.append("    end")
        L.append("")
        # datapath: registers (no reset needed)
        L.append("    always @(posedge clk) begin")
        L.append("        case (state)")
        L.append("            S_IDLE: if (in_valid && in_ready) begin")
        L += self._leave(0, control=False, ind=" " * 16)
        L.append("            end")
        for k, s in enumerate(g.stages):
            L.append(f"            {self.state_names[k + 1]}: if ({self.cond(s.stay)}) begin")
            for r, nx in zip(s.regs, s.next):
                if nx is not r:
                    L.append(f"                {self.names[r.id]} <= {self.sop(nx)};"
                             + self.note(self.names[r.id], nx, r))
            L.append("            end else begin")
            L += self._leave(k + 1, control=False, ind=" " * 16)
            L.append("            end")
        L.append("            default: begin end")
        L.append("        endcase")
        L.append("    end")
        L.append("endmodule")
        L.append("/* verilator lint_on WIDTHTRUNC */")
        L.append("/* verilator lint_on WIDTHEXPAND */")
        L.append("/* verilator lint_on UNUSEDSIGNAL */")
        L.append("")
        L.append("`default_nettype wire")
        return "\n".join(L) + "\n"

    def _leave(self, k: int, control: bool, ind: str) -> list[str]:
        """Statements for leaving state k (0 = idle): finish with a result, or enter loop state k+1."""
        g = self.g
        t = g.transitions[k]
        if control:
            finish = [f"{ind}state     <= S_IDLE;", f"{ind}out_valid <= 1'b1;"]
            go = [f"{ind}state <= {self.state_names[k + 1]};"] if t.init is not None else []
        else:
            finish = [f"{ind}{name} <= {self.sop(n)};" + self.note(name, n)
                      for name, n in zip(self.out_names, t.outputs or [])]
            go = [f"{ind}{self.names[r.id]} <= {self.sop(v)};" + self.note(self.names[r.id], v, r)
                  for r, v in zip(g.stages[k].regs, t.init)] if t.init is not None else []
        ret = t.ret
        if ret.is_const:
            return finish if ret.attrs["value"] else go
        inner = "    "
        out = [f"{ind}if ({self.cond(ret)}) begin"] + [inner + x for x in finish] + [f"{ind}end else begin"]
        out += [inner + x for x in go] + [f"{ind}end"]
        return out


@srcmap.emitter
def emit_verilog(graph: SeqGraph, source: str = "") -> str:
    if getattr(graph, "scheduled", False):  # explicit schedule (phases, shared units, lanes)
        from .scheduling import emit_verilog as emit_scheduled

        return emit_scheduled(graph, source)
    return FsmEmitter(graph, source).emit()
