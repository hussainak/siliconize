# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Loop-carried lists in RAM.

A hardware loop carries a list (``xs = [0] * 64``; ``xs, ys = stage(xs, ...)``) as one register per element.
Every element read by a run-time index then costs a multiplexer, and every element a load / hold select:
for a few hundred bits that is most of a small FPGA. This pass runs on a SeqGraph before it is scheduled
(``scheduling.apply``) and turns such lists into RAMs, which every FPGA infers from a plain
``reg [W-1:0] mem [0:D-1]`` with one synchronous write port and one registered read port.

**Which lists** (the rule, nothing per design).  A list becomes a RAM when

1. it is loop-carried (written in the loop body) and one-dimensional, and its elements x word width
   (the union of the elements' proven ranges) is at least ``timing.RAM_MIN_BITS`` (``timing.RAM_MIN_BITS_STORED`` for a list that
   is only updated by a few indexed stores) (register file: ~2 LUT-equivalents
   per bit plus read multiplexers; RAM: about a third of a LUT per bit for the loader);
2. every read, in the loop and in the later loops, is a constant index (``xs[3]``, one read per distinct element) or a
   run-time index over the whole list (``xs[i]``, also over a permutation or a slice of its elements: a transposed tensor
   is a ROM of addresses), and every write is understood (below), and every written value fits the word.
Anything else keeps its registers. Designs with no such list are not changed at all.

**Later readers.** The registers of a finished loop hold still, so the loops after it read a list directly (they are not
passed on through the transitions). A converted list's later readers are rewritten in place (``_rewritten``): a
register becomes a RAM read, a ``sel`` over registers a RAM read at the index (through a ROM of addresses when the
elements are not consecutive). The RAM holds the list as it was when the last iteration began: a loop that stores in its
last iteration and leaves with the stores in its exit values (a chain over the old words) hands those on instead, and a
read of such values at a run-time index keeps its registers. A loop whose exit check comes first (``if t == n: break``
before the body, as the loops of ``ml/folded.py`` do) leaves with every store done and the plain registers as its exit
values, so every later loop reads the RAM: a pipeline of loops over tensors (a transformer) is a chain of RAMs.

**Reads** are ``memrd(addr)`` nodes: the RAM has a synchronous read, so the address is taken in one cycle and the
value is there one cycle later (the scheduler places consumers accordingly and serialises reads on the one read
port). **Writes** are ``memwr(addr, data, en)`` nodes, one write port, one write per cycle:

* *chain form*: ``xs[i] = v`` (possibly under ``if`` conditions, possibly several in a row) is recognised from the
  per-element ``mux(i == j, v, old_j)`` chains the frontend builds: each store becomes one write, in program order
  (the last store wins, as in Python). Such a list is updated *in place*: its writes are scheduled after every read of
  the iteration, so all reads see the values of the iteration's start (the registers' semantics), and they are
  enabled only when the loop continues (``stay``), so leaving the loop (and the exit values, which are computed from
  the old list) never sees a half-updated list.
  A read of the list after such a store in the same iteration (``xs[i] = v; w = xs[j]``) is *forwarded*: the RAM's word
  at the read's address, replaced by ``v`` where the store's condition holds and its index equals that address (one
  compare and one multiplexer per store, the last store winning), so it equals Python for any addresses.
* *whole-list form*: otherwise every element whose next value differs from its current value is one write with a
  constant address (``xs, ys = stage(xs, ys)``). If that is every element the list is *double-buffered*: the loop
  reads one half of a RAM of twice the size and writes the other, and a one-bit register swaps the halves when
  the loop repeats (iteration reads cannot be disturbed by the writes, so reads and writes need no order). Otherwise
  the list is updated in place as above.

**Loading.**  A RAM is filled before the loop starts. The values the list has when the loop is entered (computed
from the input ports and earlier code, valid only on the accepting cycle) are latched in registers and written,
one element per cycle, by an extra loop state inserted before the loop (``Stage`` of kind ``"load"``, a counter
and one ``memwr`` per RAM); the loop's other registers wait in latch registers meanwhile. The first result
therefore takes ``depth`` cycles longer. Constant initial elements need no latch. A list that is the previous loop's RAM
handed on whole (every word, in order, possibly shifted by a conditional push ``xs = xs[1:] + [v]``) is not latched
at all: the load stage reads the old RAM word by word (a latch for its bank, the push condition and the pushed value)
and writes the new one (ocr8_cnn: 756 flip-flops of exit-phase registers and 756 of latches and a 108-way select gone,
the 4-channel model of docs/ML.md fits the XC6SLX9 slices).

The cycle-accurate reference model (``ScheduledGraph.run``) models the RAM exactly (read value taken at the
read's cycle, writes applied at the end of theirs), so the model-versus-Python check covers this pass.
"""

from __future__ import annotations

import copy

from . import ir, timing
from .ir import Node
from .sequential import Stage, Transition
from .types import HWType, signed_width, type_for_range


class Memory:
    """One RAM: ``depth`` words of ``type``; ``banks`` is 2 for a double-buffered list (word = bank bit + index)."""

    def __init__(self, name: str, depth: int, banks: int, lo: int, hi: int, init: list[int] | None = None):
        self.name, self.depth, self.banks = name, depth, banks
        self.init = init          # a run-time table (see runtime_tables): its words at power-up, written over the link later
        self.aw = max(1, (depth - 1).bit_length())      # index bits
        self.lo, self.hi = lo, hi
        self.type = type_for_range(lo, hi)
        self.words = banks << self.aw

    @property
    def in_place(self) -> bool:
        return self.banks == 1

    @property
    def is_table(self) -> bool:
        return self.init is not None

    def __repr__(self):
        return f"Memory({self.name}, {self.words} x {self.type})"


class _Plan:
    """What the pass decided for one list."""

    def __init__(self, name, idx, regs, lo, hi):
        self.name, self.idx, self.regs, self.lo, self.hi = name, idx, regs, lo, hi
        self.writes: list = []        # (enable | None, address, data) in program order, original nodes
        self.banks = 1
        self.mem: Memory | None = None


def _lists(stage: Stage):
    """The one-dimensional loop-carried lists of a loop: {name: [register index of element 0, 1, ...]}."""
    groups: dict[str, dict[int, int]] = {}
    for i, (_, path) in enumerate(stage.paths):
        if stage.is_state[i] and len(path) == 1:
            groups.setdefault(stage.paths[i][0], {})[path[0]] = i
    return {name: [d[j] for j in range(len(d))] for name, d in groups.items() if sorted(d) == list(range(len(d)))}


def _stores(g, x: Node, base: Node, j: int, indexes: frozenset | None = None):
    """Next value `x` of element j as stores over `base` (its current value): [(conditions, index, value)] in program
    order, or None if `x` is not a chain of ``i == j ? v : earlier`` and ``c ? stores over earlier : earlier``. With
    `indexes` (node ids), only a comparison with one of those is the index of a store: a condition such as
    ``ph == 2`` is also ``i == j`` for the element j = 2 (see _chain_writes)."""
    if x is base:
        return []
    if x.op != "mux":
        return None
    c, a, b = x.args
    if c.op == "eq":
        p, q = c.args
        idx = p if q.is_const and not p.is_const and q.attrs["value"] == j else \
            q if p.is_const and not q.is_const and p.attrs["value"] == j else None
        if idx is not None and (indexes is None or idx.id in indexes):
            before = _stores(g, b, base, j, indexes)
            return None if before is None else before + [((), idx, a)]
    before, inner = _stores(g, b, base, j, indexes), _stores(g, a, b, j, indexes)
    if before is None or inner is None:
        return None
    return before + [((c,) + conds, idx, v) for conds, idx, v in inner]


def _chain_writes(g, regs, nexts):
    """Writes of the chain form [(enable | None, address, data)] in program order, or None.

    The frontend writes ``xs[i] = v`` as ``mux(i == j, v, old_j)`` for every element j (and an enclosing ``if c`` as
    ``mux(c, ..., old_j)``). If every written element has the same chain of stores (same conditions, index and value
    nodes), the chain is these stores, in this order. A wrap to the register's type around the chain (the range
    analysis casts a next value its interval is not inside of) moves onto the stored values: the current value is in
    the type, so wrapping it changes nothing.

    A condition that compares with a constant (``if ph == 2:``) looks like the index test ``i == j`` of the element
    j = 2, and that element then parses differently from the others. The chains disagree then; the index is the node
    that most of the elements compare with their own number, and the elements are parsed again with only that one
    allowed as an index. (Without this the list is updated as a whole, every element a write of its own: 128 states
    and a 128-way multiplexer for the output of a float LayerNorm or Softmax loop.)"""
    stores = _element_stores(g, regs, nexts)
    first = _longest_chain(stores)
    if first is None and stores:
        votes: dict[int, int] = {}
        for chains in stores:
            for _, idx, _ in chains or []:
                votes[idx.id] = votes.get(idx.id, 0) + 1
        stores = _element_stores(g, regs, nexts, frozenset(i for i, v in votes.items() if 2 * v > len(stores)))
        first = _longest_chain(stores)
    if first is None:
        return None
    writes = []
    for conds, idx, v in first:
        en = None
        for c in conds:
            en = c if en is None else _built(g, ir.merge_src(en.src, c.src), "and", en, c)
        writes.append((en, idx, v))
    return writes


def _element_stores(g, regs, nexts, indexes=None):
    """The stores of every written element (see _stores), None for an element that is not a chain."""
    lists = []
    for j, (r, x) in enumerate(zip(regs, nexts)):
        if x is r:
            continue
        wrap = None
        if x.op == "cast" and x.attrs["type"].min <= r.lo and r.hi <= x.attrs["type"].max:
            wrap, x = x.attrs["type"], x.args[0]
        chain = _stores(g, x, r, j, indexes)
        if chain and wrap is not None:
            chain = [(conds, idx, _built(g, v.src, "cast", v, type=wrap)) for conds, idx, v in chain]
        lists.append(chain or None)
    return lists


def _longest_chain(lists):
    """The stores shared by the elements' chains, or None. An element has a store only if its index can reach it (the
    frontend leaves the others out), so the elements' lists differ in which stores they contain; the stores are the
    longest list, and every other list must be a subsequence of it."""
    if not lists or None in lists:
        return None
    key = lambda st: (tuple(c.id for c in st[0]), st[1].id, st[2].id)  # noqa: E731
    first = max(lists, key=len)
    for chain in lists:
        it = iter(key(st) for st in first)
        if not all(any(k == f for f in it) for k in map(key, chain)):
            return None
    return first


def _built(g, src, op, *args, **attrs):
    """g.op(op, *args, **attrs) implementing the source references `src`."""
    with ir.source(src):
        return g.op(op, *args, **attrs)


class Table:
    """A list of the program whose words are loaded at run time (``RUNTIME_TABLES`` of the module): ``depth`` words of
    ``type``; ``init`` is what the Python program holds, the words at power-up."""

    def __init__(self, name: str, type: HWType, init: list[int]):
        self.name, self.type, self.init = name, type, list(init)


def runtime_tables(graph):
    """The graph with every read of a run-time table (a ``tblrd`` node, made by the frontend) turned into a read of its
    RAM (``memrd``): one RAM per table, written from outside (the design's table write port, see scheduling.py) and never
    by the design, so its words are not part of the program's behaviour but of the data loaded. A table is read in loops
    only (a read has a cycle of latency; there is no loop to give it one in straight-line code)."""
    reads = [n for n in graph.nodes if n.op == "tblrd"]
    if not reads:
        return graph
    out = copy.copy(graph)
    out.memories = list(getattr(graph, "memories", []))
    out._live = None
    out._cone_cache = None
    mems: dict[str, Memory] = {}
    for n in reads:
        t = n.attrs["table"]
        if t.name not in mems:
            mems[t.name] = Memory(t.name, len(t.init), 1, t.type.min, t.type.max, t.init)
    out.memories += mems.values()
    roots = []
    for st in graph.stages:
        roots += [st.stay] + list(st.next) + list(st.writes)
    for tr in graph.transitions:
        roots += [tr.ret] + list(tr.outputs or []) + list(tr.init or [])
    seen = _reachable(roots)
    memo: dict[int, Node] = {}
    for n in sorted((n for n in graph.nodes if n.id in seen), key=lambda n: n.id):
        args = [memo.get(a.id, a) for a in n.args]
        if n.op == "tblrd":
            memo[n.id] = graph._new("memrd", args, n.lo, n.hi, {"mem": mems[n.attrs["table"].name], "var": True}, src=n.src)
        elif any(x is not y for x, y in zip(args, n.args)):
            new = graph._new(n.op, args, n.lo, n.hi, dict(n.attrs), src=n.src)
            new.name = n.name
            memo[n.id] = new
    m = lambda x: memo.get(x.id, x) if x is not None else None  # noqa: E731
    for tr in graph.transitions:
        for x in [tr.ret] + list(tr.outputs or []) + list(tr.init or []):
            if x is not None and any(a.op == "memrd" and a.attrs["mem"].is_table for a in _cone(m(x))):
                raise ValueError("a run-time table can only be read inside a loop")
    stages = []
    for st in graph.stages:
        c = copy.copy(st)
        c.stay, c.next, c.writes = m(st.stay), [m(x) for x in st.next], [m(x) for x in st.writes]
        stages.append(c)
    out.stages = stages
    out.transitions = [Transition(m(t.ret), None if t.outputs is None else [m(x) for x in t.outputs],
                                  None if t.init is None else [m(x) for x in t.init]) for t in graph.transitions]
    return out


def tables(graph) -> list[Memory]:
    """The run-time tables (RAMs loaded from outside) of a scheduled design, in write-select order."""
    return [m for m in getattr(graph, "memories", []) if m.is_table]


def table_port(graph) -> dict | None:
    """The table write port of the design module (None: no run-time tables): ``tw_valid`` writes word ``tw_addr`` of the
    table numbered ``tw_mem`` (the position in :func:`tables`) with the low bits of ``tw_data``. Their widths are the
    widest table's: the same port serves them all, and the board wrapper packs one write into one link frame."""
    ts = tables(graph)
    if not ts:
        return None
    return {"mem_bits": max(1, (len(ts) - 1).bit_length()), "addr_bits": max(m.aw for m in ts),
            "data_bits": max(m.type.width for m in ts),
            "tables": [{"name": m.name, "depth": m.depth, "width": m.type.width, "signed": m.type.signed,
                        "init": list(m.init)} for m in ts]}


def _cone(x):
    """`x` and every node it is computed from."""
    seen, stack, nodes = set(), [x], []
    while stack:
        n = stack.pop()
        if n.id not in seen:
            seen.add(n.id)
            nodes.append(n)
            stack.extend(n.args)
    return nodes


def _reachable(roots) -> set[int]:
    """The ids of the nodes `roots` are computed from (and of the roots)."""
    seen, stack = set(), list(roots)
    while stack:
        n = stack.pop()
        if n.id not in seen:
            seen.add(n.id)
            stack.extend(n.args)
    return seen


def apply(graph, fam=None):
    """The graph with its eligible loop-carried lists in RAM (the graph itself if there are none)."""
    if not getattr(graph, "stages", None):
        return graph
    graph = runtime_tables(graph)
    g = graph
    out = copy.copy(g)
    out.memories = list(getattr(g, "memories", []))
    out._live = None
    out._cone_cache = None
    # the loops still to do and the transitions after them: a RAM's later readers are rewritten in place of these
    todo, after = list(g.stages), list(g.transitions[1:])
    stages, trans = [], [g.transitions[0]]
    changed = False
    for k in range(len(todo)):
        st, post = todo[k], after[k]
        start = _mark(g)
        plans = []
        for name, idx in _lists(st).items():
            mark = _mark(g)
            plan = _plan(g, st, name, idx)
            if plan is None:
                _restore(g, mark)
            else:
                plans.append(plan)
        done = _convert(out, st, trans[-1], post, plans, len(stages), todo[k + 1:], after[k + 1:]) if plans else (
            [st], [trans[-1], post], (todo[k + 1:], after[k + 1:]))
        if done[0] == [st]:                      # no list of this loop needs a RAM: leave no trace
            _restore(g, start)
        else:
            changed = True
        stages += done[0]
        trans[-1] = done[1][0]
        trans += done[1][1:]
        todo[k + 1:], after[k + 1:] = done[2]
    if not changed:
        return graph
    for i, s in enumerate(stages):
        s.index = i
    out.stages, out.transitions = stages, trans
    return out


def _plan(g, st: Stage, name: str, idx: list[int]) -> _Plan | None:
    regs = [st.regs[i] for i in idx]
    nexts = [st.next[i] for i in idx]
    lo, hi = min(r.lo for r in regs), max(r.hi for r in regs)
    bits = len(regs) * signed_width(lo, hi)
    if bits < timing.RAM_MIN_BITS_STORED:
        return None
    if all(x is r for r, x in zip(regs, nexts)):
        return None                                 # never written: a constant table, not state
    plan = _Plan(name, idx, regs, lo, hi)
    writes = _chain_writes(g, regs, nexts)
    if bits < timing.RAM_MIN_BITS and (writes is None or len(writes) > timing.STORED_LIST_WRITES):
        return None                                 # (a list rewritten as a whole stays registers up to RAM_MIN_BITS)
    if writes is None:
        writes = [(None, g.const(j), x) for j, (r, x) in enumerate(zip(regs, nexts)) if x is not r]
        if len(writes) == len(regs):
            plan.banks = 2
    plan.writes = writes
    if any(not (lo <= w[2].lo and w[2].hi <= hi) for w in writes):
        return None                                 # a stored value does not fit the word
    return plan


def _mark(g):
    return len(g.nodes), dict(g._cse), dict(g.const_products), [n.src for n in g.nodes]


def _restore(g, mark):
    """Forget the nodes made since `mark`, so a list that stays registers leaves no trace (node numbers, and with
    them the generated names, and the source references are unchanged)."""
    n0, cse, products, srcs = mark
    del g.nodes[n0:]
    for n, src in zip(g.nodes, srcs):
        n.src = src
    g._cse.clear()
    g._cse.update(cse)
    g.const_products.clear()
    g.const_products.update(products)


class _Ineligible(Exception):
    def __init__(self, plan):
        self.plan = plan


def _convert(g, st: Stage, pre: Transition, post: Transition, plans: list[_Plan], at: int, later, later_trans):
    """The loop `st` with the lists of `plans` in RAM: ([load stage, loop stage], [pre', load->loop, post'], the later
    loops and transitions with their reads of the lists turned into RAM reads)."""
    while True:
        mark = _mark(g)
        try:
            return _convert_with(g, st, pre, post, plans, at, later, later_trans)
        except _Ineligible as e:          # a read that is not a constant or a whole-list index: keep that list
            _restore(g, mark)
            plans = [p for p in plans if p is not e.plan]
            if not plans:
                return [st], [pre, post], (later, later_trans)


def _copied_ram(items: list[Node], p: _Plan):
    """(first read, condition, appended value) if `items` (the values a list has when its loop is entered) are the
    previous loop's RAM handed on whole: every word read by the previous loop's exit (a memrd of a constant address,
    one bank), or, under one condition `c`, shifted by one place with a value appended (``xs = xs[1:] + [v]`` under
    ``if c``: item j is ``c ? word j+1 : word j``, the last ``c ? v : word n-1``). The loading loop can then copy the
    RAM instead of latching every word in a register and selecting among them. The condition and the appended value
    are None for a plain copy. The words must fit the list's word."""
    n = len(items)
    word = items[0]
    plain = items[0].op == "memrd"
    if not plain and items[0].op != "mux":
        return None
    first = items[0] if plain else items[0].args[2]
    if first.op != "memrd":
        return None
    mem, bank = first.attrs["mem"], first.args[1:]

    def is_word(v, j):
        return v.op == "memrd" and v.attrs["mem"] is mem and v.args[1:] == bank and v.args[0].is_const \
            and v.args[0].attrs["value"] == j

    cond = None if plain else items[0].args[0]
    for j, v in enumerate(items):
        if plain:
            ok = is_word(v, j)
        else:
            ok = v.op == "mux" and v.args[0] is cond and is_word(v.args[2], j) and (j == n - 1 or is_word(v.args[1], j + 1))
        if not ok:
            return None
    tail = None if plain else items[-1].args[1]
    lo = min([mem.lo] + ([tail.lo] if tail is not None else []))
    hi = max([mem.hi] + ([tail.hi] if tail is not None else []))
    if n != mem.depth or not p.lo <= lo or hi > p.hi:
        return None
    return first, cond, tail


def _rewritten(m, later, later_trans):
    """The later loops and transitions with `m` (the substitution of the converted lists' reads) applied."""
    def stage(ls):
        c = copy.copy(ls)
        c.stay, c.next, c.writes = m(ls.stay), [m(x) for x in ls.next], [m(x) for x in ls.writes]
        return c

    def transition(t):
        return Transition(m(t.ret), None if t.outputs is None else [m(x) for x in t.outputs],
                          None if t.init is None else [m(x) for x in t.init])

    return [stage(ls) for ls in later], [transition(t) for t in later_trans]


def _convert_with(g, st: Stage, pre: Transition, post: Transition, plans: list[_Plan], at: int, later, later_trans):
    # the RAM ports, the load loop and its counter implement the loop (the references of its registers)
    with ir.source(ir.merge_src(*(r.src for r in st.regs))):
        return _convert_in(g, st, pre, post, plans, at, later, later_trans)


def _convert_in(g, st: Stage, pre: Transition, post: Transition, plans: list[_Plan], at: int, later, later_trans):
    n_regs = len(st.regs)
    drop = {i for p in plans for i in p.idx}
    elem = {r.id: (p, j) for p in plans for j, r in enumerate(p.regs)}
    taken = {m.name for m in g.memories}
    for p in plans:
        name, n = p.name, 1
        while name in taken:                     # two lists of one name (two loops): each RAM keeps its own identity
            name, n = f"{p.name}_{n}", n + 1
        taken.add(name)
        p.mem = Memory(name, len(p.regs), p.banks, p.lo, p.hi)
    banked = any(p.banks == 2 for p in plans)
    bank = g.reg("bank", 0, 1, at + 1) if banked else None
    one = g.const(1)
    stay_ids = {}

    # nodes that stay (everything the loop body computes, with its list reads turned into RAM reads)
    keep = [i for i in range(n_regs) if i not in drop]
    roots = ([st.stay] + [st.next[i] for i in keep] + [post.ret] + list(post.outputs or []) + list(post.init or []))
    for p in plans:
        for en, a, d in p.writes:
            roots += [x for x in (en, a, d) if x is not None]
    # the later loops read the list as the registers that hold still after this loop: those reads become RAM reads too
    for ls in later:
        roots += [ls.stay] + list(ls.next) + list(ls.writes)
    for lt in later_trans:
        roots += [lt.ret] + list(lt.outputs or []) + list(lt.init or [])
    seen = _reachable(roots)
    # what the loop's own iteration computes: a read there after a store of the iteration is forwarded; the loops after it
    # read the list's exit values (a chain over the old words), which keep the registers as before
    body = _reachable([st.stay] + [st.next[i] for i in keep] + [x for p in plans for w in p.writes for x in w if x is not None])
    memo: dict[int, Node] = {}
    rd_cache: dict[tuple, Node] = {}

    def read(p: _Plan, addr: Node, lo: int, hi: int, var: bool, src) -> Node:
        key = (p.mem.name, addr.id)
        if key not in rd_cache:
            args = [addr] + ([bank] if p.banks == 2 else [])
            rd_cache[key] = g._new("memrd", args, lo, hi, {"mem": p.mem, "var": var}, src=src)
        return rd_cache[key].cite(src)

    def address(index, js, lo):
        """The RAM address of a read at `index` of a run-time ``sel`` over the elements `js` of the list."""
        if all(j == js[0] + i for i, j in enumerate(js)):
            off = js[0] - lo
            return index if off == 0 else g.op("add", index, g.const(off))
        # the list is a permutation, slice or repetition of the RAM's words (Transpose, Slice): a ROM of addresses
        return g.op("sel", index, *(g.const(j) for j in js), lo=lo)

    def forwarded(n):
        """(plan, element numbers, stores) if every candidate of the run-time ``sel`` `n` is an element with the same
        stores of this iteration applied (``xs[i] = v`` and then a read ``xs[k]``: ``mux(i == j, v, xs_j)`` per element
        j), else None. The read is then the RAM's word at the address, replaced by the value of the last store whose
        condition holds and whose index equals the address: equal to the register semantics for any addresses."""
        found = []
        for a in n.args[1:]:
            base = a
            while base.op == "mux" and base.id not in elem:
                base = base.args[2]
            if base.id not in elem:
                return None
            found.append((a, base) + elem[base.id])
        p = found[0][2]
        if any(f[2] is not p for f in found) or p.banks != 1 or all(f[0] is f[1] for f in found):
            return None
        indexes = frozenset(w[1].id for w in p.writes)
        chains = [_stores(g, a, base, j, indexes) for a, base, _, j in found]
        stores = _longest_chain(chains)
        return (p, [f[3] for f in found], stores) if stores else None

    touch: dict[int, frozenset] = {}      # what a node is computed from: (list, the element register or the RAM read of it)
    for n in sorted((n for n in g.nodes if n.id in seen), key=lambda n: n.id):
        own = frozenset([(id(elem[n.id][0]), n.id)]) if n.id in elem else frozenset()
        touch[n.id] = own.union(*(touch[a.id] for a in n.args))
        if n.op == "reg" and n.id in elem:
            p, j = elem[n.id]
            memo[n.id] = read(p, g.const(j), n.lo, n.hi, False, n.src)
        elif n.op == "sel" and any(a.id in elem for a in n.args[1:]):
            cands = [elem.get(a.id) for a in n.args[1:]]
            p = next(c[0] for c in cands if c)
            if any(c is None or c[0] is not p for c in cands):
                raise _Ineligible(p)
            index = memo[n.args[0].id]
            addr = address(index, [c[1] for c in cands], n.attrs["lo"])
            memo[n.id] = read(p, addr, n.lo, n.hi, True, n.src)
            touch[n.id] = frozenset([(id(p), -n.id)])      # (a RAM read, not an element register)
        elif n.op == "sel" and n.id in body and (fwd := forwarded(n)) is not None:
            p, js, stores = fwd
            addr = address(memo[n.args[0].id], js, n.attrs["lo"])
            val = read(p, addr, n.lo, n.hi, True, n.src)
            for conds, idx, v in stores:          # store-to-load forwarding (see `forwarded`)
                hit = g.op("eq", memo[idx.id], addr)
                for c in conds:
                    hit = g.op("and", hit, memo[c.id])
                val = g.op("mux", hit, memo[v.id], val)
            memo[n.id] = val
            touch[n.id] = frozenset([(id(p), -n.id)])
        else:
            if n.op == "sel" and len(n.args) > 2:      # a run-time index into values computed from a list's elements
                for p in plans:                         # (a read after a store of the same iteration, or of a derived
                    used = [frozenset(k for q, k in touch[a.id] if q == id(p)) for a in n.args[1:]]   # table): one RAM read
                    used = [u for u in used if u]                                                     # per element, unless
                    if len(used) > 1 and (n.id in body or not (len(set(used)) == 1 and min(used[0]) < 0 and len(used[0]) == 1)):
                        raise _Ineligible(p)
            args = [memo.get(a.id, a) for a in n.args]
            if any(x is not y for x, y in zip(args, n.args)):
                new = g._new(n.op, args, n.lo, n.hi, dict(n.attrs), src=n.src)
                new.name = n.name
                memo[n.id] = new
            else:
                memo[n.id] = n

    def m(x):
        return memo.get(x.id, x) if x is not None else None

    stay = m(st.stay)
    writes, seq = [], 0
    for p in plans:
        for en, a, d in p.writes:
            e = m(en)
            if p.banks == 1:                       # in place: only when the loop continues
                e = stay if e is None else g.op("and", e, stay)
            else:
                e = one
            args = [m(a), m(d), e] + ([bank] if p.banks == 2 else [])
            src = ir.merge_src(*(x.src for x in (en, d) if x is not None))   # the store (`xs[i] = v`)
            w = g._new("memwr", args, 0, 0, {"mem": p.mem, "seq": seq, "invert": p.banks == 2}, src=src or None)
            writes.append(w)
            seq += 1

    # the loop with its remaining registers (+ the bank toggle)
    new = Stage(st.index, st.line, st.kind)
    new.regs = [st.regs[i] for i in keep]
    new.next = [m(st.next[i]) for i in keep]
    new.is_state = [st.is_state[i] for i in keep]
    new.paths = [st.paths[i] for i in keep]
    new.notes = list(st.notes)
    new.trip_bound = st.max_trips                  # the state space of the registers dropped here still bounds it
    new.stay = stay
    new.writes = writes
    inits = [pre.init[i] for i in keep]
    if banked:
        new.regs.append(bank)
        new.next.append(g.op("sub", one, bank))
        new.is_state.append(True)
        new.paths.append(("bank", ()))
        inits.append(g.const(0))
    exit_t = Transition(m(post.ret), None if post.outputs is None else [m(x) for x in post.outputs],
                        None if post.init is None else [m(x) for x in post.init])
    # The load stage: latch the entry values, write them one element per cycle (all lists in step, the
    # shorter ones padded and disabled beyond their depth), and hold what the loop needs at entry meanwhile.
    depth = max(len(p.regs) for p in plans)
    ld = Stage(0, st.line, "load")
    cnt = g.reg("load_i", 0, depth - 1, at)
    ld.regs, ld.is_state, ld.paths = [cnt], [True], [("load_i", ())]
    ld.next = [g.op("cast", g.op("add", cnt, one), type=cnt.type)]
    ld.stay = g.op("lt", cnt, g.const(depth - 1))
    ld.trip_bound = depth
    init_vals = [g.const(0)]

    def latch(name, v, path):
        reg = g.reg(name, v.lo, v.hi, at)
        ld.regs.append(reg)
        ld.next.append(reg)
        ld.is_state.append(False)
        ld.paths.append(path)
        init_vals.append(v)
        return reg

    for p in plans:
        items = [pre.init[p.idx[j]] for j in range(len(p.regs))]
        copy = _copied_ram(items, p)
        if copy is not None:                     # a RAM handed on whole: copy it word by word (no registers)
            first, cond, tail = copy
            bank_in = [latch(f"{p.name}_src_bank", b, (p.name, ())) for b in first.args[1:]]
            addr = cnt
            if cond is not None:                 # xs[1:] + [v] if c: read word cnt + 1; the last word is v
                c_in = latch(f"{p.name}_shift", cond, (p.name, ()))
                addr = g.op("add", cnt, g.op("and", c_in, g.op("lt", cnt, g.const(len(items) - 1))))
            mem = first.attrs["mem"]          # any word: the range of the whole RAM, not of word 0
            data = g._new("memrd", [addr] + bank_in, mem.lo, mem.hi, {"mem": mem, "var": True})
            if cond is not None:
                last = g.op("and", c_in, g.op("eq", cnt, g.const(len(items) - 1)))
                data = g.op("mux", last, latch(f"{p.name}_tail", tail, (p.name, ())), data)
        else:
            items = [v if v.is_const else latch(f"{p.name}_{j}_in", v, (p.name, (j,))) for j, v in enumerate(items)]
            items += [g.const(0)] * (depth - len(items))
            data = g.op("sel", cnt, *items, lo=0)
        en = one if len(p.regs) == depth else g.op("lt", cnt, g.const(len(p.regs)))
        args = [cnt, data, en] + ([g.const(0)] if p.banks == 2 else [])
        ld.writes.append(g._new("memwr", args, 0, 0, {"mem": p.mem, "seq": 0, "invert": False}))
    hand = [v if v.is_const else latch(f"{r.name}_wait", v, ("wait", ())) for r, v in zip(new.regs, inits)]
    g.memories += [p.mem for p in plans]
    return ([ld, new], [Transition(pre.ret, pre.outputs, init_vals), Transition(g.const(0), None, hand), exit_t],
            _rewritten(m, later, later_trans))
