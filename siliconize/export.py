# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The compiler's own data as JSON-ready dictionaries: the dataflow graph with ranges, widths, delays and source
lines, and the schedule (phases, loops, shared units, pipeline stages). Nothing is derived here that the compiler
did not already know; see docs/SERVICE_PROTOCOL.md for the shapes."""

from __future__ import annotations

from . import timing


def source_refs(node) -> list[dict]:
    """The Python lines a node came from: ``[{"file", "line"}]`` (empty when the compiler did not record any)."""
    return [{"file": f, "line": line} for f, line in getattr(node, "src", ())]


def graph_kind(graph, plan=None) -> str:
    if getattr(graph, "is_cycle", False):
        return "cycle"
    if getattr(graph, "is_stream", False):
        return "stream"
    if getattr(graph, "stages", None) is not None and (getattr(graph, "scheduled", False) or graph.stages):
        return "fsm"
    return "pipeline" if plan is not None and plan.latency > 1 else "comb"


def _live(graph) -> list:
    live = getattr(graph, "live_nodes", None)
    return live() if live else []


def _unit_names(graph) -> dict[int, str]:
    names = {}
    for u in getattr(graph, "units", ()):
        for _, node in u.bindings:
            names[node.id] = f"{u.cls}{u.index}"
    return names


def _json_value(v):
    return v if isinstance(v, (bool, int, str)) or v is None else str(v)[:80]


def design_modules(netlist: dict) -> dict:
    """A Yosys ``write_json`` document without the modules of the vendor's cell library (black boxes: megabytes
    that describe no part of the design)."""
    def lib(m):
        a = m.get("attributes", {})
        return any(str(a.get(k, "")).strip("0") for k in ("blackbox", "whitebox"))

    return {**netlist, "modules": {k: m for k, m in netlist["modules"].items() if not lib(m)}}


def critical_path(graph, fam: str):
    """(ids of the nodes on the longest input-to-output path, its delay in ns), or None when the delay model has
    no rule for an operation of this graph."""
    try:
        arrival = timing.arrival_times(graph, fam)
        outs = [n for _, n, _ in graph.outputs] or _live(graph)
        node = max(outs, key=lambda n: arrival[n.id])
        total, path = arrival[node.id], [node.id]
        while node.args:
            node = max(node.args, key=lambda a: arrival[a.id])
            path.append(node.id)
        return path[::-1], total
    except (KeyError, ValueError, AttributeError, TypeError):
        return None


def period_estimate(graph, fam: str, plan=None) -> float | None:
    """The delay model's estimate of the shortest clock period (ns) of a dataflow design: its slowest cycle, which
    for a multi-cycle design is the slowest phase of its schedule and for a pipelined one its slowest stage (not
    the whole input-to-output path, which those designs spread over several cycles). None where the model has no
    figure: loops that were not scheduled for a clock."""
    try:
        if graph_kind(graph, plan) == "fsm":
            if not getattr(graph, "scheduled", False):
                return None
            return max(d for b in graph.blocks for d in b.delays) + timing.family(fam).reg_overhead
        return plan.est_period if plan is not None else timing.min_period(graph, fam)
    except (KeyError, ValueError, AttributeError, TypeError):
        return None


def ir_json(graph, fam: str, plan=None) -> dict:
    """Operations with value ranges, bit widths, estimated delays and source lines; ports; the critical path."""
    kind = graph_kind(graph, plan)
    nodes = _live(graph)
    fan = timing.fanouts(graph) if nodes else {}
    units = _unit_names(graph)
    out = []
    for n in nodes:
        try:
            delay = round(timing.op_delay(n, fam, fanout=fan.get(n.id, 1)), 3)
        except (KeyError, ValueError, AttributeError, TypeError):
            delay = None
        entry = {"id": n.id, "op": n.op, "args": [a.id for a in n.args], "lo": n.lo, "hi": n.hi,
                 "width": n.width, "signed": n.type.signed, "refs": source_refs(n), "delayNs": delay,
                 "unit": units.get(n.id)}
        attrs = {k: _json_value(v) for k, v in n.attrs.items()}
        if n.name:
            entry["name"] = n.name
        if "value" in attrs:
            entry["value"] = attrs.pop("value")
        if attrs:
            entry["attrs"] = attrs
        out.append(entry)
    crit = critical_path(graph, fam) if nodes and kind != "fsm" else None
    return {
        "kind": kind, "name": graph.name,
        "nodes": out,
        "inputs": [{"name": n.name, "node": n.id, "type": str(n.attrs["type"])} for n in getattr(graph, "inputs", [])],
        "outputs": [{"name": name, "node": n.id, "type": str(t)} for name, n, t in getattr(graph, "outputs", [])],
        "critical": None if crit is None else {"nodes": crit[0], "delayNs": round(crit[1], 3), "source": "delay model"},
        "family": fam,
    }


def _loop_json(graph, k: int) -> dict:
    """What the compiler knows about hardware loop `k`: its Python line and kind, the bound on its iterations and
    its registers (the value each is loaded with on entry and after an iteration; `carried`: loop-carried, as
    opposed to a latched loop-invariant value)."""
    stage = graph.stages[k]
    init = graph.transitions[k].init or [None] * len(stage.regs)
    return {"line": stage.line, "loopKind": stage.kind, "maxTrips": stage.max_trips,
            "registers": [{"node": r.id, "carried": bool(state), "init": i.id if i is not None else None, "next": nx.id}
                          for r, state, i, nx in zip(stage.regs, stage.is_state, init, stage.next)]}


def _block_json(graph, i: int, b) -> dict:
    loop = _loop_json(graph, b.stage) if b.stage is not None else {}
    cycle = {r["node"]: 0 for r in loop.get("registers", ())}      # a loop's registers are read from its first phase
    for phase, nodes in enumerate(b.phase_nodes):
        for n in nodes:
            cycle.setdefault(n.id, phase)
    out = {"id": i, "kind": b.kind, **loop,
           "cyclesPerIteration": b.D + 1 if loop else b.X + 1, "phases": b.X + 1, "exitCycles": b.exit_cycles if loop else 0,
           "nodes": list(cycle), "phaseNodes": [[n.id for n in ns] for ns in b.phase_nodes],
           "nodeCycle": {str(k): v for k, v in cycle.items()}, "delaysNs": [round(d, 3) for d in b.delays]}
    if b.II is not None:              # a pipelined loop (modulo schedule): a new iteration every `ii` cycles
        out["ii"] = b.II
    return out


def _loop_of(graph) -> dict[int, int]:
    """Block index (0: the idle block, k + 1: hardware loop k) of every operation and register of a design whose
    loops run one iteration per cycle: an operation belongs to the last loop whose registers it reads."""
    block: dict[int, int] = {}
    for n in _live(graph):            # (in dependency order)
        own = n.attrs.get("stage", -1) + 1 if n.op == "reg" else 0
        block[n.id] = max([own] + [block.get(a.id, 0) for a in n.args])
    return {n.id: block[n.id] for n in _live(graph) if n.op not in ("input", "const")}


def _lanes(blocks: list[dict]) -> dict[str, int]:
    """Cycle lane of every operation for a drawing: the phases of the blocks numbered one after another (one
    pass through each block; an operation is in the first block that computes it)."""
    lanes: dict[str, int] = {}
    start = 0
    for b in blocks:
        for k, v in b["nodeCycle"].items():
            lanes.setdefault(k, start + v)
        start += b["phases"]
    return lanes


def schedule_json(graph, plan=None, latency_min: int | None = None) -> dict:
    """Phases, hardware loops, shared units and cycle numbers of a multi-cycle design; the pipeline stage of every
    operation of a pipelined one; the latency."""
    kind = graph_kind(graph, plan)
    latency = {"min": latency_min if latency_min is not None else 1, "max": getattr(graph, "max_latency", 1)}
    if kind == "fsm" and getattr(graph, "scheduled", False):
        blocks = [_block_json(graph, i, b) for i, b in enumerate(graph.blocks)]
        units = [{"name": f"{u.cls}{u.index}", "class": u.kind, "multiCycle": u.mc is not None,
                  "nodes": sorted({n.id for _, n in u.bindings})} for u in graph.units]
        return {"kind": "fsm", "blocks": blocks, "units": units, "nodeCycle": _lanes(blocks), "lanes": graph.lanes,
                "latency": latency}
    if kind == "fsm":                  # hardware loops, one iteration per cycle (nothing scheduled)
        of = _loop_of(graph)
        blocks = [{"id": i, "kind": "loop" if i else "idle", **(_loop_json(graph, i - 1) if i else {}),
                   "cyclesPerIteration": 1, "phases": 1, "exitCycles": 0,
                   "nodes": [n for n, b in of.items() if b == i],
                   "nodeCycle": {str(n): 0 for n, b in of.items() if b == i}}
                  for i in range(len(graph.stages) + 1)]
        return {"kind": "fsm", "blocks": blocks, "units": [], "nodeCycle": _lanes(blocks), "latency": latency}
    if kind == "pipeline":
        cycle = {}
        try:
            for n in _live(graph):
                name = plan._emitter.names.get(n.id)
                if name in plan._stage:
                    cycle[str(n.id)] = plan._stage[name]
        except AttributeError:
            pass
        return {"kind": "pipeline", "blocks": [], "units": [], "nodeCycle": cycle,
                "stageDelaysNs": [round(d, 3) for d in plan.stage_delays], "registerBits": plan.reg_bits,
                "latency": {"min": plan.latency, "max": plan.latency}}
    return {"kind": kind, "blocks": [], "units": [], "nodeCycle": {}, "latency": {"min": 1, "max": 1}}
