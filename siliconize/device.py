# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""One API for running a compiled function on every target: Python, IR, RTL simulation, FPGA.

    import siliconize.device

    with siliconize.device.open("examples/add.py", target="sim") as dev:
        assert dev.add(200, 100) == 300               # same as add(200, 100) in Python
        assert dev.call_many([(1, 2), (3, 4)]) == [3, 7]

Targets:

``python``  the original Python function, with the declared result types applied (results wrap
            exactly as the hardware's do) and argument ranges checked against the annotations.
``ir``      the compiler's dataflow graph, interpreted (:meth:`siliconize.ir.Graph.interpret`).
``sim``     the generated Verilog, simulated cycle by cycle with Verilator through the top-level
            handshake (``in_valid``/``in_ready``/``out_valid``/``out_ready``), with ``out_ready``
            low on a random 25% of the cycles to check output back-pressure too.
``fpga``    a real board over USB (``port="<port>"``), optionally loading a bitstream first;
            ``port="sim"`` runs the complete board design (UART wrapper included) in Verilator.
            Before any call the board must identify the design it holds: its design hash must
            equal the hash of what `source` compiles to now, else :class:`siliconize.host.DesignMismatch`.

Every target returns what the Python function returns: an ``int``, or a ``tuple`` of ints for a
function with several results.  Every target raises ``ValueError`` for an argument outside its
declared type and ``TypeError`` for a wrong number of arguments.

Stream designs (generators over ``Stream[T]``, siliconize.stream) are run with
``dev.stream(elements) -> list``: one whole stream in (ints, or tuples for a tuple element; raw
integers for fixed-point fields, like the arguments of a call), the list of yielded values out
(``dev.fir(...)`` is the same).  On ``sim`` and ``fpga`` the elements are streamed through the
design's valid/ready handshake followed by the end marker, and the outputs are collected up to
the design's own end marker.
"""

from __future__ import annotations

import random
from pathlib import Path

from .boards import sdram

from .board_design import compile_board_design
from .frontend import compile_file
from .fixed import port_formats
from .floats import FloatType
from .host import pack_word, unpack_word
from .testbench import generate_inputs, golden_outputs

TARGETS = ("python", "ir", "sim", "fpga")


class Device:
    """A compiled function on some target.  Use :func:`open` to create one."""

    target = "?"

    def __init__(self, graph, fn, source: Path):
        self.graph = graph
        self.fn = fn                     # the original Python function (the golden model)
        self.source = source
        self.name = graph.name
        self.in_types = [n.attrs["type"] for n in graph.inputs]
        self.out_types = [t for _, _, t in graph.outputs]
        self.in_formats, self.out_formats = port_formats(graph)   # FloatType: the port takes / gives float values

    # -- public API -------------------------------------------------------------
    def call(self, *args: int):
        return self.call_many([args])[0]

    def call_many(self, arg_list) -> list:
        """Evaluate many argument tuples (batched/pipelined on sim and fpga); results in order."""
        if self.is_stream:
            raise TypeError(f"{self.name} is a stream design: use dev.stream(elements)")
        checked = [self._check(a) for a in arg_list]
        if not checked:
            return []
        return [self._shape(self._decode(r)) for r in self._run(checked)]

    def _decode(self, raw: tuple) -> tuple:
        """Raw port values -> what the Python function returns (float ports: float values)."""
        return tuple(f.from_raw(v) if isinstance(f, FloatType) else v for v, f in zip(raw, self.out_formats))

    @property
    def is_stream(self) -> bool:
        return bool(getattr(self.graph, "is_stream", False))

    def stream(self, elements) -> list:
        """Run one whole stream through a stream design; returns the yielded values in order."""
        if not self.is_stream:
            raise TypeError(f"{self.name} is not a stream design (use call / call_many)")
        checked = [self._check(e if isinstance(e, (tuple, list)) else (e,)) for e in elements]
        wm = getattr(self.graph, "weight_memory", None)
        if wm and self.target != "fpga":     # the board's memory adds the weights; the other targets add them here
            from .boards import sdram

            checked = sdram.interleave(checked, wm)
        return [self._shape(r) for r in self._run_stream(checked)]

    def _run_stream(self, elements: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
        raise NotImplementedError

    def close(self):
        pass

    def __getattr__(self, name):
        if name != "__setstate__" and name == self.__dict__.get("name"):
            return self.stream if getattr(self.__dict__.get("graph"), "is_stream", False) else self.call
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r} "
                             f"(the compiled function is {self.__dict__.get('name')!r})")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return f"<siliconize {self.target} device {self.name}({', '.join(map(str, self.in_types))})>"

    # -- helpers ----------------------------------------------------------------
    def _check(self, args, raw: bool = False) -> tuple[int, ...]:
        """The arguments as raw port values; a float port takes any number (`raw`: its bit pattern)."""
        args = tuple(args)
        if len(args) != len(self.in_types):
            raise TypeError(f"{self.name} expects {len(self.in_types)} arguments, got {len(args)}")
        out = []
        for node, t, v, f in zip(self.graph.inputs, self.in_types, args, self.in_formats):
            if isinstance(f, FloatType) and not raw:
                try:
                    out.append(f.raw_of(v))
                except TypeError:
                    raise TypeError(f"argument {node.name} of {self.name} must be a number for {f}, got {v!r}") from None
                continue
            if isinstance(v, bool) or not isinstance(v, int):
                if not hasattr(v, "__index__"):
                    raise TypeError(f"argument {node.name} of {self.name} must be an integer, got {v!r}")
                v = v.__index__()
            if not t.fits(v):
                raise ValueError(f"{v} does not fit input {node.name}: {t}")
            out.append(int(v))
        return tuple(out)

    def _shape(self, values: tuple[int, ...]):
        return values[0] if len(values) == 1 else tuple(values)

    def _run(self, arg_list: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
        raise NotImplementedError


class PythonDevice(Device):
    target = "python"

    def _run(self, arg_list):
        return golden_outputs(self.fn, self.graph, arg_list)

    def _run_stream(self, elements):
        from .stream import python_stream

        return python_stream(self.fn, self.graph, elements)


class IRDevice(Device):
    target = "ir"

    def _run_stream(self, elements):
        return self.graph.run_stream(elements)

    def _run(self, arg_list):
        out = []
        for args in arg_list:
            r = self.graph.interpret(*args)
            out.append(r if isinstance(r, tuple) else (r,))
        return out


def _fields(graph):
    from .boards import bridge

    ins, outs, _, _ = bridge.port_fields(graph)
    return ins, outs


class SimDevice(Device):
    """Verilator co-simulation of the generated top level (persistent process)."""

    target = "sim"
    BATCH = 4096

    def __init__(self, graph, fn, source, verilog: str | None = None, stall: float = 0.25):
        super().__init__(graph, fn, source)
        from .sim import RtlSim, build_verilator, rtl_harness
        from .verilog import emit_verilog

        self.in_fields, self.out_fields = _fields(graph)
        self.verilog = verilog if verilog is not None else emit_verilog(graph, f"{source.name}:{graph.name}")
        self.in_end = sum(f["width"] for f in self.in_fields)    # stream designs: end flag positions
        self.out_end = sum(f["width"] for f in self.out_fields)
        harness = rtl_harness(graph.module, self.in_fields, self.out_fields, stream=self.is_stream)
        exe = build_verilator(graph.name, graph.module, {f"{graph.name}.v": self.verilog}, harness)
        self._sim = RtlSim(exe, graph.name, stall=stall)

    def _run(self, arg_list):
        out = []
        for i in range(0, len(arg_list), self.BATCH):
            words = self._sim.run([pack_word(a, self.in_fields) for a in arg_list[i:i + self.BATCH]])
            out += [unpack_word(w, self.out_fields) for w in words]
        return out

    def _run_stream(self, elements):
        words = [pack_word(e, self.in_fields) for e in elements] + [1 << self.in_end]
        out = self._sim.run(words, stream=True)
        if not out or not out[-1] >> self.out_end & 1 or any(w >> self.out_end & 1 for w in out[:-1]):
            raise RuntimeError(f"simulation of {self.name}: the outputs do not end with exactly one end marker")
        return [unpack_word(w, self.out_fields) for w in out[:-1]]

    def close(self):
        self._sim.close()


class FpgaDevice(Device):
    """A board running the design, reached through its UART bridge (siliconize.host.Board)."""

    target = "fpga"

    def __init__(self, graph, fn, source, port: str | None, board: str | None = None,
                 bitstream: str | Path | None = None, flash: bool = False, window: int | None = None,
                 fifo_depth: int | None = None, verilog: str | None = None, timeout: float = 1.0,
                 verify: bool = True):
        super().__init__(graph, fn, source)
        from . import boards
        from .boards import bridge
        from .host import open_board

        if not board:
            raise ValueError(f"the fpga target needs a board, e.g. board='<name>' (one of {', '.join(boards.names())})")
        self.board_spec = boards.get(board)

        if not port:
            raise ValueError("the fpga target needs a port, e.g. port='/dev/ttyUSB0' or 'COM3' (or 'sim')")
        # The identity the board must report: the design this source compiles to (or `verilog`).
        self.layout = bridge.layout(graph, self.board_spec, fifo_depth, verilog)
        if bitstream and port != "sim":
            import time

            boards.load_bitstream(self.board_spec, bitstream, port, flash=flash)
            time.sleep(0.3)
        self.board = open_board(port, self.layout, graph=graph, verilog=verilog, timeout=timeout, window=window,
                                verify=verify, board=self.board_spec)
        if "memory" in self.layout:       # the weights go into the board's external memory first
            self.board.load_memory(Path(graph.weight_memory["image"]).read_bytes())

    def _run(self, arg_list):
        return self.board.call_many(arg_list)

    def _run_stream(self, elements):
        return self.board.stream(elements)

    def close(self):
        self.board.close()


class BundleLink:
    """The board holding a bundle (siliconize.bundle): one host link shared by the devices of its functions,
    closed when the last of them is."""

    def __init__(self, bundle, board):
        self.bundle = bundle
        self.board = board                  # siliconize.host.Board
        self.open_members: set[int] = set()

    def close(self):
        self.open_members.clear()
        self.board.close()


class BundleMemberDevice(Device):
    """One function of a bundle on the board: a call is the function select and the arguments packed as that
    function's own frame, the result is unpacked with its own result fields."""

    target = "fpga"

    def __init__(self, link: BundleLink, index: int):
        m = link.bundle.members[index]
        super().__init__(m.graph, m.fn, m.source)
        self.link, self.index, self.member = link, index, m
        link.open_members.add(index)

    def _run(self, arg_list):
        if self.link.bundle.graph.is_stream:      # a bundle with streams is a stream design on the link: a call is a stream of one element
            return [unpack_word(self.link.board.stream([(self.index, pack_word(a, self.member.in_fields))])[0][0],
                                self.member.out_fields) for a in arg_list]
        calls = [(self.index, pack_word(a, self.member.in_fields)) for a in arg_list]
        return [unpack_word(r[0], self.member.out_fields) for r in self.link.board.call_many(calls)]

    def _run_stream(self, elements):
        frames = [(self.index, pack_word(e, self.member.in_fields)) for e in elements]
        return [unpack_word(r[0], self.member.out_fields) for r in self.link.board.stream(frames)]

    def close(self):
        self.link.open_members.discard(self.index)
        if not self.link.open_members:
            self.link.board.close()


def open_design(design, port: str, *, bitstream: str | Path | None = None, flash: bool = False,
                window: int | None = None, timeout: float = 1.0, verify: bool = True) -> dict[str, Device]:
    """The functions of a compiled board design (siliconize.bundle: a single function or a bundle) on the board at
    `port` (``"sim"``: the simulated board), by name.  As :func:`open` with ``target="fpga"``, the board must
    identify itself as this design; a bundle's functions share one link."""
    from . import boards
    from .host import open_board

    spec = boards.get(design.board)
    if bitstream and port != "sim":
        import time

        boards.load_bitstream(spec, bitstream, port, flash=flash)
        time.sleep(0.3)
    if len(design.members) == 1:
        m = design.members[0]
        return {m.name: FpgaDevice(m.graph, m.fn, m.source, port, board=design.board, window=window, timeout=timeout,
                                   verify=verify, verilog=m.built.verilog)}
    board = open_board(port, design.layout(), graph=design.graph, verilog=design.verilog, timeout=timeout,
                       window=window, verify=verify, board=spec)
    link = BundleLink(design, board)
    return {m.name: BundleMemberDevice(link, i) for i, m in enumerate(design.members)}


def open(source: str | Path, top: str | None = None, target: str = "python", *, port: str | None = None,
         board: str | None = None, bitstream: str | Path | None = None, **options) -> Device:
    """Compile `source` (function `top`, default: the only one) and open it on `target`.

    Extra options: ``verilog=`` (sim / fpga with port "sim": simulate this Verilog instead of the
    generated design), ``window=``/``fifo_depth=``/``flash=``/``timeout=`` (fpga), ``verify=False`` (fpga: run
    even if the board does not report the identity of this design; unsafe).
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose one of {', '.join(TARGETS)}")
    source = Path(source)
    if target == "fpga":          # the design the bitstream of `siliconize SOURCE --board B` was built from
        graph, compiler, built = compile_board_design(source, top, board)
        options.setdefault("verilog", built)
    else:
        graph, compiler = compile_file(source, top)
    fn = getattr(compiler.module, graph.name)
    if target == "python":
        return PythonDevice(graph, fn, source)
    if target == "ir":
        return IRDevice(graph, fn, source)
    if target == "sim":
        return SimDevice(graph, fn, source, verilog=options.get("verilog"))
    return FpgaDevice(graph, fn, source, port=port, board=board, bitstream=bitstream, **options)


def check_against_python(dev: Device, count: int = 1000, seed: int = 1, vectors=None) -> int:
    """Assert `dev` matches the original Python function on golden vectors; returns how many.

    The vectors are the compiler's (corner cases + random, or exhaustive for small input spaces,
    see :func:`siliconize.testbench.generate_inputs`), thinned out to at most about `count`.
    """
    if dev.is_stream:
        return _check_streams(dev, count, seed, vectors)
    if vectors is None:
        vectors, _ = generate_inputs(dev.graph, count, seed)
        if len(vectors) > count:
            step = len(vectors) / count
            vectors = [vectors[int(i * step)] for i in range(count)]
    vectors = [tuple(v) for v in vectors]
    expected = [dev._shape(e) for e in golden_outputs(dev.fn, dev.graph, vectors)]
    got = [dev._shape(r) for r in dev._run([dev._check(v, raw=True) for v in vectors])]   # raw bits: NaN-safe
    bad = [(v, g, e) for v, g, e in zip(vectors, got, expected) if g != e]
    if bad:
        lines = [f"  {dev.name}{v}: {dev.target} gave {g}, Python gives {e}" for v, g, e in bad[:10]]
        raise AssertionError(f"{len(bad)} of {len(vectors)} results on the {dev.target} target differ "
                             "from Python:\n" + "\n".join(lines))
    return len(vectors)


assert_matches_python = check_against_python


def _check_streams(dev: Device, count: int, seed: int, streams=None) -> int:
    """check_against_python for a stream design: whole test streams (siliconize.stream.stream_inputs)."""
    from .stream import python_stream, stream_inputs

    wm = getattr(dev.graph, "weight_memory", None)
    if streams is None and wm:        # whole inferences of random elements (the weights are not part of the stream)
        rng = random.Random(seed)
        streams = [[(rng.randint(-128, 127),) for _ in range(wm["inputs"] * k)] for k in (1, 2, 1)]
    elif streams is None:
        streams = stream_inputs(dev.graph, count, seed)
    bad = []
    n = 0
    for s in streams:
        s = [tuple(e) for e in s]
        want = [dev._shape(e) for e in python_stream(dev.fn, dev.graph, sdram.interleave(s, wm) if wm else s)]
        got = dev.stream(s)
        n += len(s)
        if got != want:
            bad.append((s, got, want))
    if bad:
        lines = []
        for s, g, w in bad[:5]:
            k = next((i for i, (a, b) in enumerate(zip(g, w)) if a != b), min(len(g), len(w)))
            lines.append(f"  stream of {len(s)} element(s): {dev.target} gave {len(g)} output(s), Python {len(w)}; "
                         f"first difference at output {k}: {g[k] if k < len(g) else '(none)'} vs "
                         f"{w[k] if k < len(w) else '(none)'}")
        raise AssertionError(f"{len(bad)} of {len(streams)} streams on the {dev.target} target differ from Python:\n"
                             + "\n".join(lines))
    return n
