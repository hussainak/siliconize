# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""`siliconize serve`: the editor service. JSON-RPC 2.0 over stdio with LSP-style ``Content-Length`` framing.

Every method is a thin wrapper over the steps the command line uses (siliconize.steps) and the exports of the
compiler's own data (siliconize.export, siliconize.placement). The protocol (methods, parameters, results,
errors) is documented in docs/SERVICE_PROTOCOL.md; keep the two in step.

Results are cached on disk by a hash of everything that decides them (see ``Server.input_hash``); requests run on
worker threads and can be cancelled (``$/cancelRequest``): a cancelled request is answered at once, and the
tools it started are killed with their process groups (siliconize.tools.CANCEL). Code of the user's program
runs under one lock (it is imported as a module, which is process-global)."""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__, boards, doctor, export, placement, steps, tools
from .board_design import board_defaults, delay_family, delay_model_label
from .frontend import CompileError
from .scheduling import DEVICES
from .tools import SYNTH_TARGETS

PROTOCOL = 1

ERROR_CODES = {
    "parseError": -32700, "invalidRequest": -32600, "methodNotFound": -32601, "invalidParams": -32602,
    "internalError": -32603, "compileError": -32001, "toolMissing": -32002, "stale": -32003, "timeout": -32004,
    "boardBusy": -32005, "boardError": -32006, "toolFailed": -32007, "cancelled": -32800,
}
OPTION_KEYS = ("board", "clock", "strict", "lanes", "multipliers", "dividers", "autoLanes", "exampleArgs", "exampleMargin",
               "examples")
MAX_SIMS = 4                        # simulations kept running for try_call
_PY_LOCK = threading.RLock()        # the user's program runs as an imported module: one at a time


class ServiceError(Exception):
    """An error response: `kind` is one of ERROR_CODES, `data` goes into the error's ``data``."""

    def __init__(self, kind: str, message: str, data: dict | None = None):
        super().__init__(message)
        self.kind, self.data = kind, data or {}


def tool_missing(tool: str, message: str, feature: str | None = None) -> ServiceError:
    info = next((t for t in doctor.report()["tools"] if t["name"] == tool), {})
    return ServiceError("toolMissing", message, {"tool": tool, "feature": feature, "install": info.get("install")})


# --- framing ---------------------------------------------------------------------------------------------


def read_message(stream) -> dict | None:
    """The next message (a dict), or None at end of input. Raises ServiceError("parseError") on garbage."""
    length = None
    while True:
        line = stream.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            if length is not None:
                break
            continue
        name, _, value = line.partition(b":")
        if name.lower() == b"content-length":
            try:
                length = int(value)
            except ValueError:
                raise ServiceError("parseError", "bad Content-Length") from None
    body = stream.read(length)
    if len(body) < length:
        return None
    try:
        msg = json.loads(body)
    except ValueError as exc:
        raise ServiceError("parseError", str(exc)) from None
    if not isinstance(msg, dict):
        raise ServiceError("invalidRequest", "batches and non-objects are not supported")
    return msg


def encode_message(msg: dict) -> bytes:
    body = json.dumps(msg, separators=(",", ":")).encode()
    return b"Content-Length: %d\r\n\r\n" % len(body) + body


# --- requests ----------------------------------------------------------------------------------------------


class Request:
    def __init__(self, server: "Server", id, method: str, params: dict):
        self.server, self.id, self.method, self.params = server, id, method, params
        self.cancel = threading.Event()
        self.done = False

    def check(self):
        if self.cancel.is_set():
            raise ServiceError("cancelled", "request cancelled")

    def notify(self, method: str, params: dict):
        self.server.send({"jsonrpc": "2.0", "method": method, "params": {"id": self.id, **params}})


@dataclass
class Design:
    """A compiled design the service holds: what asked for it and what it produced."""
    hash: str
    file: str                    # the path the client named (the file name is part of the generated Verilog)
    top: str
    options: dict
    dir: Path
    src: Path                    # the copy of the buffer that was compiled
    c: object = None             # steps.Compiled (None until restored from disk)
    built: object = None
    gen: object = None           # steps.Generated | StreamDesign | CycleDesign
    result: dict = field(default_factory=dict)

    @property
    def build(self) -> Path:
        return self.dir / "build"

    @property
    def module(self) -> str:
        from .verilog import verilog_name

        return verilog_name(self.c.graph.top) if self.c.kind == "cycle" else self.c.graph.module


class Server:
    def __init__(self, inp, out, cache_dir: Path | None = None, workers: int | None = None):
        self.inp, self.out = inp, out
        self.cache_dir = Path(cache_dir) if cache_dir else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "siliconize" / "serve"
        self.cache_limit = 1 << 30
        self.pool = ThreadPoolExecutor(max_workers=workers or min(4, os.cpu_count() or 2))
        self.write_lock = threading.Lock()
        self.pending: dict = {}
        self.pending_lock = threading.Lock()
        self.latest_compile: dict[str, Request] = {}
        self.designs: dict[str, Design] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.busy_ports: set[str] = set()
        self.sims: dict = {}             # the running simulation of a design (try_call), by inputHash
        self.sim_lock = threading.Lock()
        self._versions: dict | None = None
        self.stopped = False

    # -- transport -----------------------------------------------------------------------------------------
    def send(self, msg: dict):
        data = encode_message(msg)
        with self.write_lock:
            self.out.write(data)
            self.out.flush()

    def reply(self, req: Request, result=None, error: ServiceError | None = None):
        with self.pending_lock:
            if req.done:
                return
            req.done = True
            self.pending.pop(req.id, None)
        if error is None:
            self.send({"jsonrpc": "2.0", "id": req.id, "result": result})
        else:
            self.send({"jsonrpc": "2.0", "id": req.id,
                       "error": {"code": ERROR_CODES[error.kind], "message": str(error),
                                 "data": {"kind": error.kind, **error.data}}})

    def run(self):
        """Read messages until end of input or `exit`."""
        while not self.stopped:
            try:
                msg = read_message(self.inp)
            except ServiceError as exc:
                self.send({"jsonrpc": "2.0", "id": None, "error": {"code": ERROR_CODES[exc.kind], "message": str(exc)}})
                continue
            if msg is None:
                break
            self.handle(msg)
        self.pool.shutdown(wait=False, cancel_futures=True)
        for sim in self.sims.values():
            sim.close()

    def handle(self, msg: dict):
        method = msg.get("method")
        if method is None:
            return                      # a response to something we never asked: ignore
        params = msg.get("params") or {}
        if "id" not in msg:
            if method in ("$/cancelRequest", "$/cancel"):
                self.cancel(params.get("id"))
            elif method == "exit":
                self.stopped = True
            return
        req = Request(self, msg["id"], method, params)
        if not isinstance(params, dict):
            self.reply(req, error=ServiceError("invalidParams", "params must be an object"))
            return
        with self.pending_lock:
            self.pending[req.id] = req
        if method == "compile":      # a newer compile of a file replaces an older one still running
            file = str(params.get("file"))
            old = self.latest_compile.get(file)
            self.latest_compile[file] = req
            if old is not None:
                self.cancel(old.id)
        self.pool.submit(self.execute, req)

    def cancel(self, id):
        with self.pending_lock:
            req = self.pending.get(id)
        if req is not None:
            req.cancel.set()
            self.reply(req, error=ServiceError("cancelled", "request cancelled"))

    def execute(self, req: Request):
        token = tools.CANCEL.set(req.cancel)
        try:
            handler = getattr(self, "m_" + req.method.replace("/", "_"), None)
            if handler is None:
                raise ServiceError("methodNotFound", f"unknown method {req.method!r}")
            req.check()
            result = handler(req, req.params)
            self.reply(req, result)
        except ServiceError as exc:
            self.reply(req, error=exc)
        except tools.Cancelled:
            self.reply(req, error=ServiceError("cancelled", "request cancelled"))
        except Exception as exc:  # noqa: BLE001  a bug must not take the service down
            self.reply(req, error=ServiceError("internalError", f"{type(exc).__name__}: {exc}",
                                               {"traceback": traceback.format_exc()}))
        finally:
            tools.CANCEL.reset(token)

    # -- tool versions, hashing, the cache -----------------------------------------------------------------
    def versions(self) -> dict:
        if self._versions is None:
            self._versions = {t["name"]: t["version"] for t in doctor.report()["tools"]}
        return self._versions

    def tool_info(self, *names) -> dict:
        return {"siliconize": __version__, "protocol": PROTOCOL, **{n: self.versions().get(n) for n in names}}

    def input_hash(self, file: str, text: str, top: str | None, options: dict) -> str:
        """Everything that decides the generated design: the file name and text, the local modules it imports, the
        top, the options that change the output, the protocol and the compiler's version."""
        payload = {"protocol": PROTOCOL, "version": __version__, "name": Path(file).name, "text": text,
                   "imports": local_imports(Path(file), text), "top": top, "options": options,
                   "examples": [self.read_text(f) for f in options.get("examples", ())]}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]

    @staticmethod
    def read_text(path: str) -> str | None:
        try:
            return Path(path).read_text()
        except OSError:
            return None

    def hash_lock(self, h: str) -> threading.Lock:
        with self.pending_lock:
            return self.locks.setdefault(h, threading.Lock())

    def cached(self, d: Design, key: list, compute):
        """Result of an analysis of `d`, from the disk cache when the same question was answered before (the
        key holds the method, its parameters and the tool versions)."""
        name = hashlib.sha256(json.dumps([key, self.versions()], sort_keys=True).encode()).hexdigest()[:24]
        path = d.dir / "results" / f"{name}.json"
        if path.exists():
            os.utime(path)
            return {**json.loads(path.read_text()), "cached": True}
        result = compute()
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        return {**result, "cached": False}

    def prune(self):
        """Keep the cache within its limit: least recently used designs go first."""
        dirs = [p for p in self.cache_dir.iterdir() if p.is_dir()] if self.cache_dir.exists() else []
        size = {p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) for p in dirs}
        total = sum(size.values())
        for p in sorted(dirs, key=lambda p: p.stat().st_mtime):
            if total <= self.cache_limit:
                break
            shutil.rmtree(p, ignore_errors=True)
            self.designs.pop(p.name, None)
            if p.name in self.sims:
                self.sims.pop(p.name).close()
            total -= size[p]

    # -- finding the design a request is about -------------------------------------------------------------
    def design(self, req: Request, p: dict) -> Design:
        """The design named by ``inputHash``, or compiled from ``file`` (+ ``text``, ``top``, ``options``)."""
        if "inputHash" in p:
            h = p["inputHash"]
            d = self.designs.get(h) or self.restore(h)
            if d is None:
                raise ServiceError("stale", f"unknown inputHash {h}: compile again", {"inputHash": h})
            if p.get("top") not in (None, d.top):
                raise ServiceError("invalidParams", f"inputHash {h} is a design of `{d.top}`, not `{p['top']}`")
        elif "file" in p:
            result = self.compile(req, p)
            if not result["ok"]:
                err = next((x for x in result["diagnostics"] if x["severity"] == "error"), None)
                raise ServiceError("compileError", err["message"] if err else "compile failed",
                                   {"diagnostics": result["diagnostics"], "inputHash": result["inputHash"]})
            d = self.designs[result["inputHash"]]
        else:
            raise ServiceError("invalidParams", "give inputHash (from compile) or file")
        return self.load(d)

    def restore(self, h: str) -> Design | None:
        meta = self.cache_dir / h / "meta.json"
        if not (isinstance(h, str) and re.fullmatch(r"[0-9a-f]{32}", h) and meta.exists()):
            return None
        m = json.loads(meta.read_text())
        d = Design(h, m["file"], m["top"], m["options"], self.cache_dir / h, self.cache_dir / h / "src" / Path(m["file"]).name,
                   result=json.loads((self.cache_dir / h / "compile.json").read_text()))
        self.designs[h] = d
        os.utime(d.dir)
        return d

    def load(self, d: Design) -> Design:
        """Make sure the compiled graph is in memory (after a restart only the files are on disk)."""
        if d.c is None:
            with self.hash_lock(d.hash), _PY_LOCK, importing(Path(d.file).parent):
                if d.c is None:
                    self.build_design(d, d.src.read_text())
        return d

    # -- compile -------------------------------------------------------------------------------------------
    def normalize_options(self, options) -> dict:
        options = dict(options or {})
        unknown = set(options) - set(OPTION_KEYS)
        if unknown:
            raise ServiceError("invalidParams", f"unknown option(s): {', '.join(sorted(unknown))}")
        out = {k: options[k] for k in OPTION_KEYS if options.get(k) is not None}
        if "board" in out and out["board"] not in boards.names():
            raise ServiceError("invalidParams", f"unknown board {out['board']!r}; known: {', '.join(boards.names())}")
        if "clock" in out:
            from .pipeline import parse_clock

            try:
                out["clock"] = parse_clock(out["clock"])
            except ValueError as exc:
                raise ServiceError("invalidParams", f"bad clock: {exc}") from None
        out["strict"] = bool(out.get("strict", False))
        if "exampleArgs" in out:
            try:
                ast.literal_eval(out["exampleArgs"])
            except (ValueError, SyntaxError, TypeError) as exc:
                raise ServiceError("invalidParams", f"exampleArgs must be a Python literal list of tuples: {exc}") from None
        if out.get("exampleMargin") == 0:
            del out["exampleMargin"]
        if not out.get("examples"):
            out.pop("examples", None)
        if out.pop("autoLanes", True):        # on is the default: only "off" is part of the design's identity
            return out
        out["autoLanes"] = False
        return out

    def compile(self, req: Request, p: dict) -> dict:
        if not isinstance(p.get("file"), str):
            raise ServiceError("invalidParams", "compile needs `file`")
        file = p["file"]
        text = p.get("text")
        if text is None:
            try:
                text = Path(file).read_text()
            except OSError as exc:
                raise ServiceError("invalidParams", f"cannot read {file}: {exc}") from None
        options = self.normalize_options(p.get("options"))
        top = p.get("top")
        h = self.input_hash(file, text, top, options)
        with self.hash_lock(h):
            req.check()
            done = self.cache_dir / h / "compile.json"
            if done.exists():
                result = {**json.loads(done.read_text()), "cached": True, "version": p.get("version")}
                os.utime(done.parent)
                if h not in self.designs:
                    self.restore(h)
                return result
            d = Design(h, file, top, options, self.cache_dir / h, self.cache_dir / h / "src" / Path(file).name)
            shutil.rmtree(d.dir, ignore_errors=True)
            d.src.parent.mkdir(parents=True)
            d.src.write_text(text)
            try:
                with _PY_LOCK, importing(Path(file).parent):
                    req.check()
                    self.build_design(d, text)
            except CompileError as exc:
                shutil.rmtree(d.dir, ignore_errors=True)
                return {"ok": False, "inputHash": h, "top": top, "cached": False, "version": p.get("version"),
                        "tool": self.tool_info(), "diagnostics": [self.error_diagnostic(exc, file, d.src)]}
            req.check()
            d.result = self.compile_result(req, d)
            (d.dir / "meta.json").write_text(json.dumps({"file": file, "top": d.top, "options": options}))
            (d.dir / "compile.json").write_text(json.dumps(d.result))
            self.designs[h] = d
            self.prune()
            return {**d.result, "cached": False, "version": p.get("version")}

    def build_design(self, d: Design, text: str):
        """Front end, the Verilog and the testbench files into d.dir/build, under the lock of the user's program."""
        o = d.options
        d.c = steps.compile_design(d.src, d.top, clock_mhz=o.get("clock"), lanes=o.get("lanes"),
                                   multipliers=o.get("multipliers"), dividers=o.get("dividers"), board=o.get("board"),
                                   auto_lanes=o.get("autoLanes", True),
                                   example_args=ast.literal_eval(o["exampleArgs"]) if "exampleArgs" in o else None,
                                   margin=o.get("exampleMargin", 0), examples=[Path(f) for f in o.get("examples", ())])
        d.top = d.c.top
        d.build.mkdir(parents=True, exist_ok=True)
        if d.c.kind == "dataflow":
            d.built = steps.build_dataflow(d.c)
        self.write_files(d, d.build, 1000, 1)

    def write_files(self, d: Design, out: Path, vectors: int, seed: int):
        """The design, its testbench and golden vectors in `out`; sets d.gen when `out` is the build directory."""
        c = d.c
        out.mkdir(parents=True, exist_ok=True)
        if c.kind == "dataflow":
            gen = steps.write_dataflow(c, d.built, out, vectors, seed)
        elif c.kind == "stream":
            gen = steps.generate_stream(c, out, vectors, seed, c.clock_mhz or getattr(c.graph, "clock", None))
        else:
            gen = steps.generate_cycle(c, out, vectors, seed, "auto")
        if out == d.build:
            d.gen = gen
        return gen

    def error_diagnostic(self, exc: CompileError, file: str, src: Path) -> dict:
        line = exc.lineno or 1
        col = exc.col or 0
        # (the compiler saw the service's copy of the buffer: name the client's file)
        return {"severity": "error", "code": "compileError", "message": exc.message.replace(str(src), file),
                "ref": {"file": file, "line": line, "col": col, "endLine": exc.end_lineno or line,
                        "endCol": exc.end_col if exc.end_col is not None and (exc.end_lineno or line) == line else col + 1}}

    def diagnostics(self, d: Design) -> list[dict]:
        c = d.c
        fdef = c.compiler.functions.get(d.top)
        where = {"file": d.file, "line": fdef.lineno if fdef else 1, "col": fdef.col_offset if fdef else 0,
                 "endLine": fdef.lineno if fdef else 1, "endCol": (fdef.col_offset + 4 + len(d.top)) if fdef else 1}
        out = []
        for note in getattr(c.graph, "assert_notes", ()):
            out.append({"severity": "information", "code": "note", "message": note, "ref": where})
        severity = "error" if d.options["strict"] else "warning"
        warnings = list(c.graph.warnings)
        if d.built is not None and d.built.plan is not None:
            warnings += [w for w in d.built.plan.warnings if w not in warnings]
        for w in warnings:
            m = re.match(r"line (\d+): (.*)", w, re.S)
            ref = {**where, "line": int(m.group(1)), "endLine": int(m.group(1)), "col": 0, "endCol": 0} if m else where
            code = "unproven" if "UNPROVEN" in w else "timing" if w.startswith("timing") else "range" if "range" in w else "warning"
            out.append({"severity": severity, "code": code, "message": m.group(2) if m else w, "ref": ref})
        return out

    def summary(self, req: Request, d: Design) -> dict:
        c, built, gen = d.c, d.built, d.gen
        g = c.graph
        clock = (built.clock_mhz if built else None) or c.clock_mhz or getattr(g, "clock", None) or 50.0
        fam = delay_family(c.board)
        if c.kind == "dataflow":
            if built.sequential:
                latency = [min(gen.cycles), g.max_latency]
                met = not any(w.startswith("timing") for w in g.warnings)
                fmax = None
            elif built.plan is not None:
                latency = [built.plan.latency] * 2
                met, fmax = built.plan.meets, round(built.plan.fmax_mhz, 1)
            else:
                from . import timing

                period = timing.min_period(g, fam)
                latency, fmax, met = [1, 1], round(1000.0 / period, 1), period <= 1000.0 / clock
        elif c.kind == "stream":
            latency, fmax = [1, 1], None
            met = not any(w.startswith("timing") for w in g.warnings)
        else:
            latency, fmax = None, None
            met = gen.est_ns <= gen.period_ns
        counts = self.yosys_counts(req, d)
        return {"luts": counts.get("luts"), "dsp": counts.get("dsp"), "ffs": counts.get("ffs"), "latencyCycles": latency,
                "clockMHz": round(clock, 3), "fmaxMHz": fmax, "timingMet": met, "family": fam,
                "timingModel": delay_model_label(c.board), "resourceSource": counts.get("source")}

    def yosys_counts(self, req: Request, d: Design) -> dict:
        """LUT, flip-flop and DSP counts of the design from Yosys (for the board's family, else Spartan-6)."""
        if tools.find_yosys() is None:
            return {}
        target = boards.get(d.options["board"]).synth if d.options.get("board") else None
        target = target if target in SYNTH_TARGETS else "spartan6"
        from .vendors import flows

        command = flows.board_synth(boards.get(d.options["board"])) if d.options.get("board") else None
        work = d.dir / f"synth_{target}"
        work.mkdir(exist_ok=True)
        shutil.copy(d.build / d.gen.design, work / d.gen.design)
        r = tools.synthesize(work, d.gen.design, d.module, target, command=command)
        req.check()
        if not r.ok or not r.summary[:1].isdigit():
            return {}
        cells = tools.cell_counts(r.summary)
        return {"luts": sum(n for k, n in cells.items() if k.startswith("LUT") or k in ("INV", "SB_LUT4", "LUT4")),
                "ffs": sum(n for k, n in cells.items() if k.startswith(("FD", "SB_DFF", "TRELLIS_FF", "DFF"))),
                "dsp": sum(n for k, n in cells.items() if k.startswith(("DSP", "SB_MAC16", "MULT"))),
                "source": f"yosys {command or 'synth ' + target}"}

    def ref_of(self, node, d: Design) -> dict:
        return {"file": d.file, "line": node.lineno, "col": node.col_offset,
                "endLine": getattr(node, "end_lineno", node.lineno), "endCol": getattr(node, "end_col_offset", 0)}

    def compile_result(self, req: Request, d: Design) -> dict:
        c, gen = d.c, d.gen
        g = c.graph
        diagnostics = self.diagnostics(d)
        if c.kind == "cycle":
            ports = [{"name": n, "type": repr(t)} for n, t in g.specs]
            inputs, outputs = ports, []
        else:
            inputs, outputs = ([{"name": n, "type": t} for n, t in side] for side in steps.ports(g))
        files = {"design": str(d.build / gen.design), "testbench": str(d.build / gen.tb), "directory": str(d.build)}
        return {"ok": not (d.options["strict"] and any(x["severity"] == "error" for x in diagnostics)),
                "top": d.top, "inputHash": d.hash, "kind": c.kind, "tool": self.tool_info("yosys"),
                "diagnostics": diagnostics, "summary": self.summary(req, d), "signature": {"inputs": inputs, "outputs": outputs},
                "functions": [{"name": n, "ref": self.ref_of(c.compiler.functions[n], d)} for n in c.compiler.top_candidates()],
                "verilog": files}

    # -- the methods ---------------------------------------------------------------------------------------
    def m_initialize(self, req, p):
        wanted = p.get("protocol", PROTOCOL)
        if wanted != PROTOCOL:
            raise ServiceError("invalidParams", f"protocol {wanted} is not supported (this service speaks {PROTOCOL})",
                               {"protocol": PROTOCOL, "version": __version__})
        if p.get("cacheDir"):
            self.cache_dir = Path(p["cacheDir"])
        if p.get("cacheLimitMB"):
            self.cache_limit = int(p["cacheLimitMB"]) << 20
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return {"version": __version__, "protocol": PROTOCOL, "tools": self.versions(), "cacheDir": str(self.cache_dir),
                "methods": sorted(n[2:] for n in dir(self) if n.startswith("m_"))}

    def m_shutdown(self, req, p):
        return None

    def m_doctor(self, req, p):
        self._versions = None
        return doctor.report()

    def m_boards(self, req, p):
        from .vendors import flows

        out = []
        for name in boards.names():
            b = boards.get(name)
            out.append({"name": b.name, "title": b.title, "vendor": b.vendor, "family": b.family, "part": b.part,
                        "device": board_defaults(name).get("fit"), "clockHz": b.clock_hz, "baud": b.baud,
                        "flow": list(b.toolchains), "testedFlows": [t for t in b.toolchains if t in flows.TESTED],
                        "loader": b.loader, "hardwareTested": b.hardware_tested,
                        "runNeeds": doctor.board_needs(name), "loadNeeds": doctor.board_needs(name, build=False)})
        return out

    def m_compile(self, req, p):
        return self.compile(req, p)

    def m_ir_graph(self, req, p):
        d = self.design(req, p)

        def compute():
            with _PY_LOCK:
                out = export.ir_json(d.c.graph, delay_family(d.c.board), d.built.plan if d.built else None)
            return self.remap(out, d)

        return {"inputHash": d.hash, "tool": self.tool_info(), **self.cached(d, ["ir_graph"], compute)}

    def m_schedule(self, req, p):
        d = self.design(req, p)

        def compute():
            gen = d.gen
            return export.schedule_json(d.c.graph, d.built.plan if d.built else None,
                                        min(gen.cycles) if getattr(gen, "cycles", None) else None)

        return {"inputHash": d.hash, "tool": self.tool_info(), **self.cached(d, ["schedule"], compute)}

    def remap(self, obj, d: Design):
        """Name the client's file where the compiler saw its private copy of the buffer."""
        if isinstance(obj, dict):
            return {k: (d.file if k == "file" and v == str(d.src) else self.remap(v, d)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.remap(v, d) for v in obj]
        return obj

    def synth_key(self, d: Design, p: dict) -> str:
        board = p.get("board") or d.options.get("board")
        key = p.get("family") or (boards.get(board).synth if board else None) or "spartan6"
        if key not in SYNTH_TARGETS:
            raise ServiceError("invalidParams", f"unknown family {key!r}; known: {', '.join(SYNTH_TARGETS)}")
        return key

    def design_copy(self, d: Design, name: str) -> Path:
        work = d.dir / name
        work.mkdir(exist_ok=True)
        shutil.copy(d.build / d.gen.design, work / d.gen.design)
        return work

    def m_netlist_json(self, req, p):
        d = self.design(req, p)
        key = self.synth_key(d, p)
        if tools.find_yosys() is None:
            raise tool_missing("yosys", "Yosys is needed to synthesize the netlist", "schematic")

        def compute():
            work = self.design_copy(d, f"netlist_{key}")
            out_json = f"{d.module}_{key}.json"
            r = tools.synthesize(work, d.gen.design, d.module, key, json_out=out_json)
            req.check()
            if not r.ok:
                raise ServiceError("internalError", f"synthesis failed:\n{r.summary}")
            crit = export.critical_path(d.c.graph, delay_family(d.c.board)) if d.c.kind == "dataflow" else None
            return {"family": key, "top": d.module, "yosys": export.design_modules(json.loads((work / out_json).read_text())),
                    "cells": r.summary, "source": self.source_map(d), "timing": self.timing_estimate(d),
                    "critical": None if crit is None else {"nodes": crit[0], "delayNs": round(crit[1], 3), "cells": None,
                                                          "source": "delay model; netlist cells are not mapped"}}

        return {"inputHash": d.hash, "tool": self.tool_info("yosys"), **self.cached(d, ["netlist_json", key], compute)}

    @staticmethod
    def timing_json(fmax: float | None, clock: float | None, estimated: bool, source: str, met: bool | None = None) -> dict | None:
        """The `timing` of a result: the clock a design can run at against the clock it must run at, and where the
        figure is from (`estimated`: the compiler's delay model, as opposed to a place-and-route tool's report)."""
        if not fmax:
            return None
        if met is None and clock:
            met = fmax >= clock
        return {"fmaxMHz": round(fmax, 2), "periodNs": round(1000.0 / fmax, 3), "clockMHz": clock and round(clock, 3),
                "met": met, "estimated": estimated, "source": source}

    def timing_estimate(self, d: Design) -> dict | None:
        """The delay model's timing of a dataflow design (None: the model has no figure for it)."""
        if d.c.kind != "dataflow":
            return None
        with _PY_LOCK:
            period = export.period_estimate(d.c.graph, d.built.family, d.built.plan)
        return period and self.timing_json(1000.0 / period, d.built.clock_mhz, True, d.built.model)

    def build_timing(self, d: Design, board) -> dict | None:
        """The timing report of the board design's build (place and route), when the design was built."""
        from .vendors import flows

        for tc in board.toolchains:
            if tc in flows.TESTED:
                fmax, target, met, _, bit = flows.read_reports(d.dir / f"board_{board.name}", board, tc)
                if fmax and bit:
                    return self.timing_json(fmax, target, False, f"{tc} build, placed and routed", met)
        return None

    def source_lines(self, d: Design):
        """The compiler's line map of the design file (siliconize.srcmap.SourceRef), or None when the text the
        map belongs to is not the file that was written (a map of other text would point at the wrong lines)."""
        from . import srcmap

        with _PY_LOCK, importing(Path(d.file).parent):
            text, refs = srcmap.design_map(d.c.graph, d.c.compiler, d.src.name, d.c.clock_mhz, d.c.board)
        return refs if text == (d.build / d.gen.design).read_text() else None

    def source_map(self, d: Design) -> dict | None:
        """The `source` of netlist_json: generated Verilog line -> the signal it drives and its Python lines, and
        the functions, loops and line text of the Python files (the buffer, and the modules next to it)."""
        from . import srcmap

        refs = self.source_lines(d)
        if refs is None:
            return None
        python = {}
        for name in {f for r in refs for f, _ in r.src}:
            path = d.src if name == d.src.name else Path(d.file).parent / name
            if path.is_file():
                python[name] = path.read_text(errors="replace")
        return srcmap.source_json(d.gen.design, refs, python, d.top)

    def m_placement(self, req, p):
        d = self.design(req, p)
        board = boards.get(p.get("board") or d.options["board"]) if (p.get("board") or d.options.get("board")) else None
        target = placement.resolve_target(board, p.get("device"))
        if target is None and p.get("device") and p["device"] not in DEVICES:
            raise ServiceError("invalidParams", f"unknown device {p['device']!r}")
        # The board design (the design in the board's wrapper) is what is built and loaded: that is what is placed,
        # where there is one (a dataflow design compiled for this board). Else the design alone.
        whole = board is not None and target is not None and d.options.get("board") == board.name and d.c.kind == "dataflow"

        def compute():
            try:
                if target is None:
                    work = self.design_copy(d, "place_estimate")
                    device = p.get("device") or (board_defaults(board.name).get("fit") or board.part if board else None)
                    out = placement.estimate(work, d.gen.design, d.module, (board.synth if board else None) or "spartan6", device)
                elif whole:
                    work, files = self.board_files(d, board)
                    clock = board.clock_hz / 1e6
                    out = placement.place(work, f"{d.gen.design} {files['wrapper']}", board.top, target, clock, board)
                else:
                    work = self.design_copy(d, "place_" + target.family)
                    clock = d.built.clock_mhz if d.built else None
                    out = placement.place(work, d.gen.design, d.module, target, clock)
                req.check()
                if target is not None:
                    python = {r.line: [{"file": f, "line": n} for f, n in r.src] for r in self.source_lines(d) or ()}
                    for cell in out["cells"]:       # a cell made from one Verilog statement of the design: its Python lines
                        v = cell["verilog"]
                        one = v and v["file"] == d.gen.design and v["line"] == v["endLine"]
                        cell["refs"] = python.get(v["line"], []) if one else []
                    out["scope"] = "board" if whole else "design"
                    out["timing"] = self.timing_json(out.pop("fmaxMHz"), clock, False, f"{out['placer']}, placed, not routed")
            except placement.ToolError as exc:
                if exc.missing:
                    raise tool_missing(exc.tool, str(exc), "deviceGrid") from None
                what = "the board design" if whole else "the design"
                where = f"{board.title} ({target.device})" if board and target else "the device"
                raise ServiceError("toolFailed", f"{exc.tool} could not place {what} on {where}:\n{exc}",
                                   {"tool": exc.tool, "feature": "deviceGrid"}) from None
            return {"top": d.top, **out}

        key = ["placement", target.device if target else p.get("device"), board.name if board else None, "board" if whole else "design"]
        out = self.cached(d, key, compute)
        if whole:               # a build made since (run_board with `build`) has the routed design's timing
            out = {**out, "timing": self.build_timing(d, board) or out.get("timing")}
        return {"inputHash": d.hash, "tool": self.tool_info("yosys", *([f"nextpnr-{target.family}"] if target else [])), **out}

    def board_for(self, d: Design, p: dict, kinds=("dataflow",)):
        name = p.get("board") or d.options.get("board")
        if not name:
            raise ServiceError("invalidParams", "this method needs a board: pass `board` or compile with options.board")
        if name not in boards.names():
            raise ServiceError("invalidParams", f"unknown board {name!r}")
        if d.options.get("board") != name:      # the board's clock decides the generated Verilog
            raise ServiceError("invalidParams", f"compile the design with options.board = {name!r} first")
        if d.c.kind not in kinds:
            raise ServiceError("invalidParams", f"{d.c.kind} designs are not supported by this method yet")
        return boards.get(name)

    def board_files(self, d: Design, board):
        """(directory, files) of the board wrapper, constraints, build scripts and host layout
        (siliconize.steps.write_board), written once."""
        out = d.dir / f"board_{board.name}"
        listing = out / "files.json"
        with _PY_LOCK:                  # (requests run concurrently: the files are written once, before any tool reads them)
            if not listing.exists():
                gen = self.write_files(d, out, 1000, 1)
                _, files = steps.write_board(board.name, out, d.c.graph, gen.design, gen.inputs, gen.expected, False)
                listing.write_text(json.dumps(files))
        return out, json.loads(listing.read_text())

    def pins_board_files(self, d: Design, board):
        """(directory, build flows) of the pin-level wrapper of a cycle-level design (written once)."""
        out = d.dir / f"board_{board.name}"
        listing = out / "flows.json"
        with _PY_LOCK:
            if not listing.exists():
                gen = self.write_files(d, out, 1000, 1)
                _, files, _ = steps.write_cycle_board(d.c, out, gen.design, None)
                listing.write_text(json.dumps({"flows": files["flows"]}))
        return out, json.loads(listing.read_text())

    def m_fit(self, req, p):
        d = self.design(req, p)
        board = self.board_for(d, p)
        device = p.get("device") or board_defaults(board.name).get("fit")
        if device is None or device not in DEVICES:
            raise ServiceError("invalidParams", f"no known device for board {board.name} (known devices: {', '.join(DEVICES)})")
        if tools.find_yosys() is None:
            raise tool_missing("yosys", "Yosys is needed for the fit estimate", "fit")

        def compute():
            from . import fit

            out, files = self.board_files(d, board)
            f = fit.check(out, d.gen.design, files["wrapper"], board.top, device, board)
            req.check()
            if f is None:
                raise ServiceError("internalError", "the Yosys synthesis of the board design failed")
            return {"device": device, "luts": f.luts, "limit": f.limit, "enforced": f.enforced, "fits": f.fits,
                    "crowded": f.crowded, "message": f.message(), "parts": [[n, b] for n, b in f.parts],
                    "yosysLuts": f.yosys_luts, "summary": f.summary()}

        return {"inputHash": d.hash, "tool": self.tool_info("yosys"), **self.cached(d, ["fit", board.name, device], compute)}

    # simulate / verify
    def generated(self, d: Design, vectors: int, seed: int):
        """(work directory, generated files) with `vectors` test vectors, in a directory of their own."""
        work = d.dir / f"sim_{vectors}_{seed}"
        with _PY_LOCK, importing(Path(d.file).parent):
            gen = self.write_files(d, work, vectors, seed)
        return work, gen

    @staticmethod
    def mismatches(output: str) -> list[dict]:
        out = []
        for line in output.splitlines():
            if line.startswith("MISMATCH"):
                m = re.match(r"MISMATCH #(\d+)", line)
                out.append({"vector": int(m.group(1)) if m else None, "detail": line})
        return out[:20]

    def simulation(self, req, d: Design, vectors, seed, simulator, work, gen) -> dict:
        r = steps.run_simulation(work, gen.design, gen.tb, d.module, simulator)
        req.check()
        if r.tool == "none":
            raise tool_missing("verilator", r.summary, "simulate")
        n = len(gen.inputs) if hasattr(gen, "inputs") else getattr(gen, "n_in", None) or len(getattr(gen, "rows", []))
        return {"ok": r.ok, "tool": r.tool, "summary": r.summary, "vectors": n,
                "exhaustive": getattr(gen, "exhaustive", None), "mismatches": [] if r.ok else self.mismatches(r.output),
                "log": "" if r.ok else r.output[-3000:]}

    def m_simulate(self, req, p):
        d = self.design(req, p)
        vectors, seed, simulator = int(p.get("vectors", 1000)), int(p.get("seed", 1)), p.get("simulator", "auto")
        if simulator not in ("auto", "iverilog", "verilator"):
            raise ServiceError("invalidParams", f"unknown simulator {simulator!r}")

        def compute():
            work, gen = self.generated(d, vectors, seed)
            return self.simulation(req, d, vectors, seed, simulator, work, gen)

        return {"inputHash": d.hash, "tool": self.tool_info("verilator", "iverilog"),
                **self.cached(d, ["simulate", vectors, seed, simulator], compute)}

    VERIFY_STEPS = ("ir", "rtl", "lint", "netlist", "board")

    def m_verify(self, req, p):
        d = self.design(req, p)
        wanted = list(p.get("steps") or ["ir", "rtl", "netlist"])
        bad = [s for s in wanted if s not in self.VERIFY_STEPS]
        if bad:
            raise ServiceError("invalidParams", f"unknown step(s) {bad}; known: {', '.join(self.VERIFY_STEPS)}")
        vectors, seed = int(p.get("vectors", 1000)), int(p.get("seed", 1))
        work, gen = self.generated(d, vectors, seed)
        results = []
        for step in wanted:
            req.check()
            start = time.perf_counter()
            r = {"step": step, **getattr(self, "verify_" + step)(req, d, p, work, gen, vectors, seed)}
            r["durationMs"] = round((time.perf_counter() - start) * 1000)
            results.append(r)
            req.notify("verify/step", {"step": step, "state": r["state"], "detail": r["detail"]})
        return {"inputHash": d.hash, "tool": self.tool_info("verilator", "iverilog", "yosys"),
                "ok": not any(r["state"] == "fail" for r in results),
                "allRan": all(r["state"] != "notRun" for r in results), "steps": results}

    def verify_ir(self, req, d, p, work, gen, vectors, seed):
        """Python = IR: the IR interpreter against the Python function on the golden vectors."""
        from . import device

        if d.c.kind == "cycle":
            return {"state": "notRun", "detail": "cycle-level designs have no IR step"}
        fn = getattr(d.c.compiler.module, d.c.top)
        with _PY_LOCK:
            dev = device.IRDevice(d.c.graph, fn, d.src)
            try:
                n = device.check_against_python(dev, vectors, seed)
            except AssertionError as exc:
                return {"state": "fail", "detail": str(exc).splitlines()[0], "log": str(exc)}
        return {"state": "pass", "detail": f"IR interpreter, {n} vectors", "vectorsRun": n}

    def verify_rtl(self, req, d, p, work, gen, vectors, seed):
        try:
            r = self.simulation(req, d, vectors, seed, p.get("simulator", "auto"), work, gen)
        except ServiceError as exc:
            if exc.kind != "toolMissing":
                raise
            return {"state": "notRun", "detail": f"not run: {exc.data.get('tool')} not found", "tool": exc.data.get("tool")}
        return {"state": "pass" if r["ok"] else "fail", "detail": f"{r['tool']}, {r['vectors']} vectors: {r['summary'].splitlines()[0] if r['summary'] else ''}",
                "vectorsRun": r["vectors"], "mismatches": r["mismatches"], "log": r["log"]}

    def verify_lint(self, req, d, p, work, gen, vectors, seed):
        if tools.find_verilator() is None:
            return {"state": "notRun", "detail": "not run: verilator not found", "tool": "verilator"}
        r = steps.run_lint(work, gen.design, d.module)
        return {"state": "pass" if r.ok else "fail", "detail": r.summary.splitlines()[0] if r.summary else "", "log": "" if r.ok else r.output[-3000:]}

    def verify_netlist(self, req, d, p, work, gen, vectors, seed):
        from .vendors import yosys_netlist

        board = boards.get(d.options["board"]) if d.options.get("board") else None
        family = (p.get("family") or (steps.netlist_family(board) if board else None) or "xc6s").removeprefix("yosys-")
        if family in steps.VENDORS:
            reason, tool = steps.vendor_module(family).available(), family
        elif family in yosys_netlist.FAMILIES:
            reason, tool = yosys_netlist.available(family), "yosys"
        else:
            raise ServiceError("invalidParams", f"unknown netlist family {family!r}; known: {', '.join(steps.VENDORS)}, {', '.join(yosys_netlist.FAMILIES)}")
        if reason:
            return {"state": "notRun", "detail": f"not run: {reason}", "tool": tool, "family": family}
        r = steps.run_netlist(work, gen.design, d.module, gen.tb, family if family in steps.VENDORS else f"yosys-{family}")
        req.check()
        n = len(gen.inputs) if hasattr(gen, "inputs") else None
        return {"state": "pass" if r.ok else "fail", "detail": f"{r.tool}: {r.summary.splitlines()[0] if r.summary else ''}",
                "family": family, "vectorsRun": n, "mismatches": [] if r.ok else self.mismatches(r.output),
                "log": "" if r.ok else r.output[-3000:]}

    def verify_board(self, req, d, p, work, gen, vectors, seed):
        if d.c.kind == "cycle":
            return {"state": "notRun", "detail": "not run: a design on pins has no vectors to exchange; its pins are the result"}
        if not p.get("port"):
            return {"state": "notRun", "detail": "not run: no port given (the extension asks before using a serial port)"}
        try:
            r = self.run_board(req, d, p)
        except ServiceError as exc:
            if exc.kind in ("toolMissing", "boardError", "boardBusy", "invalidParams"):
                return {"state": "notRun", "detail": f"not run: {exc}"}
            raise
        return {"state": "pass" if r["matched"] == r["total"] else "fail",
                "detail": f"{r['matched']}/{r['total']} vectors, {r['callsPerSecond']} calls/s", "vectorsRun": r["total"],
                "mismatches": r["mismatches"], "link": r["link"]}

    # boards
    def m_run_board(self, req, p):
        d = self.design(req, p)
        return {"inputHash": d.hash, "tool": self.tool_info(), **self.run_board(req, d, p)}

    @contextlib.contextmanager
    def board_session(self, req: Request, d: Design, p: dict):
        """(board, the open host link, layout, directory of the board files) of the design on ``p["port"]``; ``sim``
        is the simulated board (nothing is opened). A bitstream (given, or built with ``build``) is loaded first.
        Failures of the board, the link and the loader become ``boardError``."""
        from . import host

        board = self.board_for(d, p)
        port = p.get("port")
        if not port or not isinstance(port, str):
            raise ServiceError("invalidParams", "this method needs `port` (a serial port, or 'sim' for the simulated board)")
        with self.port_claim(port):
            out, files = self.board_files(d, board)
            lay = json.loads((out / files["layout"]).read_text())
            req.check()
            bitstream = p.get("bitstream")
            if p.get("build") and not bitstream and port != "sim":
                bitstream = self.build_bitstream(req, board, out, files)
            try:
                if bitstream and port != "sim":
                    boards.load_bitstream(board, bitstream, port, flash=bool(p.get("flash")))
                    time.sleep(0.3)
                with _PY_LOCK:
                    b = host.open_board(port, lay, graph=d.c.graph, verilog=d.built.verilog, window=p.get("window"))
                with contextlib.closing(b):
                    yield board, b, lay, out
            except (host.DesignMismatch, host.LinkError, host.LoaderError, OSError) as exc:
                stats = getattr(exc, "link_stats", None)
                raise ServiceError("boardError", " ".join(str(exc).split()),
                                   {"link": self.link(stats) if stats else None, "exception": type(exc).__name__}) from None

    @contextlib.contextmanager
    def port_claim(self, port: str):
        """One request at a time on a serial port (``sim`` is not one)."""
        with self.pending_lock:
            if port in self.busy_ports and port != "sim":
                raise ServiceError("boardBusy", f"port {port} is in use by another request")
            if port != "sim":
                self.busy_ports.add(port)
        try:
            yield
        finally:
            with self.pending_lock:
                self.busy_ports.discard(port)

    def build_bitstream(self, req: Request, board, out: Path, files: dict) -> str:
        """The bitstream of the board design from the board's first tested build flow that succeeds."""
        results, generated = steps.build_flows(out, board, files)
        req.check()
        for _, r in results:
            if r.ok and r.bitstream:
                return str(r.bitstream)
        why = "; ".join(r.summary.splitlines()[0] for _, r in results) or f"no flow siliconize can run (generated: {', '.join(generated)})"
        raise ServiceError("toolMissing", f"no bitstream for {board.name}: {why}",
                           {"tool": None, "feature": f"bitstream.{board.family}", "install": None,
                            "log": "\n".join(r.log[-3000:] for _, r in results)})

    def run_board(self, req: Request, d: Design, p: dict) -> dict:
        """Run the golden vectors through the board and report. Never cancelled once the board is open. A cycle-level
        design has no vectors on the link: its pins are the result, so it is only built and loaded."""
        from . import host

        if d.c.kind == "cycle":
            return self.load_pins(req, d, p)
        with self.board_session(req, d, p) as (board, b, lay, out):
            r = host.check_golden(b, lay, out, int(p.get("limit", 2000)))
            stats, ident, window = b.stats, b.identity, b.window
        return {"board": board.name, "port": p["port"], "matched": r.checked - r.errors, "total": r.checked,
                "mismatches": [{"inputs": list(i), "got": list(g), "expected": list(e)} for i, g, e in r.mismatches],
                "callsPerSecond": round(r.checked / r.seconds), "inFlight": window, "link": self.link(stats),
                "timing": self.build_timing(d, board),
                "identity": None if ident is None else {"top": ident["top"], "designHash": ident["design_hash"],
                                                        "matches": ident["design_hash"] == lay.get("design_hash")}}

    def load_pins(self, req: Request, d: Design, p: dict) -> dict:
        """Build and load the pin-level board design of a cycle-level design (``sim``: nothing is built or loaded)."""
        from . import host

        board = self.board_for(d, p, ("cycle",))
        port = p.get("port")
        if not port or not isinstance(port, str):
            raise ServiceError("invalidParams", "this method needs `port` (a serial port, or 'sim' for the simulated board)")
        sim = port == "sim"
        if not sim and not (p.get("build") or p.get("bitstream")):
            raise ServiceError("invalidParams", "a design on pins is loaded from a bitstream: pass `build` or `bitstream`")
        if not sim:
            with self.port_claim(port):
                bitstream = p.get("bitstream")
                if p.get("build") and not bitstream:
                    out, files = self.pins_board_files(d, board)
                    bitstream = self.build_bitstream(req, board, out, files)
                req.check()
                try:
                    boards.load_bitstream(board, bitstream, port, flash=bool(p.get("flash")))
                except (host.LoaderError, OSError) as exc:
                    raise ServiceError("boardError", " ".join(str(exc).split()), {"link": None, "exception": type(exc).__name__}) from None
        message = ("Loaded. The design's pins are the observable result (e.g. the LED)." if not sim else
                   "Simulated board: nothing was built or loaded. The design's pins are the observable result on a real board.")
        return {"board": board.name, "port": port, "loaded": not sim, "check": "pins", "message": message,
                "timing": None if sim else self.build_timing(d, board)}

    # annotations for a function that is not hardware yet
    def m_infer_signature(self, req, p):
        """Hardware annotations for `function` of `file` as text edits (siliconize.annotate): the parameter types from
        asserts, the program's own calls (run with no standard input, output discarded, a time limit) or ``given``,
        the return type from range analysis. Nothing is written; the editor applies the edits."""
        file, function = p.get("file"), p.get("function")
        if not isinstance(file, str) or not isinstance(function, str):
            raise ServiceError("invalidParams", "infer_signature needs `file` and `function`")
        text = p.get("text")
        if text is None:
            try:
                text = Path(file).read_text()
            except OSError as exc:
                raise ServiceError("invalidParams", f"cannot read {file}: {exc}") from None
        given = p.get("given") or {}
        if not isinstance(given, dict):
            raise ServiceError("invalidParams", "`given` must be an object")
        from . import annotate

        try:
            with _PY_LOCK, importing(Path(file).parent):
                result = annotate.propose_signature(file, text, function, given, check=req.check)
        except ValueError as exc:
            raise ServiceError("invalidParams", str(exc)) from None
        return {**result, "version": p.get("version"), "tool": self.tool_info()}

    # try it
    def m_try_call(self, req, p):
        """One call (``args``) or a batch of the compiler's test vectors (``random``: how many) on a target, next
        to what the Python function gives."""
        from . import device
        from .testbench import generate_inputs

        d = self.design(req, p)
        target = p.get("target", "sim")
        if target not in ("python", "sim", "fpga"):
            raise ServiceError("invalidParams", f"unknown target {target!r}; known: python, sim, fpga")
        if d.c.kind != "dataflow":
            raise ServiceError("invalidParams", f"{d.c.kind} designs cannot be called yet")
        graph = d.c.graph
        golden = device.PythonDevice(graph, getattr(d.c.compiler.module, d.c.top), d.src)
        if "args" in p:
            vectors = [tuple(flatten(p["args"]))]
        else:
            n = int(p.get("random", 1000))
            vectors, _ = generate_inputs(graph, n, int(p.get("seed", 1)))
            vectors = [tuple(v) for v in vectors[::max(1, len(vectors) // max(1, n))][:n]]
        try:
            with _PY_LOCK, importing(Path(d.file).parent):
                expected = golden.call_many(vectors)
        except (TypeError, ValueError) as exc:
            raise ServiceError("invalidParams", str(exc)) from None
        link = None
        start = time.perf_counter()
        if target == "python":
            got = expected
        elif target == "sim":
            if tools.find_verilator() is None:
                raise tool_missing("verilator", "Verilator is needed to call the simulated design", "simulate")
            with self.sim_lock:
                sim = self.sims.get(d.hash)
                if sim is None:
                    while len(self.sims) >= MAX_SIMS:       # (the oldest: every edit of a program is a new design)
                        self.sims.pop(next(iter(self.sims))).close()
                    sim = self.sims[d.hash] = device.SimDevice(graph, golden.fn, d.src, verilog=d.built.verilog)
                    start = time.perf_counter()        # (the build of the simulation is not part of a call)
                got = sim.call_many(vectors)
        else:
            with self.board_session(req, d, p) as (_, b, _, _):
                start = time.perf_counter()
                got = [golden._shape(r) for r in b.call_many(vectors)]
                link = self.link(b.stats)
        seconds = max(time.perf_counter() - start, 1e-9)
        bad = [(v, g, e) for v, g, e in zip(vectors, got, expected) if g != e]
        common = {"inputHash": d.hash, "tool": self.tool_info("verilator"), "link": link}
        if "args" in p:
            return {**common, "python": expected[0], "target": got[0], "match": not bad, "ms": round(seconds * 1000, 3)}
        return {**common, "matched": len(vectors) - len(bad), "total": len(vectors),
                "callsPerSecond": round(len(vectors) / seconds),
                "mismatches": [{"inputs": list(v), "got": g, "expected": e} for v, g, e in bad[:10]]}

    @staticmethod
    def link(stats) -> dict:
        return {"retries": stats.retries, "crcErrors": stats.crc_errors, "timeouts": stats.timeouts,
                "outOfStep": stats.out_of_step, "portErrors": stats.port_errors, "resyncs": stats.resyncs,
                "boardCrcErrors": stats.fpga_crc_errors}

    # model import
    def m_import_model(self, req, p):
        path, out = p.get("path"), p.get("out")
        if not path or not out:
            raise ServiceError("invalidParams", "import_model needs `path` and `out`")
        try:
            import numpy as np
        except ImportError:
            raise tool_missing("numpy", "NumPy is needed to import a model", "importModel") from None
        from . import ml

        suffix = Path(path).suffix.lower()
        loaders = {".onnx": ml.from_onnx, ".tflite": ml.from_tflite, ".keras": ml.from_keras, ".h5": ml.from_keras,
                   ".pt2": ml.from_torch}
        if suffix == ".safetensors":
            raise ServiceError("invalidParams", "a .safetensors file holds weights only: import needs the model definition (siliconize.ml.from_torch(model, ..., weights=path))")
        if suffix not in loaders:
            raise ServiceError("invalidParams", f"unsupported model format {suffix!r}; supported: {', '.join(loaders)}")
        calib = self.load_array(p.get("calib"), np) if p.get("calib") else None
        if calib is None:
            raise ServiceError("invalidParams", "import_model needs `calib`, a .npy or .csv file of example inputs")
        try:
            qm = loaders[suffix](path, calib)
        except ImportError as exc:
            raise tool_missing(exc.name or "ml", f"{exc}; install the framework (pip install \"siliconize[ml]\")", "importModel") from None
        except (ml.UnsupportedLayer, ml.UnsupportedModel, ValueError) as exc:
            raise ServiceError("invalidParams", f"{type(exc).__name__}: {exc}") from None
        req.check()
        top = p.get("top") or Path(out).stem.replace("-", "_")
        module = qm.write(out, top, device=ml.layout.board_device(p.get("board")))   # laid out for the board, if known
        report = {"layers": [s.describe() if hasattr(s, "describe") else type(s).__name__ for s in qm.float_graph.layers],
                  "inputs": int(len(np.atleast_2d(calib)))}
        float_pred = np.argmax(qm.float_graph.forward(calib), axis=-1)
        int_pred = qm.predict_int(calib)
        report["agreement"] = float(np.mean(float_pred == int_pred))
        if p.get("labels"):
            y = self.load_array(p["labels"], np).reshape(-1)
            report["floatAccuracy"], report["intAccuracy"] = float(np.mean(float_pred == y)), float(np.mean(int_pred == y))
        return {"module": str(module), "top": top, "report": report, "tool": self.tool_info()}

    @staticmethod
    def load_array(path, np):
        try:
            return np.load(path) if str(path).endswith(".npy") else np.loadtxt(path, delimiter=",")
        except (OSError, ValueError) as exc:
            raise ServiceError("invalidParams", f"cannot read {path}: {exc}") from None


def local_imports(path: Path, text: str, seen: dict | None = None) -> dict:
    """The text of the modules next to `path` that its source imports (recursively): a change to one of them
    changes the design."""
    seen = {} if seen is None else seen
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return seen
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.append(node.module)
            if node.level:
                names += [a.name for a in node.names]
    for name in names:
        rel = Path(*name.split("."))
        for cand in (path.parent / rel.with_suffix(".py"), path.parent / rel / "__init__.py"):
            if str(cand) not in seen and cand.is_file() and cand.resolve() != path.resolve():
                seen[str(cand.relative_to(path.parent))] = cand.read_text(errors="replace")
                local_imports(cand, seen[str(cand.relative_to(path.parent))], seen)
    return seen


def flatten(value) -> list:
    """The integers of a JSON argument list, lists (array arguments) spread in order."""
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in flatten(v)]
    return [value]


@contextlib.contextmanager
def importing(directory: Path):
    """The directory of the client's file is importable while its program loads (the compiled copy lives in the cache)."""
    sys.path.insert(0, str(directory))
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(directory))


def serve(inp=None, out=None, cache_dir=None, workers=None) -> int:
    server = Server(inp or sys.stdin.buffer, out, cache_dir, workers)
    server.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="siliconize serve",
                                 description="The editor service: JSON-RPC 2.0 on stdin/stdout, Content-Length framing "
                                             "(docs/SERVICE_PROTOCOL.md).")
    ap.add_argument("--cache-dir", type=Path, help="where results are cached (default: the user cache directory)")
    ap.add_argument("--workers", type=int, help="requests handled at once (default: the cores, at most 4)")
    args = ap.parse_args(argv)
    # The protocol owns the real stdout. The user's program runs inside this process and may print: send that to stderr.
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(sys.stdin.buffer, out, args.cache_dir, args.workers)
