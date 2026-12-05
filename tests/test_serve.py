# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""The editor service (`siliconize serve`): a stdio client drives `python -m siliconize serve` through every method on
small designs, plus cancellation, the cache and the error responses. The shapes are documented in
docs/SERVICE_PROTOCOL.md."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from siliconize import serve
from siliconize.tools import find_iverilog, find_verilator, find_yosys

ROOT = Path(__file__).resolve().parent.parent
needs_sim = pytest.mark.skipif(find_verilator() is None and find_iverilog() is None, reason="no simulator installed")
needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")

ADD = "from siliconize import UInt\n\n\ndef add(a: UInt[4], b: UInt[4]) -> UInt[5]:\n    return a + b\n"
MAC = ("from siliconize import SInt\n\n\ndef mac(a: SInt[8], b: SInt[8], c: SInt[8]) -> SInt[17]:\n"
       "    return a * b + c\n")
GCD = (ROOT / "examples" / "gcd.py").read_text()
# more port bits than an iCE40 UP5K package has I/O pins: only the board design (ports behind the serial link) can be placed
WIDE = "from siliconize import UInt\n\n\ndef wide(a: UInt[32], b: UInt[32], c: UInt[32]) -> UInt[34]:\n    return a + b + c\n"
BAD = "from siliconize import UInt\n\n\ndef f(a: UInt[4]) -> UInt[4]:\n    return a / 2\n"


class Client:
    """A JSON-RPC client of `siliconize serve` over its stdin and stdout (Content-Length framing)."""

    def __init__(self, cache: Path):
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        self.proc = subprocess.Popen([sys.executable, "-m", "siliconize", "serve", "--cache-dir", str(cache)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.responses: dict = {}
        self.notifications: list = []
        self.cond = threading.Condition()
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            msg = serve.read_message(self.proc.stdout)
            with self.cond:
                if msg is None:
                    self.responses["eof"] = True
                elif "id" in msg and "method" not in msg:
                    self.responses[msg["id"]] = msg
                else:
                    self.notifications.append(msg)
                self.cond.notify_all()
            if msg is None:
                return

    def send(self, msg: dict):
        self.proc.stdin.write(serve.encode_message(msg))
        self.proc.stdin.flush()

    def start(self, method: str, **params) -> int:
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        return self.next_id

    def wait(self, id: int, timeout: float = 300) -> dict:
        deadline = time.monotonic() + timeout
        with self.cond:
            while id not in self.responses:
                assert "eof" not in self.responses, "the service exited"
                assert self.cond.wait(max(0.0, deadline - time.monotonic())) or id in self.responses, f"no answer to request {id}"
            return self.responses[id]

    def call(self, method: str, **params) -> dict:
        """The result; raises AssertionError carrying the error object when the service answered with one."""
        msg = self.wait(self.start(method, **params))
        if "error" in msg:
            raise ServiceFailure(msg["error"])
        return msg["result"]

    def fail(self, method: str, **params) -> dict:
        """The error object of a request that must fail."""
        msg = self.wait(self.start(method, **params))
        assert "error" in msg, msg
        return msg["error"]

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class ServiceFailure(AssertionError):
    def __init__(self, error: dict):
        super().__init__(error)
        self.error = error


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    client = Client(tmp_path_factory.mktemp("serve-cache"))
    client.call("initialize", protocol=1)
    yield client
    client.close()


@pytest.fixture
def src(tmp_path):
    """Write a program into a fresh directory; returns its path."""
    def write(text: str, name: str = "prog.py") -> str:
        path = tmp_path / name
        path.write_text(text)
        return str(path)
    return write


def children(pid: int) -> list[int]:
    out = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if int(fields[1]) == pid:
                out.append(int(entry.name))
    return out


# --- framing and errors -------------------------------------------------------------------------------------


def test_framing_round_trip():
    stream = io.BytesIO(serve.encode_message({"jsonrpc": "2.0", "id": 1, "method": "boards"}) +
                        serve.encode_message({"jsonrpc": "2.0", "method": "exit"}))
    assert serve.read_message(stream)["method"] == "boards"
    assert serve.read_message(stream)["method"] == "exit"
    assert serve.read_message(stream) is None
    with pytest.raises(serve.ServiceError) as exc:
        serve.read_message(io.BytesIO(b"Content-Length: 3\r\n\r\n{x}"))
    assert exc.value.kind == "parseError"


def test_initialize_reports_tools_and_methods(svc):
    r = svc.call("initialize", protocol=1)
    assert r["protocol"] == 1 and r["version"]
    assert set(r["tools"]) >= {"yosys", "verilator", "iverilog", "nextpnr-ice40", "vivado"}
    assert {"compile", "ir_graph", "schedule", "netlist_json", "placement", "fit", "simulate", "verify", "boards",
            "run_board", "import_model", "infer_signature", "doctor", "initialize"} <= set(r["methods"])
    assert svc.fail("initialize", protocol=99)["data"]["kind"] == "invalidParams"


def test_error_responses(svc):
    err = svc.fail("no_such_method")
    assert err["code"] == -32601 and err["data"]["kind"] == "methodNotFound"
    assert svc.fail("ir_graph", inputHash="0" * 32)["data"]["kind"] == "stale"
    assert svc.fail("ir_graph")["data"]["kind"] == "invalidParams"
    assert svc.fail("compile", file="x.py", options={"nonsense": 1})["data"]["kind"] == "invalidParams"
    svc.proc.stdin.write(b"Content-Length: 5\r\n\r\n{nope")
    svc.proc.stdin.flush()
    with svc.cond:
        assert svc.cond.wait_for(lambda: None in svc.responses, 20)
        assert svc.responses[None]["error"]["code"] == -32700
    assert svc.call("boards")           # the service survives garbage


# --- compile ------------------------------------------------------------------------------------------------


def test_compile_result_shape(svc, src):
    path = src(ADD)
    r = svc.call("compile", file=path, version=7)
    assert r["ok"] and r["top"] == "add" and r["kind"] == "dataflow" and r["version"] == 7
    assert len(r["inputHash"]) == 32 and r["cached"] is False
    assert r["signature"] == {"inputs": [{"name": "a", "type": "UInt[4]"}, {"name": "b", "type": "UInt[4]"}],
                              "outputs": [{"name": "result", "type": "UInt[5]"}]}
    s = r["summary"]
    assert s["latencyCycles"] == [1, 1] and s["clockMHz"] == 50.0 and s["timingMet"] is True
    if find_yosys():
        assert s["luts"] > 0 and s["ffs"] is not None
    assert r["functions"][0]["name"] == "add" and r["functions"][0]["ref"]["file"] == path
    verilog = Path(r["verilog"]["design"])
    assert verilog.exists() and "module add" in verilog.read_text()
    assert Path(r["verilog"]["testbench"]).exists()
    assert r["tool"]["protocol"] == 1 and r["tool"]["siliconize"]
    assert str(Path(path).parent) not in verilog.read_text()      # the service never writes into the source tree
    assert sorted(p.name for p in Path(path).parent.iterdir()) == ["prog.py"]


def test_compile_error_carries_its_line(svc, src):
    path = src(BAD)
    r = svc.call("compile", file=path)
    assert r["ok"] is False
    (d,) = r["diagnostics"]
    assert d["severity"] == "error" and d["ref"]["file"] == path
    assert (d["ref"]["line"], d["ref"]["col"]) == (5, 11) and d["ref"]["endLine"] == 5 and d["ref"]["endCol"] > 11
    # a method that needs the design answers with an error response that has the same diagnostic
    err = svc.fail("ir_graph", file=path)
    assert err["code"] == -32001 and err["data"]["kind"] == "compileError"
    assert err["data"]["diagnostics"][0]["ref"]["line"] == 5


def test_compile_uses_the_buffer_text_not_the_disk(svc, src):
    path = src(BAD)                                     # the file on disk is broken ...
    r = svc.call("compile", file=path, text=ADD)        # ... the editor's unsaved buffer is not
    assert r["ok"] and r["top"] == "add"
    r2 = svc.call("compile", file=str(Path(path).parent / "never_saved.py"), text=ADD)
    assert r2["ok"]


def test_warning_becomes_a_diagnostic_with_a_line(svc, src):
    path = src("from siliconize import SInt, UInt\n\n\ndef f(a: UInt[4]) -> UInt[2]:\n    x: UInt[2] = a\n    return x\n")
    r = svc.call("compile", file=path)
    warnings = [d for d in r["diagnostics"] if d["severity"] == "warning"]
    assert warnings and warnings[0]["ref"]["line"] == 5 and "range" in warnings[0]["message"]
    strict = svc.call("compile", file=path, options={"strict": True})
    assert strict["ok"] is False and strict["diagnostics"][0]["severity"] == "error"


def test_program_output_does_not_corrupt_the_protocol(svc, src):
    path = src("print('hello from the user program')\n" + ADD + "\nif __name__ == '__main__':\n    print(add(1, 2))\n")
    assert svc.call("compile", file=path)["ok"]


def test_cache_hit_and_invalidation(svc, src):
    path = src(ADD + "# cache test\n")      # text no other test compiled: the hash is of the content
    first = svc.call("compile", file=path)
    again = svc.call("compile", file=path)
    assert first["cached"] is False and again["cached"] is True and again["inputHash"] == first["inputHash"]
    h = first["inputHash"]
    g1, g2 = svc.call("ir_graph", inputHash=h), svc.call("ir_graph", inputHash=h)
    assert g1["cached"] is False and g2["cached"] is True and g1["nodes"] == g2["nodes"]
    other = svc.call("compile", file=path, text=ADD.replace("UInt[5]", "UInt[6]"))
    assert other["inputHash"] != h and other["cached"] is False
    clocked = svc.call("compile", file=path, options={"clock": "100MHz"})
    assert clocked["inputHash"] != h


def test_changed_local_import_changes_the_hash(svc, tmp_path):
    (tmp_path / "helper.py").write_text("K = 3\n")
    prog = tmp_path / "prog.py"
    prog.write_text("from siliconize import UInt\nfrom helper import K\n\n\ndef f(a: UInt[4]) -> UInt[8]:\n    return a * K\n")
    first = svc.call("compile", file=str(prog))
    assert first["ok"]
    (tmp_path / "helper.py").write_text("K = 5\n")
    second = svc.call("compile", file=str(prog))
    assert second["ok"] and second["inputHash"] != first["inputHash"] and second["cached"] is False


def test_design_survives_a_restart(tmp_path, src):
    """The cache is on disk: a new service process knows the inputHash of an earlier one."""
    path = src(ADD)
    a = Client(tmp_path / "cache")
    h = a.call("compile", file=path)["inputHash"]
    a.close()
    b = Client(tmp_path / "cache")
    try:
        assert b.call("compile", file=path)["cached"] is True
        assert b.call("ir_graph", inputHash=h)["nodes"]
    finally:
        b.close()


# --- analyses -----------------------------------------------------------------------------------------------


def test_ir_graph(svc, src):
    r = svc.call("compile", file=src(MAC, "mac.py"))
    g = svc.call("ir_graph", inputHash=r["inputHash"])
    by_op = {n["op"]: n for n in g["nodes"]}
    assert {"input", "mul", "add"} <= set(by_op)
    mul = by_op["mul"]
    assert (mul["lo"], mul["hi"]) == (-16256, 16384) and mul["signed"] and mul["width"] == 16
    assert len(mul["args"]) == 2 and mul["delayNs"] > 0 and mul["refs"] == [{"file": "mac.py", "line": 5}]
    assert by_op["input"]["name"] in "abc" and "name" not in by_op["input"].get("attrs", {})
    assert g["critical"]["nodes"][-1] == g["outputs"][0]["node"] and g["critical"]["delayNs"] > 0
    assert [p["name"] for p in g["inputs"]] == ["a", "b", "c"]


def test_ir_graph_src_comes_from_the_node():
    """Nodes that carry `src` (file, line pairs) export it."""
    from siliconize import export
    from siliconize.ir import Node

    assert export.source_refs(Node(0, "add", [], 0, 1, {})) == []

    class Located(Node):
        __slots__ = ("src",)
    n = Located(0, "add", [], 0, 1, {})
    n.src = (("a.py", 13), ("a.py", 14))
    assert export.source_refs(n) == [{"file": "a.py", "line": 13}, {"file": "a.py", "line": 14}]


def test_schedule_of_a_loop_design(svc, src):
    r = svc.call("compile", file=src(GCD, "gcd.py"))
    assert r["ok"] and r["summary"]["latencyCycles"][0] >= 1 and r["summary"]["latencyCycles"][1] >= 2
    s = svc.call("schedule", inputHash=r["inputHash"])
    assert s["kind"] == "fsm" and s["latency"]["max"] == r["summary"]["latencyCycles"][1]
    loops = [b for b in s["blocks"] if b["kind"] == "loop"]
    assert len(loops) == 1 and loops[0]["line"] == 19 and loops[0]["maxTrips"] >= 1 and loops[0]["cyclesPerIteration"] >= 1
    assert all(isinstance(k, str) and isinstance(v, int) for k, v in s["nodeCycle"].items())
    g = svc.call("ir_graph", inputHash=r["inputHash"])
    assert g["kind"] == "fsm" and g["nodes"]
    # the loop as the dataflow view draws it: its kind, its registers with the values they load, its operations
    loop, by_id = loops[0], {n["id"]: n for n in g["nodes"]}
    assert loop["loopKind"] == "while" and "ii" not in loop
    assert [by_id[x["node"]]["name"] for x in loop["registers"]] == ["a_q", "b_q"]
    assert all(x["carried"] and x["init"] in by_id and x["next"] in loop["nodes"] for x in loop["registers"])
    assert {by_id[n]["op"] for n in loop["nodes"]} >= {"reg", "ne", "sub", "mux"}
    # lanes: the idle block's operations come before the loop's
    idle = s["blocks"][0]
    assert idle["kind"] == "idle" and idle["nodes"] and not set(idle["nodes"]) & set(loop["nodes"])
    assert max(s["nodeCycle"][str(n)] for n in idle["nodes"]) < min(s["nodeCycle"][str(n)] for n in loop["nodes"])


def test_schedule_reports_the_initiation_interval_of_a_pipelined_loop(svc):
    """Modulo scheduling: iterations of `dot` take 2 cycles and start every cycle at 100 MHz (tests/test_modulo.py)."""
    r = svc.call("compile", file=str(ROOT / "tests" / "modulo_programs.py"), top="dot", options={"clock": 100})
    assert r["ok"], r["diagnostics"]
    s = svc.call("schedule", inputHash=r["inputHash"])
    loop = next(b for b in s["blocks"] if b["kind"] == "loop")
    assert (loop["ii"], loop["cyclesPerIteration"], loop["loopKind"], loop["line"]) == (1, 2, "for", 17)
    assert set(loop["nodeCycle"].values()) >= {0, 1} and loop["registers"]
    assert s["latency"]["max"] == r["summary"]["latencyCycles"][1]


def test_schedule_of_a_pipelined_design(svc, src):
    r = svc.call("compile", file=src(MAC, "mac.py"), options={"clock": "400MHz"})
    s = svc.call("schedule", inputHash=r["inputHash"])
    assert s["kind"] == "pipeline" and s["latency"]["min"] == s["latency"]["max"] > 1 and s["nodeCycle"]


@needs_yosys
def test_netlist_json(svc, src):
    r = svc.call("compile", file=src(ADD))
    n = svc.call("netlist_json", inputHash=r["inputHash"], family="ice40")
    assert n["family"] == "ice40" and "add" in n["yosys"]["modules"]
    cells = n["yosys"]["modules"]["add"]["cells"]
    assert cells and all("type" in c for c in cells.values())
    assert n["critical"]["delayNs"] > 0 and n["critical"]["nodes"]
    assert n["top"] == "add" and list(n["yosys"]["modules"]) == ["add"]          # no cell library modules
    t = n["timing"]             # the delay model's estimate, and it says that it is one (no board: the fallback model)
    assert t["estimated"] is True and t["source"] == "spartan6 model" and t["clockMHz"] is None and t["met"] is None
    assert abs(t["fmaxMHz"] * t["periodNs"] - 1000) < 1
    assert svc.call("netlist_json", inputHash=r["inputHash"], family="ice40")["cached"] is True
    assert svc.fail("netlist_json", inputHash=r["inputHash"], family="nonsense")["data"]["kind"] == "invalidParams"


@needs_yosys
def test_netlist_json_source_groups_the_netlist_by_python_line(svc, src):
    """`source`: every generated Verilog statement with the signal it drives and its Python lines (the compiler's
    own map, not the comments), and the scopes and text of the Python file. Yosys names the same Verilog lines."""
    path = src(GCD, "gcd.py")
    r = svc.call("compile", file=path)
    n = svc.call("netlist_json", inputHash=r["inputHash"], family="ice40")
    source = n["source"]
    assert source["top"] == "gcd" and list(source["verilog"]) == ["gcd.v"] and list(source["python"]) == ["gcd.py"]
    verilog = Path(r["verilog"]["design"]).read_text().splitlines()
    statements = source["verilog"]["gcd.v"]
    assert len(statements) >= 12
    for line, name, refs in statements:
        assert name in verilog[line - 1] and refs and all(f == "gcd.py" for f, _ in refs)
        assert verilog[line - 1].endswith("// gcd.py:" + ",".join(str(n) for _, n in refs))
    by_name = {name: refs for _, name, refs in statements}
    assert by_name["a_1"] == [["gcd.py", 21]] and by_name["b_2"] == [["gcd.py", 23]]
    py = source["python"]["gcd.py"]
    assert py["scopes"] == [{"kind": "function", "name": "gcd", "line": 14, "endLine": 24, "parent": -1, "depth": 0},
                            {"kind": "while", "line": 19, "endLine": 23, "parent": 0}]
    assert py["lines"]["21"] == "a -= b" and py["lines"]["19"] == "while a != b:" and py["lines"]["14"].startswith("def gcd(")
    # the cells of the netlist carry Verilog lines the map knows: that is what groups them by Python line
    mapped = {line for line, _, _ in statements}
    cells = n["yosys"]["modules"]["gcd"]["cells"].values()
    hits = [c for c in cells if any(int(part.split(":")[1].split(".")[0]) in mapped
                                    for part in c.get("attributes", {}).get("src", "").split("|") if part.startswith("gcd.v:"))]
    assert len(hits) > 10


@needs_yosys
def test_netlist_json_source_of_other_design_kinds(svc, src):
    """Pipelined, stream and scheduled designs: the map is of the very file that was written."""
    for path, top, options in ((src(MAC, "mac.py"), None, {"clock": "400MHz"}), (str(ROOT / "examples" / "rle.py"), None, {}),
                               (src(GCD, "gcd.py"), None, {"board": "icebreaker"})):
        r = svc.call("compile", file=path, **({"top": top} if top else {}), options=options)
        assert r["ok"], r["diagnostics"]
        n = svc.call("netlist_json", inputHash=r["inputHash"], family="ice40")
        vfile, = n["source"]["verilog"]
        text = Path(r["verilog"]["design"]).read_text().splitlines()
        assert n["source"]["verilog"][vfile] and all(".py:" in text[line - 1] for line, _, _ in n["source"]["verilog"][vfile])


@needs_yosys
@pytest.mark.parametrize("board,family", [("icebreaker", "ice40"), ("ulx3s_12f", "ecp5"), ("tangnano9k", "gowin")])
def test_placement_with_nextpnr(svc, src, board, family):
    from siliconize import placement

    if placement._json_cmd(family) is None:
        pytest.skip(f"nextpnr for {family} not installed")
    r = svc.call("compile", file=src(ADD), options={"board": board})
    p = svc.call("placement", inputHash=r["inputHash"])
    assert p["kind"] == "placed" and p["family"] == family
    dev = p["device"]
    assert dev["cols"] > 10 and dev["rows"] > 10
    assert p["cells"] and all(0 <= c["x"] < dev["cols"] and 0 <= c["y"] < dev["rows"] for c in p["cells"])
    assert {"x", "y", "z", "type", "kind", "name", "bel", "refs"} <= set(p["cells"][0])
    assert p["utilization"]["luts"][0] > 0 and p["utilization"]["luts"][1] > p["utilization"]["luts"][0]
    # what the device view draws: the kinds of the cells, the Python line of a cell made from one statement
    assert p["top"] == "add" and family in p["placer"] and dev["family"] == family
    kinds = {c["kind"] for c in p["cells"]}
    assert kinds <= {"lut", "ff", "lut+ff", "carry", "dsp", "ram", "io", "global", "other"} and kinds & {"lut", "carry"} and "io" in kinds
    assert p["scope"] == "board" and p["timing"]["estimated"] is False and p["timing"]["clockMHz"] > 0
    refs = [x for c in p["cells"] for x in c["refs"]]
    assert all(x == {"file": "prog.py", "line": 5} for x in refs)
    if family != "ice40":       # (nextpnr packs an iCE40 adder into the logic cells of the output flip-flops: several statements)
        assert refs
    # every tile has a kind, and a DSP or block RAM cell sits on a tile of its kind (the board wrapper's FIFOs are
    # block RAM on an iCE40, distributed RAM, that is LUTs, elsewhere)
    kind = {(x, y): t for x, y, t in dev["tiles"]}
    assert len(kind) == dev["cols"] * dev["rows"] and set(kind.values()) >= {"logic", "io"}
    special = [c for c in p["cells"] if c["kind"] in ("dsp", "ram")]
    assert all(kind[c["x"], c["y"]] == c["kind"] for c in special) and (special or family != "ice40")
    if family == "ice40":
        assert dev["columns"] == [{"x": 6, "type": "ram"}, {"x": 19, "type": "ram"}] and (dev["cols"], dev["rows"]) == (26, 32)


@needs_yosys
def test_timing_is_estimated_with_the_delay_model_of_the_board(svc, src):
    """Compile, schedule and the netlist's timing use one model, the board family's; the estimated period of a
    multi-cycle design is its slowest cycle, not its whole input-to-output path."""
    r = svc.call("compile", file=src(GCD, "gcd.py"), options={"board": "icebreaker"})
    s = r["summary"]
    assert (s["family"], s["timingModel"], s["clockMHz"]) == ("ice40", "ice40 model", 12.0)
    assert "(83.33 ns, ice40)" in Path(r["verilog"]["design"]).read_text()
    n = svc.call("netlist_json", inputHash=r["inputHash"])
    t = n["timing"]
    assert t["estimated"] is True and t["source"] == s["timingModel"] and t["clockMHz"] == 12.0
    assert t["met"] is s["timingMet"] is True and t["periodNs"] < 1000 / 12
    assert svc.call("ir_graph", inputHash=r["inputHash"])["family"] == "ice40"
    mojo = svc.call("compile", file=src(GCD, "gcd.py"), options={"board": "mojo_v3"})
    assert mojo["summary"]["timingModel"] == "spartan6 model" and "ns, spartan6)" in Path(mojo["verilog"]["design"]).read_text()
    gowin = svc.call("compile", file=src(GCD, "gcd.py"), options={"board": "tangnano9k"})
    assert gowin["summary"]["timingModel"] == "estimate (no calibrated model for gw1n; spartan6 delays)"
    piped = svc.call("compile", file=src(MAC, "mac.py"), options={"clock": 200, "board": "icebreaker"})
    pt = svc.call("netlist_json", inputHash=piped["inputHash"])["timing"]          # a pipelined design: its slowest stage
    assert abs(pt["fmaxMHz"] - piped["summary"]["fmaxMHz"]) < 0.1 and pt["met"] is piped["summary"]["timingMet"]


@needs_yosys
def test_placement_is_of_the_board_design(svc, src):
    """What is placed for a board is the design inside the board's wrapper, on the board's pins: what is built and
    loaded. A design with more port bits than the package has pins is placed that way, and only that way."""
    from siliconize import placement

    if placement._json_cmd("ice40") is None:
        pytest.skip("nextpnr for ice40 not installed")
    r = svc.call("compile", file=src(WIDE), options={"board": "icebreaker"})
    p = svc.call("placement", inputHash=r["inputHash"])
    assert p["kind"] == "placed" and p["scope"] == "board" and p["top"] == "wide" and p["device"]["name"] == "up5k"
    files = {c["verilog"]["file"] for c in p["cells"] if c["verilog"]}
    assert files == {"wide.v", "wide_icebreaker.v"}                       # the design and its wrapper
    # only the design's own cells lead to Python (an iCE40 packs the adders into the logic cells of the registers,
    # which then span several statements: no single line)
    lines = {x["line"] for c in p["cells"] for x in c["refs"]}
    assert lines <= {5} and all(c["verilog"]["file"] == "wide.v" for c in p["cells"] if c["refs"])
    assert sum(c["kind"] == "io" for c in p["cells"]) < 10               # the board's pins, not the design's ports
    t = p["timing"]             # nextpnr's own figure for the placed design, against the board's clock
    assert t["estimated"] is False and "nextpnr-ice40" in t["source"] and "not routed" in t["source"]
    assert t["clockMHz"] == 12.0 and t["fmaxMHz"] > 0 and t["met"] is (t["fmaxMHz"] >= 12.0)
    # the design alone does not fit the package: the placer's own message, as a tool that failed (not a missing one)
    bare = svc.call("compile", file=src(WIDE))
    e = svc.fail("placement", inputHash=bare["inputHash"], device="up5k")
    assert e["data"]["kind"] == "toolFailed" and e["data"]["tool"] == "nextpnr-ice40" and e["code"] == -32007
    assert e["message"].startswith("nextpnr-ice40 could not place the design on the device:\nERROR: ")
    assert "placement location" in e["message"]


@needs_yosys
def test_placement_estimate_where_no_open_placer_exists(svc, src):
    r = svc.call("compile", file=src(ADD), options={"board": "mojo_v3"})
    p = svc.call("placement", inputHash=r["inputHash"])
    assert p["kind"] == "estimate" and "not a placement" in p["label"]
    assert "cells" not in p and p["device"]["name"] == "xc6slx9" and p["calibrated"] is True
    assert sum(c["luts"] for c in p["columns"]) == p["utilization"]["luts"][0] > 0
    assert p["utilization"]["luts"][1] == 5720 and p["counts"]["luts"] == p["utilization"]["luts"][0]
    # the drawing: a square of logic tiles that holds the device's LUTs, inside a ring of I/O
    dev = p["device"]
    assert dev["cols"] == dev["rows"] and (dev["cols"] - 2) ** 2 * dev["lutsPerTile"] >= 5720 > (dev["cols"] - 3) ** 2 * dev["lutsPerTile"]
    assert dev["ioRing"] is True and "tiles" not in dev and p["top"] == "add" and "Yosys" in p["placer"]


@needs_yosys
def test_placement_estimate_knows_the_device_of_a_part_number(svc, src):
    """An Artix-7 part number goes on after the device name (xc7a35t + icsg324): the estimate names the device and
    counts against its totals."""
    r = svc.call("compile", file=src(MAC, "mac.py"), options={"board": "arty_a7_35"})
    p = svc.call("placement", inputHash=r["inputHash"])
    assert p["kind"] == "estimate" and p["device"]["name"] == "xc7a35t" and p["family"] == "xilinx7"
    u = p["utilization"]
    assert u["luts"] == [p["counts"]["luts"], 20800] and u["dsp"] == [p["counts"]["dsp"], 90]
    assert sum(c["luts"] for c in p["columns"]) == u["luts"][0]
    assert [b["device"] for b in svc.call("boards") if b["name"] in ("arty_a7_35", "basys3")] == ["xc7a35t"] * 2
    plain = svc.call("compile", file=src(MAC, "mac.py"))["inputHash"]
    # a MAX 10 part number resolves to its device in the device table and counts against its totals
    m10 = svc.call("placement", inputHash=plain, board="max1000")
    assert m10["device"]["name"] == "10m08" and m10["utilization"]["luts"] == [m10["counts"]["luts"], 8064]


def test_gowin_design_with_more_ports_than_pins_is_refused_in_words():
    """The design alone is given any pins of the package; when they run out that is said, not an IndexError."""
    from siliconize import boards, placement

    pytest.importorskip("apycula")
    target = placement.resolve_target(boards.get("tangnano9k"))
    ports = lambda n: {"modules": {"t": {"ports": {"a": {"bits": list(range(n))}}}}}     # noqa: E731
    assert placement._gowin_cst(ports(8), "t", target).count("IO_LOC") == 8
    with pytest.raises(placement.ToolError, match=r"500 port bits .* I/O pins: it can be placed only as a board design") as e:
        placement._gowin_cst(ports(500), "t", target)
    assert e.value.tool == "nextpnr-gowin" and not e.value.missing


@needs_yosys
def test_fit(svc, src):
    r = svc.call("compile", file=src(MAC, "mac.py"), options={"board": "mojo_v3"})
    f = svc.call("fit", inputHash=r["inputHash"])
    assert f["device"] == "xc6slx9" and f["limit"] == 5720 and f["enforced"] is True and f["fits"] is True
    assert 0 < f["yosysLuts"] < f["luts"] < 5720
    assert svc.fail("fit", inputHash=svc.call("compile", file=src(ADD, "other.py"))["inputHash"])["data"]["kind"] == "invalidParams"


# --- simulate and verify ------------------------------------------------------------------------------------


@needs_sim
def test_simulate(svc, src):
    r = svc.call("compile", file=src(ADD))
    s = svc.call("simulate", inputHash=r["inputHash"])
    assert s["ok"] and s["vectors"] == 256 and s["exhaustive"] is True and s["mismatches"] == []
    assert svc.call("simulate", inputHash=r["inputHash"])["cached"] is True


@needs_sim
def test_verify_steps_and_notifications(svc, src):
    r = svc.call("compile", file=src(ADD))
    before = len(svc.notifications)
    v = svc.call("verify", inputHash=r["inputHash"], steps=["ir", "rtl", "lint", "netlist", "board"], family="ice40")
    states = {s["step"]: s["state"] for s in v["steps"]}
    assert states["ir"] == "pass" and states["rtl"] == "pass" and states["board"] == "notRun"
    assert states["lint"] in ("pass", "notRun")
    assert states["netlist"] in ("pass", "notRun") and v["ok"] is True and v["allRan"] is False
    assert all("durationMs" in s and s["detail"] for s in v["steps"])
    seen = [m for m in svc.notifications[before:] if m["method"] == "verify/step"]
    assert [m["params"]["step"] for m in seen] == ["ir", "rtl", "lint", "netlist", "board"]
    assert {m["params"]["id"] for m in seen} == {svc.next_id}


@needs_sim
def test_verify_mismatch_in_process(tmp_path, src):
    server = serve.Server(io.BytesIO(), io.BytesIO(), tmp_path / "cache", workers=1)
    req = serve.Request(server, 1, "verify", {})
    path = src(ADD)
    result = server.compile(req, {"file": path})
    d = server.designs[result["inputHash"]]
    work, gen = server.generated(d, 100, 1)
    broken = (work / gen.design).read_text().replace("}) + $signed(", "}) - $signed(")
    assert broken != (work / gen.design).read_text()
    (work / gen.design).write_text(broken)
    step = server.verify_rtl(req, d, {}, work, gen, 100, 1)
    assert step["state"] == "fail" and step["mismatches"] and step["mismatches"][0]["vector"] is not None


# --- boards -------------------------------------------------------------------------------------------------


def test_boards(svc):
    listing = svc.call("boards")
    by_name = {b["name"]: b for b in listing}
    ice = by_name["icebreaker"]
    assert ice["family"] == "ice40" and ice["clockHz"] == 12_000_000 and "icestorm" in ice["flow"] and ice["vendor"] == "lattice"
    assert by_name["mojo_v3"]["device"] == "xc6slx9" and by_name["mojo_v3"]["hardwareTested"] is True


@needs_sim
def test_run_board_on_the_simulated_board(svc, src):
    r = svc.call("compile", file=src(ADD), options={"board": "mojo_v3"})
    h = r["inputHash"]
    assert svc.fail("run_board", inputHash=h)["data"]["kind"] == "invalidParams"      # the port is a parameter
    run = svc.call("run_board", inputHash=h, port="sim", limit=64)
    assert run["matched"] == run["total"] == 64 and run["mismatches"] == []
    assert run["link"] == {"retries": 0, "crcErrors": 0, "timeouts": 0, "outOfStep": 0, "portErrors": 0, "resyncs": 0,
                           "boardCrcErrors": 0}
    assert run["identity"]["matches"] is True and run["callsPerSecond"] > 0 and run["inFlight"] > 0
    assert svc.fail("run_board", inputHash=h, port="sim", board="icebreaker")["data"]["kind"] == "invalidParams"


def test_run_board_builds_and_loads_the_bitstream_when_asked(tmp_path, src, monkeypatch):
    """`build`: the board's own flow makes the bitstream, the board's loader gets it, then the vectors run. (No
    port is opened here: the loader is replaced and the board is the simulated one.)"""
    from siliconize import boards, host, placement
    from siliconize.tools import _find

    if placement._json_cmd("ice40") is None or not (_find("icepack") or _find("yowasp-icepack")) or find_verilator() is None:
        pytest.skip("the iCE40 flow or Verilator is not installed")
    server = serve.Server(io.BytesIO(), io.BytesIO(), tmp_path / "cache", workers=1)
    req = serve.Request(server, 1, "run_board", {})
    d = server.designs[server.compile(req, {"file": src(ADD), "options": {"board": "icebreaker"}})["inputHash"]]
    loaded = []
    monkeypatch.setattr(boards, "load_bitstream", lambda board, bit, port, flash=False: loaded.append((board.name, bit, port, flash)))
    real_open = host.open_board
    monkeypatch.setattr(host, "open_board", lambda port, lay, **kw: real_open("sim", lay, **kw))
    r = server.run_board(req, d, {"port": "not-a-port", "build": True, "limit": 16})
    assert r["matched"] == r["total"] == 16 and r["port"] == "not-a-port"
    (name, bit, port, flash), = loaded
    assert (name, port, flash) == ("icebreaker", "not-a-port", False) and Path(bit).is_file() and Path(bit).stat().st_size > 1000
    # the build's own timing report (routed) comes back with the run and replaces the placement's figure from then on
    t = r["timing"]
    assert t["estimated"] is False and t["source"] == "icestorm build, placed and routed" and t["clockMHz"] == 12.0
    assert t["met"] is True and t["fmaxMHz"] > 12.0
    assert server.m_placement(req, {"inputHash": d.hash})["timing"] == t
    assert not server.busy_ports


BLINKY = (ROOT / "examples" / "blinky.py").read_text()


def test_run_board_of_a_design_on_pins_returns_the_pins_result(svc, src):
    """A cycle-level design has no vector exchange: on the simulated board nothing is built or loaded."""
    h = svc.call("compile", file=src(BLINKY, "blinky.py"), options={"board": "icebreaker"})["inputHash"]
    r = svc.call("run_board", inputHash=h, port="sim", build=True)
    assert (r["check"], r["loaded"], r["board"], r["port"]) == ("pins", False, "icebreaker", "sim")
    assert "pins are the observable result" in r["message"] and "matched" not in r
    assert svc.fail("run_board", inputHash=h, port="/dev/null")["data"]["kind"] == "invalidParams"    # nothing to load
    v = svc.call("verify", inputHash=h, steps=["board"], port="sim")
    assert v["steps"][0]["state"] == "notRun"


def test_run_board_builds_and_loads_a_design_on_pins(tmp_path, src, monkeypatch):
    from siliconize import boards, placement
    from siliconize.tools import _find

    if placement._json_cmd("ice40") is None or not (_find("icepack") or _find("yowasp-icepack")):
        pytest.skip("the iCE40 flow is not installed")
    server = serve.Server(io.BytesIO(), io.BytesIO(), tmp_path / "cache", workers=1)
    req = serve.Request(server, 1, "run_board", {})
    d = server.designs[server.compile(req, {"file": src(BLINKY, "blinky.py"), "options": {"board": "icebreaker"}})["inputHash"]]
    loaded = []
    monkeypatch.setattr(boards, "load_bitstream", lambda board, bit, port, flash=False: loaded.append((board.name, bit, port, flash)))
    r = server.run_board(req, d, {"port": "not-a-port", "build": True})
    assert (r["check"], r["loaded"], r["port"]) == ("pins", True, "not-a-port") and r["message"].startswith("Loaded.")
    (name, bit, port, flash), = loaded
    assert (name, port, flash) == ("icebreaker", "not-a-port", False) and Path(bit).stat().st_size > 1000
    assert r["timing"]["estimated"] is False
    assert not server.busy_ports


def test_board_runs_need_a_board_compile(svc, src):
    h = svc.call("compile", file=src(ADD))["inputHash"]
    assert svc.fail("run_board", inputHash=h, port="sim")["data"]["kind"] == "invalidParams"


# --- infer_signature (hardware annotations as text edits; the logic is tested in tests/test_annotate.py) ---------------

INTERACTIVE = ("def add(a, b):\n    return a + b\n\n\ndef ask(prompt):\n    return int(input(prompt))\n\n\ndef main():\n"
               "    print(add(ask('a: '), ask('b: ')))\n\n\nif __name__ == '__main__':\n    main()\n")


def test_infer_signature_of_an_interactive_program_does_not_hang_and_the_service_stays_usable(svc, src):
    path = src(INTERACTIVE)
    t0 = time.monotonic()
    first = svc.call("infer_signature", file=path, function="add", version=5)
    assert time.monotonic() - t0 < 8 and first["version"] == 5      # (input() got EOF: nothing was waited for)
    assert first["ok"] and not first["complete"] and [p["needsInput"] for p in first["params"]] == [True, True]
    done = svc.call("infer_signature", file=path, function="add", given={"a": {"range": [0, 255]}, "b": {"range": [0, 255]}})
    assert done["signature"] == "def add(a: UInt[8], b: UInt[8]) -> UInt[9]:" and done["imports"] == ["UInt"]
    assert [e["newText"] for e in done["edits"]] == [": UInt[8]", ": UInt[8]", " -> UInt[9]",
                                                        "import siliconize\nfrom siliconize import UInt\n\n\n@siliconize.hardware\n"]
    assert done["decorator"] is True and "rules" not in done
    refused = svc.call("infer_signature", file=path, function="ask")
    assert not refused["ok"] and "input() reads the keyboard" in refused["reason"] and refused["line"] == 6
    assert refused["rules"] and any("input()" in rule for rule in refused["rules"])       # (every refusal carries the rules)
    assert svc.call("boards")                                           # (the protocol stream is intact)


def test_infer_signature_uses_the_buffer_and_reports_bad_requests(svc, src):
    path = src("def f(a):\n    return a\n")
    buffer = "def f(a):\n    return a + 1\n\n\nif __name__ == '__main__':\n    f(200)\n"
    r = svc.call("infer_signature", file=path, function="f", text=buffer)
    assert r["signature"] == "def f(a: UInt[8]) -> UInt[9]:" and r["observed"]["calls"] == 1
    assert svc.fail("infer_signature", file=path, function="nope")["data"]["kind"] == "invalidParams"
    assert svc.fail("infer_signature", file=path, function="f", given={"a": "os.system('x')"})["data"]["kind"] == "invalidParams"
    assert svc.fail("infer_signature", function="f")["data"]["kind"] == "invalidParams"


# --- try it -------------------------------------------------------------------------------------------------


def test_try_call_python_target_and_argument_errors(svc, src):
    h = svc.call("compile", file=src(GCD, "gcd.py"))["inputHash"]
    r = svc.call("try_call", inputHash=h, target="python", args=[84, 36])
    assert (r["python"], r["target"], r["match"]) == (12, 12, True) and r["ms"] >= 0
    assert svc.fail("try_call", inputHash=h, target="python", args=[84, 300])["data"]["kind"] == "invalidParams"   # does not fit UInt[8]
    assert svc.fail("try_call", inputHash=h, target="python", args=[84])["data"]["kind"] == "invalidParams"
    assert svc.fail("try_call", inputHash=h, target="nowhere", args=[1, 2])["data"]["kind"] == "invalidParams"
    assert svc.fail("try_call", inputHash=h, target="fpga", args=[1, 2])["data"]["kind"] == "invalidParams"        # no board, no port


@needs_sim
def test_try_call_on_the_simulation(svc, src):
    if find_verilator() is None:
        pytest.skip("verilator not installed")
    h = svc.call("compile", file=src(GCD, "gcd.py"))["inputHash"]
    one = svc.call("try_call", inputHash=h, target="sim", args=[84, 36])
    assert (one["python"], one["target"], one["match"]) == (12, 12, True)
    batch = svc.call("try_call", inputHash=h, target="sim", random=300, seed=2)
    assert batch["matched"] == batch["total"] == 300 and batch["mismatches"] == [] and batch["callsPerSecond"] > 0
    # a pipelined design, and array arguments given as lists
    h = svc.call("compile", file=src(MAC, "mac.py"), options={"clock": "400MHz"})["inputHash"]
    assert svc.call("try_call", inputHash=h, target="sim", args=[3, -4, 5])["target"] == -7
    h = svc.call("compile", file=str(ROOT / "tests" / "modulo_programs.py"), top="dot", options={"clock": 100})["inputHash"]
    xs, ws = list(range(16)), [1] * 16
    assert svc.call("try_call", inputHash=h, target="sim", args=[xs, ws, 4])["target"] == 0 + 1 + 2 + 3


@needs_sim
def test_try_call_on_the_simulated_board(svc, src):
    if find_verilator() is None:
        pytest.skip("verilator not installed")
    h = svc.call("compile", file=src(ADD), options={"board": "mojo_v3"})["inputHash"]
    r = svc.call("try_call", inputHash=h, target="fpga", port="sim", random=40)
    assert r["matched"] == r["total"] == 40 and r["link"]["retries"] == 0
    assert svc.call("try_call", inputHash=h, target="fpga", port="sim", args=[7, 9])["target"] == 16


# --- cancellation -------------------------------------------------------------------------------------------


@needs_sim
@needs_yosys
def test_cancel_kills_the_tools_it_started(svc, src):
    h = svc.call("compile", file=src(ADD.replace("UInt[4]", "UInt[8]").replace("UInt[5]", "UInt[9]")))["inputHash"]
    kept = set(children(svc.proc.pid))       # (simulations that try_call keeps running are not this request's)

    def started():
        return [c for c in children(svc.proc.pid) if c not in kept]

    rid = svc.start("verify", inputHash=h, steps=["netlist"], family="ice40", vectors=2000)
    deadline = time.monotonic() + 60
    while not started() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert started(), "the netlist step never started a tool"
    start = time.monotonic()
    svc.send({"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {"id": rid}})
    answer = svc.wait(rid, 10)
    assert answer["error"]["data"]["kind"] == "cancelled" and answer["error"]["code"] == -32800
    while started() and time.monotonic() < start + 10:
        time.sleep(0.05)
    assert started() == [], "a tool of the cancelled request is still running"
    assert svc.call("boards")             # the service itself carries on


def test_a_newer_compile_of_the_same_file_replaces_the_older_one(svc, src):
    path = src(ADD)
    first = svc.start("compile", file=path, text=ADD.replace("UInt[5]", "UInt[7]"))
    second = svc.start("compile", file=path, text=ADD.replace("UInt[5]", "UInt[8]"))
    a, b = svc.wait(first), svc.wait(second)
    assert b["result"]["ok"]
    assert "result" in a or a["error"]["data"]["kind"] == "cancelled"


# --- model import -------------------------------------------------------------------------------------------


def test_import_model_errors(svc, tmp_path):
    np = pytest.importorskip("numpy")
    calib = tmp_path / "c.npy"
    np.save(calib, np.zeros((4, 2)))
    for name, kind in (("m.safetensors", "invalidParams"), ("m.xyz", "invalidParams")):
        err = svc.fail("import_model", path=str(tmp_path / name), calib=str(calib), out=str(tmp_path / "o.py"))
        assert err["data"]["kind"] == kind
    assert svc.fail("import_model", path="m.onnx", out="o.py")["data"]["kind"] == "invalidParams"


def test_import_model_onnx(svc, tmp_path):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = np.array([[1.0, -1.0], [0.5, 2.0], [-1.5, 0.25]], dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["x", "w", "b"], ["y"], transB=1)], "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(np.zeros(3, np.float32), "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path = tmp_path / "tiny.onnx"
    onnx.save(model, path)
    calib = tmp_path / "calib.npy"
    rng = np.random.default_rng(0)
    np.save(calib, rng.normal(size=(64, 2)).astype(np.float32))
    r = svc.call("import_model", path=str(path), calib=str(calib), out=str(tmp_path / "tiny_fpga.py"), top="tiny")
    assert Path(r["module"]).exists() and "def tiny" in Path(r["module"]).read_text()
    assert r["report"]["inputs"] == 64 and 0.0 <= r["report"]["agreement"] <= 1.0 and r["report"]["layers"]
    assert r["top"] == "tiny"
    compiled = svc.call("compile", file=r["module"])
    assert compiled["ok"], compiled["diagnostics"]


# --- doctor -------------------------------------------------------------------------------------------------


def test_doctor_method_and_cli_agree(svc):
    from siliconize import doctor

    rep = svc.call("doctor")
    cli = json.loads(subprocess.run([sys.executable, "-m", "siliconize", "doctor", "--json"], capture_output=True,
                                    text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, check=True).stdout)
    assert rep == cli
    tools = {t["name"]: t for t in rep["tools"]}
    features = {f["id"]: f for f in rep["features"]}
    assert features["compile"]["ok"] is True
    assert {"yosys", "verilator", "nextpnr-ice40", "vivado", "openfpgaloader"} <= set(tools)
    for t in rep["tools"]:
        assert isinstance(t["found"], bool) and (t["found"] or t["install"]), t
        if t["found"]:
            assert t["path"] and t["how"] in ("pip", "system", "vendor")
    for f in rep["features"]:
        assert f["ok"] == (not f["missing"])
        assert f["ok"] or f["install"], f                  # a missing feature always says how to get it
        for need in f["needs"]:
            assert any(tools[a]["found"] for a in need.split("|")) == (need not in f["missing"])
    assert features["schematic"]["ok"] == tools["yosys"]["found"]
    assert features["lint"]["ok"] == tools["verilator"]["found"]
    text = doctor.format_report(rep)
    assert "Features:" in text and "Schematic view" in text


def test_doctor_with_no_tools(monkeypatch, tmp_path):
    """On a machine with nothing installed every feature but compile is missing, with an install hint."""
    from siliconize import doctor

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("SILICONIZE_IVERILOG_ROOT", str(tmp_path))
    monkeypatch.setattr(doctor, "TOOLS", tuple(
        doctor.Tool(t.name, t.title, lambda: None, t.version_args, t.package, t.extra, t.how, t.kind) for t in doctor.TOOLS))
    rep = doctor.report()
    assert [f["id"] for f in rep["features"] if f["ok"]] == ["compile"]
    schematic = next(f for f in rep["features"] if f["id"] == "schematic")
    assert schematic["missing"] == ["yosys"] and schematic["install"] == ['pip install "siliconize[synth]"']
    sim = next(f for f in rep["features"] if f["id"] == "simulate")
    assert sim["missing"] == ["verilator|iverilog"]


def test_extras_metadata():
    tomllib = pytest.importorskip("tomllib")      # Python 3.11+

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = meta["project"]["optional-dependencies"]
    assert {"sim", "synth", "place", "boards", "all", "tools"} <= set(extras)

    def names(extra):
        return {r.split(";")[0].split("[")[0].strip() for r in extras[extra]}

    assert names("sim") == {"verilator"} and names("synth") == {"yowasp-yosys"}
    assert {"yowasp-nextpnr-ice40", "yowasp-nextpnr-ecp5", "yowasp-nextpnr-himbaechel-gowin", "apycula"} <= names("place")
    assert names("boards") == {"pyserial", "openfpgaloader"}
    assert extras["all"] == ["siliconize[sim,synth,place,boards]"]
    # every extra the doctor recommends exists
    from siliconize import doctor

    assert {t.extra for t in doctor.TOOLS if t.extra} <= set(extras)
    # each distribution the doctor reads a version from is named by an extra
    packages = {t.package for t in doctor.TOOLS if t.package}
    declared = set().union(*(names(e) for e in ("sim", "synth", "place", "boards")))
    assert packages <= declared
    # there is no separate icepack / ecppack package on PyPI: they ship inside the nextpnr wheels
    assert "yowasp-icepack" not in declared and "yowasp-ecppack" not in declared


@pytest.mark.parametrize("board", ["icebreaker", "ulx3s_12f", "tangnano9k", "mojo_v3"])
def test_summary_counts_match_board_flow(svc, src, board):
    """The summary's resource counts come from the synthesis command of the board's build flow (iCE40: `-dsp`), so
    they agree with the placed board design, DSP blocks included."""
    iris = (Path(__file__).parent.parent / "examples" / "ml" / "iris_onnx_fpga.py").read_text()
    r = svc.call("compile", file=src(iris, "iris.py"), options={"board": board})
    s = r["summary"]
    if board == "icebreaker":
        assert s["dsp"] > 0 and "-dsp" in s["resourceSource"]
    try:
        p = svc.call("placement", inputHash=r["inputHash"])
    except ServiceFailure as exc:
        if exc.args[0]["data"]["kind"] != "toolMissing":
            raise
        pytest.skip(exc.args[0]["message"])       # the place tools (siliconize[place]) are not installed
    if p["kind"] == "placed":
        assert s["dsp"] == p["utilization"]["dsp"][0]


def test_auto_lanes_option_is_on_by_default_and_off_gives_one_lane(svc, src):
    """M16.1: the service compiles a loop design slower than the link with 2 lanes for a board, 1 with autoLanes false."""
    from .test_auto_lanes import LOOP

    path = src(LOOP.format(decorator=""))
    on = svc.call("compile", file=path, options={"board": "mojo_v3"})
    off = svc.call("compile", file=path, options={"board": "mojo_v3", "autoLanes": False})
    assert svc.call("schedule", inputHash=on["inputHash"])["lanes"] == 2
    assert svc.call("schedule", inputHash=off["inputHash"])["lanes"] == 1
    assert svc.call("compile", file=path, options={"board": "mojo_v3", "autoLanes": True})["inputHash"] == on["inputHash"]


def test_example_options_reach_the_compiler_and_a_bad_literal_is_refused(svc, src):
    f = src("def k(a, b):\n    return a + b\n")
    bad = svc.fail("compile", file=f, options={"exampleArgs": "[(1,"})
    assert bad["data"]["kind"] == "invalidParams"
    r = svc.call("compile", file=f, options={"exampleArgs": "[(1, 2), (300, -5)]", "exampleMargin": 1})
    assert r["ok"] and r["summary"]
