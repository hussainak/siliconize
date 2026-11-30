# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""AES-128 and SHA-256: Python design vs an independent reference, then the siliconize chain.

Reference: FIPS-197 / FIPS 180-4 example vectors plus pycryptodome (AES) and hashlib (SHA-256),
which share no code with the designs. Chain: IR, Verilator RTL (expected values come from the
reference, not from the design), Spartan-6 fit (Yosys), ISE netlist, ISE timing at 50 MHz.
"""

import hashlib
import random
import shutil
from pathlib import Path

import pytest

from siliconize.device import open as open_device
from siliconize.frontend import compile_file
from siliconize.testbench import emit_testbench, vector_file
from siliconize.tools import find_verilator, find_yosys, lint, simulate, synthesize
from siliconize.vendors import ise
from siliconize.verilog import emit_verilog

ROOT = Path(__file__).parent.parent
AES = ROOT / "benchmarks" / "aes" / "aes128.py"
SHA = ROOT / "benchmarks" / "sha256" / "sha256.py"
# name -> (source, top, cycles per block)
BENCH = {"aes": (AES, "encrypt", 12), "sha256": (SHA, "compress", 66)}
XC6SLX9 = {"LUT": 5720, "FF": 11440, "DSP": 16}

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")
needs_ise = pytest.mark.skipif(ise.available() is not None, reason=str(ise.available()))
needs_ise_timing = pytest.mark.skipif(ise.timing_available() is not None, reason=str(ise.timing_available()))

FIPS197 = [  # (key, plaintext, ciphertext): Appendix B and C.1
    ("2b7e151628aed2a6abf7158809cf4f3c", "3243f6a8885a308d313198a2e0370734", "3925841d02dc09fbdc118597196a0b32"),
    ("000102030405060708090a0b0c0d0e0f", "00112233445566778899aabbccddeeff", "69c4e0d86a7b0430d8cdb78070b4c55a"),
]
FIPS180 = [  # (message, SHA-256): the one- and two-block examples of FIPS 180-4
    (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    (b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
]


def _module(name):
    return compile_file(*BENCH[name][:2])[1].module


def aes_reference(n_random=40, seed=1):
    """(flat inputs: block + key bytes, flat outputs: ciphertext bytes); pycryptodome supplies the random ones."""
    cases = [(bytes.fromhex(k), bytes.fromhex(p), bytes.fromhex(c)) for k, p, c in FIPS197]
    if n_random:
        aes = pytest.importorskip("Crypto.Cipher.AES", reason="pip install pycryptodome")
        rng = random.Random(seed)
        for _ in range(n_random):
            k, p = rng.randbytes(16), rng.randbytes(16)
            cases.append((k, p, aes.new(k, aes.MODE_ECB).encrypt(p)))
    return [(tuple(p) + tuple(k), tuple(c)) for k, p, c in cases]


def sha_words(data: bytes) -> tuple[int, ...]:
    return tuple(int.from_bytes(data[i:i + 4], "big") for i in range(0, len(data), 4))


def sha_reference(n_random=40, seed=1):
    """One-block messages (<= 55 bytes) from the IV: the digest is the block's output state."""
    sha = _module("sha256")
    rng = random.Random(seed)
    msgs = [m for m, _ in FIPS180[:1]] + [b"", b"a" * 55] + [rng.randbytes(rng.randrange(56)) for _ in range(n_random)]
    cases = []
    for m in msgs:
        block = m + b"\x80" + b"\0" * (55 - len(m)) + (8 * len(m)).to_bytes(8, "big")
        cases.append((sha_words(block) + tuple(sha.IV), sha_words(hashlib.sha256(m).digest())))
    return cases


REFERENCE = {"aes": aes_reference, "sha256": sha_reference}


@pytest.fixture(scope="module", params=list(BENCH))
def bench(request):
    name = request.param
    graph, compiler = compile_file(*BENCH[name][:2])
    return name, graph, getattr(compiler.module, graph.name), REFERENCE[name]


# -- 1. the Python design against the independent reference -------------------------------------
def test_python_matches_reference(bench):
    name, graph, fn, reference = bench
    cases = reference(n_random=100)
    for ins, outs in cases:
        arrays, i = [], 0
        for n in graph.arg_shapes:
            arrays.append(list(ins[i:i + n]))
            i += n
        assert tuple(fn(*arrays)) == outs


def test_sha256_multiblock_host_chaining_matches_hashlib():
    sha = _module("sha256")
    for m, digest in FIPS180:
        assert sha.sha256_digest(m).hex() == digest
    rng = random.Random(5)
    for n in [0, 1, 55, 56, 63, 64, 65, 119, 120, 128, 1000] + [rng.randrange(600) for _ in range(20)]:
        m = rng.randbytes(n)
        assert sha.sha256_digest(m) == hashlib.sha256(m).digest(), n


def test_aes_matches_reference_for_every_sbox_input():
    """Every S-box entry is exercised: the cipher of a block equals pycryptodome's for 256 distinct bytes."""
    aes = pytest.importorskip("Crypto.Cipher.AES", reason="pip install pycryptodome")
    enc = _module("aes").encrypt
    key = bytes(range(16))
    for v in range(0, 256, 16):
        block = bytes((v + i) & 0xFF for i in range(16))
        assert bytes(enc(list(block), list(key))) == aes.new(key, aes.MODE_ECB).encrypt(block)


# -- 2. IR, RTL -----------------------------------------------------------------------------------
def test_ir_matches_reference(bench):
    name, graph, _, reference = bench
    for ins, outs in reference(n_random=3):
        got, cycles = graph.run(*ins)
        assert tuple(got) == outs and cycles == BENCH[name][2]


def _build(tmp_path, bench, n_random):
    name, graph, _, reference = bench
    cases = reference(n_random=n_random)
    inputs, outputs = [c[0] for c in cases], [c[1] for c in cases]
    (tmp_path / f"{graph.name}.v").write_text(emit_verilog(graph))
    (tmp_path / f"{graph.name}_vectors.hex").write_text(vector_file(graph, inputs, outputs))
    # the watchdog allows exactly the modelled latency (+ the cycle the result is registered in)
    tb = emit_testbench(graph, len(inputs), f"{graph.name}_vectors.hex", BENCH[name][2] + 2)
    (tmp_path / f"tb_{graph.name}.v").write_text(tb)
    return graph


@needs_sim
def test_rtl_lint_and_simulation_match_reference(tmp_path, bench):
    graph = _build(tmp_path, bench, n_random=60)
    r = lint(tmp_path, f"{graph.name}.v", graph.name)
    assert r.ok, r.summary
    result = simulate(tmp_path, f"{graph.name}.v", f"tb_{graph.name}.v", graph.name, "verilator")
    assert result.ok, result.output[-2000:]


@needs_sim
def test_sha256_device_hashes_multiblock_messages_like_hashlib():
    """Host code pads and chains; the simulated hardware compresses each block."""
    sha = _module("sha256")
    with open_device(SHA, target="sim") as dev:
        for m in [b"abc", FIPS180[1][0], b"x" * 119, bytes(range(200))]:
            digest = sha.sha256_digest(m, block=lambda words, state: dev.call(*words, *state))
            assert digest == hashlib.sha256(m).digest()


# -- 3. Spartan-6 fit, ISE netlist, ISE timing -----------------------------------------------------
@needs_yosys
def test_fits_spartan6(tmp_path, bench):
    graph = _build(tmp_path, bench, n_random=0)
    r = synthesize(tmp_path, f"{graph.name}.v", graph.name, "spartan6")
    assert r.ok, r.summary
    used = {"LUT": 0, "FF": 0, "DSP": 0}
    for item in r.summary.split(", "):
        count, kind = item.split()
        key = "LUT" if kind.startswith("LUT") else "FF" if kind.startswith("FD") else "DSP" if kind.startswith("DSP") else None
        if key:
            used[key] += int(count)
    print(f"{graph.name}: {used}")
    assert all(used[k] <= XC6SLX9[k] for k in used), used


@needs_ise
def test_ise_netlist_matches_reference(bench, ise_dir):
    name, graph, _, _ = bench
    d = ise_dir
    _build(d, bench, n_random=4)
    result = ise.netlist_check(d, f"{graph.name}.v", graph.name, f"tb_{graph.name}.v")
    assert result.ok, result.summary


@needs_ise_timing
def test_ise_timing_met_at_50mhz(bench, ise_dir):
    name, graph, _, _ = bench
    d = ise_dir
    (d / f"{graph.name}.v").write_text(emit_verilog(graph))
    r = ise.timing_check(d, f"{graph.name}.v", graph, 50.0)
    print(r.summary)
    assert r.ok and r.report.worst_slack > 0, r.summary
