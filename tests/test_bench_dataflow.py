# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Benchmarks: matmul, systolic array, bitonic sort, multiplier architectures, FFT.

Per benchmark: (1) the Python design against an independent reference that shares no code with it
(numpy, `sorted()`, Python `*`); (2) the siliconize chain: compile, lint, Verilator RTL simulation against
the golden vectors from the Python; (3) fit on the XC6SLX9; (4) the XST netlist (`--netlist ise`) and
(5) ISE place-and-route timing at 50 MHz for every design (`heavy`: minutes each).
`python -m benchmarks.harness <design> --ise` prints the numbers behind benchmarks/*/README.md.
"""

import functools
import itertools
import random
import re

import numpy as np
import pytest

from benchmarks import harness
from benchmarks.bitonic import bitonic
from benchmarks.fft import fft
from benchmarks.harness import DESIGNS, MULTIPLIER_TOPS
from benchmarks.matmul import matmul
from benchmarks.multipliers import multipliers as mult
from benchmarks.systolic import systolic

LUTS, DSPS = 5720, 16              # XC6SLX9
# builds that take minutes in Verilator / yosys
SLOW_RTL = {"matmul8", "matmul8_loop", "sort32", "fft32", "fft64_loop"}

needs_ise = pytest.mark.skipif(harness.needs_ise is not None, reason=str(harness.needs_ise))
needs_ise_timing = pytest.mark.skipif(harness.needs_ise_timing is not None, reason=str(harness.needs_ise_timing))


@functools.cache
def built(name):
    return harness.build_design(name)


def _id_slow(names, marks=("heavy",)):
    return [pytest.param(n, marks=[getattr(pytest.mark, m) for m in marks]) if n in SLOW_RTL else n for n in names]


# -- 1. the Python designs against independent references ------------------------------------------
def _int8_matrices(n, count, seed):
    rng = np.random.default_rng(seed)
    yield from (rng.integers(-128, 128, (2, n, n)) for _ in range(count))
    for lo, hi in ((-128, -128), (127, 127), (-128, 127)):         # extreme entries: the widest sums
        yield rng.choice([lo, hi], (2, n, n))
    yield np.zeros((2, n, n), dtype=int)


@pytest.mark.parametrize("fn, n", [(matmul.matmul4, 4), (matmul.matmul8, 8), (matmul.matmul8_loop, 8),
                                   (systolic.systolic2, 2), (systolic.systolic4, 4)])
def test_matmul_matches_numpy(fn, n):
    for a, b in _int8_matrices(n, 150, seed=n):
        got = fn(a.flatten().tolist(), b.flatten().tolist())
        assert got == (a.astype(np.int64) @ b.astype(np.int64)).flatten().tolist()


@pytest.mark.parametrize("fn, n", [(systolic.systolic2, 2), (matmul.matmul4, 4)])
def test_matmul_extreme_value_sets(fn, n):
    """Every 2x2 pair over {-128, 0, 127} (3**8 pairs), and 6561 random 4x4 pairs over the same values."""
    vals = (-128, 0, 127)
    if n == 2:
        pairs = itertools.product(vals, repeat=8)
    else:
        rng = random.Random(1)
        pairs = (tuple(rng.choice(vals) for _ in range(32)) for _ in range(6561))
    for p in pairs:
        a, b = np.array(p[:n * n]).reshape(n, n), np.array(p[n * n:]).reshape(n, n)
        assert fn(list(p[:n * n]), list(p[n * n:])) == (a @ b).flatten().tolist()


def test_systolic_data_flow_is_what_the_docstring_says():
    """A[i][k] and B[k][j] meet in PE (i, j) at step i + j + k: results appear after 3n - 2 steps."""
    n = 3
    a = [[i * n + k + 1 for k in range(n)] for i in range(n)]
    b = [[(k * n + j + 1) * (-1) ** k for j in range(n)] for k in range(n)]
    flat = lambda m: [v for row in m for v in row]  # noqa: E731
    ar, br, acc = [0] * 9, [0] * 9, [0] * 9
    for t in range(3 * n - 2):
        ar, br, acc = systolic.step(flat(a), flat(b), ar, br, acc, t, n)
    assert acc == (np.array(a) @ np.array(b)).flatten().tolist()


def test_bitonic_zero_one_principle_exhaustive_16():
    """A comparator network sorts every input iff it sorts every 0/1 input: all 2**16 of them."""
    for bits in range(1 << 16):
        x = [65535 * ((bits >> i) & 1) for i in range(16)]
        assert bitonic.sort16(x) == sorted(x)


def _sorted_cases(n, count, seed):
    rng = random.Random(seed)
    yield list(range(n)), list(range(n))[::-1], [7] * n, [0, 65535] * (n // 2), [65535] * n
    for _ in range(count):
        yield [rng.randrange(65536) for _ in range(n)]
        yield [rng.randrange(4) for _ in range(n)]                       # many duplicates
        yield [65535 * rng.randrange(2) for _ in range(n)]               # 0/1


@pytest.mark.parametrize("fn, n", [(bitonic.sort16, 16), (bitonic.sort32, 32), (bitonic.sort32_loop, 32)])
def test_bitonic_matches_sorted(fn, n):
    for case in _sorted_cases(n, 400, seed=n):
        for x in (case if isinstance(case[0], list) else [case]):
            assert fn(x) == sorted(x)


@pytest.mark.parametrize("signed", [False, True])
def test_multipliers_exhaustive_8_bit(signed):
    """The helpers are width-generic: every 8x8 pair against Python's `*`."""
    lo, hi = (-128, 128) if signed else (0, 256)
    for a in range(lo, hi):
        for b in range(lo, hi):
            for arch in (mult.array, mult.wallace, mult.booth):
                got = arch(a, b, 8, signed)
                assert (mult.as_signed(got, 8) if signed else got) == a * b, (arch.__name__, a, b)


@pytest.mark.parametrize("top", [t for t in MULTIPLIER_TOPS])
def test_multipliers_16_bit_against_python_mul(top):
    fn = getattr(mult, top)
    signed = top.endswith("_s")
    edge = [0, 1, 2, 3, 255, 256, 0x7FFF, 0x5555, 0x2AAA, 0xFFFF, 0x8000, 0x8001, 0x4000] if not signed else \
        [0, 1, -1, 2, -2, 255, -256, 0x7FFF, -0x8000, -0x7FFF, 0x5555, -0x5556, 0x4000, -0x4000]
    rng = random.Random(3)
    lo, hi = (-0x8000, 0x7FFF) if signed else (0, 0xFFFF)
    pairs = list(itertools.product(edge, edge)) + [(rng.randint(lo, hi), rng.randint(lo, hi)) for _ in range(1500)]
    for a, b in pairs:
        assert fn(a, b) == a * b, (top, a, b)


def _fft_input(rng, n, mode):
    if mode == "random":
        return rng.integers(-2048, 2048, n), rng.integers(-2048, 2048, n)
    if mode == "extremes":
        return rng.choice([-2048, 2047], n), rng.choice([-2048, 2047], n)
    if mode == "tone":
        k = int(rng.integers(0, n))
        t = 2 * np.pi * k * np.arange(n) / n
        return np.round(2047 * np.cos(t)).astype(int), np.round(2047 * np.sin(t)).astype(int)
    return np.full(n, -2048), np.full(n, -2048)                      # dc at the most negative value


@pytest.mark.parametrize("fn, n", [(fft.fft32, 32), (fft.fft32_loop, 32), (fft.fft64_loop, 64)])
def test_fft_error_bound_against_numpy(fn, n):
    """|hw - numpy.fft.fft(x) / n| <= 0.832 * log2(n) LSB per output (derivation: fft.py docstring)."""
    bound = 0.832 * (n.bit_length() - 1)
    rng = np.random.default_rng(n)
    worst = 0.0
    for t in range(240):
        re, im = _fft_input(rng, n, ("random", "extremes", "tone", "dc")[t % 4])
        yr, yi = fn(re.tolist(), im.tolist())
        ref = np.fft.fft(re + 1j * im) / n
        worst = max(worst, np.abs(np.array(yr) - ref.real).max(), np.abs(np.array(yi) - ref.imag).max())
    assert worst <= bound, f"{worst:.2f} LSB exceeds the documented {bound:.2f}"
    assert worst > 0.5                                  # the bound is meaningful: real rounding happens


def test_fft_known_results_and_loop_equals_unrolled():
    n = 32
    impulse = [2047] + [0] * (n - 1)
    yr, yi = fft.fft32(impulse, [0] * n)
    assert all(abs(v - 2047 / n) <= 1 for v in yr) and all(abs(v) <= 1 for v in yi)    # flat spectrum
    rng = np.random.default_rng(0)
    for _ in range(100):                                # same arithmetic, so bit-exact
        re, im = rng.integers(-2048, 2048, (2, n)).tolist()
        assert fft.fft32(re, im) == fft.fft32_loop(re, im)


# -- 2. siliconize: compile, lint, RTL simulation against the golden vectors from the Python -----------
@pytest.mark.parametrize("name", _id_slow(list(DESIGNS)))
def test_rtl_matches_python(name):
    lint, sim = harness.rtl(built(name))
    assert lint.ok, lint.summary
    assert sim.ok, sim.summary


# -- 3. fit on the Spartan-6 XC6SLX9 (yosys counts; ISE's map in the timing test is the final word) --
# Straight-line designs larger than the device are not folded (user, 2026-12-05): for them the build still writes the
# Verilog for the board and says why it does not fit, in numbers (the fit check, WORKPLAN M16.12).
LARGER_THAN_DEVICE = ("sort32", "fft32")


@pytest.mark.parametrize("name", _id_slow([n for n in DESIGNS if n not in LARGER_THAN_DEVICE], ("heavy",)))
def test_fits_spartan6(name):
    r = harness.resources(built(name))
    assert r["LUT"] <= LUTS and r["DSP"] <= DSPS, r
    assert not [c for c in r["cells"] if c.startswith(("LD", "$_DLATCH", "$dlatch"))]


@pytest.mark.parametrize("name", LARGER_THAN_DEVICE)
def test_larger_than_the_device_is_reported_in_numbers(name):
    b = built(name)
    assert (b.dir / b.design).stat().st_size > 0          # the Verilog is generated all the same
    f = harness.fit_report(b)
    assert f is not None and f.enforced and not f.fits, f
    assert re.search(rf"does not fit mojo_v3 \(xc6slx9\S*\): needs about {f.luts:,} of {f.limit:,} LUTs \(\d+%\)", f.message()), f.message()
    assert f.luts > LUTS


def test_multiplier_architectures_use_what_they_should():
    res = {t: harness.resources(built(t)) for t in MULTIPLIER_TOPS}
    for t, r in res.items():
        assert (r["DSP"] == 1) == t.startswith("mul_plain"), (t, r)
    assert res["mul_shiftadd_u"]["FF"] > 33            # the only sequential one: registers for the loop
    assert res["mul_shiftadd_u"]["LUT"] < min(res[f"mul_{a}_u"]["LUT"] for a in ("array", "booth", "wallace"))


# -- 4. the circuit XST builds, simulated against the same vectors ---------------------------------
@pytest.mark.heavy
@needs_ise
@pytest.mark.parametrize("name", list(DESIGNS))
def test_ise_netlist_matches_python(name):
    r = harness.netlist(built(name))
    assert r.ok, r.summary


def test_mac_sums_are_read_through_their_registers():
    """The exit of systolic4's time loop reads the accumulators, not the sums `acc + a * b` (XST 14.7 builds a
    wrong DSP48A1 multiply-accumulate when the sum has a second user; the old workaround `use_dsp48="no"`
    moved the multipliers to the fabric). Both must stay away: no attribute, and the registers load on leaving."""
    text = (built("systolic4_50mhz").dir / "systolic4.v").read_text()
    assert "use_dsp48" not in text
    assert all(f"result_{i} <= acc_{i}_q;" in text for i in range(16))
    assert text.count(") acc_") == 16 and "acc_0_q <= n" in text      # `if (sel) acc_i_q <= sum;` for all 16


@pytest.mark.heavy
@needs_ise
def test_xst_keeps_systolic4_multipliers_in_dsps():
    """The XST netlist computes right (test_ise_netlist_matches_python) with the 16 multipliers in DSP48A1s."""
    b = built("systolic4_50mhz")
    r = harness.netlist(b)
    assert r.ok, r.summary
    u = harness.xst_utilization(b)
    assert u["DSP"] == 16 and u["LUT"] < 1500, u


# -- 5. ISE place and route at 50 MHz ----------------------------------------------------------------
@pytest.mark.heavy
@needs_ise_timing
@pytest.mark.parametrize("name", [n for n in DESIGNS if n not in LARGER_THAN_DEVICE])      # (those do not place: see section 3)
def test_ise_timing_met_at_50mhz(name):
    # built as `--board mojo_v3` builds it (its clock unless the design states its own, its device: a software-pipelined
    # loop the device cannot hold is compiled unpipelined, board_design.fit_pipelining)
    b = harness.build_design(name)
    r = harness.ise_timing(b, 50.0)
    assert r.report is not None, r.summary               # None: ISE could not place it (does not fit)
    assert r.ok, r.summary
