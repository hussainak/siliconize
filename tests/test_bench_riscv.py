# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""the RV32I CPU in benchmarks/riscv, written in plain Python and compiled by siliconize.

Chain: independent ISS (reference.py) == rv32i.py run as Python == siliconize IR == Verilator RTL ==
XST netlist; plus the Spartan-6 fit and ISE place-and-route timing.
"""

import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from siliconize.frontend import compile_file
from siliconize.testbench import emit_testbench, golden_outputs, vector_file
from siliconize.tools import find_iverilog, find_verilator, find_yosys, lint, simulate, synthesize
from siliconize.verilog import emit_verilog

HERE = Path(__file__).parent
BENCH = HERE.parent / "benchmarks" / "riscv"
sys.path.insert(0, str(BENCH))

import build_board  # noqa: E402
import programs  # noqa: E402
import reference  # noqa: E402
import rv32i  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")

CASES = programs.PROGRAMS + programs.EXTRA
IDS = [p.name for p in CASES]

# Encodings published outside this repository, checked against the assembler:
#  * RISC-V Unprivileged ISA, RV32I chapter: ecall 0x00000073, ebreak 0x00100073, nop = addi x0,x0,0
#    (0x00000013), and the opcode map (LUI 0110111, ..., SYSTEM 1110011).
#  * Instructions as printed by `riscv64-unknown-elf-objdump -d` for GCC output: the `ret`
#    (jalr x0, 0(ra)) 0x00008067 and the stack frame code `addi sp,sp,-16` 0xff010113,
#    `sw ra,12(sp)` 0x00112623, `lw ra,12(sp)` 0x00c12083, `mv a0,a5` 0x00078513,
#    `lui a5,0x10000` 0x100007b7; branch and jump immediates (the scrambled bit layout):
#    `j .+8` 0x0080006f, `beq a0,a1,.+8` 0x00b50463, the endless loop `beq zero,zero,.-4`
#    0xfe000ee3 and `j .-4` 0xffdff06f.
KNOWN_ENCODINGS = [
    ("ecall", 0x00000073), ("ebreak", 0x00100073), ("nop", 0x00000013), ("ret", 0x00008067),
    ("addi sp, sp, -16", 0xFF010113), ("sw ra, 12(sp)", 0x00112623), ("lw ra, 12(sp)", 0x00C12083),
    ("mv a0, a5", 0x00078513), ("lui a5, 0x10000", 0x100007B7), ("j 8", 0x0080006F), ("beq a0, a1, 8", 0x00B50463),
    ("beq zero, zero, -4", 0xFE000EE3), ("j -4", 0xFFDFF06F),
    # hand-derived from the format tables (R: funct7 rs2 rs1 funct3 rd opcode, I: imm12 ...)
    ("add x3, x1, x2", 0x002081B3), ("sub x3, x1, x2", 0x402081B3), ("and x5, x6, x7", 0x007372B3),
    ("srai x1, x1, 31", 0x41F0D093), ("slli x1, x1, 1", 0x00109093), ("lw x2, 4(x1)", 0x0040A103),
    ("sw x2, 4(x1)", 0x0020A223), ("auipc x1, 0", 0x00000097), ("jalr ra, 0(x5)", 0x000280E7),
]


def test_assembler_matches_published_encodings():
    for text, word in KNOWN_ENCODINGS:
        assert reference.assemble(text) == [word], f"{text}: {reference.assemble(text)[0]:#010x} != {word:#010x}"


def test_assembler_labels_pseudo_and_errors():
    assert reference.assemble("start: addi a0, a0, 1\n bnez a0, start") == [0x00150513, 0xFE051EE3]
    assert reference.assemble("li a0, 0x12345678") == reference.assemble("lui a0, 0x12345\naddi a0, a0, 0x678")
    assert reference.assemble("li a0, 0x12345800") == reference.assemble("lui a0, 0x12346\naddi a0, a0, -2048")  # rounds up
    assert reference.assemble("li a0, 0xFFFFFFFF") == reference.assemble("addi a0, x0, -1")
    assert reference.assemble("li a0, 0x80000000") == reference.assemble("lui a0, 0x80000")
    for bad in ("addi x1, x0, 2048", "slli x1, x1, 32", "frob x1", "lw x1, x2", "addi x32, x0, 0", "beq x0, x0, 3"):
        with pytest.raises(reference.AsmError):
            reference.assemble(bad)


def _words(source):
    return programs.image(source, rv32i.PROG_WORDS)


@pytest.mark.parametrize("p", CASES, ids=IDS)
def test_iss_matches_hand_derived_results(p):
    """The reference itself is right: registers equal the values computed by hand in programs.py."""
    x, pc, n, status = reference.run(_words(p.source), p.max_cycles)
    for reg, value in p.expect.items():
        assert x[reference.REGISTERS[reg]] == value, f"{p.name}: {reg} = {x[reference.REGISTERS[reg]]:#x}, want {value:#x}"
    assert x[0] == 0
    assert status == (0 if p is programs.INFINITE_LOOP else 2 if p is programs.ILLEGAL else 1)
    if p.retired is not None:
        assert n == p.retired


def test_iss_rejects_undefined_behaviour():
    for src in ("lw a0, 2(x0)", "sw a0, 64(x0)", "lh a0, 1(x0)", "j 2", "j -4", "li a0, 3\njalr x0, 0(a0)"):
        with pytest.raises(reference.IssError):
            reference.run(_words(src), 10)


def _random_program(seed, n=20):
    """Straight-line mix of every instruction class, forward branches/jumps only, memory via x0."""
    rng = random.Random(seed)
    lines = [f"lui x{r}, {rng.getrandbits(20)}" for r in range(1, 9)]
    reg = lambda: f"x{rng.randrange(0, 9)}"      # noqa: E731
    dst = lambda: f"x{rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 31])}"   # noqa: E731
    for i in range(n):
        kind = rng.choice("rrrriiissmmbbjuu")
        if kind == "r":
            lines.append(f"{rng.choice(list(reference.R_TYPE))} {dst()}, {reg()}, {reg()}")
        elif kind == "i":
            op = rng.choice(list(reference.I_ALU) + list(reference.I_SHIFT))
            imm = rng.randrange(32) if op in reference.I_SHIFT else rng.randrange(-2048, 2048)
            lines.append(f"{op} {dst()}, {reg()}, {imm}")
        elif kind == "s":
            op = rng.choice(list(reference.STORES))
            size = 1 << reference.STORES[op]
            lines.append(f"{op} {reg()}, {size * rng.randrange(64 // size)}(x0)")
        elif kind == "m":
            op = rng.choice(list(reference.LOADS))
            size = 1 << (reference.LOADS[op] & 3)
            lines.append(f"{op} {dst()}, {size * rng.randrange(64 // size)}(x0)")
        elif kind == "b":
            lines.append(f"{rng.choice(list(reference.BRANCHES))} {reg()}, {reg()}, {4 * rng.randrange(1, 4)}")
        elif kind == "j":
            lines.append(f"jal {dst()}, {4 * rng.randrange(1, 4)}")
        else:
            lines.append(f"{rng.choice(['lui', 'auipc'])} {dst()}, {rng.randrange(1 << 20)}")
    lines += ["nop"] * 3 + ["ecall"]
    return _words("\n".join(lines))


RANDOM = [_random_program(seed) for seed in range(80)]


def test_python_cpu_matches_iss_on_programs_and_random_streams():
    for p in CASES:
        prog = _words(p.source)
        iss = reference.run(prog, p.max_cycles)
        cpu = rv32i.rv32i(prog, p.max_cycles)
        assert (*cpu[0], *cpu[1:]) == reference.observable(*iss), p.name
    for seed, prog in enumerate(RANDOM):
        iss = reference.run(prog, 200)
        cpu = rv32i.rv32i(prog, 200)
        assert (*cpu[0], *cpu[1:]) == reference.observable(*iss), f"random program {seed}"


def test_random_streams_cover_the_isa():
    """The random programs reach every instruction class (so the comparison above means something)."""
    seen = set()
    for prog in RANDOM:
        seen |= {(w & 0x7F, w >> 12 & 7 if w & 0x7F not in (0x37, 0x17, 0x6F) else 0) for w in prog if w}
    assert {op for op, _ in seen} >= {0x33, 0x13, 0x03, 0x23, 0x63, 0x6F, 0x37, 0x17, 0x73}
    assert len({f3 for op, f3 in seen if op == 0x63}) == 6 and len({f3 for op, f3 in seen if op == 0x03}) == 5


# -- compiled hardware -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def compiled():
    graph, compiler = compile_file(BENCH / "rv32i.py", "rv32i")
    return graph, compiler.module.rv32i


def _vectors(graph, fn, cases, random_programs=()):
    """Inputs (program image + cycle bound) and Python's results."""
    inputs = [(*_words(p.source), p.max_cycles) for p in cases] + [(*r, 200) for r in random_programs]
    return inputs, golden_outputs(fn, graph, inputs)


def _write(d, graph, inputs, outputs, name="rv32i"):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.v").write_text(emit_verilog(graph))
    (d / f"{name}_vectors.hex").write_text(vector_file(graph, inputs, outputs))
    (d / f"tb_{name}.v").write_text(emit_testbench(graph, len(inputs), f"{name}_vectors.hex"))


def test_compiles_to_one_hardware_loop(compiled):
    graph, _ = compiled
    assert len(graph.stages) == 1 and not graph.warnings
    assert len(graph.inputs) == rv32i.PROG_WORDS + 1


def test_ir_matches_python_and_iss(compiled):
    """The cycle-accurate model of the compiled FSM: iss == python == compiled graph, and one
    instruction per clock: 1 accept cycle + one per instruction (+1 to leave the loop when the
    cycle bound ends the run instead of an ecall)."""
    graph, fn = compiled
    for p in CASES:
        args = (*_words(p.source), p.max_cycles)
        got, cycles = graph.run(*args)
        iss = reference.run(list(args[:-1]), p.max_cycles)
        assert got == reference.observable(*iss), p.name
        assert cycles == iss[2] + (2 if iss[3] == 0 else 1), (p.name, cycles, iss[2])


@needs_sim
def test_rtl_matches_python(tmp_path, compiled):
    graph, fn = compiled
    inputs, outputs = _vectors(graph, fn, CASES, RANDOM)
    _write(tmp_path, graph, inputs, outputs)
    r = lint(tmp_path, "rv32i.v", "rv32i")
    assert r.ok, r.summary
    result = simulate(tmp_path, "rv32i.v", "tb_rv32i.v", "rv32i", "verilator")
    assert result.ok, result.output[-2000:]
    assert f"all {len(inputs)} vectors" in result.summary


@needs_sim
def test_rtl_catches_a_wrong_cpu(tmp_path, compiled):
    """The check bites: a corrupted expected register must FAIL."""
    graph, fn = compiled
    inputs, outputs = _vectors(graph, fn, [programs.FIBONACCI, programs.SORT_SIGNED])
    outputs[1] = (outputs[1][0] ^ 1, *outputs[1][1:])
    _write(tmp_path, graph, inputs, outputs)
    result = simulate(tmp_path, "rv32i.v", "tb_rv32i.v", "rv32i", "verilator")
    assert not result.ok and "MISMATCH #1" in result.output


# -- the same CPU with the program in a ROM (the design that goes on the board) ---------------------
BOUNDS = build_board.CYCLE_BOUNDS     # cycle bounds that stop a program part way


def _rom_design(tmp_path, program):
    """Compile rv32i_rom with `program` as its ROM (a copy of rv32i.py with the ROM line replaced)."""
    d = tmp_path / program.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "rv32i.py").write_text(build_board.rom_source(_words(program.source)))
    graph, compiler = compile_file(d / "rv32i.py", "rv32i_rom")
    return graph, compiler.module.rv32i_rom, d


def test_rom_in_source_is_the_demo_program():
    assert rv32i.ROM == _words(programs.SORT_SIGNED.source)


@pytest.mark.parametrize("p", CASES, ids=IDS)
def test_rom_cpu_matches_iss_in_python_and_ir(tmp_path, p):
    graph, fn, _ = _rom_design(tmp_path, p)
    assert len(graph.inputs) == 1
    for bound in [p.max_cycles, *BOUNDS]:
        iss = reference.run(_words(p.source), bound)
        got = fn(bound)
        assert (*got[0], *got[1:]) == reference.observable(*iss), (p.name, bound)
        assert graph.run(bound)[0] == reference.observable(*iss), (p.name, bound)


@needs_sim
def test_rom_rtl_and_board_simulation(tmp_path):
    """Verilator RTL == Python for three programs; then the whole board design (UART frames, FIFOs,
    CPU) in Icarus (the pip Verilator here cannot build the board testbench: see benchmarks/riscv/README.md)."""
    from siliconize.boards import mojo_v3

    for p in (programs.SORT_SIGNED, programs.JUMPS, programs.SIGN_EXTENSION):
        graph, fn, d = _rom_design(tmp_path, p)
        inputs = [(b,) for b in [p.max_cycles, *BOUNDS]]
        _write(d, graph, inputs, golden_outputs(fn, graph, inputs), "rv32i_rom")
        assert lint(d, "rv32i_rom.v", "rv32i_rom").ok
        result = simulate(d, "rv32i_rom.v", "tb_rv32i_rom.v", "rv32i_rom", "verilator")
        assert result.ok, (p.name, result.output[-2000:])
    if find_iverilog() is None:
        pytest.skip("Icarus Verilog not installed")
    outputs = golden_outputs(fn, graph, inputs)
    files = mojo_v3.write_files(d, graph, "rv32i_rom.v", inputs, outputs)
    iverilog, vvp = find_iverilog()
    subprocess.run([*iverilog, "-g2012", "-o", "board.vvp", "-s", "tb_mojo_top", files["tb"], "rv32i_rom.v", files["wrapper"]],
                   cwd=d, check=True)
    out = subprocess.run([*vvp, "-n", "board.vvp"], cwd=d, capture_output=True, text=True, check=True).stdout
    assert "PASS:" in out and "FAIL" not in out, out[-2000:]


# The Mojo's XC6SLX9
LUTS, FFS, DSPS = 5720, 11440, 16


def resources(summary):
    counts = {}
    for n, cell in re.findall(r"(\d+) (\w+)", summary):
        key = "lut" if cell.startswith("LUT") else "ff" if cell.startswith("FD") else cell
        counts[key] = counts.get(key, 0) + int(n)
    return counts


@needs_yosys
@pytest.mark.parametrize("top", ["rv32i", "rv32i_rom"])
def test_fits_spartan6(tmp_path, top):
    graph, _ = compile_file(BENCH / "rv32i.py", top)
    (tmp_path / "d.v").write_text(emit_verilog(graph))
    r = synthesize(tmp_path, "d.v", top, "spartan6")
    assert r.ok, r.summary
    res = resources(r.summary)
    print(f"{top} on xc6slx9 (yosys): {res}")
    assert res["lut"] < 0.9 * LUTS and res["ff"] < 0.9 * FFS and res.get("DSP48A1", 0) <= DSPS
    assert not re.search(r"LD[CEP]|DLATCH", r.summary)


def _ise_unavailable():
    from siliconize.vendors import ise

    return ise.available()


@pytest.mark.skipif(_ise_unavailable() is not None, reason=str(_ise_unavailable()))
def test_ise_netlist_matches_python(compiled, ise_dir):
    """The circuit XST builds runs real programs like Python does (catches vendor-tool miscompiles)."""
    from siliconize.vendors import ise

    graph, fn = compiled
    names = ("fibonacci", "memcpy", "sort_signed", "branch_bltu", "shifts", "sign_extension", "jumps", "alu", "illegal")
    inputs, outputs = _vectors(graph, fn, [p for p in CASES if p.name in names], RANDOM[:6])
    d = ise_dir
    _write(d, graph, inputs, outputs)
    result = ise.netlist_check(d, "rv32i.v", "rv32i", "tb_rv32i.v")
    assert result.ok, result.summary


@pytest.mark.skipif(_ise_unavailable() is not None, reason=str(_ise_unavailable()))
def test_ise_netlist_of_the_rom_cpu_matches_python(ise_dir):
    from siliconize.vendors import ise

    graph, fn, d = _rom_design(ise_dir, programs.SORT_SIGNED)
    inputs = [(b,) for b in [programs.SORT_SIGNED.max_cycles, *BOUNDS]]
    _write(d, graph, inputs, golden_outputs(fn, graph, inputs), "rv32i_rom")
    result = ise.netlist_check(d, "rv32i_rom.v", "rv32i_rom", "tb_rv32i_rom.v")
    assert result.ok, result.summary


def _ise_timing_reason():
    from siliconize.vendors import ise

    return ise.timing_available()


@pytest.mark.skipif(_ise_timing_reason() is not None, reason=str(_ise_timing_reason()))
@pytest.mark.parametrize("top", ["rv32i", "rv32i_rom"])
def test_ise_timing_met_at_50mhz(top, ise_dir):
    """Real place and route of the CPU on the XC6SLX9-2: the 50 MHz clock of the Mojo is met."""
    from siliconize.vendors import ise

    graph, _ = compile_file(BENCH / "rv32i.py", top)
    d = ise_dir
    (d / "d.v").write_text(emit_verilog(graph))
    r = ise.timing_check(d, "d.v", graph, 50.0)
    assert r.ok and r.report.worst_slack > 0, r.summary
