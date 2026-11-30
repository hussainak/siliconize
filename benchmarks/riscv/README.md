# RV32I CPU in plain Python

A RISC-V RV32I processor written as ordinary Python (`rv32i.py`) and compiled to Verilog by
siliconize. One call runs a whole program, one instruction per clock cycle, until `ecall` or a cycle
bound. The same functions run as plain Python.

```python
from rv32i import rv32i
a0_a7, signature, pc, instructions, status = rv32i(program_words, max_cycles=1000)
```

## Files

| File | Role |
|---|---|
| `rv32i.py` | the CPU. `cycle()` executes one instruction; `rv32i` and `rv32i_rom` are the two top levels |
| `reference.py` | independent reference: an RV32I assembler (labels, pseudo-instructions) and an instruction-set simulator. Shares no code with `rv32i.py` |
| `programs.py` | test programs (assembly) with results derived by hand |
| `build_board.py` | writes a board design for one program (wrapper, constraints, build script, host layout; the Spartan-6 reference board) |
| `../../tests/test_bench_riscv.py` | the verification chain below |
| `../../tests/test_bench_gaps.py` | compiler gaps found (strict xfail) |

## Interface

```python
def rv32i(prog: Array[UInt[32], 32], max_cycles: UInt[12]) -> tuple[
        Array[UInt[32], 8], UInt[32], UInt[7], UInt[13], UInt[2]]:   # a0..a7, signature, pc, instructions, status
def rv32i_rom(max_cycles: UInt[12]) -> <same>                       # program = the module constant ROM
```

* **Why two tops.** `rv32i` takes the program as an **input array**: one bitstream runs any program
  and every test program runs on the same hardware and the same Python function. That is the
  verification top (lint, RTL, vendor netlist, fit, timing). But the board wrapper's frame FIFOs
  hold whole call frames, and a 130-byte frame (32 words) made the *board* design 5358 of 5720 LUTs
  at 94% of the slices, where ISE's router had not converged after an hour. `rv32i_rom` takes the
  program from the module-level constant `ROM` (a LUT ROM in the bitstream), so a frame is 2 bytes,
  and the board design routes at 50 MHz using 48% of the LUTs. The price is a compile and an ISE run
  per program (`build_board.py PROGRAM`). Both tops call the same `cycle()`.
* **`max_cycles`** bounds the run (a hardware loop with a data-dependent trip count).
* **The result**: a0..a7 (x10..x17), a **signature** of x1..x31 (each register rotated left by its
  own number, xor-ed: any differing bit in any register changes it), the pc, the instruction count
  and the stop reason (0 = cycle bound reached, 1 = `ecall`, 2 = illegal instruction). All 32
  registers would add 96 bytes to every result and about 1000 FFs. Data memory is internal;
  programs load what they want to show into registers.

## Machine model

* **Harvard**: 32 instruction words (`pc` is 7 bits, wraps at 128 bytes) and 16 data words
  (64 bytes, little endian, at address 0; the address wraps modulo 64). Misaligned data accesses,
  a pc with bit 1 set and anything outside these memories are undefined: the reference
  simulator raises, so test programs cannot rely on it.
* **Instruction set**: all 40 RV32I user instructions.
  * R/I ALU: `add sub and or xor sll srl sra slt sltu` and the immediate forms (shift amounts use
    the low 5 bits).
  * `lui auipc jal jalr` (the jalr target has bit 0 cleared), `beq bne blt bge bltu bgeu`.
  * `lb lh lw lbu lhu sb sh sw` (read-modify-write of a data word).
  * `fence`, `ebreak` and the CSR instructions are **no-ops** (CSR instructions do not write `rd`);
    `ecall` stops the run. x0 reads as 0 and ignores writes.
* **Not implemented / missing**: privileged architecture, interrupts, real CSRs, misaligned-access
  traps, the M/C extensions, memory-mapped I/O, a data memory larger than 64 bytes, a program
  longer than 32 words. Decoding looks at the opcode, funct3 and bit 30 only, so some invalid
  encodings (a stray funct7) execute instead of stopping with status 2; the reference simulator is
  strict. There is no pipeline: the whole fetch-decode-execute-write-back path is one clock period.

## How it is verified

`python -m pytest tests/test_bench_riscv.py` (the ISE tests take a few minutes each)

1. **Assembler against published encodings**: `ecall`, `ebreak`, `nop`, `ret`, `addi sp,sp,-16`,
   `sw ra,12(sp)`, `lw ra,12(sp)`, `mv a0,a5`, `lui a5,0x10000` and the scrambled branch/jump
   immediates (`beq a0,a1,.+8`, `beq zero,zero,.-4`, `j .+8`, `j .-4`) as printed by GCC/objdump
   and in the RISC-V Unprivileged ISA specification (RV32I chapter), plus R/I/S/U encodings
   derived from its format tables (`KNOWN_ENCODINGS` in the test file).
2. **The reference simulator against hand-derived results**: every program in `programs.py` ends
   with registers computed with plain Python integer arithmetic, not by the simulator.
3. **`rv32i.py` as Python == reference simulator** (a0..a7, signature of x1..x31, pc, count,
   status) on all programs and 80 random instruction streams covering every instruction class.
4. **siliconize's cycle-accurate IR model == Python == simulator**, including the cycle count.
5. **Verilator RTL == Python** on every program and 80 random streams, lint clean (a corrupted
   expectation is caught); the same for the ROM top on three programs and five cycle bounds each.
6. **The vendor netlist (Xilinx XST, simulated with the UNISIM models) == Python** for both tops.
7. **The whole board design** (UART frames, FIFOs, ROM CPU) in Icarus Verilog.
8. **Spartan-6 fit** (yosys `synth_xilinx -family xc6s`) and **ISE place and route at 50 MHz** of
   both tops.

Test programs: fibonacci, array sum, memcpy (words), unaligned byte copy, bubble sort (signed and
unsigned), signed/unsigned compare edges (`slt/sltu/slti/sltiu`, all six branches on
min/max/-1/0/1, taken and not taken), shifts by 0, 31 and 36 (= low 5 bits), byte/half
sign-extension and partial stores, `jal`/`jalr` with an odd target, `auipc`/`lui`, the ALU with
overflow and x0 writes, an endless loop (cycle bound), an illegal instruction.

## Results

XC6SLX9-2: 5720 LUTs, 11440 FFs, 16 DSP48A1 (the CPU uses no multiplier).

| design | LUTs yosys | FFs yosys | ISE, 50 MHz clock |
|---|---|---|---|
| `rv32i` | 2956 | 2885 | met: slack +0.56 ns, minimum period 19.4 ns (51 MHz). Design plus the timing register harness: 4459 LUTs (77%) |
| `rv32i_rom` | 2421 | 1884 | met: slack +2.67 ns, minimum period 17.3 ns (58 MHz). With harness: 2681 LUTs (46%) |
| `rv32i_rom` + UART wrapper (Spartan-6 board) | - | - | **met: slack +3.89 ns, minimum period 16.1 ns (62 MHz)**. 2778 LUTs (48%), 1573 FFs (13%), 59% of the slices; `build_ise.sh` produces the bitstream |

(The wrapper's frame FIFOs are distributed RAM; ISE counts more LUTs than yosys.)

**Cycles.** One instruction per clock cycle, so CPI = 1.0. A call takes `instructions + 1`
cycles when the program ends with `ecall` (1 cycle to accept the call, then one per instruction,
`ecall` included) and `max_cycles + 2` when the cycle bound ends it. At 50 MHz that is 50 MIPS;
the UART (500 kbaud, 2 bytes out and 39 bytes back per `rv32i_rom` call) is far slower.

| program | words | instructions | cycles per call |
|---|---|---|---|
| `fibonacci` (F20) | 10 | 125 | 126 |
| `array_sum` | 17 | 107 | 108 |
| `memcpy` (8 words) | 26 | 124 | 125 |
| `bytecopy` | 19 | 51 | 52 |
| `sort_signed` / `sort_unsigned` (6 words) | 32 | 182 / 180 | 183 / 181 |
| `sum_loop` (1..100) | 6 | 303 | 304 |

**Compiler gap found** (`tests/test_bench_gaps.py`, strict xfail): an element store `xs[i] = v`
inside a hardware loop is silently dropped (the list is not carried between iterations, and the
hardware returns the initial list). `cycle()` therefore copies, stores and rebinds
(`new = list(xs); new[i] = v; xs = new`), which compiles correctly.

Two things worth knowing for other designs. The way a loop is written changes the area a lot:
committing the new registers before the `break` test, instead of after it, made the compiler build
a second 32-bit mux for each of the 31 registers (about 1000 extra LUTs), so `rv32i` calls
`cycle()` into temporaries and commits them after the test. And the pip Verilator here cannot
build the board-level testbench (its generated makefile has an empty precompiled-header flag),
so that one test uses Icarus.

## Running it on a board

```console
python benchmarks/riscv/build_board.py sort_signed build/riscv    # any program name from programs.py; writes the board design of the reference board
(cd build/riscv && ./build_ise.sh)                                # ISE 14.7 (Docker image if not installed), ~15 minutes
# load the bitstream with the board's loader or programmer, then:
python -m siliconize.host build/riscv/rv32i_rom_board.json --port <port>
```

The host sends `max_cycles` (the program's own bound, then 1, 3, 20 and 100, which stop it part
way) and compares a0..a7, the signature, the pc, the instruction count and the status with the
Python results in the golden vectors.
