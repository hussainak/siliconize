# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""A RISC-V RV32I CPU written as plain Python functions, compiled to Verilog by siliconize.

One call runs a whole program, one instruction per clock cycle, until an ``ecall`` or until
``max_cycles`` instructions have run. The CPU itself is ``cycle``: one instruction. Two top-level
functions wrap it in the hardware loop; they differ only in where the program comes from:

  * ``rv32i(prog, max_cycles)``: the program is an ``Array[UInt[32], PROG_WORDS]`` *input*. One
    bitstream runs any program (the host sends it with every call) and every test program runs on
    the same hardware and the same Python function. The program sits in flip-flops, and the call
    frame is 130 bytes. This is the verification top: lint, RTL, vendor netlist and the Spartan-6
    fit are all checked on it. As a bare design it fits an XC6SLX9 (Spartan-6) and meets 50 MHz.
  * ``rv32i_rom(max_cycles)``: the program is the module-level constant ``ROM`` (a LUT ROM baked
    into the bitstream). The call frame is two bytes, which is what makes the *whole board design*
    (UART bridge with its frame FIFOs) small enough to route on the XC6SLX9; the price is a new
    compile and ISE run per program (``build_board.py PROGRAM``).

Both return the same state: a0..a7 (x10..x17), a 32-bit signature of x1..x31, the pc, the
instructions executed and a stop reason (0 = cycle bound reached, 1 = ecall, 2 = illegal
instruction). All 32 registers would make each result 96 bytes longer; the signature (each register
rotated left by its own number, xor-ed) changes if any bit of any register differs. Data memory is
internal; programs read results back into registers.

Machine model (a Harvard machine, the smallest thing that is RV32I)
  * Instruction memory: word addressed by ``pc >> 2``. The pc is PC_BITS wide, so it wraps modulo
    4 * PROG_WORDS bytes. Data memory: DMEM_WORDS little-endian words at byte address 0; the address
    wraps modulo 4 * DMEM_WORDS. Misaligned data accesses and a pc with bit 1 set are not supported
    (the result is defined by this code but the reference simulator rejects them).
  * ``fence`` and the CSR instructions are no-ops, ``ebreak`` is a no-op, ``ecall`` stops the run.
    Any other encoding stops the run with status 2.

Everything is ordinary Python: ``python -c "from rv32i import rv32i"`` runs it as is.
"""

from siliconize import Array, SInt, UInt

PROG_WORDS = 32   # instruction memory, words
PC_BITS = 7       # log2(4 * PROG_WORDS)
DMEM_WORDS = 16   # data memory, words (a power of two)
CYCLE_BITS = 12   # max_cycles; the instruction count has one more bit

# The program of rv32i_rom (benchmarks/riscv/programs.py: sort_signed; build_board.py replaces it).
ROM = [7340691, 5251107, 4291822227, 5251619, 2147484343, 4294083219, 5252131, 2147484343, 5252643, 4293919379, 5253155, 659, 5253667, 5243923, 659, 20972307, 172931, 4369923, 8279651, 29532195, 7512611, 4358803, 4267873507, 4294181907, 4228127971, 9475, 4203907, 8398339, 12592771, 16787203, 20981635, 115]

LUI, AUIPC, JAL, JALR, BRANCH, LOAD, STORE, OPIMM, OP, FENCE, SYSTEM = (
    0x37, 0x17, 0x6F, 0x67, 0x63, 0x03, 0x23, 0x13, 0x33, 0x0F, 0x73)
ECALL = 0x00000073
MASK32 = 0xFFFFFFFF


def alu(a, b, f3, alt):
    """add/sub, sll, slt, sltu, xor, srl/sra, or, and (selected by funct3; alt picks sub / sra)."""
    shamt = b & 31
    sa = SInt[32](a)
    results = [
        UInt[32](a - b) if alt else UInt[32](a + b),
        UInt[32](a << shamt),
        1 if sa < SInt[32](b) else 0,
        1 if a < b else 0,
        a ^ b,
        UInt[32](sa >> shamt) if alt else a >> shamt,
        a | b,
        a & b,
    ]
    return results[f3]


def branch_taken(a, b, f3):
    """beq, bne, -, -, blt, bge, bltu, bgeu."""
    eq = 1 if a == b else 0
    lt = 1 if SInt[32](a) < SInt[32](b) else 0
    ltu = 1 if a < b else 0
    return [eq, 1 - eq, 0, 0, lt, 1 - lt, ltu, 1 - ltu][f3]


def load_value(word, off, f3):
    """lb, lh, lw, -, lbu, lhu from the little-endian word at byte offset `off`."""
    lo = word >> (off * 8)
    byte = lo & 0xFF
    half = lo & 0xFFFF
    return [UInt[32](SInt[8](byte)), UInt[32](SInt[16](half)), word, 0, byte, half, 0, 0][f3]


def store_value(word, data, off, f3):
    """The word after sb, sh or sw of `data` at byte offset `off`."""
    mask = UInt[32]([0xFF, 0xFFFF, MASK32, MASK32, 0, 0, 0, 0][f3] << (off * 8))
    return (word & (MASK32 ^ mask)) | (UInt[32](data << (off * 8)) & mask)


def cycle(prog, pc, regs, dmem):
    """Execute the instruction at `pc`. Returns (next pc, registers, data memory, status); when the
    status is not 0 the caller stops and discards the rest."""
    inst = prog[pc >> 2]
    opcode = inst & 0x7F
    rd = (inst >> 7) & 31
    f3 = (inst >> 12) & 7
    a = regs[(inst >> 15) & 31]
    b = regs[(inst >> 20) & 31]
    imm_i = SInt[12](inst >> 20)
    imm_s = SInt[12](((inst >> 25) << 5) | ((inst >> 7) & 31))
    imm_b = SInt[13](((inst >> 31) << 12) | (((inst >> 7) & 1) << 11) | (((inst >> 25) & 63) << 5)
                     | (((inst >> 8) & 15) << 1))
    imm_u = inst & 0xFFFFF000
    imm_j = SInt[21](((inst >> 31) << 20) | (((inst >> 12) & 255) << 12) | (((inst >> 20) & 1) << 11)
                     | (((inst >> 21) & 1023) << 1))

    npc = pc + 4
    wr = 0
    wb = 0
    status = 0
    if opcode == LUI:
        wr = 1
        wb = imm_u
    elif opcode == AUIPC:
        wr = 1
        wb = pc + imm_u
    elif opcode == JAL:
        wr = 1
        wb = pc + 4
        npc = pc + imm_j
    elif opcode == JALR:
        wr = 1
        wb = pc + 4
        npc = (a + imm_i) & 0xFFFFFFFE
    elif opcode == BRANCH:
        if branch_taken(a, b, f3):
            npc = pc + imm_b
    elif opcode == LOAD:
        addr = a + imm_i
        wr = 1
        wb = load_value(dmem[(addr >> 2) & (DMEM_WORDS - 1)], addr & 3, f3)
    elif opcode == STORE:
        addr = a + imm_s
        widx = (addr >> 2) & (DMEM_WORDS - 1)
        new_dmem = list(dmem)       # copy, store, rebind: the way a list update reaches a hardware loop
        new_dmem[widx] = store_value(dmem[widx], b, addr & 3, f3)
        dmem = new_dmem
    elif opcode == OPIMM:
        wr = 1
        wb = alu(a, UInt[32](imm_i), f3, (inst >> 30) & 1 if f3 == 5 else 0)
    elif opcode == OP:
        wr = 1
        wb = alu(a, b, f3, (inst >> 30) & 1)
    elif opcode == FENCE or (opcode == SYSTEM and inst != ECALL):
        pass
    else:
        status = 1 if inst == ECALL else 2
    if wr and rd != 0:
        new_regs = list(regs)
        new_regs[rd] = UInt[32](wb)
        regs = new_regs
    return UInt[PC_BITS](npc), regs, dmem, status


def signature(regs):
    """x1..x31, each rotated left by its register number, xor-ed together."""
    sig = 0
    for i in range(1, 32):
        sig ^= UInt[32]((regs[i] << i) | (regs[i] >> (32 - i)))
    return sig


def rv32i(prog: Array[UInt[32], PROG_WORDS], max_cycles: UInt[CYCLE_BITS]) -> tuple[
        Array[UInt[32], 8], UInt[32], UInt[PC_BITS], UInt[CYCLE_BITS + 1], UInt[2]]:
    regs = [0] * 32
    dmem = [0] * DMEM_WORDS
    pc = 0
    retired = 0
    status = 0
    for _ in range(max_cycles):
        retired += 1
        next_pc, next_regs, next_dmem, status = cycle(prog, pc, regs, dmem)
        if status:
            break
        pc, regs, dmem = next_pc, next_regs, next_dmem
    return regs[10:18], signature(regs), pc, retired, status


def rv32i_rom(max_cycles: UInt[CYCLE_BITS]) -> tuple[
        Array[UInt[32], 8], UInt[32], UInt[PC_BITS], UInt[CYCLE_BITS + 1], UInt[2]]:
    regs = [0] * 32
    dmem = [0] * DMEM_WORDS
    pc = 0
    retired = 0
    status = 0
    for _ in range(max_cycles):
        retired += 1
        next_pc, next_regs, next_dmem, status = cycle(ROM, pc, regs, dmem)
        if status:
            break
        pc, regs, dmem = next_pc, next_regs, next_dmem
    return regs[10:18], signature(regs), pc, retired, status
