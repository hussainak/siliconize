# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""An independent RV32I reference: a small assembler and an instruction-set simulator (ISS).

This file shares no code with ``rv32i.py`` (the CPU that siliconize compiles). It is written the
plain way, as an interpreter with a ``bytearray`` memory, and it raises on anything the
CPU model leaves undefined (misaligned or out-of-range accesses and jumps) so a test program
cannot depend on that behaviour by accident.

Encodings follow the RISC-V Unprivileged ISA specification, "RV32I Base Instruction Set"
(opcode map and the R/I/S/B/U/J formats). ``tests/test_bench_riscv.py`` checks them against
encodings that are published (spec text and compiler output, see ``KNOWN_ENCODINGS`` there).
"""

import re

ABI = ("zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6").split()
REGISTERS = {f"x{i}": i for i in range(32)} | {name: i for i, name in enumerate(ABI)} | {"fp": 8}

# mnemonic -> (opcode, funct3, funct7)
R_TYPE = {"add": (0, 0), "sub": (0, 0x20), "sll": (1, 0), "slt": (2, 0), "sltu": (3, 0), "xor": (4, 0),
          "srl": (5, 0), "sra": (5, 0x20), "or": (6, 0), "and": (7, 0)}
I_ALU = {"addi": 0, "slti": 2, "sltiu": 3, "xori": 4, "ori": 6, "andi": 7}
I_SHIFT = {"slli": (1, 0), "srli": (5, 0), "srai": (5, 0x20)}
LOADS = {"lb": 0, "lh": 1, "lw": 2, "lbu": 4, "lhu": 5}
STORES = {"sb": 0, "sh": 1, "sw": 2}
BRANCHES = {"beq": 0, "bne": 1, "blt": 4, "bge": 5, "bltu": 6, "bgeu": 7}


class AsmError(Exception):
    pass


def _reg(token):
    if token not in REGISTERS:
        raise AsmError(f"unknown register {token!r}")
    return REGISTERS[token]


def _int(token):
    try:
        return int(token, 0)
    except ValueError:
        raise AsmError(f"bad number {token!r}") from None


def _fits(value, bits, what):
    if not -(1 << (bits - 1)) <= value < (1 << (bits - 1)):
        raise AsmError(f"{what} {value} does not fit in {bits} signed bits")
    return value & ((1 << bits) - 1)


def encode_r(f7, rs2, rs1, f3, rd, opcode):
    return f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | opcode


def encode_i(imm, rs1, f3, rd, opcode):
    return _fits(imm, 12, "immediate") << 20 | rs1 << 15 | f3 << 12 | rd << 7 | opcode


def encode_s(imm, rs2, rs1, f3, opcode):
    imm = _fits(imm, 12, "offset")
    return (imm >> 5) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | (imm & 31) << 7 | opcode


def encode_b(imm, rs2, rs1, f3, opcode):
    if imm % 2:
        raise AsmError("branch offset must be even")
    imm = _fits(imm, 13, "branch offset")
    return ((imm >> 12) << 31 | ((imm >> 5) & 63) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12
            | ((imm >> 1) & 15) << 8 | ((imm >> 11) & 1) << 7 | opcode)


def encode_u(imm20, rd, opcode):
    return (imm20 & 0xFFFFF) << 12 | rd << 7 | opcode


def encode_j(imm, rd, opcode):
    if imm % 2:
        raise AsmError("jump offset must be even")
    imm = _fits(imm, 21, "jump offset")
    return ((imm >> 20) << 31 | ((imm >> 1) & 0x3FF) << 21 | ((imm >> 11) & 1) << 20
            | ((imm >> 12) & 0xFF) << 12 | rd << 7 | opcode)


def _expand(mnemonic, ops):
    """Pseudo-instructions -> list of (mnemonic, operands). `li` always has a fixed size."""
    if mnemonic == "nop":
        return [("addi", ["x0", "x0", "0"])]
    if mnemonic == "mv":
        return [("addi", [ops[0], ops[1], "0"])]
    if mnemonic == "not":
        return [("xori", [ops[0], ops[1], "-1"])]
    if mnemonic == "neg":
        return [("sub", [ops[0], "x0", ops[1]])]
    if mnemonic == "j":
        return [("jal", ["x0", ops[0]])]
    if mnemonic == "ret":
        return [("jalr", ["x0", "0(x1)"])]
    if mnemonic == "beqz":
        return [("beq", [ops[0], "x0", ops[1]])]
    if mnemonic == "bnez":
        return [("bne", [ops[0], "x0", ops[1]])]
    if mnemonic == "li":
        value = _int(ops[1]) & 0xFFFFFFFF
        small = value - (1 << 32) if value >> 31 else value        # as a signed 32-bit number
        if -2048 <= small < 2048:
            return [("addi", [ops[0], "x0", str(small)])]
        low = value & 0xFFF
        low -= 0x1000 if low >= 0x800 else 0          # addi sign-extends, so lui rounds up
        upper = [("lui", [ops[0], str(((value - low) >> 12) & 0xFFFFF)])]
        return upper + [("addi", [ops[0], ops[0], str(low)])] * (low != 0)
    return [(mnemonic, ops)]


def assemble(text):
    """Assemble RV32I source (labels, comments with # or ;, ``.word``) into a list of 32-bit words."""
    lines = []   # (mnemonic, operands) after pseudo-expansion
    labels = {}
    for raw in text.splitlines():
        line = re.split(r"[#;]", raw)[0].strip()
        while ":" in line:
            label, line = line.split(":", 1)
            labels[label.strip()] = 4 * len(lines)
            line = line.strip()
        if not line:
            continue
        mnemonic, _, rest = line.partition(" ")
        ops = [o.strip() for o in rest.split(",")] if rest.strip() else []
        lines += _expand(mnemonic.lower(), ops)

    def target(token, at):
        return labels[token] - at if token in labels else _int(token)

    def mem(token):
        m = re.fullmatch(r"(.*)\((\w+)\)", token)
        if not m:
            raise AsmError(f"expected offset(register), got {token!r}")
        return _int(m.group(1) or "0"), _reg(m.group(2))

    words = []
    for index, (m, ops) in enumerate(lines):
        at = 4 * index
        try:
            if m == ".word":
                words.append(_int(ops[0]) & 0xFFFFFFFF)
            elif m in R_TYPE:
                f3, f7 = R_TYPE[m]
                words.append(encode_r(f7, _reg(ops[2]), _reg(ops[1]), f3, _reg(ops[0]), 0x33))
            elif m in I_ALU:
                words.append(encode_i(_int(ops[2]), _reg(ops[1]), I_ALU[m], _reg(ops[0]), 0x13))
            elif m in I_SHIFT:
                f3, f7 = I_SHIFT[m]
                shamt = _int(ops[2])
                if not 0 <= shamt < 32:
                    raise AsmError("shift amount must be 0..31")
                words.append(encode_r(f7, shamt, _reg(ops[1]), f3, _reg(ops[0]), 0x13))
            elif m in LOADS:
                off, base = mem(ops[1])
                words.append(encode_i(off, base, LOADS[m], _reg(ops[0]), 0x03))
            elif m in STORES:
                off, base = mem(ops[1])
                words.append(encode_s(off, _reg(ops[0]), base, STORES[m], 0x23))
            elif m in BRANCHES:
                words.append(encode_b(target(ops[2], at), _reg(ops[1]), _reg(ops[0]), BRANCHES[m], 0x63))
            elif m == "lui":
                words.append(encode_u(_int(ops[1]), _reg(ops[0]), 0x37))
            elif m == "auipc":
                words.append(encode_u(_int(ops[1]), _reg(ops[0]), 0x17))
            elif m == "jal":
                if len(ops) == 1:
                    ops = ["x1", ops[0]]
                words.append(encode_j(target(ops[1], at), _reg(ops[0]), 0x6F))
            elif m == "jalr":
                if len(ops) == 2:                      # jalr rd, offset(rs1)
                    off, base = mem(ops[1])
                else:                                  # jalr rd, rs1, offset
                    off, base = _int(ops[2]), _reg(ops[1])
                words.append(encode_i(off, base, 0, _reg(ops[0]), 0x67))
            elif m == "fence":
                words.append(0x0FF0000F)
            elif m == "ecall":
                words.append(0x00000073)
            elif m == "ebreak":
                words.append(0x00100073)
            else:
                raise AsmError(f"unknown instruction {m!r}")
        except (AsmError, KeyError, IndexError) as e:
            raise AsmError(f"{m} {', '.join(ops)}: {e}") from None
    return words


class IssError(Exception):
    """The program did something the CPU model leaves undefined."""


def _signed(v):
    return v - (1 << 32) if v & 0x80000000 else v


def _sext(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def run(prog, max_cycles, imem_words=64, dmem_bytes=64):
    """Execute until ecall, an illegal instruction or `max_cycles`. Returns the same state as
    ``rv32i.rv32i``: (x0..x31 as unsigned, pc, instructions executed, status) with status
    0 = cycle bound, 1 = ecall, 2 = illegal instruction."""
    prog = list(prog) + [0] * (imem_words - len(prog))
    x = [0] * 32
    mem = bytearray(dmem_bytes)
    pc = 0
    executed = 0
    status = 0

    def address(base, offset, size):
        a = (x[base] + offset) & 0xFFFFFFFF
        if a % size or a + size > dmem_bytes:
            raise IssError(f"bad data access at {a:#x} (size {size}) from pc {pc:#x}")
        return a

    while executed < max_cycles:
        if pc % 4 or not 0 <= pc < 4 * imem_words:
            raise IssError(f"bad pc {pc:#x}")
        w = prog[pc // 4]
        executed += 1
        opcode, rd, f3 = w & 0x7F, w >> 7 & 31, w >> 12 & 7
        rs1, rs2, f7 = w >> 15 & 31, w >> 20 & 31, w >> 25
        imm_i = _sext(w >> 20, 12)
        imm_s = _sext(w >> 25 << 5 | w >> 7 & 31, 12)
        imm_b = _sext(w >> 31 << 12 | (w >> 7 & 1) << 11 | (w >> 25 & 63) << 5 | (w >> 8 & 15) << 1, 13)
        imm_j = _sext(w >> 31 << 20 | (w >> 12 & 255) << 12 | (w >> 20 & 1) << 11 | (w >> 21 & 1023) << 1, 21)
        next_pc = pc + 4
        result = None   # value written to rd

        if opcode == 0x37:                                   # lui
            result = w & 0xFFFFF000
        elif opcode == 0x17:                                 # auipc
            result = pc + (w & 0xFFFFF000)
        elif opcode == 0x6F:                                 # jal
            result, next_pc = pc + 4, pc + imm_j
        elif opcode == 0x67 and f3 == 0:                     # jalr
            result, next_pc = pc + 4, (x[rs1] + imm_i) & 0xFFFFFFFE
        elif opcode == 0x63 and f3 in (0, 1, 4, 5, 6, 7):    # branches
            a, b = x[rs1], x[rs2]
            taken = {0: a == b, 1: a != b, 4: _signed(a) < _signed(b), 5: _signed(a) >= _signed(b),
                     6: a < b, 7: a >= b}[f3]
            if taken:
                next_pc = pc + imm_b
        elif opcode == 0x03 and f3 in (0, 1, 2, 4, 5):       # loads
            size = {0: 1, 1: 2, 2: 4, 4: 1, 5: 2}[f3]
            a = address(rs1, imm_i, size)
            raw = int.from_bytes(mem[a:a + size], "little")
            result = _sext(raw, 8 * size) if f3 < 3 else raw
        elif opcode == 0x23 and f3 in (0, 1, 2):             # stores
            size = 1 << f3
            a = address(rs1, imm_s, size)
            mem[a:a + size] = (x[rs2] & ((1 << 8 * size) - 1)).to_bytes(size, "little")
        elif opcode in (0x13, 0x33):
            a = x[rs1]
            if opcode == 0x13:
                b = imm_i & 0xFFFFFFFF
                shift_ok = f7 == 0 or (f7 == 0x20 and f3 == 5)
                if f3 in (1, 5) and not shift_ok:
                    status = 2
            else:
                b = x[rs2]
                if (f7, f3) not in [(0, i) for i in range(8)] + [(0x20, 0), (0x20, 5)]:
                    status = 2
            sh = b & 31
            if not status:
                result = {0: a - b if opcode == 0x33 and f7 == 0x20 else a + b,
                          1: a << sh,
                          2: int(_signed(a) < _signed(b)),
                          3: int(a < b),
                          4: a ^ b,
                          5: _signed(a) >> sh if f7 == 0x20 else a >> sh,
                          6: a | b,
                          7: a & b}[f3]
        elif opcode == 0x0F:                                 # fence: no-op
            pass
        elif opcode == 0x73 and w == 0x00000073:             # ecall
            status = 1
        elif opcode == 0x73:                                 # ebreak and CSR instructions: no-ops
            pass
        else:
            status = 2
        if status:
            break
        if result is not None and rd:
            x[rd] = result & 0xFFFFFFFF
        pc = next_pc
    return x, pc, executed, status


def observable(x, pc, executed, status):
    """The part of the final state that ``rv32i.rv32i`` returns: a0..a7, a signature of x1..x31
    (each register rotated left by its number, xor-ed), pc, instruction count, status."""
    sig = 0
    for i in range(1, 32):
        sig ^= (x[i] << i | x[i] >> (32 - i)) & 0xFFFFFFFF
    return (*x[10:18], sig, pc, executed, status)
