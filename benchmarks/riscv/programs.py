# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""RV32I test programs (assembly source for ``reference.assemble``) with hand-derived results.

Each program ends with ``ecall``. ``expect`` maps ABI register names to the value the program
must leave there; it is computed here with plain Python integer arithmetic (not by the ISS and
not by the CPU), so the reference simulator itself is checked against it.
"""

from dataclasses import dataclass, field

from reference import assemble

M32 = 0xFFFFFFFF
MIN, MAX = 0x80000000, 0x7FFFFFFF


def signed(v):
    return v - (1 << 32) if v & MIN else v


@dataclass
class Program:
    name: str
    source: str
    expect: dict = field(default_factory=dict)   # ABI register name -> value
    retired: int | None = None                   # exact instruction count, when worth pinning down
    max_cycles: int = 4000


def image(source, words):
    """Assemble `source` and pad it with zero words (illegal instructions) to `words` words."""
    code = assemble(source)
    if len(code) > words:
        raise ValueError(f"program of {len(code)} words does not fit in {words}")
    return code + [0] * (words - len(code))


def _words_to_memory(words):
    """Source that stores the 32-bit words at byte addresses 0, 4, ..."""
    return "".join(f"li t0, {w}\nsw t0, {4 * i}(x0)\n" for i, w in enumerate(words))


FIBONACCI = Program("fibonacci", """
    li a0, 0            # F(0)
    li a1, 1            # F(1)
    li t0, 20
loop:
    beqz t0, done
    add a2, a0, a1
    mv a0, a1
    mv a1, a2
    addi t0, t0, -1
    j loop
done:
    ecall
""", {"a0": 6765, "a1": 10946, "a2": 10946, "t0": 0})

ARRAY_SUM = Program("array_sum", """
    li t0, 0            # byte offset
    li t1, 1
    li t2, 11
fill:                   # a[i] = 3 * i for i = 1..10
    add t3, t1, t1
    add t3, t3, t1
    sw t3, 0(t0)
    addi t0, t0, 4
    addi t1, t1, 1
    bne t1, t2, fill
    li a0, 0
    li t0, 0
    li t4, 40
sum:
    lw t3, 0(t0)
    add a0, a0, t3
    addi t0, t0, 4
    bne t0, t4, sum
    ecall
""", {"a0": 3 * 55})

_COPY_SRC = [(0x01234567 + i * 0x11111111) & M32 for i in range(8)]
_XOR = 0
for _w in _COPY_SRC:
    _XOR ^= _w
MEMCPY = Program("memcpy", """
    li t0, 0x01234567
    li t5, 0x11111111
    li t1, 0
    li t2, 32
fill:
    sw t0, 0(t1)
    add t0, t0, t5
    addi t1, t1, 4
    bne t1, t2, fill
    li t1, 0            # copy 8 words from 0 to 32
copy:
    lw t3, 0(t1)
    sw t3, 32(t1)
    addi t1, t1, 4
    bne t1, t2, copy
    li t1, 0            # checksums: xor of source and of destination
    li a0, 0
    li a1, 0
check:
    lw t3, 0(t1)
    lw t4, 32(t1)
    xor a0, a0, t3
    xor a1, a1, t4
    addi t1, t1, 4
    bne t1, t2, check
    xor a2, a0, a1      # 0 when the copy is exact
    ecall
""", {"a0": _XOR, "a1": _XOR, "a2": 0})

BYTECOPY = Program("bytecopy", _words_to_memory([0x44332211, 0x88776655, 0xCCBBAA99]) + """
    li t1, 1            # copy 9 bytes from address 1 to address 33 (unaligned source)
    li t2, 10
copy:
    lbu t3, 0(t1)
    sb t3, 32(t1)
    addi t1, t1, 1
    bne t1, t2, copy
    lw a0, 32(x0)
    lw a1, 36(x0)
    lw a2, 40(x0)
    ecall
""", {"a0": 0x44332200, "a1": 0x88776655, "a2": 0x0000AA99})   # bytes 22 33 44 55 66 77 88 99 AA land at 33..41


def _sort_program(name, in_order, key, data):
    """Bubble sort of the words 0..4*(n-1); `in_order` branches over the swap when a pair is fine."""
    n = len(data)
    return Program(name, _words_to_memory(data) + f"""
    li s0, {n - 1}
outer:
    li t0, 0
    li t1, {4 * (n - 1)}
inner:
    lw t2, 0(t0)
    lw t3, 4(t0)
    {in_order} t3, t2, next     # t3 >= t2: in order
    sw t3, 0(t0)
    sw t2, 4(t0)
next:
    addi t0, t0, 4
    bne t0, t1, inner
    addi s0, s0, -1
    bnez s0, outer
""" + "".join(f"lw a{i}, {4 * i}(x0)\n" for i in range(n)) + "ecall\n",
                   {f"a{i}": v for i, v in enumerate(sorted(data, key=key))})


_SORT_DATA = [7, M32 - 2, MAX, MIN, M32, 0]    # 7, -3, 2**31-1, -2**31, -1, 0
SORT_SIGNED = _sort_program("sort_signed", "bge", signed, _SORT_DATA)
SORT_UNSIGNED = _sort_program("sort_unsigned", "bgeu", int, _SORT_DATA)

_EDGE = {"t0": MIN, "t1": MAX, "t2": M32, "x0": 0, "t4": 1}
COMPARE_EDGES = Program("compare_edges", """
    li t0, 0x80000000
    li t1, 0x7FFFFFFF
    li t2, -1
    li t3, 0
    li t4, 1
    slt a0, t0, t1      # -2**31 < 2**31-1
    sltu a1, t0, t1     # 2**31 < 2**31-1 (unsigned): false
    slt a2, t2, t3      # -1 < 0
    sltu a3, t2, t3     # 0xFFFFFFFF < 0: false
    slti a4, t3, -1     # 0 < -1: false
    sltiu a5, t3, -1    # 0 < 0xFFFFFFFF: true
    slt a6, t0, t0
    sltiu a7, t4, 1     # 1 < 1: false
    sltiu s2, t3, 1     # seqz: true
    slti s3, t2, 0      # -1 < 0: true
    sltu s4, t3, t2     # 0 < 0xFFFFFFFF
    slt s5, t1, t0      # 2**31-1 < -2**31: false
    ecall
""", {"a0": 1, "a1": 0, "a2": 1, "a3": 0, "a4": 0, "a5": 1, "a6": 0, "a7": 0, "s2": 1, "s3": 1, "s4": 1, "s5": 0})

_BRANCH_PAIRS = [("t0", "t1"), ("t1", "t0"), ("t2", "x0"), ("x0", "t2"), ("t4", "t4")]
_BRANCH_COND = {"beq": lambda a, b: a == b, "bne": lambda a, b: a != b,
                "blt": lambda a, b: signed(a) < signed(b), "bge": lambda a, b: signed(a) >= signed(b),
                "bltu": lambda a, b: a < b, "bgeu": lambda a, b: a >= b}


def _branch_program(branch):
    """Five operand pairs through one branch. Each test shifts a bit into s3: 0 when the branch was
    taken (it skips the `ori`), 1 when it fell through."""
    src = "li t0, 0x80000000\nli t1, 0x7FFFFFFF\nli t2, -1\nli t4, 1\n"
    expected = 0
    for r1, r2 in _BRANCH_PAIRS:
        src += f"slli s3, s3, 1\n{branch} {r1}, {r2}, 8\nori s3, s3, 1\n"
        expected = expected << 1 | (not _BRANCH_COND[branch](_EDGE[r1], _EDGE[r2]))
    return Program(f"branch_{branch}", src + "ecall\n", {"s3": expected})


BRANCHES = [_branch_program(b) for b in _BRANCH_COND]

_V = 0x80000001
SHIFTS = Program("shifts", """
    li t0, 0x80000001
    li t1, 0x7FFFFFFF
    li t2, 0
    li t3, 31
    li t4, 36               # shift amounts use only the low 5 bits: 36 acts as 4
    sll a0, t0, t2
    sll a1, t0, t3
    srl a2, t0, t3
    sra a3, t0, t3
    srl a4, t0, t2
    sra a5, t0, t4
    srl a6, t0, t4
    sra a7, t0, t2
    slli s2, t0, 0
    slli s3, t0, 31
    srli s4, t0, 31
    srai s5, t0, 31
    srai s6, t1, 31
    srai s7, t0, 0
    srli s8, t0, 0
    slli s9, t1, 1
    sra s10, t1, t3
    sll s11, t1, t4
    ecall
""", {"a0": _V, "a1": MIN, "a2": 1, "a3": M32, "a4": _V, "a5": (signed(_V) >> 4) & M32, "a6": _V >> 4,
      "a7": _V, "s2": _V, "s3": MIN, "s4": 1, "s5": M32, "s6": 0, "s7": _V, "s8": _V, "s9": M32 - 1,
      "s10": 0, "s11": (MAX << 4) & M32})

_W = 0x8180FF7F
_B0, _B1, _B2, _B3 = 0x7F, 0xFF, 0x80, 0x81


def _sext(v, bits):
    return (v - (1 << bits) if v >> (bits - 1) else v) & M32


SIGN_EXTENSION = Program("sign_extension", """
    li t0, 0x8180FF7F
    sw t0, 0(x0)
    lb a0, 0(x0)
    lb a1, 1(x0)
    lb a2, 2(x0)
    lb a3, 3(x0)
    lbu a4, 1(x0)
    lbu a5, 3(x0)
    lh a6, 0(x0)
    lh a7, 2(x0)
    lhu s2, 0(x0)
    lhu s3, 2(x0)
    lw s4, 0(x0)
    li t1, 0x1234ABCD
    sb t1, 5(x0)            # byte 1 of word 1
    sh t1, 10(x0)           # upper half of word 2
    sb t1, 15(x0)           # byte 3 of word 3
    lw s5, 4(x0)
    lw s6, 8(x0)
    lw s7, 12(x0)
    li t2, 0x12
    sb t2, 0(x0)            # a store must not touch its neighbours
    li t2, 0xBEEF
    sh t2, 2(x0)
    lw s8, 0(x0)
    ecall
""", {"a0": _B0, "a1": _sext(_B1, 8), "a2": _sext(_B2, 8), "a3": _sext(_B3, 8), "a4": _B1, "a5": _B3,
      "a6": _sext(0xFF7F, 16), "a7": _sext(0x8180, 16), "s2": 0xFF7F, "s3": 0x8180, "s4": _W,
      "s5": 0xCD00, "s6": 0xABCD0000, "s7": 0xCD000000, "s8": 0xBEEFFF12})

JUMPS = Program("jumps", """
    jal ra, f           # 0: ra = 4
    li a1, 7            # 1
    j done              # 2
f:
    li a0, 5            # 3
    ret                 # 4
done:
    auipc t0, 0         # 5: t0 = 20
    addi t0, t0, 17     # 6: 37
    jalr ra, 0(t0)      # 7: target 37 & ~1 = 36 (instruction 9); ra = 32
    li a2, 111          # 8: skipped
    li a3, 9            # 9
    lui a4, 0xABCDE     # 10
    auipc a5, 0xFFFFF   # 11: 44 + 0xFFFFF000
    ecall               # 12
""", {"ra": 32, "a0": 5, "a1": 7, "a2": 0, "a3": 9, "t0": 37, "a4": 0xABCDE000, "a5": 0xFFFFF02C}, retired=12)

ALU = Program("alu", """
    li t0, -1
    li t1, 1
    li t2, 0x12345678
    li t3, 0x80000000
    add a0, t0, t1          # wraps to 0
    sub a1, t3, t1          # wraps to 0x7FFFFFFF
    sub a2, t1, t0
    xor a3, t2, t0
    or a4, t2, t3
    and a5, t2, t0
    addi a6, t3, -1
    xori a7, t2, -1
    ori s2, t1, -2048
    andi s3, t2, 0x7FF
    andi s4, t0, -256
    addi x0, x0, 5          # writes to x0 are ignored
    lui x0, 1
    add s5, x0, x0
    add s6, x0, t1
    lui s7, 0x80000
    lui s8, 0xFFFFF
    addi s9, s8, -1
    ecall
""", {"a0": 0, "a1": MAX, "a2": 2, "a3": 0x12345678 ^ M32, "a4": 0x92345678, "a5": 0x12345678, "a6": MAX,
      "a7": 0x12345678 ^ M32, "s2": 0xFFFFF801, "s3": 0x12345678 & 0x7FF, "s4": 0xFFFFFF00, "s5": 0, "s6": 1,
      "s7": MIN, "s8": 0xFFFFF000, "s9": 0xFFFFEFFF})

SUM_LOOP = Program("sum_loop", """
    li a0, 0
    li t0, 100
loop:
    add a0, a0, t0
    addi t0, t0, -1
    bnez t0, loop
    ecall
""", {"a0": 5050}, retired=2 + 3 * 100 + 1)

# No-ops and the odd encodings: fence, ebreak and a CSR instruction do nothing
NOPS = Program("nops", """
    li a0, 3
    fence
    ebreak
    .word 0x30001073    # csrrw x0, mstatus, x0
    nop
    addi a0, a0, 1
    ecall
""", {"a0": 4}, retired=7)

PROGRAMS = [FIBONACCI, ARRAY_SUM, MEMCPY, BYTECOPY, SORT_SIGNED, SORT_UNSIGNED, COMPARE_EDGES, *BRANCHES,
            SHIFTS, SIGN_EXTENSION, JUMPS, ALU, SUM_LOOP, NOPS]

# runs that stop without an ecall
INFINITE_LOOP = Program("infinite_loop", "loop:\n    addi a0, a0, 1\n    j loop\n", {"a0": 50}, retired=100, max_cycles=100)
ILLEGAL = Program("illegal", "li a0, 1\n.word 0\n", {"a0": 1}, retired=2)
EXTRA = [INFINITE_LOOP, ILLEGAL]
