# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""QuantizedModel -> a readable, self-contained siliconize Python module.

The generated module is ordinary Python (it imports nothing but ``siliconize.SInt/UInt``): its
top function *is* the golden model of the hardware, so ``python -m siliconize <file> --sim``
checks the RTL bit-exactly against it. Only the subset of Python that siliconize compiles today
is used: integer arithmetic, module-level constant lists, unrolled ``for`` loops over
``zip``/``range``, inlined helpers, ``if``, ``min``/``max`` and shifts by constants.
"""

from __future__ import annotations

import inspect
import keyword
import re
from collections import Counter

import numpy as np

from ..types import HWType, signed_width, type_for_range
from .layout import choose_layout
from .quantize import (CELL_FRAC, NORM_FRAC, NORM_GAIN_BITS, SOFTMAX_OUT, QBinary, QConv, QDense, QEmbed, QGather, QLut,
                       QMatMul, QNorm, QPool, QRecurrent, QReindex, QReLU, QRescale, QSoftmax, QuantizedModel)

OUTPUT_MODES = ("both", "logits", "class")


def _fmt_matrix(name: str, rows) -> str:
    width = max(len(str(v)) for row in rows for v in row)
    body = "\n".join("    [" + ", ".join(f"{v:>{width}}" for v in row) + "]," for row in rows)
    return f"{name} = [\n{body}\n]"


def _fmt_list(name: str, values) -> str:
    return f"{name} = [" + ", ".join(str(v) for v in values) + "]"


def _type_name(t) -> str:
    return f"{'SInt' if t.signed else 'UInt'}[{t.width}]"


_DENSE = '''def _dense(xs, weights, biases):
    """int32 accumulators: bias + sum(w * x) for every output channel."""
    accs = []
    for row, bias in zip(weights, biases):
        acc = bias
        for w, x in zip(row, xs):
            acc += w * x
        accs.append(acc)
    return accs'''

_REQUANTIZE = '''def _requantize(accs, multipliers, shifts, lo, hi):
    """acc * M0 * 2**-n, rounded half up, clamped to [lo, hi] (lo = 0 is the ReLU)."""
    out = []
    for acc, m, n in zip(accs, multipliers, shifts):
        y = (acc * m + (1 << (n - 1))) >> n
        out.append(min(max(y, lo), hi))
    return out'''

_RELU = '''def _relu(xs):
    out = []
    for x in xs:
        out.append(max(x, 0))
    return out'''

_ARGMAX = '''def _argmax(xs):
    """Index of the first largest value (same tie rule as numpy/torch argmax)."""
    best = xs[0]
    index = 0
    for i in range(1, len(xs)):
        if xs[i] > best:
            best = xs[i]
            index = i
    return index'''


_ROWS = '''def _rows(xs, weights, biases, rows):
    """_dense on every row of a (rows, features) tensor."""
    width = len(xs) // rows
    accs = []
    for r in range(rows):
        for acc in _dense(xs[r * width:(r + 1) * width], weights, biases):
            accs.append(acc)
    return accs'''

_ADD = '''def _add(xs, ys, ma, mb, shift):
    """(x * Ma + y * Mb + half) >> shift, clamped to int8: two tensors on a common output scale."""
    out = []
    for x, y in zip(xs, ys):
        out.append(min(max((x * ma + y * mb + (1 << (shift - 1))) >> shift, -128), 127))
    return out'''

_MUL = '''def _mul(xs, ys, m, shift):
    """(x * y * M + half) >> shift, clamped to int8."""
    out = []
    for x, y in zip(xs, ys):
        out.append(min(max((x * y * m + (1 << (shift - 1))) >> shift, -128), 127))
    return out'''

_MATMUL = '''def _matmul(a, b, batch, m, k, n, mult, shift):
    """a @ b for (batch, m, k) @ (batch, k, n) int8 tensors: int32 sums, requantized and clamped to int8."""
    out = []
    for z in range(batch):
        for i in range(m):
            for j in range(n):
                acc = 0
                for p in range(k):
                    acc += a[(z * m + i) * k + p] * b[(z * k + p) * n + j]
                out.append(min(max((acc * mult + (1 << (shift - 1))) >> shift, -128), 127))
    return out'''

_TAKE = '''def _take(xs, index):
    """Transpose / slice / concatenate: wiring only, out[j] = xs[index[j]]."""
    out = []
    for i in index:
        out.append(xs[i])
    return out'''

_RESCALE = '''def _rescale(xs, m, shift):
    """An int8 tensor on another scale: (x * M + half) >> shift, clamped."""
    out = []
    for x in xs:
        out.append(min(max((x * m + (1 << (shift - 1))) >> shift, -128), 127))
    return out'''

_EMBED = '''def _embed(ids, table):
    """Token embedding: row table[id] of the ROM for every id."""
    out = []
    for i in ids:
        for v in table[i]:
            out.append(v)
    return out'''

_LUT = '''def _lut(xs, table):
    """Elementwise nonlinearity as a 256-entry table: the entry of every int8 value (index = value + 128)."""
    out = []
    for x in xs:
        out.append(table[x + 128])
    return out'''

_ISQRT = '''def _isqrt(v, bits):
    """floor(sqrt(v)) for v < 4**bits, digit by digit: shifts, compares and subtracts only."""
    root = 0
    for i in range(bits - 1, -1, -1):
        step = 1 << (2 * i)
        if v >= root + step:
            v -= root + step
            root = (root >> 1) + step
        else:
            root = root >> 1
    return root'''

_NORM = '''def _norm(xs, gains, offsets, center, eps, root_min, root_bits, recip, recip_shift, zmax, shift):
    """LayerNorm (center) / RMSNorm of every row of len(gains) int8 values, integers only, requantized to int8.

    d = n * x - sum(x) (centered) or x;  root = sqrt(sum(d * d) + eps);  z = d * sqrt(n) / root with
    one division per row;  y = (z * gain + offset) >> shift.  The clamp of z never acts (|d| <= root).
    """
    n = len(gains)
    out = []
    for r in range(len(xs) // n):
        row = xs[r * n:(r + 1) * n]
        total = 0
        for x in row:
            total += x
        ds = []
        squares = eps
        for x in row:
            d = n * x - total if center else x
            ds.append(d)
            squares += d * d
        inv = recip // max(_isqrt(squares, root_bits), root_min)
        for d, g, b in zip(ds, gains, offsets):
            z = min(max((d * inv + (1 << (recip_shift - 1))) >> recip_shift, -zmax), zmax)
            y = (z * g + b + (1 << (shift - 1))) >> shift
            out.append(min(max(y, -128), 127))
    return out'''

_SOFTMAX = '''def _softmax(xs, table, width, mask):
    """uint8 probabilities of every row of `width` int8 values: table[max - x] is exp(-scale * (max - x)) for every
    int8 difference; entries with mask 1 (the mask repeats down the tensor) are excluded and get probability 0."""
    out = []
    for r in range(len(xs) // width):
        top = -128
        for j in range(width):
            if mask[(r * width + j) % len(mask)] == 0:
                top = max(top, xs[r * width + j])
        es = []
        total = 0
        for j in range(width):
            m = mask[(r * width + j) % len(mask)]
            d = top - xs[r * width + j]
            if m != 0:
                d = 0
            e = table[d] * (1 - m)
            es.append(e)
            total += e
        den = max(total, 1)
        for e in es:
            out.append(min((e * 255 + den // 2) // den, 255))
    return out'''


# (helper source, which stages need it); the order is the order in the generated module
_EXTRA = ((_LUT, lambda s: isinstance(s, QLut)),
          (_ISQRT, lambda s: isinstance(s, QNorm)),
          (_NORM, lambda s: isinstance(s, QNorm)),
          (_SOFTMAX, lambda s: isinstance(s, QSoftmax)))
_EXTRA_GRAPH = ((_ROWS, lambda s: isinstance(s, QDense) and s.rows > 1),
          (_ADD, lambda s: isinstance(s, QBinary) and s.op == "add"),
          (_MUL, lambda s: isinstance(s, QBinary) and s.op == "mul"),
          (_MATMUL, lambda s: isinstance(s, QMatMul)),
          (_TAKE, lambda s: isinstance(s, QReindex)),
          (_RESCALE, lambda s: isinstance(s, QRescale)),
          (_EMBED, lambda s: isinstance(s, QEmbed)))


def _helpers(q: QuantizedModel, ram: frozenset = frozenset(), runtime: bool = False) -> str:
    """The hardware helper functions of the generated module (all inlined by siliconize)."""
    from . import folded as loops

    extras = [src for src, needed in _EXTRA if any(needed(s) for s in q.stages if id(s) not in ram)]
    for kind, fns in ((QNorm, (loops._norm_stats, loops._norm_apply)), (QSoftmax, (loops._softmax_stats, loops._softmax_apply))):
        if any(isinstance(s, kind) and id(s) in ram for s in q.stages):
            extras += [inspect.getsource(fn) for fn in fns]
    for loop, needed in ((loops._lut_loop, lambda s: isinstance(s, QLut)),
                         (loops._add_loop, lambda s: isinstance(s, QBinary) and s.op == "add"),
                         (loops._mul_loop, lambda s: isinstance(s, QBinary) and s.op == "mul"),
                         (loops._rescale_loop, lambda s: isinstance(s, QRescale)),
                         (loops._embed_loop, lambda s: isinstance(s, QEmbed))):
        if any(needed(s) and id(s) in ram for s in q.stages):
            extras.append(inspect.getsource(loop))
    if runtime:
        extras.append(inspect.getsource(loops._dense_rom_rt))
    elif any(isinstance(s, QDense) and id(s) in ram for s in q.stages):
        extras.append(inspect.getsource(loops._dense_rom))
    if any(isinstance(s, QMatMul) and id(s) in ram for s in q.stages):
        extras.append(inspect.getsource(loops._matmul_rom))
    if any(isinstance(s, QGather) for s in q.stages):
        extras.append(inspect.getsource(loops._gather))
    recurrent = [s for s in q.stages if isinstance(s, QRecurrent)]
    if any(id(s) not in ram for s in recurrent):
        extras.append(inspect.getsource(loops._gates))
    for cell in sorted({s.cell for s in recurrent}):
        extras.append(inspect.getsource(getattr(loops, f"_{cell}_unit")))
        extras += [inspect.getsource(getattr(loops, f"_{cell}" + ("_rom" if rom else "")))
                   for rom in (False, True) if any(s.cell == cell and (id(s) in ram) == rom for s in recurrent)]
    extras += [src for src, needed in _EXTRA_GRAPH if any(needed(s) for s in q.stages if id(s) not in ram)]
    if not q.folded:
        return "\n\n\n".join((_DENSE, _REQUANTIZE, _RELU, _ARGMAX, *extras))
    sources = [inspect.getsource(f) for f in (loops._pad, loops._rotate, loops._conv, loops._pool)]
    if _ROWS in extras:                                     # the unrolled Dense helpers, next to the loops
        sources += [_DENSE, _REQUANTIZE]
    return "\n\n".join(sources + [_RELU, _ARGMAX, *extras])


def _fmt_table(name: str, values, per_line: int = 16) -> str:
    width = max(len(str(v)) for v in values)
    rows = [values[i:i + per_line] for i in range(0, len(values), per_line)]
    return f"{name} = [\n" + "\n".join("    " + ", ".join(f"{v:>{width}}" for v in row) + "," for row in rows) + "\n]"


def _vector_stage(stage, k: int, var: str, lines: list, body: list, ram: frozenset = frozenset()) -> str:
    """LayerNorm / RMSNorm / Softmax of a vector: constants and one helper call; returns the new variable."""
    p, new = f"N{k}", f"v{k}"
    if isinstance(stage, QSoftmax):
        lines.append(f"# Softmax over rows of {stage.width}: uint8 probabilities (one step = 1/{SOFTMAX_OUT}); the table holds "
                     f"65535 * exp(-{stage.in_scale:.6g} * k) for every int8 difference k")
        lines.append(_fmt_table(f"{p}_EXP", stage.table))
        lines.append(f"# 1 = excluded from the Softmax (attention mask); the {len(stage.mask) // stage.width} row(s) repeat down the tensor")
        lines.append(_fmt_list(f"{p}_MASK", stage.mask))
        if id(stage) in ram:
            rows = len(stage.in_ranges) // stage.width
            body.append(f"    {p.lower()}s = _softmax_stats({var}, {p}_EXP, {stage.width}, {p}_MASK, {rows})")
            body.append(f"    {new} = _softmax_apply({var}, {p.lower()}s, {p}_EXP, {stage.width}, {p}_MASK, {rows})")
        else:
            body.append(f"    {new} = _softmax({var}, {p}_EXP, {stage.width}, {p}_MASK)")
    else:
        lines.append(f"# {'LayerNorm' if stage.center else 'RMSNorm'}({stage.n}): integer mean/variance/square root, gain and "
                     f"offset like weights, requantized to int8 (one step = {stage.out_scale:.6g})")
        lines.append(_fmt_list(f"{p}_GAINS", stage.gains))
        lines.append(_fmt_list(f"{p}_OFFSETS", stage.offsets))
        args = (stage.center, stage.eps_term, stage.root_min, stage.root_bits, stage.recip, stage.recip_shift,
                stage.zmax, NORM_FRAC + NORM_GAIN_BITS)
        if id(stage) in ram:
            rows = len(stage.in_ranges) // stage.n
            body.append(f"    {p.lower()}s = _norm_stats({var}, {stage.center}, {stage.eps_term}, {stage.root_min}, "
                        f"{stage.root_bits}, {stage.recip}, {stage.n}, {rows})")
            body.append(f"    {new} = _norm_apply({var}, {p.lower()}s, {p}_GAINS, {p}_OFFSETS, {stage.center}, "
                        f"{stage.recip_shift}, {stage.zmax}, {NORM_FRAC + NORM_GAIN_BITS}, {stage.n}, {rows})")
        else:
            body.append(f"    {new} = _norm({var}, {p}_GAINS, {p}_OFFSETS, " + ", ".join(str(a) for a in args) + ")")
    lines.append("")
    return new


def _lut_stage(stage, k: int, var: str, lines: list, body: list, ram: frozenset = frozenset()) -> str:
    """A QLut: its 256-entry table as a constant and the statement that indexes it (a loop over the elements when the
    layout says so)."""
    lines.append(f"# Activation {k}: {stage.op} as a lookup table over the int8 input (index = value + 128); "
                 f"input step {stage.in_scale:.6g}, output step {stage.out_scale:.6g}")
    lines.append(_fmt_table(f"A{k}_TABLE", stage.table))
    lines.append("")
    body.append(f"    a{k} = _lut_loop({var}, A{k}_TABLE, {len(stage.out_ranges)})" if id(stage) in ram else
                f"    a{k} = _lut({var}, A{k}_TABLE)")
    return f"a{k}"


def _gather_stage(stage, k: int, var: str, lines: list, body: list) -> str:
    """A QGather: its index and weight tables and the helper call."""
    lines.append(f"# Resampling {k}: {stage.what}, {'x'.join(map(str, stage.in_shape))} -> {'x'.join(map(str, stage.out_shape))}: "
                 f"every output is a weighted sum (weights sum to {1 << stage.shift}) of constant inputs")
    lines.append(_fmt_matrix(f"R{k}_INDEX", stage.index))
    lines.append(_fmt_matrix(f"R{k}_WEIGHTS", stage.weights))
    lines.append("")
    body.append(f"    r{k} = _gather({var}, R{k}_INDEX, R{k}_WEIGHTS, {stage.shift})")
    return f"r{k}"


def _recurrent_stage(stage, k: int, var: str, lines: list, body: list, rom: bool = False) -> str:
    """A QRecurrent: constants (gate rows over [x_t, h], tables) and the helper call; ``rom``: the gate weights are
    four flat ROM tables (one per gate row kind, layout.py) read by `_lstm_rom` / `_gru_rom`."""
    p, name = f"S{k}", stage.cell.upper()
    lines.append(f"# Recurrent layer {k}: {name}({stage.feats} -> {stage.hid}), {stage.steps} steps"
                 + (", every hidden state" if stage.sequence else ", last hidden state")
                 + f"; h is int8 with step 1/{1 << 7}, gate rows {'i, f, g, o' if stage.cell == 'lstm' else 'r, z, n(x), n(h)'}")
    lines.append(f"# gate row scales: {', '.join(f'{v:.4g}' for v in stage.row_scale)}")
    if rom:
        lines.append("# the weights of each gate row kind, row-major (one ROM each, block RAM)")
        for g in range(4):
            lines.append(_fmt_table(f"{p}_W{g}", [w for row in stage.weights[g * stage.hid:(g + 1) * stage.hid] for w in row]))
        weights = ", ".join(f"{p}_W{g}" for g in range(4))
    else:
        lines.append(_fmt_matrix(f"{p}_WEIGHTS", stage.weights))
        weights = f"{p}_WEIGHTS"
    lines.append(_fmt_list(f"{p}_BIASES", stage.biases))
    lines.append(_fmt_list(f"{p}_MULTIPLIERS", stage.mults))
    for tname, table in stage.tables.items():
        lines.append(f"# {tname} table: input step {stage.scales[tname]:.6g}")
        lines.append(_fmt_table(f"{p}_{tname.upper()}", table))
    lines.append("")
    args = [var, stage.steps, stage.feats, stage.hid, weights, f"{p}_BIASES", f"{p}_MULTIPLIERS", stage.shift,
            *(f"{p}_{t.upper()}" for t in stage.tables)]
    if stage.cell == "lstm":
        args += [CELL_FRAC, stage.cell_max, *stage.cell_requant]
    body.append(f"    s{k} = _{stage.cell}{'_rom' if rom else ''}(" + ", ".join(str(a) for a in args) + ")")
    if not stage.sequence:                     # the loop returns every step; the last one is all that is kept
        body.append(f"    s{k} = s{k}[{(stage.steps - 1) * stage.hid}:]")
    return f"s{k}"


def _graph_stage(stage, srcs: list, n: int, lines: list, ram: frozenset = frozenset()) -> tuple[str, str]:
    """A graph-op stage (Add/Mul/MatMul/Transpose/Slice/Concat/rescale/embedding): its constant tables (appended to
    ``lines``), the name of its result and its statement."""
    new = f"t{n}"
    if isinstance(stage, QBinary):
        what = ("Add" if stage.op == "add" else "Mul") + (" with a constant" if stage.const is not None else "")
        lines.append(f"# Op {n}: {what}, int8 result (one step = {stage.out_scale:.6g})")
        other = srcs[1] if stage.const is None else f"G{n}_CONST"
        if stage.const is not None:
            lines += [f"# the constant as int8 (one step = {stage.const_scale:.6g})", _fmt_list(other, stage.const)]
        loop = id(stage) in ram
        size = f", {len(stage.out_ranges)}" if loop else ""
        call = (f"_add{'_loop' if loop else ''}({srcs[0]}, {other}, {stage.mult_a}, {stage.mult_b}, {stage.shift}{size})"
                if stage.op == "add" else f"_mul{'_loop' if loop else ''}({srcs[0]}, {other}, {stage.mult_a}, {stage.shift}{size})")
    elif isinstance(stage, QMatMul):
        batch, m, k, n_out = stage.dims
        in_ram = id(stage) in ram
        lines.append(f"# Op {n}: MatMul ({batch}, {m}, {k}) @ ({batch}, {k}, {n_out}) of two activations, int8 result "
                     f"(one step = {stage.out_scale:.6g})" + (", one multiply-accumulate per cycle" if in_ram else ""))
        acc = f", {signed_width(-k * 128 * 128, k * 128 * 128)}" if in_ram else ""     # int8 products: the sum's range
        call = (f"_matmul{'_rom' if in_ram else ''}({srcs[0]}, {srcs[1]}, {batch}, {m}, {k}, {n_out}, "
                f"{stage.mult}, {stage.shift}{acc})")
    elif isinstance(stage, QReindex):
        both = " + ".join(srcs)
        if stage.index == list(range(len(stage.index))):
            lines.append(f"# Op {n}: Concat (wiring)" if len(srcs) > 1 else f"# Op {n}: Reshape (wiring)")
            call = both
        else:
            lines += [f"# Op {n}: Transpose / Slice / Concat (wiring only)", _fmt_list(f"G{n}_INDEX", stage.index)]
            call = f"_take({both}, G{n}_INDEX)"
    elif isinstance(stage, QRescale):
        lines.append(f"# Op {n}: rescale to the scale of the other Concat inputs (one step = {stage.out_scale:.6g})")
        call = (f"_rescale_loop({srcs[0]}, {stage.mult}, {stage.shift}, {len(stage.out_ranges)})" if id(stage) in ram else
                f"_rescale({srcs[0]}, {stage.mult}, {stage.shift})")
    else:
        assert isinstance(stage, QEmbed)
        loop = id(stage) in ram
        lines.append(f"# Op {n}: token embedding, a {len(stage.table)} x {len(stage.table[0])} int8 ROM "
                     f"(one step = {stage.out_scale:.6g})")
        lines.append(_fmt_table(f"G{n}_TABLE", [v for row in stage.table for v in row]) if loop else
                     _fmt_matrix(f"G{n}_TABLE", stage.table))
        call = (f"_embed_loop({srcs[0]}, G{n}_TABLE, {len(stage.table[0])}, {len(stage.out_ranges)})" if loop else
                f"_embed({srcs[0]}, G{n}_TABLE)")
    lines.append("")
    return new, f"    {new} = {call}"


def _relu_stage(stage, src: str, uses, names) -> str:
    """A ReLU on its own: in place when nothing else reads the tensor, else into a new name."""
    new = src if uses[stage.src[0]] == 1 else f"u{stage.out}"
    names[stage.out] = new
    return f"    {new} = _relu({src})"


def _dense_unrolled(q: QuantizedModel, stage, idx: int, var: str, lines: list, body: list) -> str:
    """A Dense layer as unrolled sums (constant tables appended to ``lines``, statements to ``body``)."""
    p = f"L{idx}"
    is_out = stage.requant is None
    rows = f" per row of {stage.rows}" if stage.rows > 1 else ""
    what = f"Dense({stage.in_features} -> {stage.out_features}){rows}" + (" + ReLU" if stage.relu else "")
    if is_out:
        lines.append(f"# Layer {idx}: {what}, output layer: int32 accumulators are the logits")
    else:
        lines.append(f"# Layer {idx}: {what}, requantized to int8 (one step = {stage.out_scale:.6g})")
    lines.append(f"# weight scales: {', '.join(f'{s:.4g}' for s in stage.weight_scale) if q.per_channel and not is_out else f'{stage.weight_scale[0]:.6g}'}")
    lines.append(_fmt_matrix(f"{p}_WEIGHTS", stage.weight))
    lines.append(_fmt_list(f"{p}_BIASES", stage.bias))
    if not is_out:
        lines.append(_fmt_list(f"{p}_MULTIPLIERS", [m for m, _ in stage.requant] * stage.rows))
        lines.append(_fmt_list(f"{p}_SHIFTS", [n for _, n in stage.requant] * stage.rows))
    lines.append("")
    new = "logits" if is_out else f"h{idx}"
    dense = f"_dense({var}, {p}_WEIGHTS, {p}_BIASES)" if stage.rows == 1 else \
        f"_rows({var}, {p}_WEIGHTS, {p}_BIASES, {stage.rows})"
    if is_out:
        body.append(f"    {new} = {dense}")
        if stage.relu:
            body.append(f"    {new} = _relu({new})")
    else:
        lo, hi = stage.clamp
        note = "   # ReLU + clamp to int8" if stage.relu else "   # clamp to int8"
        body.append(f"    {new} = _requantize({dense}, "
                    f"{p}_MULTIPLIERS, {p}_SHIFTS, {lo}, {hi}){note}")
    return new


def _dense_ram_stage(q: QuantizedModel, stage, k: int, var: str, lines: list, body: list) -> str:
    """A Dense layer with its weights in a block-RAM ROM (layout.py): one `_dense_rom` loop, `k` numbers the layer."""
    p, new = f"L{k}", f"h{k}"
    is_out = stage.requant is None
    rows = f" per row of {stage.rows}" if stage.rows > 1 else ""
    lines.append(f"# Layer {k}: Dense({stage.in_features} -> {stage.out_features}){rows}" + (" + ReLU" if stage.relu else "")
                 + ", weights in block RAM (one multiply-accumulate per cycle)"
                 + (", output layer: int32 accumulators are the logits" if is_out else
                    f", requantized to int8 (one step = {stage.out_scale:.6g})"))
    lines.append(f"# weight scales: {', '.join(f'{v:.4g}' for v in stage.weight_scale) if q.per_channel and not is_out else f'{stage.weight_scale[0]:.6g}'}")
    lines.append(_fmt_table(f"{p}_WEIGHTS", [int(w) for row in stage.weight for w in row]))
    lines.append(_fmt_list(f"{p}_BIASES", stage.bias))
    if is_out:                                  # the clamp is the accumulator's proven range: it never acts
        shift, mults = 0, [0]
        lo, hi = min(r[0] for r in stage.acc_ranges), max(r[1] for r in stage.acc_ranges)
    else:
        shift = max(n for _, n in stage.requant)     # one shift for the layer, as in the folded layout
        mults = [m << (shift - n) for m, n in stage.requant]
        lo, hi = stage.clamp
        lines.append(_fmt_list(f"{p}_MULTIPLIERS", mults))
    lines.append("")
    mult_arg = f"{p}_MULTIPLIERS" if not is_out else "[0]"
    body.append(f"    {new} = _dense_rom({var}, {p}_WEIGHTS, {p}_BIASES, {mult_arg}, {shift}, {stage.rows}, "
                f"{stage.in_features}, {stage.out_features}, {lo}, {hi}, "
                f"{signed_width(min(r[0] for r in stage.acc_ranges), max(r[1] for r in stage.acc_ranges))})")
    if is_out and stage.relu:
        body.append(f"    {new} = _relu({new})")
    return new


def rt_table_words(stage, k: int) -> dict[str, list[int]]:
    """The run-time tables of Dense layer `k` (`_dense_rt_stage`) with the words this network puts in them: the weights
    (row-major), the int32 biases and, in a hidden layer, the multipliers M0 and the shifts n - 1 of the requantization."""
    t = {f"L{k}_WEIGHTS": [int(w) for row in stage.weight for w in row], f"L{k}_BIASES": [int(b) for b in stage.bias]}
    if stage.requant is not None:
        t[f"L{k}_MULTIPLIERS"] = [m for m, _ in stage.requant]
        t[f"L{k}_SHIFTS"] = [n - 1 for _, n in stage.requant]
    return t


def runtime_tables(q: QuantizedModel) -> dict[str, list[int]]:
    """Every run-time table of the model's module (``runtime_weights=True``) and its words, in the module's order."""
    out, k = {}, 0
    for stage in q.stages:
        if not isinstance(stage, QDense):
            raise ValueError("runtime_weights: only models of Dense layers can load their weights at run time so far "
                             f"(found {type(stage).__name__[1:]})")
        out.update(rt_table_words(stage, k))
        k += 1
    return out


def _dense_rt_stage(q: QuantizedModel, stage, k: int, var: str, lines: list, body: list, tables: dict) -> str:
    """A Dense layer whose weights, biases and requantization are tables loaded at run time: one `_dense_rom_rt` loop.
    The tables' words in the module are this network's (the Python model and the power-up values of the RAMs);
    `tables` collects their types for the module's ``RUNTIME_TABLES``."""
    p, new = f"L{k}", f"h{k}"
    is_out = stage.requant is None
    rows = f" per row of {stage.rows}" if stage.rows > 1 else ""
    lines.append(f"# Layer {k}: Dense({stage.in_features} -> {stage.out_features}){rows}" + (" + ReLU" if stage.relu else "")
                 + ", weights loaded at run time (block RAM, one multiply-accumulate per cycle)"
                 + (", output layer: int32 accumulators are the logits" if is_out else
                    f", requantized to int8 (one step = {stage.out_scale:.6g})"))
    words = rt_table_words(stage, k)
    lines.append(_fmt_table(f"{p}_WEIGHTS", words[f"{p}_WEIGHTS"]))
    lines.append(_fmt_list(f"{p}_BIASES", words[f"{p}_BIASES"]))
    tables[f"{p}_WEIGHTS"], tables[f"{p}_BIASES"] = f"SInt[{q.weight_bits}]", "SInt[32]"
    if not is_out:
        lines.append(_fmt_list(f"{p}_MULTIPLIERS", words[f"{p}_MULTIPLIERS"]))
        lines.append(_fmt_list(f"{p}_SHIFTS", words[f"{p}_SHIFTS"]))
        tables[f"{p}_MULTIPLIERS"], tables[f"{p}_SHIFTS"] = f"UInt[{q.multiplier_bits + 1}]", "UInt[6]"
    lines.append("")
    reach = stage.in_features * 128 * 128       # int8 products; an int32 bias on top
    acc_bits = signed_width(-(1 << 31) - reach, (1 << 31) - 1 + reach)
    # the clamp of an output layer is the accumulator's range: it never acts
    lo, hi = stage.clamp if not is_out else (-(1 << (acc_bits - 1)), (1 << (acc_bits - 1)) - 1)
    mults, shifts = (f"{p}_MULTIPLIERS", f"{p}_SHIFTS") if not is_out else ("[0]", "[0]")
    body.append(f"    {new} = _dense_rom_rt({var}, {p}_WEIGHTS, {p}_BIASES, {mults}, {shifts}, {stage.rows}, "
                f"{stage.in_features}, {stage.out_features}, {lo}, {hi}, {acc_bits}, {int(not is_out)})")
    if is_out and stage.relu:
        body.append(f"    {new} = _relu({new})")
    return new


def _reuse_names(body: list) -> list:
    """The statements `target = call(...)` / `return ...` with a tensor's variable handed to a later tensor once its last
    reader has run. Every variable of the top function is latched by every hardware loop that follows it (the loops
    of a RAM layout are many), so a variable that stays bound for the rest of the function costs registers and compile
    time; a variable that is rebound does not."""
    ident = re.compile(r"\b[a-z][a-z0-9]*\b")
    stmts = [(m.group(1), m.group(2)) if (m := re.match(r"    (\w+) = (.*)", s)) else (None, s) for s in body]
    defined = {t for t, _ in stmts if t}
    last = {}
    for i, (_, rhs) in enumerate(stmts):
        for name in ident.findall(rhs):
            if name in defined:
                last[name] = i
    mapped, free, out = {}, [], []
    for i, (target, rhs) in enumerate(stmts):
        used = {n for n in ident.findall(rhs) if n in defined}
        rhs = ident.sub(lambda m: mapped.get(m.group(0), m.group(0)), rhs)
        free += [mapped.pop(n) for n in sorted(used) if last[n] == i and n in mapped]
        if target is None:
            out.append(rhs)
            continue
        if target not in mapped:
            mapped[target] = free.pop() if free else f"v{len(set(mapped.values()) | set(free))}"
        out.append(f"    {mapped[target]} = {rhs}")
    return out


def _scores(q: QuantizedModel, names: dict) -> str:
    """The variable the class is the argmax of: the int8 input of a final Softmax, else the result."""
    last = q.stages[-1]
    return names[last.src[0]] if isinstance(last, QSoftmax) else names[last.out]


def _stages_unrolled(q: QuantizedModel, lines: list, ram: frozenset, tables: dict | None = None) -> tuple[list, str, str]:
    """Constant tables (appended to ``lines``), the top function's statements (one expression per layer), the
    variable that holds the result and the one the class is the argmax of (differs after a Softmax)."""
    body = []
    uses = Counter(v for stage in q.stages for v in stage.src)
    names = {0: "x"}
    dense_idx = ops = vec = luts = seq = 0
    for stage in q.stages:
        srcs = [names[v] for v in stage.src]
        if isinstance(stage, QReLU):
            body.append(_relu_stage(stage, srcs[0], uses, names))
        elif isinstance(stage, QLut):
            names[stage.out] = _lut_stage(stage, luts, srcs[0], lines, body, ram)
            luts += 1
        elif isinstance(stage, (QNorm, QSoftmax)):
            names[stage.out] = _vector_stage(stage, vec, srcs[0], lines, body, ram)
            vec += 1
        elif isinstance(stage, (QGather, QRecurrent)):
            names[stage.out] = (_gather_stage(stage, seq, srcs[0], lines, body) if isinstance(stage, QGather) else
                                _recurrent_stage(stage, seq, srcs[0], lines, body, id(stage) in ram))
            seq += 1
        elif isinstance(stage, QDense):
            names[stage.out] = (_dense_rt_stage(q, stage, dense_idx, srcs[0], lines, body, tables) if tables is not None else
                                (_dense_ram_stage if id(stage) in ram else _dense_unrolled)(
                                    q, stage, dense_idx, srcs[0], lines, body))
            dense_idx += 1
        else:
            ops += 1
            names[stage.out], statement = _graph_stage(stage, srcs, ops, lines, ram)
            body.append(statement)
    return body, names[q.stages[-1].out], _scores(q, names)


def _stages_folded(q: QuantizedModel, lines: list, ram: frozenset) -> tuple[list, str, str]:
    """The folded layout: one hardware-loop helper call per layer (see the module docstring)."""
    body = []
    uses = Counter(v for stage in q.stages for v in stage.src)
    names = {0: "x"}
    idx = ops = vec = luts = seq = 0
    for stage in q.stages:
        srcs = [names[v] for v in stage.src]
        var = srcs[0]
        if isinstance(stage, QReLU):
            body.append(_relu_stage(stage, var, uses, names))
            continue
        if isinstance(stage, QLut):
            names[stage.out] = _lut_stage(stage, luts, var, lines, body, ram)
            luts += 1
            continue
        if isinstance(stage, (QNorm, QSoftmax)):
            names[stage.out] = _vector_stage(stage, vec, var, lines, body, ram)
            vec += 1
            continue
        if isinstance(stage, (QGather, QRecurrent)):
            names[stage.out] = (_gather_stage(stage, seq, var, lines, body) if isinstance(stage, QGather) else
                                _recurrent_stage(stage, seq, var, lines, body, id(stage) in ram))
            seq += 1
            continue
        if not isinstance(stage, (QPool, QConv, QDense)):
            ops += 1
            names[stage.out], statement = _graph_stage(stage, srcs, ops, lines, ram)
            body.append(statement)
            continue
        if isinstance(stage, QDense) and (stage.rows > 1 or id(stage) in ram):     # per-row Dense: unrolled sums or the ROM loop
            names[stage.out] = (_dense_ram_stage if id(stage) in ram else _dense_unrolled)(q, stage, idx, var, lines, body)
            idx += 1
            continue
        new = f"h{idx}"
        names[stage.out] = new
        if isinstance(stage, QPool):
            c, h, w = stage.in_shape
            lines.append(f"# Layer {idx}: {stage.kind.capitalize()}Pool({stage.size[0]}x{stage.size[1]}"
                         + (f", stride {stage.stride[0]}x{stage.stride[1]}" if stage.stride != stage.size else "") + ")")
            body.append(f"    {new} = _pool({var}, {c}, {h}, {w}, {stage.size[0]}, {stage.size[1]}, "
                        f"{stage.stride[0]}, {stage.stride[1]}, {stage.kind == 'max'})")
            lines.append("")
            idx += 1
            continue
        p = f"L{idx}"
        is_out = stage.requant is None
        if isinstance(stage, QConv):
            c, h, w = stage.in_shape
            kh, kw = stage.kernel
            ph, pw = stage.padding
            what = (f"Conv2D({c} -> {stage.out_shape[0]}, {kh}x{kw}"
                    + (f", stride {stage.stride[0]}x{stage.stride[1]}" if stage.stride != (1, 1) else "")
                    + (f", padding {ph}x{pw}" if (ph, pw) != (0, 0) else "")
                    + (f", dilation {stage.dilation[0]}x{stage.dilation[1]}" if stage.dilation != (1, 1) else "")
                    + (f", {stage.groups} groups" if stage.groups != 1 else "") + ")")
            eh, ew = (kh - 1) * stage.dilation[0] + 1, (kw - 1) * stage.dilation[1] + 1
            unstored = 2 * ph < eh and 2 * pw < ew       # the padding is not stored (a window larger than twice it)
            geom = (c, stage.out_shape[0], *((h, w) if unstored else (h + 2 * ph, w + 2 * pw)), kh, kw, *stage.stride)
            extra = (f"{stage.groups}, {stage.dilation[0]}, {stage.dilation[1]}, "
                     + (f"{ph}, {pw}" if unstored else "0, 0"))                  # groups, dh, dw, ph, pw
        else:
            what = f"Dense({stage.in_features} -> {stage.out_features})"
            geom = (stage.in_features, stage.out_features, 1, 1, 1, 1, 1, 1)
            extra = "1, 1, 1, 0, 0"
        what += " + ReLU" if stage.relu else ""
        lines.append(f"# Layer {idx}: {what}" + (", output layer: int32 accumulators are the logits" if is_out else
                     f", requantized to int8 (one step = {stage.out_scale:.6g})"))
        lines.append(f"# weight scales: {', '.join(f'{v:.4g}' for v in stage.weight_scale) if q.per_channel and not is_out else f'{stage.weight_scale[0]:.6g}'}")
        lines.append(_fmt_matrix(f"{p}_WEIGHTS", stage.weight))
        lines.append(_fmt_list(f"{p}_BIASES", stage.bias))
        if is_out:
            shift, lo, hi, mults = 0, 0, 0, [0]
        else:
            # one shift for the layer: M0 * 2**(n_max - n) >> n_max is exactly M0 >> n
            shift = max(n for _, n in stage.requant)
            mults = [m << (shift - n) for m, n in stage.requant]
            lo, hi = stage.clamp
            lines.append(_fmt_list(f"{p}_MULTIPLIERS", mults))
        lines.append("")
        src = var
        if isinstance(stage, QConv) and (ph, pw) != (0, 0) and not unstored:
            body.append(f"    {new} = _pad({var}, {c}, {h}, {w}, {ph}, {pw})")
            src = new
        body.append(f"    {new} = _conv({src}, {p}_WEIGHTS, {p}_BIASES, {p}_MULTIPLIERS, {shift}, "
                    + ", ".join(str(g) for g in geom) + f", {lo}, {hi}, {extra})" if not is_out else
                    f"    {new} = _conv({src}, {p}_WEIGHTS, {p}_BIASES, [0], 0, "
                    + ", ".join(str(g) for g in geom) + f", 0, 0, {extra})")
        idx += 1
        if is_out and stage.relu:
            body.append(f"    {new} = _relu({new})")
    return body, names[q.stages[-1].out], _scores(q, names)


def generate_source(q: QuantizedModel, top_name: str, outputs: str = "both", **kwargs) -> str:
    """Generate the module text, with output port types exactly as siliconize will compute them.

    The source is rendered once with widths from the quantizer's own interval analysis, then
    compiled with siliconize; the return annotation is replaced by the compiler's exact types.
    (The quantizer's interval analysis can be a bit wider than the compiler's exact ranges.)
    """
    import tempfile
    from pathlib import Path

    from ..frontend import compile_file

    src = _render(q, top_name, outputs, None, **kwargs)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{top_name}.py"
        path.write_text(src)
        graph, _ = compile_file(path, top_name, {"clock": 50} if kwargs.get("runtime_weights") else None)   # (run-time tables are scheduled; only the types are read)
    exact = [node.type for _, node, _ in graph.outputs]   # the logits' types (per port), then the class
    return _render(q, top_name, outputs, exact, **kwargs)


def _render(q: QuantizedModel, top_name: str, outputs: str, out_types, title: str | None = None,
            report: str | None = None, examples=None, class_names=None, device: str | None = None, min_ram: int = 0,
            runtime_weights: bool = False) -> str:
    """Render the module text (``out_types``: exact output types, or None to estimate them).

    ``outputs``: ``"both"`` (logits then class index, default), ``"logits"`` or ``"class"``.
    ``report``: free text (e.g. an accuracy table) placed in the module docstring.
    ``examples``: optional ``(features_float, labels)`` embedded for the ``__main__`` demo.
    ``device``: the target device (siliconize.scheduling.DEVICES), which decides where large layers keep their
    weights (layout.py); the default is the largest known device.
    """
    if outputs not in OUTPUT_MODES:
        raise ValueError(f"outputs must be one of {OUTPUT_MODES}")
    if not top_name.isidentifier() or keyword.iskeyword(top_name) or top_name.startswith("_"):
        raise ValueError(f"{top_name!r} is not a valid public function name")
    g = q.float_graph
    n_in, n_out = q.in_features, q.out_features
    if class_names is None:
        class_names = g.class_names
    title = title or f"{n_in}-input classifier"
    ids = q.input_ids is not None
    id_type = _type_name(type_for_range(0, q.input_ids - 1)) if ids else None
    params = f"x: Array[{id_type if ids else 'SInt[8]'}, {n_in}]"
    if runtime_weights:
        runtime_tables(q)                      # refuses a model that has other stages than Dense
    layout = choose_layout(q, device, min_ram)

    # -- docstring -----------------------------------------------------------------------
    out_desc = {
        "both": f"{n_out} integer logits, then the class index",
        "logits": f"{n_out} integer logits",
        "class": "the class index",
    }[outputs]
    doc = [
        f"{title}: generated by siliconize.ml from a {g.source} model. Do not edit by hand.",
        "",
        f"Model     : {g.summary()}",
    ]
    doc += [f"            ({note})" for note in g.notes]
    doc += [
        (f"Inputs    : x, {n_in} token ids below {q.input_ids} (ports x_0..x_{n_in - 1})" if ids else
         f"Inputs    : x, {n_in} int8 values (ports x_0..x_{n_in - 1}); x[i] = clamp(floor(feature_i / INPUT_SCALE + 1/2), -128, 127)"),
        f"Outputs   : {out_desc}. A logit's real value is LOGIT_SCALE * logit;",
        "            the class is the index of the first largest logit.",
        f"Arithmetic: int{q.weight_bits} weights ({'per-output-channel' if q.per_channel else 'per-tensor'} scales in hidden layers,",
        "            per-tensor in the output layer), int32 biases, exact accumulation,",
        f"            requantization acc * M0 >> n ({q.multiplier_bits}-bit M0, round half up), ReLU = max(0, x).",
        "Multipliers: plain `*` by constants; the siliconize compiler turns each into shifts and adds (LUTs) or a DSP block.",
    ] + (["Weights   : loaded at run time over the board link (RUNTIME_TABLES): one bitstream serves every network of this shape;",
          "            the words below are this network's (QuantizedModel.load_weights writes them to a board)."] if runtime_weights else
         [f"Layout    : {layout.summary()}"] if layout.ram_layers else []) + ([
        "Tables    : each nonlinearity is a 256-entry int8 lookup table, exact for every int8 input (index = value + 128).",
    ] if any(isinstance(s, QLut) for s in q.stages) else []) + ([
        "Norm/Softmax: integer only (integer square root and divisions, a 256-entry exp table); the class is the argmax of the",
        "            int8 values before a final Softmax, whose uint8 outputs (one step = 1/255) are the probabilities.",
    ] if any(isinstance(s, (QNorm, QSoftmax)) for s in q.stages) else []) + ([
        "Graph ops : Add/Mul (two activations or a constant) and MatMul requantize to int8; Transpose/Slice/Concat/Reshape",
        "            are wiring; an embedding is an int8 ROM indexed by the integer input.",
    ] if g.is_dag else []) + [
        "",
        "The top function below is the hardware *and* its golden model:",
        f"    python -m siliconize <this file> --lint --sim --synth spartan6",
    ]
    if report:
        doc += [""] + report.rstrip().splitlines()
    lines = ['"""' + "\n".join(doc).replace('"""', "'''") + '\n"""', "", "from siliconize import Array, SInt, UInt", ""]
    if not ids:
        lines.append(f"INPUT_SCALE = {q.input_scale!r}   # real feature value of one input step (host side only)")
    lines.append(f"LOGIT_SCALE = {q.logit_scale!r}   # real logit value of one output step")
    if class_names is not None:
        lines.append("CLASS_NAMES = " + repr(list(class_names)))
    lines.append("")

    # -- constants + the body of the top function ------------------------------------------
    tables = {} if runtime_weights else None
    body, var, scores = (_stages_folded if q.folded else _stages_unrolled)(q, lines, layout.ram_layers,
                                                                         *([tables] if runtime_weights else []))
    if runtime_weights:
        lines.append("RUNTIME_TABLES = {" + ", ".join(f'"{n}": {t}' for n, t in tables.items()) + "}   # loaded at run time (siliconize.memory)")
        lines.append("")

    class_type = type_for_range(0, max(n_out - 1, 0))
    # one element type for the whole logit array: the widest of the per-logit types
    logit_types = out_types[:n_out] if out_types is not None and outputs != "class" else \
        [type_for_range(lo, hi) for lo, hi in q.logit_ranges]
    logit_type = HWType(max(t.width for t in logit_types), any(t.signed for t in logit_types))
    rets, types = [], []
    if outputs in ("both", "logits"):
        rets.append(var)                       # the logits, one array port per class
        types.append(f"Array[{_type_name(logit_type)}, {n_out}]")
    if outputs in ("both", "class"):
        rets.append(f"_argmax({scores})")
        types.append(_type_name(class_type))
    ret_ann = types[0] if len(types) == 1 else "tuple[" + ", ".join(types) + "]"

    lines += ["", _helpers(q, layout.ram_layers, runtime_weights).strip("\n")]
    lines.append("")
    lines.append("")
    lines.append(f"def {top_name}({params}) -> {ret_ann}:")
    body.append("    return " + ", ".join(rets))
    if layout.ram_layers and g.is_dag:         # a graph keeps many tensors alive otherwise (see _reuse_names)
        body = _reuse_names(body)
    lines += body

    # -- host-side helpers (plain Python, never hardware) ---------------------------------
    class_expr = {"both": "out[1]", "class": "out", "logits": "max(range(len(out)), key=lambda j: (out[j], -j))"}[outputs]
    lines += [
        "",
        "",
        "def quantize_input(features):",
        '    """Host side: token ids -> the ids the hardware takes."""' if ids else
        '    """Host side: float features -> the int8 values the hardware takes."""',
        "    return [int(f) for f in features]" if ids else
        "    return [min(max(int((f / INPUT_SCALE + 0.5) // 1), -128), 127) for f in features]",
        "",
        "",
        "def predict(features):",
        '    """Host side: float features -> class index, through the integer model above."""',
        f"    out = {top_name}(quantize_input(features))",
        f"    return {class_expr}",
    ]
    if examples is not None:
        xs, ys = examples
        xs = np.asarray(xs, dtype=np.float64)
        ys = [int(v) for v in np.asarray(ys).reshape(-1)]
        lines += ["", "", "# Held-out examples (float features, label) for the demo below; not hardware."]
        lines.append("EXAMPLES = [\n" + "\n".join(
            "    ([" + ", ".join(repr(float(v)) for v in row) + f"], {y})," for row, y in zip(xs, ys)) + "\n]")
    lines += ["", "", 'if __name__ == "__main__":']
    if examples is not None:
        show = "CLASS_NAMES[c]" if class_names is not None else "c"
        lines += [
            "    correct = 0",
            "    for i, (features, label) in enumerate(EXAMPLES):",
            "        q = quantize_input(features)",
            f"        out = {top_name}(q)",
            "        c = predict(features)",
            "        correct += c == label",
            "        if i < 5:",
            f"            print(f\"{{features}} -> int8 {{q}} -> {{out}} -> class {{{show}}} (label {{label}})\")",
            "    print(f\"integer model accuracy on {len(EXAMPLES)} held-out examples: {correct / len(EXAMPLES):.3f}\")",
        ]
    else:
        lines += [f"    print({top_name}([0] * {n_in}))"]
    return "\n".join(lines) + "\n"
