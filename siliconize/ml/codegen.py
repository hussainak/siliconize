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

import numpy as np

from ..types import HWType, type_for_range
from .quantize import QConv, QDense, QPool, QReLU, QuantizedModel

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


def _helpers(folded: bool = False) -> str:
    """The hardware helper functions of the generated module (all inlined by siliconize)."""
    if not folded:
        return "\n\n\n".join((_DENSE, _REQUANTIZE, _RELU, _ARGMAX))
    from . import folded as loops

    sources = [inspect.getsource(f) for f in (loops._pad, loops._rotate, loops._conv, loops._pool)]
    return "\n\n".join(sources + [_RELU, _ARGMAX])


def _stages_unrolled(q: QuantizedModel, lines: list) -> tuple[list, str]:
    """Constant tables (appended to ``lines``) and the top function's statements, one expression per layer."""
    body = []
    var = "x"
    dense_idx = 0
    for stage in q.stages:
        if isinstance(stage, QReLU):
            body.append(f"    {var} = _relu({var})")
            continue
        assert isinstance(stage, QDense)
        p = f"L{dense_idx}"
        is_out = stage.requant is None
        what = f"Dense({stage.in_features} -> {stage.out_features})" + (" + ReLU" if stage.relu else "")
        if is_out:
            lines.append(f"# Layer {dense_idx}: {what}, output layer: int32 accumulators are the logits")
        else:
            lines.append(f"# Layer {dense_idx}: {what}, requantized to int8 (one step = {stage.out_scale:.6g})")
        lines.append(f"# weight scales: {', '.join(f'{s:.4g}' for s in stage.weight_scale) if q.per_channel and not is_out else f'{stage.weight_scale[0]:.6g}'}")
        lines.append(_fmt_matrix(f"{p}_WEIGHTS", stage.weight))
        lines.append(_fmt_list(f"{p}_BIASES", stage.bias))
        if not is_out:
            lines.append(_fmt_list(f"{p}_MULTIPLIERS", [m for m, _ in stage.requant]))
            lines.append(_fmt_list(f"{p}_SHIFTS", [n for _, n in stage.requant]))
        lines.append("")
        new = "logits" if is_out else f"h{dense_idx}"
        if is_out:
            body.append(f"    {new} = _dense({var}, {p}_WEIGHTS, {p}_BIASES)")
            if stage.relu:
                body.append(f"    {new} = _relu({new})")
        else:
            lo, hi = stage.clamp
            note = "   # ReLU + clamp to int8" if stage.relu else "   # clamp to int8"
            body.append(f"    {new} = _requantize(_dense({var}, {p}_WEIGHTS, {p}_BIASES), "
                        f"{p}_MULTIPLIERS, {p}_SHIFTS, {lo}, {hi}){note}")
        var = new
        dense_idx += 1
    return body, var


def _stages_folded(q: QuantizedModel, lines: list) -> tuple[list, str]:
    """The folded layout: one hardware-loop helper call per layer (see the module docstring)."""
    body = []
    var = "x"
    idx = 0
    for stage in q.stages:
        if isinstance(stage, QReLU):
            body.append(f"    {var} = _relu({var})")
            continue
        new = f"h{idx}"
        if isinstance(stage, QPool):
            c, h, w = stage.in_shape
            lines.append(f"# Layer {idx}: {stage.kind.capitalize()}Pool({stage.size[0]}x{stage.size[1]}"
                         + (f", stride {stage.stride[0]}x{stage.stride[1]}" if stage.stride != stage.size else "") + ")")
            body.append(f"    {new} = _pool({var}, {c}, {h}, {w}, {stage.size[0]}, {stage.size[1]}, "
                        f"{stage.stride[0]}, {stage.stride[1]}, {stage.kind == 'max'})")
            lines.append("")
            var = new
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
                    + (f", padding {ph}x{pw}" if (ph, pw) != (0, 0) else "") + ")")
            geom = (c, stage.out_shape[0], h + 2 * ph, w + 2 * pw, kh, kw, *stage.stride)
        else:
            what = f"Dense({stage.in_features} -> {stage.out_features})"
            geom = (stage.in_features, stage.out_features, 1, 1, 1, 1, 1, 1)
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
        if isinstance(stage, QConv) and (ph, pw) != (0, 0):
            body.append(f"    {new} = _pad({var}, {c}, {h}, {w}, {ph}, {pw})")
            src = new
        body.append(f"    {new} = _conv({src}, {p}_WEIGHTS, {p}_BIASES, {p}_MULTIPLIERS, {shift}, "
                    + ", ".join(str(g) for g in geom) + f", {lo}, {hi})" if not is_out else
                    f"    {new} = _conv({src}, {p}_WEIGHTS, {p}_BIASES, [0], 0, "
                    + ", ".join(str(g) for g in geom) + ", 0, 0)")
        var = new
        idx += 1
        if is_out:
            if stage.relu:
                body.append(f"    {new} = _relu({new})")
            var = new
    return body, var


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
        graph, _ = compile_file(path, top_name)
    exact = [node.type for _, node, _ in graph.outputs]   # the logits' types (per port), then the class
    return _render(q, top_name, outputs, exact, **kwargs)


def _render(q: QuantizedModel, top_name: str, outputs: str, out_types, title: str | None = None,
            report: str | None = None, examples=None, class_names=None) -> str:
    """Render the module text (``out_types``: exact output types, or None to estimate them).

    ``outputs``: ``"both"`` (logits then class index, default), ``"logits"`` or ``"class"``.
    ``report``: free text (e.g. an accuracy table) placed in the module docstring.
    ``examples``: optional ``(features_float, labels)`` embedded for the ``__main__`` demo.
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
    params = f"x: Array[SInt[8], {n_in}]"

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
        f"Inputs    : x, {n_in} int8 values (ports x_0..x_{n_in - 1}); x[i] = clamp(floor(feature_i / INPUT_SCALE + 1/2), -128, 127)",
        f"Outputs   : {out_desc}. A logit's real value is LOGIT_SCALE * logit;",
        "            the class is the index of the first largest logit.",
        f"Arithmetic: int8 weights ({'per-output-channel' if q.per_channel else 'per-tensor'} scales in hidden layers,",
        "            per-tensor in the output layer), int32 biases, exact accumulation,",
        f"            requantization acc * M0 >> n ({q.multiplier_bits}-bit M0, round half up), ReLU = max(0, x).",
        "Multipliers: plain `*` by constants; the siliconize compiler turns each into shifts and adds (LUTs) or a DSP block.",
        "",
        "The top function below is the hardware *and* its golden model:",
        f"    python -m siliconize <this file> --lint --sim --synth spartan6",
    ]
    if report:
        doc += [""] + report.rstrip().splitlines()
    lines = ['"""' + "\n".join(doc).replace('"""', "'''") + '\n"""', "", "from siliconize import Array, SInt, UInt", ""]
    lines.append(f"INPUT_SCALE = {q.input_scale!r}   # real feature value of one input step (host side only)")
    lines.append(f"LOGIT_SCALE = {q.logit_scale!r}   # real logit value of one output step")
    if class_names is not None:
        lines.append("CLASS_NAMES = " + repr(list(class_names)))
    lines.append("")

    # -- constants + the body of the top function ------------------------------------------
    body, var = (_stages_folded if q.folded else _stages_unrolled)(q, lines)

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
        rets.append(f"_argmax({var})")
        types.append(_type_name(class_type))
    ret_ann = types[0] if len(types) == 1 else "tuple[" + ", ".join(types) + "]"

    lines += ["", _helpers(q.folded).strip("\n")]
    lines.append("")
    lines.append("")
    lines.append(f"def {top_name}({params}) -> {ret_ann}:")
    body.append("    return " + ", ".join(rets))
    lines += body

    # -- host-side helpers (plain Python, never hardware) ---------------------------------
    class_expr = {"both": "out[1]", "class": "out", "logits": "max(range(len(out)), key=lambda j: (out[j], -j))"}[outputs]
    lines += [
        "",
        "",
        "def quantize_input(features):",
        '    """Host side: float features -> the int8 values the hardware takes."""',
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
