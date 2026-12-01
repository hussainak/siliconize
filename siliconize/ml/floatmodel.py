# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Float inference (M14.7): a model imported with ``weight_format="float16" | "bfloat16" | "float32"`` keeps its
weights *and* activations in that IEEE format instead of int8 quantization (opt-in, never chosen automatically).

The generated module is an ordinary siliconize program over ``Float16`` / ``BFloat16`` / ``Float32`` ports, so the whole
verification chain (Python = IR = RTL) applies unchanged. The arithmetic is fixed, because the generated Python is the
golden model:

* every weight and bias is rounded once to the format (nearest, ties to even);
* Dense / Conv: ``acc = bias``; then for every tap in order (Dense: input 0, 1, ...; Conv: input channel, kernel row,
  kernel column) ``acc = acc + w * x``: the product is rounded, then the sum is rounded (no fused multiply-add, no wider
  accumulator); a convolution skips the taps that fall in the zero padding;
* ReLU is ``x if x > 0 else 0`` (a NaN gives 0), max pooling keeps the first of equal values, average pooling is the sum of
  the window (left to right) times the rounded reciprocal of the window size, Add is a rounded sum;
* the class is the first largest logit.

:meth:`FloatModel.forward` repeats this in NumPy (exact: operations are done in float64, which holds every product
and almost every sum of the narrow formats exactly, and rounded to the format by :func:`round_to`); the tests check it
against the generated module run as Python.
"""

from __future__ import annotations

import copy
import inspect
import keyword
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..types import type_for_range
from . import folded as loops
from .graph import (ALIASES, Add, Argmax, AvgPool, Conv2D, Dense, MaxPool, ModelGraph, ReLU, UnsupportedLayer)

# name -> (exponent bits, stored mantissa bits, type name in the generated module)
FORMATS = {"float16": (5, 10, "Float16"), "bfloat16": (8, 7, "BFloat16"), "float32": (8, 23, "Float32")}
OUTPUT_MODES = ("both", "logits", "class")
SUPPORTED = (Dense, Conv2D, MaxPool, AvgPool, ReLU, Add, Argmax, *ALIASES)


# LUTs of one float adder and multiplier on its own (Yosys synth_xilinx, Spartan-6, LUT1..LUT6 cells: docs/FLOAT.md,
# bfloat16 from scripts/float_cost.py) and the DSP48A1 blocks of a multiplier. The rest is fitted to the whole generated
# designs (Yosys, Mojo V3 flow at 50 MHz, docs/ML.md "Float inference": Iris 2,231 / 1,902 / 4,898 LUTs in float16 / bfloat16 / float32, the digits CNN 3,794 as loops,
# 10,418 with the pooling unrolled): "loop" is the control and pipeline registers of one hardware loop beyond its
# operators (`folded._fconv` / `_fpool`: counters, addresses, RAM ports), "cmp" one unrolled pooling comparison
# including the multiplexing of its operands out of a RAM tensor, "input" an input port of a loop that reads them.
# The digits CNN is float16 only. Other families use the Spartan-6 figures. These are estimates for
# the layout decision; the board flow (`--board`) measures the real design.
FLOAT_COST = {"float16": {"add": 302, "mul": 238, "dsp": 1, "cmp": 90, "loop": 900, "input": 12},
              "bfloat16": {"add": 263, "mul": 213, "dsp": 1, "cmp": 90, "loop": 700, "input": 12},
              "float32": {"add": 670, "mul": 650, "dsp": 4, "cmp": 160, "loop": 1700, "input": 24}}


class ModelDoesNotFit(ValueError):
    """The float model does not fit the device (reported, never worked around by changing the format)."""


def check_format(weight_format: str) -> tuple:
    if weight_format not in FORMATS:
        raise ValueError(f"weight_format must be one of {', '.join(FORMATS)}, got {weight_format!r}")
    return FORMATS[weight_format]


def round_to(x, e: int, m: int):
    """``x`` (float64, any shape) rounded to the nearest value of the format with ``e`` exponent and ``m`` mantissa
    bits, ties to even, subnormals included, overflow to infinity (NaN stays NaN)."""
    x = np.asarray(x, dtype=np.float64)
    bias = (1 << (e - 1)) - 1
    with np.errstate(all="ignore"):
        _, ex = np.frexp(np.abs(x))                    # |x| = f * 2**ex, f in [0.5, 1)
        quantum = np.ldexp(1.0, np.maximum(ex - 1, 1 - bias) - m)
        y = np.rint(x / quantum) * quantum
        return np.where(np.abs(y) > (2.0 - 2.0 ** -m) * 2.0 ** bias, np.copysign(np.inf, x), y)


def literal(v: float, e: int, m: int) -> str:
    """The shortest decimal that rounds (through float64, like the compiler's literals) to the format value ``v``."""
    if not np.isfinite(v):
        raise UnsupportedLayer(f"a weight is {v}: not finite in the chosen float format (the value overflows it)")
    for digits in range(1, 18):
        s = f"{v:.{digits}g}"
        if float(round_to(float(s), e, m)) == v:
            return s if ("." in s or "e" in s or "n" in s) else s + ".0"
    return repr(float(v))


# -- the hardware helpers of the generated module (T is the format's type name) -------------------------------------
_DENSE = '''def _dense(xs, weights, biases):
    """bias + sum(w * x) for every output: products and sums rounded to {T}, inputs in order."""
    outs = []
    for row, bias in zip(weights, biases):
        acc = {T}(bias)
        for w, x in zip(row, xs):
            acc = acc + w * x
        outs.append(acc)
    return outs'''

_CONV = '''def _conv(x, weights, biases, cin, h, w, kh, kw, sh, sw, ph, pw):
    """Conv2D of a (cin, h, w) map into (cout, oh, ow): bias + sum(w * x) over (channel, row, column) in order;
    the taps in the zero padding are skipped."""
    out = []
    for o in range(len(weights)):
        for r in range((h + 2 * ph - kh) // sh + 1):
            for c in range((w + 2 * pw - kw) // sw + 1):
                acc = {T}(biases[o])
                for ci in range(cin):
                    for dy in range(kh):
                        for dx in range(kw):
                            y = r * sh + dy - ph
                            z = c * sw + dx - pw
                            if 0 <= y < h and 0 <= z < w:
                                acc = acc + weights[o][(ci * kh + dy) * kw + dx] * x[(ci * h + y) * w + z]
                out.append(acc)
    return out'''

_MAXPOOL = '''def _maxpool(x, c, h, w, kh, kw, sh, sw):
    """Maximum of every window (the first of equal values)."""
    out = []
    for p in range(c):
        for r in range((h - kh) // sh + 1):
            for q in range((w - kw) // sw + 1):
                best = x[(p * h + r * sh) * w + q * sw]
                for dy in range(kh):
                    for dx in range(kw):
                        if dy > 0 or dx > 0:
                            v = x[(p * h + r * sh + dy) * w + q * sw + dx]
                            if v > best:
                                best = v
                out.append(best)
    return out'''

_AVGPOOL = '''def _avgpool(x, c, h, w, kh, kw, sh, sw, inv):
    """Sum of every window (left to right) times inv = 1 / (kh * kw) rounded to {T}."""
    out = []
    for p in range(c):
        for r in range((h - kh) // sh + 1):
            for q in range((w - kw) // sw + 1):
                acc = x[(p * h + r * sh) * w + q * sw]
                for dy in range(kh):
                    for dx in range(kw):
                        if dy > 0 or dx > 0:
                            acc = acc + x[(p * h + r * sh + dy) * w + q * sw + dx]
                out.append(acc * inv)
    return out'''

_RELU = '''def _relu(xs):
    out = []
    for x in xs:
        out.append(x if x > 0.0 else {T}(0.0))
    return out'''

_ADD = '''def _add(xs, ys):
    out = []
    for x, y in zip(xs, ys):
        out.append(x + y)
    return out'''

_ADD_CONST = '''def _add_const(xs, consts):
    out = []
    for x, c in zip(xs, consts):
        out.append(x + c)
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


@dataclass
class FloatModel:
    """A model whose weights and activations are floats of one format; see the module docstring for the arithmetic."""

    float_graph: ModelGraph            # the original float64 graph (importer reference)
    weight_format: str
    layers: list                       # the graph's layers with weights, biases and constants rounded to the format
    in_features: int
    argmax: bool
    classes: list | None = field(default=None)

    # -- properties ------------------------------------------------------------------------
    @property
    def e(self) -> int:
        return FORMATS[self.weight_format][0]

    @property
    def m(self) -> int:
        return FORMATS[self.weight_format][1]

    @property
    def type_name(self) -> str:
        return FORMATS[self.weight_format][2]

    @property
    def weight_bits(self) -> int:
        return 1 + self.e + self.m

    @property
    def out_features(self) -> int:
        return self.float_graph.out_features

    @property
    def n_weights(self) -> int:
        return sum(l.weight.size for l in self.layers if isinstance(l, (Dense, Conv2D)))

    def rnd(self, x):
        return round_to(x, self.e, self.m)

    # -- the reference (NumPy) -----------------------------------------------------------------------
    def forward(self, x) -> np.ndarray:
        """Logits (as float64 values of the format) of float features ``(N, in)`` or ``(in,)``; the features are
        rounded to the format first (the module's ports take that format)."""
        x = np.asarray(x, dtype=np.float64)
        single = x.ndim == 1
        env = [self.rnd(np.atleast_2d(x))]
        graph = self.float_graph
        for i, layer in enumerate(self.layers):
            if isinstance(layer, Argmax):
                break
            ins = [env[t] for t in graph.sources(i)]
            env.append(self._layer(layer, *ins))
        y = env[-1]
        return y[0] if single else y

    def _layer(self, layer, a, b=None):
        n = len(a)
        if isinstance(layer, ALIASES):
            return a
        if isinstance(layer, ReLU):
            return np.where(a > 0.0, a, 0.0)
        if isinstance(layer, Add):
            return self.rnd(a + (b if layer.const is None else layer.operand(b)))
        if isinstance(layer, Dense):
            acc = np.broadcast_to(layer.bias, (n, layer.out_features)).copy()
            for k in range(layer.in_features):
                acc = self.rnd(acc + self.rnd(layer.weight[None, :, k] * a[:, k, None]))
            return acc
        if isinstance(layer, Conv2D):
            c, h, w = layer.in_shape
            (kh, kw), (sh, sw), (ph, pw) = layer.kernel, layer.stride, layer.padding
            xp = np.pad(a.reshape(n, c, h, w), ((0, 0), (0, 0), (ph, ph), (pw, pw)))
            _, oh, ow = layer.out_shape(layer.in_shape)
            acc = np.broadcast_to(layer.bias[None, :, None, None], (n, len(layer.bias), oh, ow)).copy()
            for ci in range(c):
                for dy in range(kh):
                    for dx in range(kw):
                        patch = xp[:, ci, dy:dy + sh * (oh - 1) + 1:sh, dx:dx + sw * (ow - 1) + 1:sw]
                        acc = self.rnd(acc + self.rnd(layer.weight[None, :, ci, dy, dx, None, None] * patch[:, None]))
            return acc.reshape(n, -1)
        # pooling
        c, h, w = layer.in_shape
        (kh, kw), (sh, sw) = layer.size, layer.stride
        _, oh, ow = layer.out_shape(layer.in_shape)
        maps = a.reshape(n, c, h, w)
        taps = [maps[:, :, dy:dy + sh * (oh - 1) + 1:sh, dx:dx + sw * (ow - 1) + 1:sw] for dy in range(kh) for dx in range(kw)]
        acc = taps[0]
        for v in taps[1:]:
            acc = np.where(v > acc, v, acc) if isinstance(layer, MaxPool) else self.rnd(acc + v)
        if isinstance(layer, AvgPool):
            acc = self.rnd(acc * float(self.rnd(1.0 / (kh * kw))))
        return acc.reshape(n, -1)

    def predict(self, x) -> np.ndarray:
        """Class indices (first maximum, comparisons as in the hardware) from float features."""
        y = self.forward(x)
        best, index = y[..., 0].copy(), np.zeros(y.shape[:-1], dtype=np.int64)
        for k in range(1, y.shape[-1]):
            better = y[..., k] > best
            best, index = np.where(better, y[..., k], best), np.where(better, k, index)
        return index

    # -- cost accounting -----------------------------------------------------------------------------------------
    def stage_uses(self):
        """(layer, {"mul", "add", "cmp"}) of every layer that has a loop form (Dense, Conv, pooling): its float operations
        as the unrolled module writes them (a convolution skips the taps in the zero padding)."""
        for i, layer in enumerate(self.layers):
            if isinstance(layer, Dense):
                yield layer, {"mul": layer.weight.size, "add": layer.weight.size, "cmp": 0}
            elif isinstance(layer, Conv2D):
                c, h, w = layer.in_shape
                (kh, kw), (sh, sw), (ph, pw) = layer.kernel, layer.stride, layer.padding
                _, oh, ow = layer.out_shape(layer.in_shape)
                taps = sum(0 <= r * sh + dy - ph < h and 0 <= q * sw + dx - pw < w for r in range(oh) for q in range(ow)
                           for dy in range(kh) for dx in range(kw)) * c * layer.weight.shape[0]
                yield layer, {"mul": taps, "add": taps, "cmp": 0}
            elif isinstance(layer, (MaxPool, AvgPool)):
                c, oh, ow = layer.out_shape(layer.in_shape)
                n = c * oh * ow * (layer.size[0] * layer.size[1] - 1)
                yield layer, ({"mul": 0, "add": 0, "cmp": n} if isinstance(layer, MaxPool) else
                              {"mul": c * oh * ow, "add": n, "cmp": 0})

    def op_counts(self) -> dict:
        """Float operations of one inference as the unrolled module writes them (before the compiler shares any)."""
        ops = {"mul": 0, "add": 0, "cmp": max(self.out_features - 1, 0)}          # the class: first largest logit
        for _, uses in self.stage_uses():
            for k, v in uses.items():
                ops[k] += v
        for i, layer in enumerate(self.layers):
            size = int(np.prod(self.float_graph.shapes[i + 1])) if i + 1 < len(self.float_graph.shapes) else 0
            if isinstance(layer, ReLU):
                ops["cmp"] += size
            elif isinstance(layer, Add):
                ops["add"] += size
        return ops

    def fit_estimate(self, device: str | None = None) -> dict:
        """Estimate of the cost on ``device`` (a ``scheduling.DEVICES`` name; default the largest known) in the layout
        ``layout.choose_layout`` picks for it: LUTs (``FLOAT_COST``: float operators and loop control), DSP blocks (one
        multiplier for the loops, one per weight use for a layer left unrolled), the weights' block RAM and ``fits``. The
        compiler's own board fit check (``--board``, siliconize/fit.py) measures the real design; a model that does not
        fit is reported, never changed to a narrower format."""
        from ..scheduling import DEVICES
        from .layout import DEFAULT_DEVICE, choose_layout

        name = device or DEFAULT_DEVICE
        lay = choose_layout(self, name)
        dev, ops, cost = DEVICES[name], self.op_counts(), FLOAT_COST[self.weight_format]
        unrolled = sum(u["mul"] for l, u in self.stage_uses() if id(l) not in lay.ram_layers)
        dsp = unrolled * cost["dsp"] + (cost["dsp"] if lay.ram_layers else 0)
        return {"device": name, "luts": lay.luts, "device_luts": dev["luts"], "dsp": dsp, "device_dsp": dev["dsp"],
                "weight_ram_bits": lay.ram_bits, "fits": lay.fits, "layout": lay, **ops}

    def check_fit(self, device: str | None = None) -> dict:
        """:meth:`fit_estimate`, raising :class:`ModelDoesNotFit` (with the numbers) when the model cannot fit."""
        est = self.fit_estimate(device)
        if not est["fits"]:
            raise ModelDoesNotFit(
                f"the {self.weight_format} model does not fit {est['device']} even with its layers as loops and the weights in "
                f"block RAM: about {est['luts']} LUTs of {est['device_luts']} and {est['weight_ram_bits']} bits of weights in "
                f"RAM ({est['mul']} multiplies, {est['add']} adds unrolled). The format is not changed for you: use a bigger "
                "device, a smaller model, or the default int8 import")
        return est

    # -- code generation ----------------------------------------------------------------------------
    def to_siliconize_source(self, top_name: str = "classify", outputs: str = "both", title: str | None = None,
                             report: str | None = None, examples=None, class_names=None, device: str | None = None) -> str:
        """The generated module (a normal siliconize program with ``{type}`` ports)."""
        if outputs not in OUTPUT_MODES:
            raise ValueError(f"outputs must be one of {OUTPUT_MODES}")
        if not top_name.isidentifier() or keyword.iskeyword(top_name) or top_name.startswith("_"):
            raise ValueError(f"{top_name!r} is not a valid public function name")
        T, e, m = self.type_name, self.e, self.m
        est = self.check_fit(device) if device else self.fit_estimate()      # a named device that cannot fit stops here
        ram = est["layout"].ram_layers                                         # the layers that run as hardware loops
        g = self.float_graph
        n_in, n_out = self.in_features, self.out_features
        class_names = g.class_names if class_names is None else class_names
        title = title or f"{n_in}-input classifier"
        lits = lambda a: ", ".join(literal(float(v), e, m) for v in np.asarray(a).reshape(-1))   # noqa: E731
        doc = [
            f"{title}: generated by siliconize.ml from a {g.source} model. Do not edit by hand.",
            "",
            f"Model     : {g.summary()}",
        ] + [f"            ({note})" for note in g.notes] + [
            f"Inputs    : x, {n_in} {T} features (ports x_0..x_{n_in - 1}); raw features, rounded to {T} by the host.",
            f"Outputs   : {n_out} {T} logits and/or the class index (the first largest logit).",
            f"Arithmetic: {self.weight_format} weights and activations (no int8 quantization). Weights and biases are rounded once",
            "            to the format; Dense/Conv: acc = bias, then acc = acc + w * x for every input in order, the product",
            "            and the sum each rounded (no fused multiply-add, no wider accumulator); ReLU = x if x > 0 else 0.",
            "            Every operation is bit-exact IEEE (round to nearest even): this function is its own golden model.",
            f"Cost      : {est['mul']} multiplies, {est['add']} adds, {est['cmp']} comparisons if unrolled; {self.n_weights} weights "
            f"of {self.weight_bits} bits.",
            f"Layout    : {len(ram)} layer(s) as hardware loops, one multiply-add (or comparison) per iteration, weights in block RAM "
            f"ROMs: about {est['luts']} LUTs, {est['dsp']} DSP blocks, {est['weight_ram_bits']} RAM bits "
            f"(estimate; {est['device']} has {est['device_luts']} LUTs, {est['device_dsp']} DSP blocks)." if ram else
            f"Layout    : unrolled, one multiplier and adder per weight use: about {est['luts']} LUTs, {est['dsp']} DSP blocks "
            f"before sharing (estimate; {est['device']} has {est['device_luts']} LUTs, {est['device_dsp']} DSP blocks).",
            "            Folded layers add acc = acc + w * x in the same order as unrolled ones (the module is its own golden model).",
            "",
            "The top function below is the hardware *and* its golden model:",
            "    python -m siliconize <this file> --lint --sim --synth spartan6",
        ]
        if report:
            doc += [""] + report.rstrip().splitlines()
        lines = ['"""' + "\n".join(doc).replace('"""', "'''") + '\n"""', "", f"from siliconize import {T}, UInt", ""]
        if class_names is not None:
            lines.append("CLASS_NAMES = " + repr(list(class_names)))
            lines.append("")

        # -- constants and the body of the top function -----------------------------------------------
        needed, body, names = set(), [], {0: "inputs"}
        body.append("    inputs = [" + ", ".join(f"x_{k}" for k in range(n_in)) + "]")
        graph_layers = [l for l in self.layers if not isinstance(l, Argmax)]
        uses = Counter(t for i in range(len(graph_layers)) for t in g.sources(i))
        zero = f"{T}(0.0)"
        fused = set()                            # ReLU layers folded into the loop of the layer before them
        for i, layer in enumerate(graph_layers):
            if (i > 0 and isinstance(layer, ReLU) and g.sources(i) == (i,) and id(graph_layers[i - 1]) in ram and uses[i] == 1
                    and isinstance(graph_layers[i - 1], (Dense, Conv2D))):
                fused.add(i)
        for i, layer in enumerate(graph_layers):
            srcs = [names[t] for t in g.sources(i)]
            var = names[i + 1] = f"h{i}" if i < len(graph_layers) - 1 else "logits"
            if isinstance(layer, ALIASES) or i in fused:
                names[i + 1] = srcs[0]
                continue
            if isinstance(layer, (Dense, Conv2D)):
                lines.append(f"# Layer {i}: {layer.describe()}" + (" + ReLU" if i + 1 in fused else ""))
                rows = layer.weight.reshape(layer.weight.shape[0], -1)
                if id(layer) in ram:            # flat typed lists: block-RAM ROMs (folded._fconv)
                    lines.append(f"L{i}_WEIGHTS = [{T}(v) for v in [\n" + "\n".join(f"    {lits(row)}," for row in rows) + "\n]]")
                    lines.append(f"L{i}_BIASES = [{T}(v) for v in [{lits(layer.bias)}]]")
                else:
                    lines.append(f"L{i}_WEIGHTS = [\n" + "\n".join(f"    [{lits(row)}]," for row in rows) + "\n]")
                    lines.append(f"L{i}_BIASES = [{lits(layer.bias)}]")
                lines.append("")
            if isinstance(layer, (Dense, Conv2D)) and id(layer) in ram:
                needed.add(loops._fconv)
                (kh, kw), (sh, sw), (ph, pw), (c, h, w) = ((1, 1), (1, 1), (0, 0), (layer.in_features, 1, 1)) if isinstance(
                    layer, Dense) else (layer.kernel, layer.stride, layer.padding, layer.in_shape)
                expr = (f"_fconv({srcs[0]}, L{i}_WEIGHTS, L{i}_BIASES, {zero}, {i + 1 in fused}, {c}, {h}, {w}, {kh}, {kw}, "
                        f"{sh}, {sw}, {ph}, {pw}, {layer.weight.shape[0]})")
            elif isinstance(layer, Dense):
                needed.add(_DENSE)
                expr = f"_dense({srcs[0]}, L{i}_WEIGHTS, L{i}_BIASES)"
            elif isinstance(layer, Conv2D):
                needed.add(_CONV)
                (kh, kw), (sh, sw), (ph, pw), (c, h, w) = layer.kernel, layer.stride, layer.padding, layer.in_shape
                expr = f"_conv({srcs[0]}, L{i}_WEIGHTS, L{i}_BIASES, {c}, {h}, {w}, {kh}, {kw}, {sh}, {sw}, {ph}, {pw})"
            elif isinstance(layer, (MaxPool, AvgPool)):
                c, h, w = layer.in_shape
                args = f"{srcs[0]}, {c}, {h}, {w}, {layer.size[0]}, {layer.size[1]}, {layer.stride[0]}, {layer.stride[1]}"
                inv = literal(float(self.rnd(1.0 / (layer.size[0] * layer.size[1]))), e, m) if isinstance(layer, AvgPool) else None
                if id(layer) in ram:
                    needed.add(loops._fpool)
                    expr = (f"_fpool({srcs[0]}, {zero}, {c}, {h}, {w}, {layer.size[0]}, {layer.size[1]}, {layer.stride[0]}, "
                            f"{layer.stride[1]}, {isinstance(layer, MaxPool)}, {zero if inv is None else f'{T}({inv})'})")
                elif isinstance(layer, MaxPool):
                    needed.add(_MAXPOOL)
                    expr = f"_maxpool({args})"
                else:
                    needed.add(_AVGPOOL)
                    expr = f"_avgpool({args}, {inv})"
            elif isinstance(layer, ReLU):
                needed.add(_RELU)
                expr = f"_relu({srcs[0]})"
            else:                                                      # Add
                if layer.const is None:
                    needed.add(_ADD)
                    expr = f"_add({srcs[0]}, {srcs[1]})"
                else:
                    needed.add(_ADD_CONST)
                    lines.append(f"A{i}_CONST = [{lits(layer.operand(None))}]")
                    lines.append("")
                    expr = f"_add_const({srcs[0]}, A{i}_CONST)"
            body.append(f"    {var} = {expr}")
        logits = names[len(graph_layers)]
        class_type = type_for_range(0, max(n_out - 1, 0))
        rets, types = [], []
        if outputs in ("both", "logits"):
            rets += [f"{logits}[{k}]" for k in range(n_out)]
            types += [T] * n_out
        if outputs in ("both", "class"):
            needed.add(_ARGMAX)
            rets.append(f"_argmax({logits})")
            types.append(f"UInt[{class_type.width}]")
        ret_ann = types[0] if len(types) == 1 else "tuple[" + ", ".join(types) + "]"
        params = ", ".join(f"x_{k}: {T}" for k in range(n_in))
        order = (_DENSE, _CONV, _MAXPOOL, _AVGPOOL, _RELU, _ADD, _ADD_CONST, _ARGMAX)
        lines.append("")
        folded_helpers = [inspect.getsource(f) for f in (loops._fconv, loops._fpool) if f in needed]
        lines.append("\n\n\n".join([src.replace("{T}", T) for src in order if src in needed]
                                  + [h.rstrip("\n") for h in folded_helpers]))
        lines += ["", "", f"def {top_name}({params}) -> {ret_ann}:"] + body + ["    return " + ", ".join(rets)]

        # -- host-side helpers (plain Python, never hardware) ---------------------------------------
        class_expr = {"both": "out[-1]", "class": "out", "logits": "max(range(len(out)), key=lambda j: (out[j], -j))"}[outputs]
        lines += [
            "", "",
            "def predict(features):",
            f'    """Host side: float features -> class index, through the {self.weight_format} model above."""',
            f"    out = {top_name}(*[{T}(f) for f in features])",
            f"    return int({class_expr})",
        ]
        if examples is not None:
            xs, ys = examples
            xs = np.asarray(xs, dtype=np.float64)
            ys = [int(v) for v in np.asarray(ys).reshape(-1)]
            lines += ["", "", "# Held-out examples (float features, label) for the demo below; not hardware."]
            lines.append("EXAMPLES = [\n" + "\n".join(
                "    ([" + ", ".join(repr(float(v)) for v in row) + f"], {y})," for row, y in zip(xs, ys)) + "\n]")
            show = "CLASS_NAMES[c]" if class_names is not None else "c"
            lines += ["", "", 'if __name__ == "__main__":', "    correct = 0",
                      "    for i, (features, label) in enumerate(EXAMPLES):",
                      "        c = predict(features)", "        correct += c == label", "        if i < 5:",
                      f"            print(f\"{{features}} -> class {{{show}}} (label {{label}})\")",
                      f"    print(f\"{self.weight_format} model accuracy on {{len(EXAMPLES)}} held-out examples: "
                      "{correct / len(EXAMPLES):.3f}\")"]
        else:
            lines += ["", "", 'if __name__ == "__main__":', f"    print({top_name}(*[{T}(0.0)] * {n_in}))"]
        return "\n".join(lines) + "\n"

    def write(self, path, top_name: str | None = None, outputs: str = "both", **kwargs):
        from pathlib import Path

        path = Path(path)
        top = top_name or path.stem.replace("-", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_siliconize_source(top, outputs=outputs, **kwargs))
        return path


def build_float_model(graph: ModelGraph, weight_format: str) -> FloatModel:
    """Round the weights of ``graph`` to the format; refuse (by layer) what float mode does not do yet."""
    e, m, _ = check_format(weight_format)
    for i, layer in enumerate(graph.layers):
        if not isinstance(layer, SUPPORTED) or isinstance(layer, Dense) and layer.rows > 1:
            what = layer.describe() if layer.describe().startswith(layer.kind) else f"{layer.kind}: {layer.describe()}"
            raise UnsupportedLayer(
                f"layer {i} ({what}) is not supported with weight_format={weight_format!r}; float inference does "
                "Dense, Conv, MaxPool, AvgPool, ReLU, Flatten and Add (use the default int8 import for other layers)")
    layers = []
    for layer in graph.layers:
        new = copy.copy(layer)
        if isinstance(layer, (Dense, Conv2D)):
            new.weight, new.bias = round_to(layer.weight, e, m), round_to(layer.bias, e, m)
        elif isinstance(layer, Add) and layer.const is not None:
            new.const = round_to(layer.const, e, m)
        layers.append(new)
    return FloatModel(graph, weight_format, layers, graph.in_features, graph.ends_with_argmax, graph.class_names)
