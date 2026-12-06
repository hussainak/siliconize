# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Check (a): the integer model against the framework's own float model."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def is_float(qmodel) -> bool:
    return hasattr(qmodel, "weight_format")


def label(qmodel) -> str:
    """Name of the model's arithmetic: ``int8``, ``int4``, ``float16`` ..."""
    return qmodel.weight_format if is_float(qmodel) else f"int{qmodel.weight_bits}"


def evaluate(qmodel, x, y, float_logits) -> dict:
    """Compare float and integer predictions on held-out data.

    ``float_logits`` are the framework's own outputs for ``x`` (before any argmax); ``x`` is
    in the domain the QuantizedModel takes (raw features when normalization was folded in).
    """
    y = np.asarray(y).reshape(-1)
    float_pred = np.argmax(np.asarray(float_logits), axis=-1)
    int_pred = qmodel.predict(x) if is_float(qmodel) else qmodel.predict_int(x)
    graph_pred = qmodel.float_graph.predict(x)
    return {
        "n": int(len(y)),
        "float_accuracy": float(np.mean(float_pred == y)),
        "int_accuracy": float(np.mean(int_pred == y)),
        "agreement": float(np.mean(float_pred == int_pred)),
        # importer sanity: our float re-implementation vs the framework (should be 1.0)
        "weight_bits": qmodel.weight_bits,
        "format": label(qmodel),
        "importer_agreement": float(np.mean(float_pred == graph_pred)),
    }


def agreement_report(results: dict, title: str = "held-out set") -> str:
    """A small plain-text table; ``results`` maps a row name (e.g. a split) to :func:`evaluate` output."""
    name = next(iter(results.values())).get("format", "int8")
    w = max(7, len(name))
    lines = [f"Accuracy ({title}):",
             f"    {'split':<8} {'n':>4} {'float':>7} {name:>{w}} {'agree':>7}"]
    for name, r in results.items():
        lines.append(f"    {name:<8} {r['n']:>4} {r['float_accuracy']:>7.3f} {r['int_accuracy']:>{w}.3f} {r['agreement']:>7.3f}")
    return "\n".join(lines)


def weight_bits_report(qmodel, calib_x, split, float_logits) -> tuple[str, dict]:
    """float vs int8 vs ``qmodel.weight_bits`` accuracy and agreement with float on each ``split`` entry.

    ``split`` is ``{name: (x, y)}``; the int8 model is quantized again from the same float graph and ``calib_x``.
    """
    from .quantize import quantize

    ref = quantize(qmodel.float_graph, calib_x, qmodel.multiplier_bits, qmodel.per_channel, 8)
    b = qmodel.weight_bits
    rows, lines = {}, [f"Weight bits ({b}-bit weights vs 8-bit, activations int8):",
                       f"    {'split':<8} {'n':>4} {'float':>7} {'int8':>7} {'int' + str(b):>7} {'agree8':>7} {'agree' + str(b):>7}"]
    for name, (x, y) in split.items():
        r8, rb = evaluate(ref, x, y, float_logits(x)), evaluate(qmodel, x, y, float_logits(x))
        rows[name] = {"int8": r8, f"int{b}": rb}
        lines.append(f"    {name:<8} {rb['n']:>4} {rb['float_accuracy']:>7.3f} {r8['int_accuracy']:>7.3f} "
                     f"{rb['int_accuracy']:>7.3f} {r8['agreement']:>7.3f} {rb['agreement']:>7.3f}")
    return "\n".join(lines), rows


def float_format_report(fmodel, calib_x, split, float_logits) -> tuple[str, dict]:
    """Float inference (docs/ML.md): the framework's float32 model, the int8 model quantized from the same graph and
    ``calib_x``, and the model in ``fmodel.weight_format``, with accuracy and agreement with the framework on each
    ``split`` entry (``{name: (x, y)}``)."""
    from .quantize import quantize

    ref = quantize(fmodel.float_graph, calib_x)
    f = fmodel.weight_format
    rows, lines = {}, [f"Float inference ({f} weights and activations vs int8):",
                       f"    {'split':<8} {'n':>4} {'float32':>8} {'int8':>7} {f:>9} {'agree8':>7} {'agree':>7}"]
    for name, (x, y) in split.items():
        r8, rf = evaluate(ref, x, y, float_logits(x)), evaluate(fmodel, x, y, float_logits(x))
        rows[name] = {"int8": r8, f: rf}
        lines.append(f"    {name:<8} {rf['n']:>4} {rf['float_accuracy']:>8.3f} {r8['int_accuracy']:>7.3f} "
                     f"{rf['int_accuracy']:>9.3f} {r8['agreement']:>7.3f} {rf['agreement']:>7.3f}")
    return "\n".join(lines), rows


def finish(qmodel, float_logits, split, out_path, top_name: str, what: str, title: str, class_names,
           device: str | None = None, board=None) -> dict:
    """Compare the integer model with the framework's float model on ``split`` = (x_train, y_train, x_test,
    y_test), write the generated siliconize module with its accuracy table, and print both.

    ``float_logits(x)`` returns the framework's own logits for the model's input rows. ``device``: the device the
    weight layout is chosen for (layout.py; default: the largest known). ``board``: a catalog `Board`; the module is laid out for
    its device and checked with the board's fit estimate, more stages becoming loops while it does not fit (`QuantizedModel.write`).
    """
    x_train, y_train, x_test, y_test = split
    results = {
        "train": evaluate(qmodel, x_train, y_train, float_logits(x_train)),
        "test": evaluate(qmodel, x_test, y_test, float_logits(x_test)),
    }
    diff = float(np.max(np.abs(qmodel.float_graph.forward(x_test) - np.asarray(float_logits(x_test)))))
    table = agreement_report(results, f"{what} vs generated {label(qmodel)} model" if is_float(qmodel) or qmodel.weight_bits == 8
                              else f"{what} vs generated model with int{qmodel.weight_bits} weights")
    if is_float(qmodel):
        text, results["float_format"] = float_format_report(qmodel, x_train, {"train": (x_train, y_train),
                                                                              "test": (x_test, y_test)}, float_logits)
        table += "\n" + text
    elif qmodel.weight_bits != 8:
        text, results["weight_bits"] = weight_bits_report(qmodel, x_train, {"train": (x_train, y_train),
                                                                            "test": (x_test, y_test)}, float_logits)
        table += "\n" + text
    table += f"\n    importer check: max |framework logit - imported float graph logit| = {diff:.2e}"
    path = qmodel.write(out_path, top_name, title=title, report=table, examples=(x_test, y_test),
                        class_names=class_names, device=device, board=board)
    try:
        path = Path(path).resolve().relative_to(Path.cwd())
    except ValueError:
        pass
    print(table)
    print(f"wrote {path}")
    print(f"next: python -m siliconize {path} --lint --sim --synth spartan6")
    results["importer_max_abs_diff"] = diff
    return results
