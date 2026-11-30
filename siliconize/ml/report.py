# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Check (a): the integer model against the framework's own float model."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def evaluate(qmodel, x, y, float_logits) -> dict:
    """Compare float and integer predictions on held-out data.

    ``float_logits`` are the framework's own outputs for ``x`` (before any argmax); ``x`` is
    in the domain the QuantizedModel takes (raw features when normalization was folded in).
    """
    y = np.asarray(y).reshape(-1)
    float_pred = np.argmax(np.asarray(float_logits), axis=-1)
    int_pred = qmodel.predict_int(x)
    graph_pred = qmodel.float_graph.predict(x)
    return {
        "n": int(len(y)),
        "float_accuracy": float(np.mean(float_pred == y)),
        "int_accuracy": float(np.mean(int_pred == y)),
        "agreement": float(np.mean(float_pred == int_pred)),
        # importer sanity: our float re-implementation vs the framework (should be 1.0)
        "importer_agreement": float(np.mean(float_pred == graph_pred)),
    }


def agreement_report(results: dict, title: str = "held-out set") -> str:
    """A small plain-text table; ``results`` maps a row name (e.g. a split) to :func:`evaluate` output."""
    lines = [f"Accuracy ({title}):",
             f"    {'split':<8} {'n':>4} {'float':>7} {'int8':>7} {'agree':>7}"]
    for name, r in results.items():
        lines.append(f"    {name:<8} {r['n']:>4} {r['float_accuracy']:>7.3f} {r['int_accuracy']:>7.3f} {r['agreement']:>7.3f}")
    return "\n".join(lines)


def finish(qmodel, float_logits, split, out_path, top_name: str, what: str, title: str, class_names) -> dict:
    """Compare the integer model with the framework's float model on ``split`` = (x_train, y_train, x_test,
    y_test), write the generated siliconize module with its accuracy table, and print both.

    ``float_logits(x)`` returns the framework's own logits for the model's input rows.
    """
    x_train, y_train, x_test, y_test = split
    results = {
        "train": evaluate(qmodel, x_train, y_train, float_logits(x_train)),
        "test": evaluate(qmodel, x_test, y_test, float_logits(x_test)),
    }
    diff = float(np.max(np.abs(qmodel.float_graph.forward(x_test) - np.asarray(float_logits(x_test)))))
    table = agreement_report(results, f"{what} vs generated int8 model")
    table += f"\n    importer check: max |framework logit - imported float graph logit| = {diff:.2e}"
    path = qmodel.write(out_path, top_name, title=title, report=table, examples=(x_test, y_test),
                        class_names=class_names)
    try:
        path = Path(path).resolve().relative_to(Path.cwd())
    except ValueError:
        pass
    print(table)
    print(f"wrote {path}")
    print(f"next: python -m siliconize {path} --lint --sim --synth spartan6")
    results["importer_max_abs_diff"] = diff
    return results
