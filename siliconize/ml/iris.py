# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Shared tail of the Iris examples (examples/ml/train_*.py): evaluate, report, generate."""

from __future__ import annotations

from pathlib import Path

from . import report
from .datasets import IRIS_CLASSES, iris_split

HIDDEN = 8
SEED = 0
EPOCHS = 500
LEARNING_RATE = 0.01


def finish(qmodel, float_logits, out_path, top_name: str, framework: str) -> dict:
    """Compare the integer model with the framework model, write the siliconize module, print a table.

    ``float_logits(x_raw)`` must return the framework's own logits for raw features.
    """
    return report.finish(qmodel, float_logits, iris_split(), out_path, top_name, f"Iris, {framework} float model",
                         "Iris classifier (4 -> 8 ReLU -> 3)", IRIS_CLASSES)


def output_path(script: str, name: str) -> Path:
    return Path(script).resolve().with_name(name)
