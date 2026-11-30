# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Shared tail of the digits example (examples/ml/train_digits_*.py): evaluate, report, generate."""

from __future__ import annotations

from pathlib import Path

from . import report
from .datasets import DIGITS_CLASSES, digits_split

SEED = 0
EPOCHS = 30
BATCH = 64
LEARNING_RATE = 0.01
PIXEL_RANGE = 16.0                 # raw pixels are 0..16; the models are trained on pixel / 16


def finish(qmodel, float_logits, out_path, top_name: str, framework: str, title: str) -> dict:
    """Compare the integer model with the framework model on the digits split and write the siliconize module.

    ``float_logits(x_raw)`` must return the framework's own logits for raw pixels (0..16).
    """
    return report.finish(qmodel, float_logits, digits_split(), out_path, top_name, f"digits, {framework} float model",
                         title, DIGITS_CLASSES)


def output_path(script: str, name: str) -> Path:
    return Path(script).resolve().with_name(name)
