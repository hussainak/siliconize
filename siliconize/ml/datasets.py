# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Small built-in datasets (no downloads): the Iris flower data set (Fisher, 1936; public domain).

``iris.csv`` is the 150-row table as distributed with scikit-learn (UCI version):
sepal length, sepal width, petal length, petal width (cm), class 0/1/2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

IRIS_FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
IRIS_CLASSES = ["setosa", "versicolor", "virginica"]
_DATA = Path(__file__).with_name("data")


def load_iris() -> tuple[np.ndarray, np.ndarray]:
    rows = np.loadtxt(_DATA / "iris.csv", delimiter=",", skiprows=1)
    return rows[:, :4].astype(np.float64), rows[:, 4].astype(np.int64)


def iris_split(test_per_class: int = 10, seed: int = 0):
    """Deterministic stratified split: ``(x_train, y_train, x_test, y_test)`` (120 / 30 by default)."""
    x, y = load_iris()
    rng = np.random.RandomState(seed)
    train, test = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        test += list(idx[:test_per_class])
        train += list(idx[test_per_class:])
    train, test = np.array(sorted(train)), np.array(sorted(test))
    return x[train], y[train], x[test], y[test]


def standardization(x) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and standard deviation (of the training set)."""
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=0), x.std(axis=0)


DIGITS_CLASSES = [str(d) for d in range(10)]


def digits_split(test_size: int = 360, seed: int = 0):
    """scikit-learn's 8x8 handwritten digits (``load_digits``, bundled with scikit-learn, no download):
    ``(x_train, y_train, x_test, y_test)`` with 1437 / 360 deterministically shuffled examples.
    Pixels are integers 0..16, one row is the 64 pixels of an 8x8 image in row order."""
    from sklearn.datasets import load_digits

    d = load_digits()
    idx = np.random.RandomState(seed).permutation(len(d.target))
    test, train = idx[:test_size], idx[test_size:]
    x = d.data.astype(np.float64)
    return x[train], d.target[train].astype(np.int64), x[test], d.target[test].astype(np.int64)
