# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Iris with decision-tree ensembles: train, convert to integer thresholds and leaves, generate siliconize hardware.

    pip install -e '.[ml]'                           # scikit-learn (xgboost / lightgbm are optional)
    python examples/ml/train_trees.py                # a random forest -> examples/ml/iris_forest_fpga.py
    python examples/ml/train_trees.py gboost         # other models write to build/ (not committed)
    python -m siliconize examples/ml/iris_forest_fpga.py --board <your-board> --sim

The hardware takes the raw measurements in centimetres as unsigned 8-bit values (the comparators are exact
integer compares; see docs/ML.md, "Decision trees and ensembles").
"""

import sys
from pathlib import Path

import siliconize.ml as ml
from siliconize.ml import trees
from siliconize.ml.datasets import IRIS_CLASSES, iris_split

SEED = 0


def model(kind: str):
    """A small trained model of the given kind; every one fits a small FPGA (an XC6SLX9 has 5720 LUTs) with room to spare."""
    if kind == "forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=5, max_depth=3, random_state=SEED)
    if kind == "gboost":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=SEED)
    if kind == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=5, max_depth=2, random_state=SEED)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=5, max_depth=2, num_leaves=4, min_child_samples=3, random_state=SEED,
                              verbose=-1)
    raise SystemExit(f"unknown model {kind!r}: forest, gboost, xgboost or lightgbm")


def main(kind: str = "forest", out=None):
    split = iris_split()
    x_train, y_train, _, _ = split
    clf = model(kind).fit(x_train, y_train)
    qt = ml.from_trees(clf, calib_x=x_train)
    if out is None:
        out = (Path(__file__).resolve().with_name("iris_forest_fpga.py") if kind == "forest"
               else Path(__file__).resolve().parents[2] / "build" / f"iris_{kind}_fpga.py")
    return trees.finish(qt, clf.predict, split, out, "iris_forest", f"Iris, {type(clf).__name__}",
                        f"Iris classifier ({type(clf).__name__})", IRIS_CLASSES)


if __name__ == "__main__":
    main(*sys.argv[1:2])
