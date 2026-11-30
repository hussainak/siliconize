# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Train an Iris classifier (StandardScaler -> MLPClassifier 4 -> 8 ReLU -> 3) in scikit-learn and turn it into siliconize hardware.

    pip install -e '.[ml]'            # or: pip install scikit-learn
    python examples/ml/train_sklearn.py
    python -m siliconize examples/ml/iris_sklearn_fpga.py --lint --sim --synth spartan6

Deterministic: fixed seed, full-batch Adam. The Pipeline's StandardScaler is folded into the first layer,
so the hardware takes raw features in centimetres.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import siliconize.ml as ml
from siliconize.ml import iris
from siliconize.ml.datasets import iris_split


def train():
    x_train, y_train, _, _ = iris_split()
    mlp = MLPClassifier(hidden_layer_sizes=(iris.HIDDEN,), activation="relu", solver="adam",
                        learning_rate_init=iris.LEARNING_RATE, batch_size=len(x_train), max_iter=iris.EPOCHS,
                        random_state=iris.SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return make_pipeline(StandardScaler(), mlp).fit(x_train, y_train)


def float_logits(pipe, x_raw):
    """The MLP's own output-layer values (scikit-learn only exposes probabilities)."""
    scaler, mlp = (s for _, s in pipe.steps)
    h = scaler.transform(x_raw)
    for w, b in zip(mlp.coefs_[:-1], mlp.intercepts_[:-1]):
        h = np.maximum(h @ w + b, 0.0)
    return h @ mlp.coefs_[-1] + mlp.intercepts_[-1]


def main(out=None):
    pipe = train()
    x_train, _, _, _ = iris_split()
    qm = ml.from_sklearn(pipe, calib_x=x_train)
    return iris.finish(qm, lambda x: float_logits(pipe, x), out or iris.output_path(__file__, "iris_sklearn_fpga.py"),
                       "iris_sklearn", "scikit-learn")


if __name__ == "__main__":
    main()
