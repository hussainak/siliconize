# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Train an Iris classifier (4 -> 8 ReLU -> 3) in Keras/TensorFlow and turn it into siliconize hardware.

    pip install -e '.[ml]'            # or: pip install tensorflow-cpu
    python examples/ml/train_keras.py
    python -m siliconize examples/ml/iris_keras_fpga.py --lint --sim --synth spartan6

Deterministic: fixed seed, TensorFlow op determinism, full-batch training without shuffling.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import iris  # noqa: E402
from siliconize.ml.datasets import iris_split, standardization  # noqa: E402


def train():
    keras.utils.set_random_seed(iris.SEED)
    tf.config.experimental.enable_op_determinism()
    x_train, y_train, _, _ = iris_split()
    mean, std = standardization(x_train)
    model = keras.Sequential([
        keras.Input(shape=(4,)),
        keras.layers.Dense(iris.HIDDEN, activation="relu"),
        keras.layers.Dense(3),
    ])
    model.compile(optimizer=keras.optimizers.Adam(iris.LEARNING_RATE),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    model.fit((x_train - mean) / std, y_train, batch_size=len(x_train), epochs=iris.EPOCHS, shuffle=False, verbose=0)
    return model, (mean, std)


def main(out=None):
    model, (mean, std) = train()

    def float_logits(x_raw):
        return model.predict((x_raw - mean) / std, verbose=0)

    x_train, _, _, _ = iris_split()
    qm = ml.from_keras(model, calib_x=x_train, normalize=(mean, std))
    return iris.finish(qm, float_logits, out or iris.output_path(__file__, "iris_keras_fpga.py"), "iris_keras", "Keras")


if __name__ == "__main__":
    main()
