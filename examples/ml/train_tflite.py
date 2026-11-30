# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Iris through TensorFlow Lite: train in Keras, convert to an int8 .tflite, import the file, generate siliconize hardware.

    pip install -e '.[ml]'            # tensorflow-cpu
    python examples/ml/train_tflite.py
    python -m siliconize examples/ml/iris_tflite_fpga.py --board <your-board> --sim

The importer sees only the .tflite file (examples/ml/iris.tflite: int8 weights, per-channel scales). Its weights are
dequantized to float and siliconize quantizes the float function again (docs/ML.md), so the integer model is siliconize's, not
TFLite's kernels'. The file takes standardized features; the importer folds the standardization into the first layer
so the hardware takes raw measurements. The "framework" logits are the TFLite interpreter's own (int8 kernels), which
is why the importer check shows a small nonzero difference here (the other examples show ~1e-7).
"""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

import siliconize.ml as ml
from siliconize.ml import iris
from siliconize.ml.datasets import iris_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_keras  # noqa: E402


def convert(model, x_calib):
    """Int8 TFLite flatbuffer of ``model`` (representative dataset: ``x_calib``, one row per step)."""
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([row[None].astype("float32")] for row in x_calib)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    return conv.convert()


def main(out=None):
    model, (mean, std) = train_keras.train()
    x_train, _, _, _ = iris_split()
    path = Path(out).with_suffix(".tflite") if out else Path(__file__).resolve().with_name("iris.tflite")
    path.write_bytes(convert(model, (x_train - mean) / std))

    def float_logits(x_raw):
        interp = tf.lite.Interpreter(model_path=str(path))
        interp.allocate_tensors()
        i, o = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
        rows = []
        for row in (x_raw - mean) / std:
            interp.set_tensor(i, row[None].astype("float32"))
            interp.invoke()
            rows.append(interp.get_tensor(o)[0])
        return np.array(rows, dtype=np.float64)

    qm = ml.from_tflite(path, calib_x=x_train, normalize=(mean, std))
    return iris.finish(qm, float_logits, out or iris.output_path(__file__, "iris_tflite_fpga.py"), "iris_tflite",
                       "TensorFlow Lite")


if __name__ == "__main__":
    main()
