# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""Trained models (PyTorch, Keras/TensorFlow, JAX) -> integer-only siliconize Python -> hardware.

    qm = siliconize.ml.from_torch(model, calib_x)          # or from_keras(model, calib_x)
    qm = siliconize.ml.from_jax(fn, params, calib_x)       #    / from_sklearn(estimator, calib_x) / from_graph(graph, calib_x)
    qm = siliconize.ml.from_keras("m.keras", calib_x)      # a .keras / .h5 file; from_onnx("m.onnx"), from_tflite("m.tflite")
    qm.predict_int(x_test)                             # integer model, NumPy reference
    qm.write("iris_fpga.py", top_name="iris")          # a normal siliconize module

Flow: framework model -> :class:`ModelGraph` (float layers) -> :func:`quantize` ->
:class:`QuantizedModel` -> generated Python -> ``python -m siliconize`` -> Verilog.
See docs/ML.md for the quantization math and the verification story.

``normalize=(mean, std)`` folds an input standardization ``(x - mean) / std`` into the first
layer, so calibration data, ``predict_int`` and the hardware all take *raw* features.
The frameworks are imported lazily: this package itself needs only NumPy.
"""

from __future__ import annotations

import numpy as np

from .graph import (ACTIVATION_OPS, GRU, LSTM, Activation, Add, Argmax, AvgPool, Bidirectional, Concat, Conv1D, Conv2D,
                    ConvTranspose1D, ConvTranspose2D, Dense, Flatten, Flip, Gather, GroupNorm, Identity, Layer, LayerNorm,
                    MatMul, MaxPool, ModelGraph, Mul, ReLU, Reshape, RMSNorm, Slice, Softmax, Transpose, UnsupportedLayer,
                    Upsample, ZeroStuff)
from .floatmodel import FloatModel, ModelDoesNotFit, build_float_model
from .quantize import QDense, QGather, QLut, QRecurrent, QReLU, QuantizedModel, quantize, quantize_multiplier, requantize
from .report import agreement_report, evaluate
from .trees import QuantizedTrees, TreeEnsemble, UnsupportedModel, from_trees

__all__ = [
    "ACTIVATION_OPS", "Activation", "Add", "Argmax", "AvgPool", "Concat", "Conv1D", "Conv2D", "Dense", "Flatten", "Gather",
    "Identity", "Layer", "LayerNorm", "MatMul", "MaxPool", "ModelGraph", "Mul", "ReLU", "Reshape", "RMSNorm", "Slice",
    "Bidirectional", "Flip", "GroupNorm", "Softmax", "Transpose", "UnsupportedLayer", "QDense", "QLut", "QReLU", "QuantizedModel", "quantize", "quantize_multiplier",
    "GRU", "LSTM", "Upsample", "ZeroStuff", "ConvTranspose1D", "ConvTranspose2D", "QGather", "QRecurrent",
    "requantize", "from_graph", "from_torch", "from_keras", "from_jax", "from_onnx", "from_sklearn", "from_tflite",
    "evaluate", "FloatModel", "ModelDoesNotFit",
    "agreement_report", "from_trees", "QuantizedTrees", "TreeEnsemble", "UnsupportedModel",
]


def from_graph(graph: ModelGraph, calib_x, normalize=None, multiplier_bits: int = 15,
               per_channel: bool = True, weight_bits: int | None = None, weight_format: str | None = None):
    """Quantize an already-built :class:`ModelGraph` with calibration inputs ``calib_x``.

    ``weight_bits=4`` stores Dense/Conv weights as signed int4 (activations stay int8); every ``from_*`` takes it.
    ``weight_format="float16" | "bfloat16" | "float32"`` instead keeps weights *and* activations in that float format
    (a :class:`FloatModel`, docs/ML.md "Float inference"); it excludes ``weight_bits``. Neither is ever chosen for you:
    the default is int8.
    """
    if weight_format is not None and weight_bits is not None:
        raise ValueError(f"weight_bits={weight_bits} and weight_format={weight_format!r} are exclusive: weight_bits is the "
                         "integer width (int8/int4), weight_format selects float weights and activations; pass one")
    if normalize is not None:
        graph = graph.fold_input_normalization(*normalize)
    if weight_format is not None:
        return build_float_model(graph, weight_format)
    return quantize(graph, calib_x, multiplier_bits=multiplier_bits, per_channel=per_channel,
                    weight_bits=8 if weight_bits is None else weight_bits)


def _example(calib_x, normalize):
    x = np.atleast_2d(np.asarray(calib_x))[:1]
    x = x if x.dtype.kind in "iu" else x.astype(np.float64)       # integer token ids stay integers
    if normalize is not None:
        x = (x - np.asarray(normalize[0])) / np.asarray(normalize[1])
    return x


def from_torch(model, calib_x, normalize=None, input_shape=None, weights=None, **kwargs) -> QuantizedModel:
    """Trained PyTorch model (Linear, Conv1d/2d, pooling, ReLU) -> :class:`QuantizedModel`.

    ``model``: a ``torch.nn.Module``, a ``torch.export.ExportedProgram``, or the path of a ``.pt2`` file
    saved with ``torch.export.save`` (no model code needed). ``weights``: path of a ``.safetensors`` or
    ``.pt``/``.pth`` state_dict loaded (strictly) into the ``nn.Module`` first. Whole pickled models are
    never loaded here (unpickling runs code): load a trusted one yourself and pass the module.

    ``calib_x`` holds flat rows; ``input_shape`` = (channels, height, width) or (channels, length)
    says how the module sees one row (not needed when the module starts with a view/Unflatten).
    """
    from .torch_frontend import graph_from_torch

    return from_graph(graph_from_torch(model, _example(calib_x, normalize), input_shape, weights), calib_x, normalize, **kwargs)


def from_keras(model, calib_x, normalize=None, **kwargs) -> QuantizedModel:
    """Trained ``keras.Sequential`` or functional ``keras.Model`` (Dense, Conv, pooling, ReLU, Add, Concatenate, Embedding, ...) or the path of its ``.keras`` / ``.h5`` file."""
    from .keras_frontend import graph_from_keras

    return from_graph(graph_from_keras(model), calib_x, normalize, **kwargs)


def from_jax(fn, params, calib_x, normalize=None, example_x=None, **kwargs) -> QuantizedModel:
    """Pure function ``fn(params, x)`` built from ``@``, ``+``, ``*`` and ``jax.nn.relu`` -> :class:`QuantizedModel`.

    ``fn`` is traced on ``example_x`` (only its shape matters), by default a batch of one row
    of ``calib_x``; pass a single vector of shape ``(in,)`` when ``fn`` is written for one
    example (``W @ x``).
    """
    from .jax_frontend import graph_from_jax

    example = _example(calib_x, normalize) if example_x is None else np.asarray(example_x, dtype=np.float64)
    return from_graph(graph_from_jax(fn, params, example), calib_x, normalize, **kwargs)


def from_onnx(model, calib_x, normalize=None, input_shape=None, **kwargs) -> QuantizedModel:
    """``onnx.ModelProto`` or ``.onnx`` path (Gemm/MatMul, Add/Mul, Conv, pooling, ReLU, Transpose, Concat, Gather, ArgMax; QDQ graphs too)."""
    from .onnx_frontend import graph_from_onnx

    return from_graph(graph_from_onnx(model, input_shape), calib_x, normalize, **kwargs)


def from_sklearn(estimator, calib_x, normalize=None, **kwargs) -> QuantizedModel | QuantizedTrees:
    """Fitted scikit-learn model -> :class:`QuantizedModel` (MLP, linear classifiers/regressors, scaler Pipeline).

    A ``Pipeline`` may start with a ``StandardScaler`` or ``MinMaxScaler`` (folded into the first layer, so the
    hardware takes raw features); ``normalize`` cannot be combined with it. Classifiers end in an Argmax over their
    scores and record ``classes_`` as the module's ``CLASS_NAMES``. Trees, forests and gradient boosting go to
    :func:`from_trees` (a :class:`QuantizedTrees`). See docs/ML.md.
    """
    from .sklearn_frontend import graph_from_sklearn
    from .trees import is_tree_model

    if is_tree_model(estimator):
        if normalize is not None:
            raise UnsupportedLayer("normalize= is not needed for tree models: they compare the raw features")
        return from_trees(estimator, calib_x, **kwargs)

    graph = graph_from_sklearn(estimator)
    if normalize is not None and any("folded into layer 0" in n for n in graph.notes):
        raise UnsupportedLayer("normalize= cannot be combined with a scaler inside the Pipeline")
    return from_graph(graph, calib_x, normalize, **kwargs)


def from_tflite(model, calib_x, normalize=None, input_shape=None, **kwargs) -> QuantizedModel:
    """``.tflite`` path or bytes (FULLY_CONNECTED, CONV_2D, pooling, RELU, ARG_MAX; int8 models too).

    ``input_shape`` is the per-example channels-last shape (height, width, 1) or (features,); default: the
    model input's. Quantized weights are dequantized and siliconize quantizes the float function (docs/ML.md).
    """
    from .tflite_frontend import graph_from_tflite

    return from_graph(graph_from_tflite(model, input_shape), calib_x, normalize, **kwargs)
