# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml graph ops (M13.3): residual connections, Add / Mul / MatMul of activations, Transpose / Reshape /
Concat / Split / Slice, and token embeddings (Gather), through every front end that exposes them.

One small tensor program (a list of steps over named tensors, with per-example shapes) is rendered by each front
end's own framework (ONNX, PyTorch, Keras, TensorFlow Lite, JAX), so every op is tested on several of them with the
same weights. The chain under test: the framework's float model (its own runtime) -> imported ModelGraph (float, must
agree with the framework) -> QuantizedModel (int8, must agree with the float model in accuracy-report terms) ->
generated module (Python) = siliconize IR = RTL simulation (bit-exact, shared helpers of tests/test_ml.py).
"""

import numpy as np
import pytest

import siliconize.ml as ml
from siliconize.frontend import compile_file
from siliconize.testbench import generate_inputs, golden_outputs
from siliconize.ml.report import evaluate

from .test_ml import _check_module_matches, _generate, _simulate_module, needs_sim

# -- the tensor programs -----------------------------------------------------------------------------------
# step := (op, outputs, inputs..., attributes...); shapes are per example (no batch axis); "x" is the input.
#   dense   (dst, src, W[in, out], b[out], relu)     relu (dst, src)         add / mul (dst, a, b)
#   addc / mulc (dst, a, constant)                   matmul (dst, a, b)      transpose (dst, a, perm)
#   reshape (dst, a, shape)                          flatten (dst, a)        concat (dst, [a, b], axis)
#   split   ([dst, ...], a, sizes, axis)             slice (dst, a, axis, start, stop)       embed (dst, ids, table)
T, D, CLASSES = 4, 6, 3


def _program(name, seed=0):
    """(steps, input shape, input kind): ``out`` is the result (the logits)."""
    r = np.random.RandomState(seed)
    w = lambda *s: (r.randn(*s) / np.sqrt(s[0])).round(3)                  # noqa: E731
    if name == "residual":                                                  # a tensor used twice
        return [("dense", "h", "x", w(6, 6), w(6) * .3, True), ("dense", "y", "h", w(6, 6), w(6) * .3, False),
                ("add", "z", "x", "y"), ("dense", "out", "z", w(6, CLASSES), w(CLASSES) * .3, False)], (6,), "float"
    if name == "gating":                                                    # Mul of activations, Mul/Add of a constant
        return [("dense", "g", "x", w(6, 6), w(6) * .3, True), ("dense", "u", "x", w(6, 6), w(6) * .3, False),
                ("mul", "m", "g", "u"), ("mulc", "n", "m", np.float64(0.5)), ("addc", "o", "n", w(6)),
                ("dense", "out", "o", w(6, CLASSES), w(CLASSES) * .3, False)], (6,), "float"
    if name == "attention":                                                 # Q K^T and scores V of activations
        return [("reshape", "xr", "x", (T, D)), ("dense", "q", "xr", w(D, D), w(D) * .3, False),
                ("dense", "k", "xr", w(D, D), w(D) * .3, False), ("dense", "v", "xr", w(D, D), w(D) * .3, False),
                ("transpose", "kt", "k", (1, 0)), ("matmul", "s", "q", "kt"), ("mulc", "s2", "s", np.float64(0.4)),
                ("matmul", "o", "s2", "v"), ("add", "y", "xr", "o"), ("flatten", "f", "y"),
                ("dense", "out", "f", w(T * D, CLASSES), w(CLASSES) * .3, False)], (T * D,), "float"
    if name == "wiring":                                                    # Transpose, Slice, Concat
        return [("reshape", "xr", "x", (T, D)), ("transpose", "t", "xr", (1, 0)), ("slice", "a", "t", 0, 1, 5),
                ("slice", "b", "t", 0, 0, 4), ("concat", "c", ["a", "b"], 1), ("flatten", "f", "c"),
                ("dense", "out", "f", w(4 * 2 * T, CLASSES), w(CLASSES) * .3, False)], (T * D,), "float"
    if name == "split":                                                     # Split, Concat of the parts swapped, Add
        return [("reshape", "xr", "x", (T, D)), ("split", ["p", "q"], "xr", (2, 4), 1), ("slice", "q2", "q", 1, 0, 2),
                ("slice", "p2", "p", 1, 0, 2), ("concat", "c", ["q2", "p2"], 1),
                ("dense", "d", "c", w(4, D), w(D) * .3, True), ("add", "y", "xr", "d"), ("flatten", "f", "y"),
                ("dense", "out", "f", w(T * D, CLASSES), w(CLASSES) * .3, False)], (T * D,), "float"
    if name == "embedding":                                                 # integer token ids -> ROM -> Dense
        return [("embed", "e", "x", r.randn(10, D).round(3)), ("dense", "h", "e", w(D, D), w(D) * .3, True),
                ("flatten", "f", "h"), ("dense", "out", "f", w(T * D, CLASSES), w(CLASSES) * .3, False)], (T,), "ids"
    raise ValueError(name)


PROGRAMS = ["residual", "gating", "attention", "wiring", "split", "embedding"]


def _data(name, n=240, seed=3):
    steps, shape, kind = _program(name)
    r = np.random.RandomState(seed)
    return r.randint(0, 10, (n, *shape)) if kind == "ids" else r.randn(n, *shape)


def _run_numpy(name, x):
    """The program in NumPy, one batch (N, ...): the framework-independent truth for each rendering."""
    steps = _program(name)[0]
    v = {"x": np.asarray(x, dtype=np.float64)}
    for op, *a in steps:
        if op == "dense":
            dst, src, W, b, relu = a
            y = v[src] @ W + b
            v[dst] = np.maximum(y, 0) if relu else y
        elif op in ("add", "mul"):
            v[a[0]] = v[a[1]] + v[a[2]] if op == "add" else v[a[1]] * v[a[2]]
        elif op in ("addc", "mulc"):
            v[a[0]] = v[a[1]] + a[2] if op == "addc" else v[a[1]] * a[2]
        elif op == "matmul":
            v[a[0]] = v[a[1]] @ v[a[2]]
        elif op == "transpose":
            v[a[0]] = v[a[1]].transpose((0, *[p + 1 for p in a[2]]))
        elif op == "reshape":
            v[a[0]] = v[a[1]].reshape(len(x), *a[2])
        elif op == "flatten":
            v[a[0]] = v[a[1]].reshape(len(x), -1)
        elif op == "concat":
            v[a[0]] = np.concatenate([v[s] for s in a[1]], axis=a[2] + 1)
        elif op == "split":
            for dst, part in zip(a[0], np.split(v[a[1]], np.cumsum(a[2])[:-1], axis=a[3] + 1)):
                v[dst] = part
        elif op == "slice":
            v[a[0]] = np.take(v[a[1]], range(a[3], a[4]), axis=a[2] + 1)
        elif op == "embed":
            v[a[0]] = a[2][v[a[1]].astype(int)]
        else:
            raise ValueError(op)
    return v["out"]


def _consts(name):
    """Every constant array of the program (weights, biases, tables, constants)."""
    return [x for s in _program(name)[0] for x in s if isinstance(x, np.ndarray)]


# -- ONNX ----------------------------------------------------------------------------------------------------
def _onnx_model(name):
    from onnx import TensorProto as TP
    from onnx import helper as h
    from onnx import numpy_helper as nh

    steps, shape, kind = _program(name)
    nodes, inits, counter = [], [], [0]

    def const(value, dtype=np.float32):
        counter[0] += 1
        inits.append(nh.from_array(np.asarray(value).astype(dtype), f"c{counter[0]}"))
        return f"c{counter[0]}"

    def ax(a):                                         # a per-example axis as an ONNX axis (batch first)
        return a + 1 if a >= 0 else a

    for op, *a in steps:
        if op == "dense":
            dst, src, W, b, relu = a
            nodes += [h.make_node("MatMul", [src, const(W)], [dst + "_m"]), h.make_node("Add", [dst + "_m", const(b)],
                                                                                       [dst + ("_b" if relu else "")])]
            if relu:
                nodes.append(h.make_node("Relu", [dst + "_b"], [dst]))
        elif op in ("add", "mul"):
            nodes.append(h.make_node(op.capitalize(), a[1:], [a[0]]))
        elif op in ("addc", "mulc"):
            nodes.append(h.make_node("Add" if op == "addc" else "Mul", [a[1], const(a[2])], [a[0]]))
        elif op == "matmul":
            nodes.append(h.make_node("MatMul", a[1:], [a[0]]))
        elif op == "transpose":
            nodes.append(h.make_node("Transpose", [a[1]], [a[0]], perm=[0, *[p + 1 for p in a[2]]]))
        elif op == "reshape":
            nodes.append(h.make_node("Reshape", [a[1], const([1, *a[2]], np.int64)], [a[0]]))
        elif op == "flatten":
            nodes.append(h.make_node("Flatten", [a[1]], [a[0]], axis=1))
        elif op == "concat":
            nodes.append(h.make_node("Concat", a[1], [a[0]], axis=ax(a[2])))
        elif op == "split":
            nodes.append(h.make_node("Split", [a[1], const(a[2], np.int64)], a[0], axis=ax(a[3])))
        elif op == "slice":
            nodes.append(h.make_node("Slice", [a[1], const([a[3]], np.int64), const([a[4]], np.int64),
                                               const([ax(a[2])], np.int64)], [a[0]]))
        elif op == "embed":
            nodes.append(h.make_node("Gather", [const(a[2]), a[1]], [a[0]], axis=0))
    graph = h.make_graph(nodes, name, [h.make_tensor_value_info("x", TP.INT64 if kind == "ids" else TP.FLOAT,
                                                                 [1, *shape])],
                         [h.make_tensor_value_info("out", TP.FLOAT, [1, CLASSES])], inits)
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])


def _onnx_runner(name):
    ort = pytest.importorskip("onnxruntime")
    model = _onnx_model(name)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    kind = _program(name)[2]

    def run(x):
        return np.concatenate([sess.run(None, {"x": row[None].astype(np.int64 if kind == "ids" else np.float32)})[0]
                               for row in x])
    return model, run


# -- the checks shared by every front end ---------------------------------------------------------------------
def _verify(qm, run, name, x, tmp_path, rtl=False, agree=0.9):
    """float framework == imported float graph; int8 model ~ float model; generated module = integer reference =
    siliconize IR (= RTL simulation when ``rtl``)."""
    framework = run(x)
    assert np.allclose(framework, _run_numpy(name, x), atol=1e-4), "the rendering differs from the NumPy program"
    graph = qm.float_graph
    assert np.allclose(graph.forward(x), framework, atol=1e-4), "the imported float graph differs from the framework"
    result = evaluate(qm, x, np.argmax(framework, axis=-1), framework)               # the accuracy-report terms
    assert result["agreement"] >= agree, result
    rel = np.abs(qm.logits_float(x) - framework).max() / np.abs(framework).max()
    assert rel < 0.15, rel
    path, mod = _generate(tmp_path, qm, outputs="both")
    _check_module_matches(qm, mod, "net", n=300)
    hw, _ = compile_file(path)
    assert hw.warnings == [] and hw.name == "net"
    inputs, _ = generate_inputs(hw, 300, seed=5)
    expected = golden_outputs(mod.net, hw, inputs)
    for args, exp in zip(inputs, expected):                                          # Python = IR
        got = hw.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == exp
    if rtl:
        _simulate_module(tmp_path, path, vectors=300)                                # Python = RTL
    return qm


@pytest.mark.parametrize("name", PROGRAMS)
def test_onnx_graph_ops(name, tmp_path):
    pytest.importorskip("onnx")
    model, run = _onnx_runner(name)
    x = _data(name)
    qm = ml.from_onnx(model, x)
    _verify(qm, run, name, x, tmp_path, rtl=name in ("attention", "embedding"))


# -- PyTorch (torch.export) --------------------------------------------------------------------------------------
def _torch_module(name):
    import torch
    from torch import nn
    from torch.nn import functional as F

    steps, shape, kind = _program(name)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)             # noqa: E731

    class Program(nn.Module):
        def __init__(self):
            super().__init__()
            self.k = nn.ParameterList([nn.Parameter(t(c), requires_grad=False) for c in _consts(name)])

        def forward(self, x):
            v, used = {"x": x}, iter(self.k)
            for op, *a in steps:
                if op == "dense":
                    W, b = next(used), next(used)
                    v[a[0]] = F.linear(v[a[1]], W.T.contiguous(), b)
                    v[a[0]] = torch.relu(v[a[0]]) if a[4] else v[a[0]]
                elif op in ("add", "mul"):
                    v[a[0]] = v[a[1]] + v[a[2]] if op == "add" else v[a[1]] * v[a[2]]
                elif op in ("addc", "mulc"):
                    c = next(used) if isinstance(a[2], np.ndarray) else float(a[2])
                    v[a[0]] = v[a[1]] + c if op == "addc" else v[a[1]] * c
                elif op == "matmul":
                    v[a[0]] = torch.matmul(v[a[1]], v[a[2]])
                elif op == "transpose":
                    v[a[0]] = v[a[1]].permute(0, *[p + 1 for p in a[2]])
                elif op == "reshape":
                    v[a[0]] = v[a[1]].reshape(1, *a[2])
                elif op == "flatten":
                    v[a[0]] = v[a[1]].flatten(1)
                elif op == "concat":
                    v[a[0]] = torch.cat([v[s] for s in a[1]], dim=a[2] + 1)
                elif op == "split":
                    for dst, part in zip(a[0], torch.split(v[a[1]], list(a[2]), dim=a[3] + 1)):
                        v[dst] = part
                elif op == "slice":
                    v[a[0]] = v[a[1]][(slice(None),) * (a[2] + 1) + (slice(a[3], a[4]),)]
                elif op == "embed":
                    v[a[0]] = F.embedding(v[a[1]], next(used))
            return v["out"]

    return Program().eval()


def _torch_runner(name):
    import torch

    module, kind = _torch_module(name), _program(name)[2]
    dtype = torch.int64 if kind == "ids" else torch.float32

    def run(x):
        with torch.no_grad():
            return np.concatenate([module(torch.as_tensor(row[None], dtype=dtype)).numpy() for row in x])
    return module, run


@pytest.mark.parametrize("name", PROGRAMS)
def test_torch_graph_ops(name, tmp_path):
    pytest.importorskip("torch")
    module, run = _torch_runner(name)
    x = _data(name)
    qm = ml.from_torch(module, x)
    _verify(qm, run, name, x, tmp_path)


# -- JAX ---------------------------------------------------------------------------------------------------------
def _jax_function(name):
    import jax.numpy as jnp

    steps = _program(name)[0]

    def fn(params, x):
        v, used = {"x": x}, iter(params)
        for op, *a in steps:
            if op == "dense":
                W, b = next(used), next(used)
                v[a[0]] = v[a[1]] @ W + b
                v[a[0]] = jnp.maximum(v[a[0]], 0) if a[4] else v[a[0]]
            elif op in ("add", "mul"):
                v[a[0]] = v[a[1]] + v[a[2]] if op == "add" else v[a[1]] * v[a[2]]
            elif op in ("addc", "mulc"):
                c = next(used) if isinstance(a[2], np.ndarray) else float(a[2])
                v[a[0]] = v[a[1]] + c if op == "addc" else v[a[1]] * c
            elif op == "matmul":
                v[a[0]] = v[a[1]] @ v[a[2]]
            elif op == "transpose":
                v[a[0]] = jnp.transpose(v[a[1]], (0, *[p + 1 for p in a[2]]))
            elif op == "reshape":
                v[a[0]] = v[a[1]].reshape(1, *a[2])
            elif op == "flatten":
                v[a[0]] = v[a[1]].reshape(1, -1)
            elif op == "concat":
                v[a[0]] = jnp.concatenate([v[s] for s in a[1]], axis=a[2] + 1)
            elif op == "split":
                for dst, part in zip(a[0], jnp.split(v[a[1]], list(np.cumsum(a[2])[:-1]), axis=a[3] + 1)):
                    v[dst] = part
            elif op == "slice":
                v[a[0]] = v[a[1]][(slice(None),) * (a[2] + 1) + (slice(a[3], a[4]),)]
            elif op == "embed":
                v[a[0]] = next(used)[v[a[1]]]
        return v["out"]

    return fn, [np.asarray(c, dtype=np.float32) for c in _consts(name)]


def _jax_runner(name):
    import jax

    fn, params = _jax_function(name)
    kind = _program(name)[2]
    jitted = jax.jit(fn)

    def run(x):
        return np.concatenate([np.asarray(jitted(params, row[None].astype(np.int32 if kind == "ids" else np.float32)))
                               for row in x])
    return fn, params, run


@pytest.mark.parametrize("name", PROGRAMS)
def test_jax_graph_ops(name, tmp_path):
    pytest.importorskip("jax")
    fn, params, run = _jax_runner(name)
    x = _data(name)
    qm = ml.from_jax(fn, params, x)
    _verify(qm, run, name, x, tmp_path)


# -- TensorFlow Lite -----------------------------------------------------------------------------------------------
def _tflite_blob(name):
    import tensorflow as tf

    steps, shape, kind = _program(name)
    consts = [tf.constant(np.asarray(c, dtype=np.float32)) for c in _consts(name)]

    class Program(tf.Module):
        @tf.function
        def __call__(self, x):
            v, used = {"x": x}, iter(consts)
            for op, *a in steps:
                if op == "dense":
                    W, b = next(used), next(used)
                    v[a[0]] = tf.matmul(v[a[1]], W) + b if len(v[a[1]].shape) == 2 else tf.tensordot(v[a[1]], W, 1) + b
                    v[a[0]] = tf.nn.relu(v[a[0]]) if a[4] else v[a[0]]
                elif op in ("add", "mul"):
                    v[a[0]] = v[a[1]] + v[a[2]] if op == "add" else v[a[1]] * v[a[2]]
                elif op in ("addc", "mulc"):
                    c = next(used) if isinstance(a[2], np.ndarray) else float(a[2])
                    v[a[0]] = v[a[1]] + c if op == "addc" else v[a[1]] * c
                elif op == "matmul":
                    v[a[0]] = tf.matmul(v[a[1]], v[a[2]])
                elif op == "transpose":
                    v[a[0]] = tf.transpose(v[a[1]], [0, *[p + 1 for p in a[2]]])
                elif op == "reshape":
                    v[a[0]] = tf.reshape(v[a[1]], [1, *a[2]])
                elif op == "flatten":
                    v[a[0]] = tf.reshape(v[a[1]], [1, -1])
                elif op == "concat":
                    v[a[0]] = tf.concat([v[s] for s in a[1]], axis=a[2] + 1)
                elif op == "split":
                    for dst, part in zip(a[0], tf.split(v[a[1]], list(a[2]), axis=a[3] + 1)):
                        v[dst] = part
                elif op == "slice":
                    v[a[0]] = v[a[1]][(slice(None),) * (a[2] + 1) + (slice(a[3], a[4]),)]
                elif op == "embed":
                    v[a[0]] = tf.gather(next(used), v[a[1]])
            return v["out"]

    module = Program()
    spec = tf.TensorSpec([1, *shape], tf.int32 if kind == "ids" else tf.float32)
    concrete = module.__call__.get_concrete_function(spec)
    return tf.lite.TFLiteConverter.from_concrete_functions([concrete], module).convert()


def _tflite_runner(name):
    import tensorflow as tf

    blob, kind = _tflite_blob(name), _program(name)[2]
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

    def run(x):
        out = []
        for row in x:
            it.set_tensor(i, row[None].astype(np.int32 if kind == "ids" else np.float32))
            it.invoke()
            out.append(it.get_tensor(o).copy())
        return np.concatenate(out)
    return blob, run


@pytest.mark.parametrize("name", PROGRAMS)
def test_tflite_graph_ops(name, tmp_path):
    pytest.importorskip("tensorflow")
    blob, run = _tflite_runner(name)
    x = _data(name)
    qm = ml.from_tflite(blob, x)
    _verify(qm, run, name, x, tmp_path)


# -- Keras (functional models) ---------------------------------------------------------------------------------
KERAS_PROGRAMS = ["residual", "gating", "attention", "wiring", "embedding"]       # Keras has no Split layer


def _keras_model(name):
    import keras
    from keras import layers as L

    steps, shape, kind = _program(name)
    inp = keras.Input(shape=shape, dtype="int32" if kind == "ids" else "float32")
    v = {"x": inp}
    for op, *a in steps:
        if op == "dense":
            layer = L.Dense(a[2].shape[1], activation="relu" if a[4] else None)
            v[a[0]] = layer(v[a[1]])
            layer.set_weights([a[2], a[3]])
        elif op in ("add", "mul"):
            v[a[0]] = (L.Add() if op == "add" else L.Multiply())([v[a[1]], v[a[2]]])
        elif op in ("addc", "mulc"):
            c = np.asarray(a[2], dtype=np.float32)
            v[a[0]] = (L.Rescaling(1.0, offset=c) if op == "addc" else L.Rescaling(float(c)))(v[a[1]])
        elif op == "matmul":
            v[a[0]] = L.Dot(axes=(2, 1))([v[a[1]], v[a[2]]])
        elif op == "transpose":
            v[a[0]] = L.Permute([p + 1 for p in a[2]])(v[a[1]])
        elif op == "reshape":
            v[a[0]] = L.Reshape(a[2])(v[a[1]])
        elif op == "flatten":
            v[a[0]] = L.Flatten()(v[a[1]])
        elif op == "concat":
            v[a[0]] = L.Concatenate(axis=a[2] + 1)([v[s] for s in a[1]])
        elif op == "slice":
            assert a[2] == 0
            v[a[0]] = L.Cropping1D((a[3], v[a[1]].shape[1] - a[4]))(v[a[1]])
        elif op == "embed":
            v[a[0]] = L.Embedding(a[2].shape[0], a[2].shape[1], weights=[a[2]])(v[a[1]])
    return keras.Model(inp, v["out"])


def _keras_runner(name):
    model, kind = _keras_model(name), _program(name)[2]

    def run(x):
        return np.asarray(model.predict(x.astype(np.int32 if kind == "ids" else np.float32), verbose=0))
    return model, run


@pytest.mark.parametrize("name", KERAS_PROGRAMS)
def test_keras_graph_ops(name, tmp_path):
    pytest.importorskip("keras")
    model, run = _keras_runner(name)
    x = _data(name)
    qm = ml.from_keras(model, x)
    _verify(qm, run, name, x, tmp_path)


# -- ops without a framework: batched MatMul (heads), Concat of different scales, constants, row-wise Dense --------
def _numpy_graph():
    rng = np.random.RandomState(7)
    layers = [ml.Reshape((6, 2)), ml.Dense(rng.randn(2, 2), rng.randn(2)), ml.Reshape((2, 3, 2)),
              ml.Transpose((0, 2, 1)), ml.MatMul(), ml.Mul(np.float64(0.5)), ml.Concat(-1), ml.Add(rng.randn(5)),
              ml.Flatten(), ml.Dense(rng.randn(3, 30), rng.randn(3))]
    layers[4].src = (3, 4)                      # (2, 3, 2) @ (2, 2, 3): two heads of Q K^T
    layers[6].src = (6, 3)                      # concatenated with the Dense output: another scale
    return ml.ModelGraph(layers, 12), rng


def test_numpy_graph_ops_are_exact(tmp_path):
    graph, rng = _numpy_graph()
    assert graph.shapes[5] == (2, 3, 3) and graph.shapes[7] == (2, 3, 5) and graph.uses[3] == 3
    assert "MatMul(x 0.5) of #3,#4" in graph.summary()          # the scalar Mul is the MatMul's scale
    x = rng.randn(200, 12)
    qm = ml.from_graph(graph, x)
    assert any(type(s).__name__ == "QRescale" for s in qm.stages)             # the Concat inputs had different scales
    assert np.mean(qm.predict_int(x) == graph.predict(x)) > 0.85
    path, mod = _generate(tmp_path, qm)
    _check_module_matches(qm, mod, "net", n=300)
    _simulate_module(tmp_path, path, vectors=300)


def _with(layer, src):
    layer.src = src
    return layer


def test_the_integer_model_of_a_residual_add_is_the_documented_formula():
    """Add: (a * Ma + b * Mb + half) >> n, both multipliers over one shift; the constant is an int8 operand."""
    rng = np.random.RandomState(2)
    layers = [ml.Dense(rng.randn(4, 4), rng.randn(4)), _with(ml.Add(), (0, 1)), ml.Add(rng.randn(4)),
              ml.Dense(rng.randn(2, 4))]
    qm = ml.from_graph(ml.ModelGraph(layers, 4), rng.randn(100, 4))
    add, add_const = [s for s in qm.stages if type(s).__name__ == "QBinary"]
    assert add.const is None and add_const.const is not None and len(add_const.const) == 4
    x = np.array([[10, -20, 30, 127]])
    h = qm.stages[0].forward(x)
    expect = np.clip((x * add.mult_a + h * add.mult_b + (1 << (add.shift - 1))) >> add.shift, -128, 127)
    assert np.array_equal(add.forward(x, h), expect)


# -- still-unsupported operations keep refusing at import --------------------------------------------------------------
@pytest.mark.parametrize("layers, message", [
    ([ml.Add(), ml.Dense(np.ones((2, 4)))], "reads 1 tensors"),
    ([ml.Dense(np.ones((4, 4))), _with(ml.MatMul(), (0, 1)), ml.Dense(np.ones((2, 16)))],
     "needs \\(..., M, K\\) @ \\(..., K, N\\)"),
    ([ml.Dense(np.ones((3, 4))), _with(ml.Add(), (0, 1)), ml.Dense(np.ones((2, 3)))], "equal shapes"),
    ([ml.Dense(np.ones((4, 4))), ml.Dense(np.ones((4, 4))), _with(ml.Dense(np.ones((2, 4))), (1,))], "never used"),
    ([ml.Dense(np.ones((4, 4))), ml.Gather(np.ones((5, 2))), ml.Dense(np.ones((2, 8)))], "only supported on the model input"),
    ([ml.Slice(0, 3, 3), ml.Dense(np.ones((2, 4)))], "is empty"),
])
def test_graph_errors(layers, message):
    with pytest.raises(ml.UnsupportedLayer, match=message):
        ml.ModelGraph(layers, 4)


def test_embedding_ids_are_not_features():
    layers = [ml.Gather(np.ones((5, 2))), _with(ml.Dense(np.ones((3, 4))), (0,)), _with(ml.Flatten(), (1,)),
              _with(ml.Concat(0), (3, 2)), ml.Dense(np.ones((2, 11)))]
    with pytest.raises(ml.UnsupportedLayer, match="both as token ids"):
        ml.ModelGraph(layers, 4)
    graph = ml.ModelGraph([ml.Gather(np.eye(5)[:, :2] + 1), ml.Flatten(), ml.Dense(np.ones((2, 8)))], 4)
    qm = ml.from_graph(graph, np.array([[0, 1, 2, 3], [4, 3, 2, 1]]))
    assert qm.input_ids == 5
    with pytest.raises(ValueError, match="token ids"):
        qm.forward_int(np.array([[0, 1, 2, 5]]))
    with pytest.raises(ValueError, match="calibration token ids"):
        ml.from_graph(graph, np.array([[0, 1, 2, 7]]))


def test_unsupported_operators_still_refuse_at_import():
    pytest.importorskip("onnx")
    from onnx import TensorProto as TP
    from onnx import helper as h

    def one(op, n_in=1, shape=(1, 4), **kw):
        names = ["x", "y"][:n_in]
        g = h.make_graph([h.make_node(op, names, ["z"], **kw)], "g", [h.make_tensor_value_info(n, TP.FLOAT, list(shape))
                                                                      for n in names],
                         [h.make_tensor_value_info("z", TP.FLOAT, list(shape))])
        return h.make_model(g)

    from siliconize.ml.onnx_frontend import graph_from_onnx
    with pytest.raises(ml.UnsupportedLayer, match="Softplus"):
        graph_from_onnx(one("Softplus"))
    with pytest.raises(ml.UnsupportedLayer, match="exactly one tensor input"):
        graph_from_onnx(one("Add", n_in=2))
    with pytest.raises(ml.UnsupportedLayer, match="batch axis cannot be changed"):
        graph_from_onnx(h.make_model(h.make_graph(
            [h.make_node("Concat", ["x", "x"], ["z"], axis=0)], "g", [h.make_tensor_value_info("x", TP.FLOAT, [1, 4])],
            [h.make_tensor_value_info("z", TP.FLOAT, [2, 4])])))
    with pytest.raises(ml.UnsupportedLayer, match="no Dense"):             # a transpose that only moves the batch axis of 1
        graph_from_onnx(h.make_model(h.make_graph(
            [h.make_node("Transpose", ["x"], ["z"], perm=[1, 0])], "g", [h.make_tensor_value_info("x", TP.FLOAT, [1, 4])],
            [h.make_tensor_value_info("z", TP.FLOAT, [4, 1])])))


def test_torch_unsupported_operation_names_the_operator():
    torch = pytest.importorskip("torch")

    class Bad(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.softplus(x) + x

    with pytest.raises(ml.UnsupportedLayer, match="softplus"):
        ml.from_torch(Bad().eval(), np.random.RandomState(0).randn(5, 4))


def test_normalization_is_not_folded_when_the_input_is_used_again():
    layers = [ml.Dense(np.ones((4, 4))), ml.Add(), ml.Dense(np.ones((2, 4)))]
    layers[1].src = (0, 1)
    graph = ml.ModelGraph(layers, 4)
    with pytest.raises(ml.UnsupportedLayer, match="used again"):
        graph.fold_input_normalization(np.zeros(4), np.ones(4))


def test_jax_einsum_transposed_operand_and_division(tmp_path):
    """``einsum("btd,bsd->bts")`` contracts the last axis of the right operand (a Transpose + MatMul); ``* c`` of a
    constant array is a Mul."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    r = np.random.RandomState(1)
    params = [(r.randn(D, D) / 2).astype(np.float32) for _ in range(3)] + [(r.randn(T * D, CLASSES) / 4).astype(np.float32),
                                                                         (r.rand(T, T) + 0.5).astype(np.float32)]

    def fn(p, x):
        xr = x.reshape(1, T, D)
        q, k, v = xr @ p[0], xr @ p[1], xr @ p[2]
        s = jnp.einsum("btd,bsd->bts", q, k) * p[4]
        return jnp.einsum("bts,bsd->btd", s, v).reshape(1, -1) @ p[3]

    x = r.randn(200, T * D)
    qm = ml.from_jax(fn, params, x)
    kinds = [type(l).__name__ for l in qm.float_graph.layers]
    assert "MatMul" in kinds and "Mul" in kinds
    ref = np.concatenate([np.asarray(jax.jit(fn)(params, row[None].astype(np.float32))) for row in x])
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-4)
    assert evaluate(qm, x, ref.argmax(-1), ref)["agreement"] >= 0.9
    _, mod = _generate(tmp_path, qm)
    _check_module_matches(qm, mod, "net", n=200)
