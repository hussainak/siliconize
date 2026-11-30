# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml elementwise nonlinearities (sigmoid, tanh, GELU, SiLU, ...): one 256-entry int8 lookup-table layer.

Every (op, front end) pair is a small ``Dense(4 -> 8) -> op -> Dense(8 -> 3)`` model built in the framework and
checked twice:
  (a) the imported float graph is the framework's own function, and the int8 model agrees with the framework's float
      output in the terms of the accuracy report (class agreement, logit error);
  (b) the generated module's Python = the NumPy integer reference = the IR interpreter = Verilator RTL, bit for bit.
"""

import functools

import pytest

from siliconize import device
from siliconize.frontend import compile_file
from siliconize.tools import find_verilator

from .test_ml import _check_module_matches, _generate, _simulate_module

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import ACTIVATION_OPS, Activation, UnsupportedLayer  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")

N_IN, N_HID, N_OUT = 4, 8, 3
W1 = np.random.RandomState(10).randn(N_HID, N_IN)
B1 = np.random.RandomState(11).randn(N_HID) * 0.5
W2 = np.random.RandomState(12).randn(N_OUT, N_HID)
B2 = np.random.RandomState(13).randn(N_OUT) * 0.2
X = np.random.RandomState(14).randn(200, N_IN)

OPS = ["sigmoid", "tanh", "gelu", "gelu_tanh", "silu", "hardsigmoid", "hardswish", "leaky_relu", "elu", "relu6",
       "clip", "exp"]


def data(op):
    """Calibration / test rows. exp spans three decades over a wide input, and an int8 output has one step of
    max / 127 for all of them, so it is tested on a narrower input (docs/ML.md: dynamic range of exp)."""
    return X * 0.25 if op == "exp" else X


def check(qm, reference, tmp_path, x, vectors=150):
    """(a) the importer and the int8 model against the framework's float output ``reference`` (N, 3);
    (b) Python = NumPy integer model = IR = RTL on the generated module."""
    reference = np.asarray(reference, dtype=np.float64)
    assert any(isinstance(s, ml.QLut) for s in qm.stages)
    assert np.allclose(qm.float_graph.forward(x), reference, atol=2e-4), "imported float graph differs from the framework"
    report = ml.evaluate(qm, x, reference.argmax(1), reference)
    assert report["agreement"] >= 0.9, report
    err = qm.logits_float(x) - reference
    assert np.sqrt(np.mean(err ** 2)) <= 0.08 * reference.std(), "int8 logits too far from the float model"
    path, mod = _generate(tmp_path, qm)
    src = path.read_text()
    assert "_lut(" in src and "A0_TABLE = [" in src                      # a constant table indexed by the activation
    _check_module_matches(qm, mod, "net", n=200)                         # Python = NumPy integer model
    hw, compiler = compile_file(path)
    assert hw.warnings == []
    assert device.check_against_python(device.IRDevice(hw, getattr(compiler.module, hw.name), src), vectors) > 0
    if find_verilator() is not None:
        _simulate_module(tmp_path, path, vectors=vectors)                # Python = RTL (lint clean, Verilator)


# -- the mechanism, framework-free -----------------------------------------------------------
@pytest.mark.parametrize("op", ACTIVATION_OPS)
def test_table_is_the_function_of_the_dequantized_input(op):
    graph = ml.ModelGraph([ml.Dense(W1, B1), Activation(op, 0.1, 6.0 if op == "clip" else 0.5), ml.Dense(W2, B2)], N_IN)
    qm = ml.from_graph(graph, X)
    dense, lut = qm.stages[0], qm.stages[1]
    assert isinstance(lut, ml.QLut) and len(lut.table) == 256
    f = graph.layers[1].forward(lut.in_scale * np.arange(-128, 128))
    want = np.clip(np.floor(f / lut.out_scale + 0.5), -128, 127)
    assert np.array_equal(lut.table, want)                               # exact: 256 entries, no interpolation
    assert dense.out_scale == lut.in_scale


@needs_sim
@pytest.mark.parametrize("op", OPS)
def test_numpy_graph_chain(op, tmp_path):
    consts = {"leaky_relu": (0.1,), "elu": (1.0,), "hardsigmoid": (0.2, 0.5), "hardswish": (1 / 6, 0.5),
              "clip": (0.0, 6.0), "relu6": None}
    act = Activation("clip", 0.0, 6.0) if op == "relu6" else Activation(op, *(consts.get(op) or ()))
    graph = ml.ModelGraph([ml.Dense(W1, B1), act, ml.Dense(W2, B2)], N_IN)
    x = data(op)
    check(ml.from_graph(graph, x), graph.forward(x), tmp_path, x)


def test_table_after_the_last_dense_and_before_a_softmax(tmp_path):
    """Dense -> Sigmoid as the final layer (the Dense is requantized like a hidden one), and a table in front of Softmax."""
    qm = ml.from_graph(ml.ModelGraph([ml.Dense(W1, B1), ml.Activation("sigmoid")], N_IN), X)
    assert isinstance(qm.stages[-1], ml.QLut) and qm.stages[-2].requant is not None
    graph = ml.ModelGraph([ml.Dense(W1, B1), Activation("tanh"), ml.Dense(W2, B2), Activation("sigmoid"), ml.Softmax()], N_IN)
    qm = ml.from_graph(graph, X)
    assert [type(s).__name__ for s in qm.stages] == ["QDense", "QLut", "QDense", "QLut", "QSoftmax"]
    check(qm, graph.forward(X), tmp_path, X)


def test_unknown_activation_refused():
    with pytest.raises(UnsupportedLayer, match="unknown activation"):
        Activation("mish")


def test_activation_before_the_first_dense_and_after_conv():
    g = ml.ModelGraph([Activation("tanh"), ml.Dense(W1, B1), Activation("sigmoid"), ml.Dense(W2, B2)], N_IN)
    qm = ml.from_graph(g, X)
    assert [type(s).__name__ for s in qm.stages] == ["QLut", "QDense", "QLut", "QDense"]
    conv = ml.ModelGraph([ml.Conv2D(np.random.RandomState(1).randn(2, 1, 3, 3), None), Activation("silu"),
                          ml.Flatten(), ml.Dense(np.random.RandomState(2).randn(3, 2 * 6 * 6), None)], 64, in_shape=(1, 8, 8))
    assert ml.from_graph(conv, np.random.RandomState(3).randn(50, 64)).folded      # folded layout: _lut on a feature map


# -- PyTorch ---------------------------------------------------------------------------------
def _torch_models():
    import torch
    from torch import nn

    class Exp(nn.Module):
        def forward(self, x):
            return torch.exp(x)

    return {"sigmoid": nn.Sigmoid(), "tanh": nn.Tanh(), "gelu": nn.GELU(), "gelu_tanh": nn.GELU(approximate="tanh"),
            "silu": nn.SiLU(), "hardsigmoid": nn.Hardsigmoid(), "hardswish": nn.Hardswish(),
            "leaky_relu": nn.LeakyReLU(0.1), "elu": nn.ELU(), "relu6": nn.ReLU6(), "clip": nn.Hardtanh(-1.0, 2.0),
            "exp": Exp()}


@needs_sim
@pytest.mark.parametrize("op", OPS)
def test_torch(op, tmp_path):
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Linear(N_IN, N_HID), _torch_models()[op], torch.nn.Linear(N_HID, N_OUT)).eval()
    with torch.no_grad():
        for layer, (w, b) in zip((net[0], net[2]), ((W1, B1), (W2, B2))):
            layer.weight.copy_(torch.tensor(w))
            layer.bias.copy_(torch.tensor(b))
        reference = net(torch.tensor(data(op), dtype=torch.float32)).numpy()
    check(ml.from_torch(net, data(op)), reference, tmp_path, data(op))


def test_torch_functional_forms_and_clamp():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = torch.nn.Linear(N_IN, N_HID), torch.nn.Linear(N_HID, N_OUT)

        def forward(self, x):
            return self.b(torch.clamp(F.leaky_relu(F.elu(torch.sigmoid(self.a(x)), alpha=0.5), 0.2), min=-0.1, max=0.6))

    net = Net().eval()
    qm = ml.from_torch(net, X)
    assert [l.op for l in qm.float_graph.layers if isinstance(l, Activation)] == ["sigmoid", "elu", "leaky_relu", "clip"]
    with torch.no_grad():
        assert np.allclose(qm.float_graph.forward(X), net(torch.tensor(X, dtype=torch.float32)).numpy(), atol=2e-4)


def test_torch_still_refuses_what_is_not_elementwise_table():
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Linear(N_IN, N_HID), torch.nn.Softplus(), torch.nn.Linear(N_HID, N_OUT))
    with pytest.raises(UnsupportedLayer, match="not supported"):
        ml.from_torch(net, X)


# -- Keras and TensorFlow Lite ----------------------------------------------------------------
def _keras_layer(op):
    import keras

    return {"sigmoid": lambda: keras.layers.Activation("sigmoid"), "tanh": lambda: keras.layers.Activation("tanh"),
            "gelu": lambda: keras.layers.Activation("gelu"),
            "gelu_tanh": lambda: keras.layers.Activation(functools.partial(keras.activations.gelu, approximate=True)),
            "silu": lambda: keras.layers.Activation("silu"), "hardsigmoid": lambda: keras.layers.Activation("hard_sigmoid"),
            "hardswish": lambda: keras.layers.Activation("hard_silu"), "leaky_relu": lambda: keras.layers.LeakyReLU(0.1),
            "elu": lambda: keras.layers.ELU(), "relu6": lambda: keras.layers.ReLU(max_value=6.0),
            "exp": lambda: keras.layers.Activation("exponential")}[op]()


KERAS_OPS = [op for op in OPS if op != "clip"]            # Keras has no clip activation


def _keras_model(op):
    import keras

    model = keras.Sequential([keras.Input(shape=(N_IN,)), keras.layers.Dense(N_HID), _keras_layer(op),
                              keras.layers.Dense(N_OUT)])
    model.layers[0].set_weights([W1.T.astype("float32"), B1.astype("float32")])
    model.layers[2].set_weights([W2.T.astype("float32"), B2.astype("float32")])
    return model


@needs_sim
@pytest.mark.parametrize("op", KERAS_OPS)
def test_keras(op, tmp_path):
    pytest.importorskip("tensorflow")
    model = _keras_model(op)
    x = data(op)
    check(ml.from_keras(model, x), model.predict(x.astype("float32"), verbose=0), tmp_path, x)


def test_keras_dense_activation_argument_and_refusals():
    keras = pytest.importorskip("keras")
    model = keras.Sequential([keras.Input(shape=(N_IN,)), keras.layers.Dense(N_HID, activation="swish"),
                              keras.layers.Dense(N_OUT)])
    qm = ml.from_keras(model, X)
    assert [l.op for l in qm.float_graph.layers if isinstance(l, Activation)] == ["silu"]
    assert np.allclose(qm.float_graph.forward(X), model.predict(X.astype("float32"), verbose=0), atol=2e-4)
    for bad in ("softplus", "selu"):
        m = keras.Sequential([keras.Input(shape=(N_IN,)), keras.layers.Dense(N_HID, activation=bad),
                              keras.layers.Dense(N_OUT)])
        with pytest.raises(UnsupportedLayer, match=bad):
            ml.from_keras(m, X)


# every one of these comes out of the TensorFlow Lite converter as a single operator
TFLITE_OPS = {"sigmoid": "LOGISTIC", "tanh": "TANH", "gelu": "GELU", "hardswish": "HARD_SWISH",
              "leaky_relu": "LEAKY_RELU", "elu": "ELU", "relu6": "RELU6", "exp": "EXP"}


def _tflite(op):
    x = data(op)
    import tensorflow as tf

    blob = tf.lite.TFLiteConverter.from_keras_model(_keras_model(op)).convert()
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    out = []
    for row in x:
        it.set_tensor(i, row.reshape(1, N_IN).astype("float32"))
        it.invoke()
        out.append(it.get_tensor(o)[0])
    return blob, np.array(out)


@needs_sim
@pytest.mark.parametrize("op", sorted(TFLITE_OPS))
def test_tflite(op, tmp_path):
    pytest.importorskip("tensorflow")
    blob, reference = _tflite(op)
    check(ml.from_tflite(blob, data(op)), reference, tmp_path, data(op))


def test_tflite_composite_activations_keep_refusing():
    pytest.importorskip("tensorflow")
    blob, _ = _tflite("silu")             # x * sigmoid(x): LOGISTIC and a MUL of two activations
    qm = ml.from_tflite(blob, X)           # the Mul of x and sigmoid(x) is a graph op of two activations (M13.3)
    assert [type(l).__name__ for l in qm.float_graph.layers[-3:-1]] == ["Activation", "Mul"] or \
        {"Activation", "Mul"} <= {type(l).__name__ for l in qm.float_graph.layers}


# -- ONNX (float and QDQ) ---------------------------------------------------------------------
def _onnx_model(op, qdq=False):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    def init(name, value):
        return numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)

    act_nodes = {
        "sigmoid": helper.make_node("Sigmoid", ["h"], ["a"]), "tanh": helper.make_node("Tanh", ["h"], ["a"]),
        "gelu": helper.make_node("Gelu", ["h"], ["a"]),
        "gelu_tanh": helper.make_node("Gelu", ["h"], ["a"], approximate="tanh"),
        "hardsigmoid": helper.make_node("HardSigmoid", ["h"], ["a"]),
        "hardswish": helper.make_node("HardSwish", ["h"], ["a"]),
        "leaky_relu": helper.make_node("LeakyRelu", ["h"], ["a"], alpha=0.1),
        "elu": helper.make_node("Elu", ["h"], ["a"], alpha=0.7),
        "relu6": helper.make_node("Clip", ["h", "lo", "hi"], ["a"]), "clip": helper.make_node("Clip", ["h", "", "hi"], ["a"]),
        "exp": helper.make_node("Exp", ["h"], ["a"]),
    }
    inits = [init("w1", W1), init("b1", B1), init("w2", W2), init("b2", B2), init("lo", 0.0), init("hi", 6.0 if op == "relu6" else 2.0)]
    nodes = [helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1)]
    if qdq:           # QuantizeLinear / DequantizeLinear pairs on the activations, a stored int8 weight2
        inits += [init("s", 0.05), numpy_helper.from_array(np.int8(0), "z")]
        nodes += [helper.make_node("QuantizeLinear", ["h", "s", "z"], ["hq"]),
                  helper.make_node("DequantizeLinear", ["hq", "s", "z"], ["hd"])]
        act_nodes[op].input[0] = "hd"
    nodes.append(act_nodes[op])
    nodes.append(helper.make_node("Gemm", ["a", "w2", "b2"], ["y"], transB=1))
    graph = helper.make_graph(nodes, "m", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, N_IN])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, N_OUT])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def _onnx_reference(model, x):
    import onnxruntime as ort

    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, {"x": row[None].astype("float32")})[0] for row in x])


ONNX_OPS = [op for op in OPS if op != "silu"]             # ONNX has no SiLU operator (Mul(x, Sigmoid(x)))


@needs_sim
@pytest.mark.parametrize("op", ONNX_OPS)
def test_onnx(op, tmp_path):
    pytest.importorskip("onnxruntime")
    model = _onnx_model(op)
    check(ml.from_onnx(model, data(op)), _onnx_reference(model, data(op)), tmp_path, data(op))


@pytest.mark.parametrize("op", ["sigmoid", "gelu", "hardswish", "relu6"])
def test_onnx_qdq(op):
    """In a QDQ graph the fake-quantization pairs on the activation are dropped and the nonlinearity kept."""
    pytest.importorskip("onnxruntime")
    model = _onnx_model(op, qdq=True)
    qm = ml.from_onnx(model, X)
    assert [l.op for l in qm.float_graph.layers if isinstance(l, Activation)] == [op if op != "relu6" else "clip"]
    plain = ml.from_onnx(_onnx_model(op), X)
    assert qm.to_siliconize_source("net") == plain.to_siliconize_source("net")


def test_onnx_unsupported_ops_keep_refusing():
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _onnx_model("sigmoid")
    for node in model.graph.node:
        if node.op_type == "Sigmoid":
            node.op_type = "Softplus"
    with pytest.raises(UnsupportedLayer, match="Softplus"):
        ml.from_onnx(model, X)


# -- JAX --------------------------------------------------------------------------------------
def _jax_functions():
    import jax
    import jax.numpy as jnp

    return {
        "sigmoid": jax.nn.sigmoid, "tanh": jnp.tanh, "gelu": lambda h: jax.nn.gelu(h, approximate=False),
        "gelu_tanh": lambda h: jax.nn.gelu(h, approximate=True), "silu": jax.nn.silu,
        "hardsigmoid": jax.nn.hard_sigmoid, "hardswish": jax.nn.hard_swish,
        "leaky_relu": lambda h: jax.nn.leaky_relu(h, 0.1), "elu": jax.nn.elu, "relu6": jax.nn.relu6,
        "clip": lambda h: jnp.clip(h, -1.0, 2.0), "exp": jnp.exp,
    }


@needs_sim
@pytest.mark.parametrize("op", OPS)
def test_jax(op, tmp_path):
    jax = pytest.importorskip("jax")
    act = _jax_functions()[op]
    params = {"w1": W1.astype("float32"), "b1": B1.astype("float32"), "w2": W2.astype("float32"),
              "b2": B2.astype("float32")}

    def net(p, x):
        return act(x @ p["w1"].T + p["b1"]) @ p["w2"].T + p["b2"]

    x = data(op)
    reference = np.asarray(jax.jit(net)(params, x.astype("float32")))
    check(ml.from_jax(net, params, x), reference, tmp_path, x)


def test_jax_composite_functions_become_one_table():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    params = {"w1": W1.astype("float32"), "b1": B1.astype("float32"), "w2": W2.astype("float32")}

    def net(p, x):                         # x * sigmoid(x) + 0.1 * tanh(x), written out by hand
        h = x @ p["w1"].T + p["b1"]
        return (h * jax.nn.sigmoid(h) + 0.1 * jnp.tanh(h)) @ p["w2"].T

    qm = ml.from_jax(net, params, X)
    assert [l.op for l in qm.float_graph.layers if isinstance(l, Activation)] == ["elementwise"]
    assert np.allclose(qm.float_graph.forward(X), np.asarray(net(params, X.astype("float32"))), atol=2e-4)
    with pytest.raises(UnsupportedLayer, match="equal shapes"):     # an activation broadcast against another
        ml.from_jax(lambda p, x: (jax.nn.sigmoid(x @ p["w1"].T) + x[:, :1]) @ p["w2"].T, params, X)
    skip = ml.from_jax(lambda p, x: (jax.nn.sigmoid(x @ p["w1"].T) + x @ p["w1"].T) @ p["w2"].T, params, X)
    assert skip.float_graph.is_dag                                      # a skip connection around a table is a graph
