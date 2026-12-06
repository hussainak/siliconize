# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml GroupNorm (and InstanceNorm: one group per channel) in PyTorch, Keras and ONNX.

A GroupNorm is a composite: the model graph replaces it by a LayerNorm over every group (a group is one row) and a
per-channel Mul and Add, so the hardware is the LayerNorm loop of test_ml_norm.py. Checked as the other layers are: the
importer against the framework's float output, the int8 model against that output (class agreement, logit error), and
Python = NumPy integer model = IR = RTL simulation, bit for bit, on the generated module. The vendor netlist leg is in
test_ml_ise.py.
"""

import io

import pytest

from siliconize.tools import find_verilator

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml.onnx_frontend import graph_from_onnx  # noqa: E402

from .test_ml_recurrent import check  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")

C_IN, C, H, W, GROUPS, N_OUT = 2, 4, 4, 4, 2, 3          # input channels, channels after the convolution, map size


def _params(seed=0):
    r = np.random.RandomState(seed)
    return dict(w=r.randn(C, C_IN, 3, 3) * 0.5, b=r.randn(C) * 0.3, gamma=0.5 + r.rand(C), beta=0.3 * r.randn(C),
                d=r.randn(N_OUT, C * (H // 2) * (W // 2)) * 0.5, e=r.randn(N_OUT) * 0.3)


X = np.random.RandomState(1).randn(200, C_IN * H * W)


def _numpy_graph(p, groups=GROUPS, affine=True):
    norm = ml.GroupNorm(groups, p["gamma"] if affine else None, p["beta"] if affine else None, 1e-5)
    return ml.ModelGraph([ml.Conv2D(p["w"], p["b"], padding=1), norm, ml.ReLU(), ml.MaxPool(2), ml.Flatten(),
                          ml.Dense(p["d"], p["e"])], C_IN * H * W, in_shape=(C_IN, H, W))


# -- the layer, framework-free --------------------------------------------------------------------------
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_group_norm_float_layer_is_the_definition(groups):
    x = np.random.RandomState(2).randn(6, 8 * 5)
    layer = ml.GroupNorm(groups, np.arange(1, 9) * 0.3, np.arange(8) * 0.1, 1e-5)
    layer.in_shapes = ((8, 5),)
    y = layer.forward(x).reshape(6, 8, 5)
    per = x.reshape(6, groups, -1)
    ref = ((per - per.mean(-1, keepdims=True)) / np.sqrt(per.var(-1, keepdims=True) + 1e-5)).reshape(6, 8, 5)
    ref = ref * (np.arange(1, 9) * 0.3)[None, :, None] + (np.arange(8) * 0.1)[None, :, None]
    assert np.allclose(y, ref)


def test_model_graph_replaces_the_composite_by_a_layernorm_and_a_per_channel_affine():
    graph = _numpy_graph(_params())
    assert [type(l).__name__ for l in graph.layers] == ["Conv2D", "Reshape", "LayerNorm", "Reshape", "Mul", "Add", "ReLU",
                                                         "MaxPool", "Flatten", "Dense"]
    assert graph.layers[2].weight.shape == (C * H * W // GROUPS,) and graph.shapes[4] == (C, H, W)
    plain = _numpy_graph(_params(), affine=False)                         # no scale and offset: no Mul, no Add
    assert [type(l).__name__ for l in plain.layers][1:4] == ["Reshape", "LayerNorm", "Reshape"] and plain.layers[4].kind == "ReLU"
    p = _params()
    ref = _numpy_graph(p).forward(X)
    conv = ml.Conv2D(p["w"], p["b"], padding=1)
    conv.in_shape = (C_IN, H, W)
    h = conv.forward(X).reshape(len(X), GROUPS, -1)
    h = ((h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5)).reshape(len(X), C, H, W)
    h = np.maximum(h * p["gamma"][None, :, None, None] + p["beta"][None, :, None, None], 0)
    h = h.reshape(len(X), C, H // 2, 2, W // 2, 2).max(axis=(3, 5)).reshape(len(X), -1)
    assert np.allclose(ref, h @ p["d"].T + p["e"])


def test_group_norm_refusals():
    p = _params()
    with pytest.raises(ml.UnsupportedLayer, match="divisible"):
        _numpy_graph(p, groups=3)
    with pytest.raises(ml.UnsupportedLayer, match="at least one group"):
        ml.GroupNorm(0)
    with pytest.raises(ml.UnsupportedLayer, match="divisible"):
        ml.ModelGraph([ml.Conv2D(p["w"], p["b"]), ml.GroupNorm(2, np.ones(3)), ml.Flatten(), ml.Dense(np.ones((1, 16)))],
                      C_IN * H * W, in_shape=(C_IN, H, W))


@pytest.mark.parametrize("groups", [1, 2, 4], ids=["whole tensor", "two groups", "instance norm"])
def test_int8_group_norm_tracks_float_and_generated_module_is_bit_exact(groups, tmp_path):
    graph = _numpy_graph(_params(), groups)
    qm = ml.from_graph(graph, X)
    assert "QNorm" in [type(s).__name__ for s in qm.stages]
    check(qm, graph.forward(X), X, tmp_path, f"groupnorm {groups} groups", rtl=groups == GROUPS and find_verilator() is not None)


# -- the importers --------------------------------------------------------------------------------------------
def _torch_model(p):
    import torch
    from torch import nn

    net = nn.Sequential(nn.Unflatten(1, (C_IN, H, W)), nn.Conv2d(C_IN, C, 3, padding=1), nn.GroupNorm(GROUPS, C),
                        nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(C * (H // 2) * (W // 2), N_OUT)).eval()
    with torch.no_grad():
        net[1].weight.copy_(torch.tensor(p["w"]))
        net[1].bias.copy_(torch.tensor(p["b"]))
        net[2].weight.copy_(torch.tensor(p["gamma"]))
        net[2].bias.copy_(torch.tensor(p["beta"]))
        net[6].weight.copy_(torch.tensor(p["d"]))
        net[6].bias.copy_(torch.tensor(p["e"]))
        return net, net(torch.tensor(X, dtype=torch.float32)).numpy()


def test_torch_group_norm(tmp_path):
    pytest.importorskip("torch")
    net, reference = _torch_model(_params())
    qm = ml.from_torch(net, X)
    check(qm, reference, X, tmp_path, "groupnorm torch", rtl=find_verilator() is not None)
    assert [l.kind for l in qm.float_graph.layers].count("LayerNorm") == 1


def test_torch_group_norm_without_affine_and_instance_norm():
    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(0)
    net = nn.Sequential(nn.Unflatten(1, (C_IN, H, W)), nn.Conv2d(C_IN, C, 3), nn.GroupNorm(C, C, affine=False),
                        nn.Flatten(), nn.Linear(C * 4, N_OUT)).eval()           # one group per channel: instance norm
    with torch.no_grad():
        reference = net(torch.tensor(X, dtype=torch.float32)).numpy()
    qm = ml.from_torch(net, X)
    assert np.allclose(qm.float_graph.forward(X), reference, atol=1e-4)
    assert np.mean(qm.predict_int(X) == reference.argmax(-1)) > 0.9


def test_keras_group_normalization(tmp_path):
    keras = pytest.importorskip("keras")
    keras.utils.set_random_seed(0)
    # a Keras image input has one channel (its flat order is then the same channels-last and channels-first)
    model = keras.Sequential([keras.layers.Input((H, W, 1)), keras.layers.Conv2D(C, 3, padding="same"),
                              keras.layers.GroupNormalization(groups=GROUPS, epsilon=1e-5), keras.layers.ReLU(),
                              keras.layers.MaxPooling2D(2), keras.layers.Flatten(), keras.layers.Dense(N_OUT)])
    p = _params()
    model.layers[1].set_weights([p["gamma"], p["beta"]])
    x = np.random.RandomState(5).randn(200, H * W)
    reference = model.predict(x.reshape(-1, H, W, 1), verbose=0)
    qm = ml.from_keras(model, x)
    assert [l.kind for l in qm.float_graph.layers].count("LayerNorm") == 1
    check(qm, reference, x, tmp_path, "groupnorm keras", rtl=find_verilator() is not None)


def test_keras_group_normalization_refusals():
    keras = pytest.importorskip("keras")
    seq = keras.Sequential([keras.layers.Input((4, 4)), keras.layers.LSTM(4, return_sequences=True),
                            keras.layers.GroupNormalization(groups=2), keras.layers.Flatten(), keras.layers.Dense(2)])
    with pytest.raises(ml.UnsupportedLayer, match="GroupNormalization"):
        ml.from_keras(seq, np.zeros((4, 16)))
    after_flatten = keras.Sequential([keras.layers.Input((4, 4, 1)), keras.layers.Conv2D(2, 3), keras.layers.Flatten(),
                                      keras.layers.GroupNormalization(groups=2), keras.layers.Dense(2)])
    with pytest.raises(ml.UnsupportedLayer, match="GroupNormalization"):
        ml.from_keras(after_flatten, np.zeros((4, 16)))


def _onnx_group_norm(p, opset, per_group=False):
    """A model with the ``GroupNormalization`` operator itself (opset 18: a scale per group; opset 21: per channel)."""
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh

    scale = p["gamma"].reshape(GROUPS, -1)[:, 0] if per_group else p["gamma"]
    bias = p["beta"].reshape(GROUPS, -1)[:, 0] if per_group else p["beta"]
    nodes = [h.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
             h.make_node("GroupNormalization", ["c", "s", "o"], ["n"], num_groups=GROUPS, epsilon=1e-5),
             h.make_node("Relu", ["n"], ["r"]), h.make_node("MaxPool", ["r"], ["m"], kernel_shape=[2, 2], strides=[2, 2]),
             h.make_node("Flatten", ["m"], ["f"]), h.make_node("Gemm", ["f", "d", "e"], ["y"], transB=1)]
    inits = [nh.from_array(np.asarray(v, np.float32), k) for k, v in
             dict(w=p["w"], b=p["b"], s=scale, o=bias, d=p["d"], e=p["e"]).items()]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, C_IN, H, W])],
                     [h.make_tensor_value_info("y", T.FLOAT, [1, N_OUT])], inits)
    return h.make_model(g, opset_imports=[h.make_opsetid("", opset)])


@pytest.mark.parametrize("opset, per_group", [(18, True), (21, False)], ids=["opset 18 (scale per group)", "opset 21 (per channel)"])
def test_onnx_group_normalization_operator(opset, per_group):
    pytest.importorskip("onnx")
    p = _params()
    if per_group:       # the operator's scale is one number per group: the reference repeats it over the group's channels
        for k in ("gamma", "beta"):
            p[k] = np.repeat(p[k].reshape(GROUPS, -1)[:, 0], C // GROUPS)
    model = _onnx_group_norm(p, opset, per_group)
    graph = graph_from_onnx(model)
    assert [l.kind for l in graph.layers].count("LayerNorm") == 1
    # the float graph is the definition of the operator (the reference is the same numbers as the torch model's)
    assert np.allclose(graph.forward(X), _numpy_graph(p).forward(X), atol=1e-4)
    qm = ml.from_onnx(model, X)
    assert np.mean(qm.predict_int(X) == graph.predict(X)) > 0.9


def test_onnx_exported_torch_group_norm_matches_onnxruntime(tmp_path):
    """PyTorch exports GroupNorm as Reshape, InstanceNormalization, Reshape, Mul, Add (shape arithmetic around it)."""
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    import onnx

    net, reference = _torch_model(_params())
    buf = io.BytesIO()
    torch.onnx.export(net, (torch.tensor(X[:1], dtype=torch.float32),), buf, opset_version=13, dynamo=False)
    model = onnx.load_from_string(buf.getvalue())
    assert "InstanceNormalization" in [n.op_type for n in model.graph.node]
    graph = graph_from_onnx(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ort_out = np.concatenate([session.run(None, {session.get_inputs()[0].name: row[None].astype(np.float32)})[0] for row in X])
    assert np.allclose(graph.forward(X), ort_out, atol=1e-4) and np.allclose(ort_out, reference, atol=1e-4)
    check(ml.from_onnx(model, X), ort_out, X, tmp_path, "groupnorm onnx (exported)", rtl=False)


def test_onnx_instance_normalization_operator():
    pytest.importorskip("onnx")
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh

    p = _params()
    d = np.random.RandomState(1).randn(N_OUT, C * 4)
    nodes = [h.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3]),
             h.make_node("InstanceNormalization", ["c", "s", "o"], ["n"], epsilon=1e-5),
             h.make_node("Flatten", ["n"], ["f"]), h.make_node("Gemm", ["f", "d"], ["y"], transB=1)]
    inits = [nh.from_array(np.asarray(v, np.float32), k) for k, v in
             dict(w=p["w"], b=p["b"], s=p["gamma"], o=p["beta"], d=d).items()]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, C_IN, H, W])],
                     [h.make_tensor_value_info("y", T.FLOAT, [1, N_OUT])], inits)
    graph = graph_from_onnx(h.make_model(g, opset_imports=[h.make_opsetid("", 13)]))
    conv = ml.Conv2D(p["w"], p["b"])
    conv.in_shape = (C_IN, H, W)
    y = conv.forward(X).reshape(len(X), C, -1)
    y = (y - y.mean(-1, keepdims=True)) / np.sqrt(y.var(-1, keepdims=True) + 1e-5)
    y = y * p["gamma"][None, :, None] + p["beta"][None, :, None]
    assert np.allclose(graph.forward(X), y.reshape(len(X), -1) @ d.astype(np.float32).T, atol=1e-4)
