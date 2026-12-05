# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml grouped, depthwise (``groups=``) and dilated (``dilation=``) convolutions in every importer that has them.

Chain under test, as in test_ml_cnn.py: framework float model = ModelGraph float model; the int8 integer model =
generated Python module = siliconize IR = RTL simulation (bit-exact); the int8 model against the float model (accuracy,
measured as agreement of the predicted class). The vendor netlist leg is in test_ml_ise.py.
"""

import importlib.util

import pytest

from benchmarks import harness
from siliconize.board_design import board_defaults
from siliconize.frontend import compile_file
from siliconize.tools import find_verilator

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml.onnx_frontend import graph_from_onnx  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")


def _load(path):
    spec = importlib.util.spec_from_file_location(f"_conv_variant_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def graph(variant, seed=0):
    """A small CNN of one convolution kind (then a Dense head); the input is (4, 4, 4), (4, 1, 8) for conv1d."""
    rng = np.random.RandomState(seed)
    r = rng.randn
    shape = (4, 4, 4)
    if variant == "grouped":              # 4 -> 6 channels in 2 groups, padded; then 6 -> 4 in 2 groups
        layers = [ml.Conv2D(r(6, 2, 3, 3) * 0.5, r(6) * 0.2, padding=1, groups=2), ml.ReLU(),
                  ml.Conv2D(r(4, 3, 1, 1) * 0.5, r(4) * 0.2, groups=2), ml.ReLU(), ml.MaxPool(2),
                  ml.Flatten(), ml.Dense(r(3, 4 * 2 * 2) * 0.5, r(3))]
    elif variant == "depthwise":          # a depthwise convolution (channel multiplier 2, strided), then a pointwise one
        layers = [ml.Conv2D(r(8, 1, 3, 3) * 0.5, r(8) * 0.2, stride=2, padding=1, groups=4), ml.ReLU(),
                  ml.Conv2D(r(5, 8, 1, 1) * 0.5, r(5) * 0.2), ml.ReLU(), ml.Flatten(), ml.Dense(r(3, 5 * 2 * 2) * 0.5, r(3))]
    elif variant == "conv1d":             # grouped 1-D: a Conv2D of height 1
        shape = (4, 1, 8)
        layers = [ml.Conv1D(r(4, 2, 3) * 0.5, r(4) * 0.2, padding=1, groups=2), ml.ReLU(), ml.Flatten(),
                  ml.Dense(r(3, 4 * 8) * 0.5, r(3))]
    elif variant == "dilated":            # 3x3 taps 2 apart (padded to keep the size), then 2x2 taps with dilation (1, 2)
        shape = (2, 5, 5)
        layers = [ml.Conv2D(r(3, 2, 3, 3) * 0.5, r(3) * 0.2, padding=2, dilation=2), ml.ReLU(),
                  ml.Conv2D(r(2, 3, 2, 2) * 0.5, r(2) * 0.2, dilation=(1, 2)), ml.ReLU(), ml.Flatten(),
                  ml.Dense(r(3, 2 * 4 * 3) * 0.5, r(3))]
    elif variant == "dilated1d":
        shape = (2, 1, 8)
        layers = [ml.Conv1D(r(4, 2, 3) * 0.5, r(4) * 0.2, padding=2, dilation=2), ml.ReLU(), ml.Flatten(),
                  ml.Dense(r(3, 4 * 8) * 0.5, r(3))]
    elif variant == "dilated_depthwise":  # both: a dilated depthwise convolution, strided
        layers = [ml.Conv2D(r(4, 1, 3, 3) * 0.5, r(4) * 0.2, stride=2, padding=2, dilation=2, groups=4), ml.ReLU(),
                  ml.Flatten(), ml.Dense(r(3, 4 * 2 * 2) * 0.5, r(3))]
    else:
        raise ValueError(variant)
    return ml.ModelGraph(layers, int(np.prod(shape)), in_shape=shape), rng


VARIANTS = ["grouped", "depthwise", "conv1d", "dilated", "dilated1d", "dilated_depthwise"]


# -- the float layer -----------------------------------------------------------------------------------------
def test_grouped_float_layer_matches_naive_loops():
    rng = np.random.RandomState(0)
    conv = ml.Conv2D(rng.randn(6, 2, 3, 2), rng.randn(6), stride=(2, 1), padding=(1, 0), groups=3)
    g = ml.ModelGraph([conv, ml.Flatten(), ml.Dense(rng.randn(2, 6 * 3 * 5))], 6 * 5 * 6, in_shape=(6, 5, 6))
    x = rng.randn(4, 180)
    maps = np.pad(x.reshape(4, 6, 5, 6), ((0, 0), (0, 0), (1, 1), (0, 0)))
    oh, ow = (5 + 2 - 3) // 2 + 1, 6 - 2 + 1
    y = np.zeros((4, 6, oh, ow))
    for o in range(6):
        first = o // 2 * 2                                    # group of o: o // (out / groups); 2 channels per group
        for r in range(oh):
            for c in range(ow):
                win = maps[:, first:first + 2, 2 * r:2 * r + 3, c:c + 2]
                y[:, o, r, c] = (win * conv.weight[o]).sum(axis=(1, 2, 3)) + conv.bias[o]
    assert np.allclose(conv.forward(x), y.reshape(4, -1))
    assert g.shapes[1] == (6, oh, ow)


def test_one_group_per_channel_is_depthwise():
    rng = np.random.RandomState(1)
    w = rng.randn(3, 1, 2, 2)
    x = rng.randn(5, 3 * 4 * 4)
    depthwise = ml.Conv2D(w, None, groups=3)
    depthwise.in_shape = (3, 4, 4)
    y = depthwise.forward(x).reshape(5, 3, 3, 3)
    for c in range(3):                                        # each channel alone through its own 1-channel kernel
        single = ml.Conv2D(w[c:c + 1], None)
        single.in_shape = (1, 4, 4)
        assert np.allclose(single.forward(x.reshape(5, 3, 16)[:, c]).reshape(5, 3, 3), y[:, c])


def test_dilated_float_layer_matches_naive_loops():
    rng = np.random.RandomState(4)
    conv = ml.Conv2D(rng.randn(3, 2, 2, 3), rng.randn(3), stride=(1, 2), padding=(1, 2), dilation=(2, 3))
    g = ml.ModelGraph([conv, ml.Flatten(), ml.Dense(rng.randn(2, 3 * 6 * 3))], 2 * 6 * 7, in_shape=(2, 6, 7))
    x = rng.randn(4, 84)
    maps = np.pad(x.reshape(4, 2, 6, 7), ((0, 0), (0, 0), (1, 1), (2, 2)))
    oh, ow = (6 + 2 - 3) // 1 + 1, (7 + 4 - 7) // 2 + 1                  # windows span (2 - 1) * 2 + 1 = 3 and (3 - 1) * 3 + 1 = 7
    y = np.zeros((4, 3, oh, ow))
    for o in range(3):
        for r in range(oh):
            for c in range(ow):
                for dy in range(2):
                    for dx in range(3):
                        y[:, o, r, c] += (maps[:, :, r + 2 * dy, 2 * c + 3 * dx] * conv.weight[o, :, dy, dx]).sum(axis=1)
                y[:, o, r, c] += conv.bias[o]
    assert conv.extent == (3, 7) and np.allclose(conv.forward(x), y.reshape(4, -1))
    assert g.shapes[1] == (3, oh, ow)


def test_dilated_window_that_does_not_fit_is_refused():
    with pytest.raises(ml.UnsupportedLayer, match="window does not fit"):
        ml.ModelGraph([ml.Conv2D(np.ones((1, 1, 3, 3)), dilation=3), ml.Flatten(), ml.Dense(np.ones((1, 1)))], 36,
                      in_shape=(1, 6, 6))


@pytest.mark.parametrize("weight, groups, message", [
    ((4, 2, 3, 3), 2, "expects 4 input channels"),                     # the model gives 3 channels
    ((3, 1, 3, 3), 2, "cannot have 2 groups"),
])
def test_bad_group_counts(weight, groups, message):
    with pytest.raises(ml.UnsupportedLayer, match=message):
        ml.ModelGraph([ml.Conv2D(np.ones(weight), groups=groups)], 3 * 4 * 4, in_shape=(3, 4, 4))


def test_input_normalization_is_refused_for_a_grouped_first_layer():
    g, _ = graph("grouped")
    with pytest.raises(ml.UnsupportedLayer, match="ungrouped"):
        g.fold_input_normalization(0.0, 2.0)


@pytest.mark.parametrize("variant", ["depthwise", "dilated"])
def test_float_inference_refuses_grouped_and_dilated_convolutions(variant):
    g, rng = graph(variant)
    with pytest.raises(ml.UnsupportedLayer, match="grouped, depthwise and dilated"):
        ml.from_graph(g, rng.randn(20, g.in_features), weight_format="float16")


# -- quantization, the generated module (Python), IR and RTL -------------------------------------------------
@pytest.mark.parametrize("variant", VARIANTS)
def test_quantized_grouped_cnn_tracks_float_model(variant):
    g, rng = graph(variant)
    x = rng.randn(300, g.in_features)
    qm = ml.from_graph(g, x)
    assert np.mean(qm.predict_int(x) == g.predict(x)) > 0.9
    assert qm.folded and any(getattr(s, "groups", 1) > 1 or getattr(s, "dilation", (1, 1)) != (1, 1) for s in qm.stages)


@pytest.mark.parametrize("variant", VARIANTS)
def test_generated_module_equals_integer_reference(tmp_path, variant):
    g, rng = graph(variant, seed=3)
    qm = ml.from_graph(g, rng.randn(200, g.in_features))
    path = tmp_path / "net.py"
    qm.write(path, "net")
    mod = _load(path)
    q = np.vstack([rng.randint(-128, 128, size=(25, g.in_features)), np.full(g.in_features, 127),
                   np.full(g.in_features, -128)])
    for row, ref in zip(q, qm.forward_int(q)):
        assert mod.net([int(v) for v in row]) == (ref.tolist(), int(np.argmax(ref)))
    hw, _ = compile_file(path, "net", option_defaults=board_defaults("mojo_v3"))       # IR as for the board: no warnings
    assert hw.warnings == []


def _built(variant, tmp_path, vectors=12):
    g, rng = graph(variant, seed=7)
    path = tmp_path / "net.py"
    ml.from_graph(g, rng.randn(100, g.in_features)).write(path, "net")
    return harness.build(path, "net", board="mojo_v3", vectors=vectors, out_dir=tmp_path / "b")


@needs_sim
@pytest.mark.parametrize("variant", VARIANTS)
def test_grouped_cnn_rtl_matches_python(variant, tmp_path):
    lint_result, sim = harness.rtl(_built(variant, tmp_path))
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


# -- the importers ---------------------------------------------------------------------------------------------
def _rows(n_in, n=120, seed=5):
    return np.random.RandomState(seed).randn(n, n_in)


def test_torch_grouped_and_depthwise_convolutions():
    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Unflatten(1, (4, 6, 6)), nn.Conv2d(4, 6, 3, padding=1, groups=2), nn.ReLU(),
                          nn.Conv2d(6, 6, 3, groups=6), nn.ReLU(), nn.Flatten(), nn.Linear(6 * 4 * 4, 3)).eval()
    x = _rows(144)
    qm = ml.from_torch(model, x)
    assert [l.groups for l in qm.float_graph.layers if isinstance(l, ml.Conv2D)] == [2, 6]
    with torch.no_grad():
        ref = model(torch.tensor(x, dtype=torch.float32)).numpy()
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-4)
    assert np.mean(qm.predict_int(x) == ref.argmax(-1)) > 0.85
    one_d = nn.Sequential(nn.Unflatten(1, (4, 8)), nn.Conv1d(4, 4, 3, padding=1, groups=4), nn.ReLU(), nn.Flatten(),
                          nn.Linear(32, 3)).eval()
    y = _rows(32)
    q1 = ml.from_torch(one_d, y)
    with torch.no_grad():
        assert np.allclose(q1.float_graph.forward(y), one_d(torch.tensor(y, dtype=torch.float32)).numpy(), atol=1e-4)


def test_keras_grouped_and_depthwise_convolutions():
    keras = pytest.importorskip("keras")
    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.Input(shape=(6, 6, 1)), keras.layers.Conv2D(4, 3, padding="same"), keras.layers.ReLU(),
                              keras.layers.Conv2D(6, 3, groups=2), keras.layers.ReLU(),
                              keras.layers.DepthwiseConv2D(3, depth_multiplier=2), keras.layers.ReLU(), keras.layers.Flatten(),
                              keras.layers.Dense(3)])
    x = _rows(36)
    qm = ml.from_keras(model, x)
    assert [l.groups for l in qm.float_graph.layers if isinstance(l, ml.Conv2D)] == [1, 2, 6]
    ref = model.predict(x.reshape(-1, 6, 6, 1), verbose=0)
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-4)
    assert np.mean(qm.predict_int(x) == ref.argmax(-1)) > 0.85
    one_d = keras.Sequential([keras.Input(shape=(8, 1)), keras.layers.Conv1D(4, 3, padding="same"),
                              keras.layers.Conv1D(4, 3, groups=2), keras.layers.Flatten(), keras.layers.Dense(2)])
    y = _rows(8)
    assert np.allclose(ml.from_keras(one_d, y).float_graph.forward(y), one_d.predict(y.reshape(-1, 8, 1), verbose=0),
                       atol=1e-4)


def _onnx_grouped(rng, groups=2, cin=4, cout=6):
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh

    w, b = rng.randn(cout, cin // groups, 3, 3).astype(np.float32) * 0.5, rng.randn(cout).astype(np.float32) * 0.2
    d = rng.randn(3, cout * 4 * 4).astype(np.float32) * 0.3
    nodes = [h.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[0] * 4, group=groups),
             h.make_node("Relu", ["c"], ["r"]), h.make_node("Flatten", ["r"], ["f"]),
             h.make_node("Gemm", ["f", "d"], ["y"], transB=1)]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, cin, 6, 6])],
                     [h.make_tensor_value_info("y", T.FLOAT, [1, 3])],
                     [nh.from_array(w, "w"), nh.from_array(b, "b"), nh.from_array(d, "d")])
    return h.make_model(g, opset_imports=[h.make_opsetid("", 13)])


@pytest.mark.parametrize("groups, cin, cout", [(2, 4, 6), (4, 4, 4), (4, 4, 8)])
def test_onnx_group_attribute_matches_onnxruntime(groups, cin, cout):
    ort = pytest.importorskip("onnxruntime")
    rng = np.random.RandomState(2)
    model = _onnx_grouped(rng, groups, cin, cout)
    x = rng.randn(60, cin * 36).astype(np.float32)
    g = graph_from_onnx(model)
    assert [l.groups for l in g.layers if isinstance(l, ml.Conv2D)] == [groups]
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ref = np.concatenate([sess.run(None, {"x": row.reshape(1, cin, 6, 6)})[0] for row in x])
    assert np.allclose(g.forward(x), ref, atol=1e-4)
    assert np.mean(ml.from_onnx(model, x).predict_int(x) == ref.argmax(-1)) > 0.8


def test_jax_feature_group_count():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    lax = jax.lax
    rng = np.random.RandomState(3)
    params = dict(w=rng.randn(6, 2, 3, 3).astype(np.float32) * 0.5, b=rng.randn(6).astype(np.float32) * 0.2,
                  d=rng.randn(6 * 4 * 4, 3).astype(np.float32) * 0.3)

    def fn(p, x):
        y = lax.conv_general_dilated(x.reshape(-1, 4, 6, 6), p["w"], (1, 1), "VALID", feature_group_count=2,
                                     dimension_numbers=("NCHW", "OIHW", "NCHW")) + p["b"][None, :, None, None]
        return jnp.maximum(y, 0).reshape(y.shape[0], -1) @ p["d"]

    x = rng.randn(60, 144)
    qm = ml.from_jax(fn, params, x)
    ref = np.asarray(fn(params, x.astype(np.float32)))
    assert [l.groups for l in qm.float_graph.layers if isinstance(l, ml.Conv2D)] == [2]
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-4)
    assert np.mean(qm.predict_int(x) == ref.argmax(-1)) > 0.8


def test_tflite_depthwise_convolution():
    tf = pytest.importorskip("tensorflow")
    import keras

    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.Input(shape=(6, 6, 1)), keras.layers.Conv2D(4, 3, padding="same"), keras.layers.ReLU(),
                              keras.layers.DepthwiseConv2D(3, depth_multiplier=2), keras.layers.ReLU(), keras.layers.Flatten(),
                              keras.layers.Dense(3)])
    blob = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    x = _rows(36)
    qm = ml.from_tflite(blob, x, input_shape=(6, 6, 1))
    assert [l.groups for l in qm.float_graph.layers if isinstance(l, ml.Conv2D)] == [1, 4]
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    i, o = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
    ref = []
    for row in x:
        interp.set_tensor(i, row.reshape(1, 6, 6, 1).astype(np.float32))
        interp.invoke()
        ref.append(interp.get_tensor(o)[0])
    assert np.allclose(qm.float_graph.forward(x), np.array(ref), atol=1e-4)


# -- dilation in the importers ---------------------------------------------------------------------------------
def test_torch_dilated_convolutions():
    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(1)
    model = nn.Sequential(nn.Unflatten(1, (2, 6, 6)), nn.Conv2d(2, 4, 3, padding=2, dilation=2), nn.ReLU(),
                          nn.Conv2d(4, 4, 3, dilation=(1, 2), groups=4, padding=(0, 2)), nn.ReLU(), nn.Flatten(),
                          nn.Linear(4 * 4 * 6, 3)).eval()
    x = _rows(72)
    qm = ml.from_torch(model, x)
    assert [l.dilation for l in qm.float_graph.layers if isinstance(l, ml.Conv2D)] == [(2, 2), (1, 2)]
    with torch.no_grad():
        ref = model(torch.tensor(x, dtype=torch.float32)).numpy()
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-4)
    assert np.mean(qm.predict_int(x) == ref.argmax(-1)) > 0.85
    one_d = nn.Sequential(nn.Unflatten(1, (2, 10)), nn.Conv1d(2, 3, 3, dilation=3), nn.ReLU(), nn.Flatten(),
                          nn.Linear(3 * 4, 2)).eval()
    y = _rows(20)
    with torch.no_grad():
        assert np.allclose(ml.from_torch(one_d, y).float_graph.forward(y),
                           one_d(torch.tensor(y, dtype=torch.float32)).numpy(), atol=1e-4)


def test_keras_dilated_convolutions():
    keras = pytest.importorskip("keras")
    keras.utils.set_random_seed(1)
    model = keras.Sequential([keras.Input(shape=(8, 8, 1)), keras.layers.Conv2D(3, 3, dilation_rate=2, padding="same"),
                              keras.layers.ReLU(), keras.layers.DepthwiseConv2D(3, dilation_rate=(2, 1)),
                              keras.layers.ReLU(), keras.layers.Flatten(), keras.layers.Dense(3)])
    x = _rows(64)
    qm = ml.from_keras(model, x)
    assert [l.dilation for l in qm.float_graph.layers if isinstance(l, ml.Conv2D)] == [(2, 2), (2, 1)]
    ref = model.predict(x.reshape(-1, 8, 8, 1), verbose=0)
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-4)
    assert np.mean(qm.predict_int(x) == ref.argmax(-1)) > 0.85
    one_d = keras.Sequential([keras.Input(shape=(10, 1)), keras.layers.Conv1D(3, 3, dilation_rate=3),
                              keras.layers.Flatten(), keras.layers.Dense(2)])
    y = _rows(10)
    assert np.allclose(ml.from_keras(one_d, y).float_graph.forward(y), one_d.predict(y.reshape(-1, 10, 1), verbose=0),
                       atol=1e-4)


def test_onnx_dilations_attribute_matches_onnxruntime():
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh

    rng = np.random.RandomState(6)
    w, b = rng.randn(3, 2, 3, 3).astype(np.float32) * 0.5, rng.randn(3).astype(np.float32) * 0.2
    d = rng.randn(3, 3 * 6 * 6).astype(np.float32) * 0.3
    nodes = [h.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2]),
             h.make_node("Relu", ["c"], ["r"]), h.make_node("Flatten", ["r"], ["f"]),
             h.make_node("Gemm", ["f", "d"], ["y"], transB=1)]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 2, 6, 6])],
                     [h.make_tensor_value_info("y", T.FLOAT, [1, 3])],
                     [nh.from_array(w, "w"), nh.from_array(b, "b"), nh.from_array(d, "d")])
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
    x = rng.randn(60, 72).astype(np.float32)
    graph = graph_from_onnx(model)
    assert [l.dilation for l in graph.layers if isinstance(l, ml.Conv2D)] == [(2, 2)]
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ref = np.concatenate([sess.run(None, {"x": row.reshape(1, 2, 6, 6)})[0] for row in x])
    assert np.allclose(graph.forward(x), ref, atol=1e-4)
    assert np.mean(ml.from_onnx(model, x).predict_int(x) == ref.argmax(-1)) > 0.8


def test_jax_rhs_dilation():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    lax = jax.lax
    rng = np.random.RandomState(7)
    params = dict(w=rng.randn(3, 2, 3, 3).astype(np.float32) * 0.5, b=rng.randn(3).astype(np.float32) * 0.2,
                  e=rng.randn(3 * 2 * 4, 3).astype(np.float32) * 0.3)

    def dilated(p, x):
        y = lax.conv_general_dilated(x.reshape(-1, 2, 6, 6), p["w"], (1, 1), "VALID", rhs_dilation=(2, 1),
                                     dimension_numbers=("NCHW", "OIHW", "NCHW")) + p["b"][None, :, None, None]
        return jnp.maximum(y, 0).reshape(y.shape[0], -1) @ p["e"]

    x = rng.randn(60, 72)
    qm = ml.from_jax(dilated, params, x)
    ref = np.asarray(dilated(params, x.astype(np.float32)))
    assert [l.dilation for l in qm.float_graph.layers if isinstance(l, ml.Conv2D)] == [(2, 1)]
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-4)
    assert np.mean(qm.predict_int(x) == ref.argmax(-1)) > 0.8


def test_tflite_dilated_convolution():
    tf = pytest.importorskip("tensorflow")

    # the Keras converter splits a dilated convolution into SPACE_TO_BATCH_ND, CONV_2D, BATCH_TO_SPACE_ND;
    # a TensorFlow function with tf.nn.conv2d(dilations=) gives the CONV_2D with dilation factors
    w = tf.random.stateless_normal((3, 3, 1, 3), seed=[1, 2]) * 0.5
    d = tf.random.stateless_normal((48, 3), seed=[3, 4]) * 0.3

    class Net(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec([1, 8, 8, 1], tf.float32)])
        def __call__(self, x):
            return tf.matmul(tf.reshape(tf.nn.relu(tf.nn.conv2d(x, w, strides=1, padding="VALID", dilations=2)), [1, 48]), d)

    net = Net()
    blob = tf.lite.TFLiteConverter.from_concrete_functions([net.__call__.get_concrete_function()], net).convert()
    x = _rows(64)
    qm = ml.from_tflite(blob, x, input_shape=(8, 8, 1))
    assert [l.dilation for l in qm.float_graph.layers if isinstance(l, ml.Conv2D)] == [(2, 2)]
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    i, o = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
    ref = []
    for row in x:
        interp.set_tensor(i, row.reshape(1, 8, 8, 1).astype(np.float32))
        interp.invoke()
        ref.append(interp.get_tensor(o)[0])
    assert np.allclose(qm.float_graph.forward(x), np.array(ref), atol=1e-4)
