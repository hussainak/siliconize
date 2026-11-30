# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml recurrent layers (LSTM, GRU) and resampling (ConvTranspose, nearest / bilinear Upsample).

Every op is built in at least two frameworks (PyTorch, ONNX run by onnxruntime, Keras) and checked twice:
  (a) the imported float graph is the framework's own function, and the int8 model agrees with the framework's float
      output in the terms of the accuracy report (class agreement, logit error; the figures are printed with -s);
  (b) the generated module's Python = the NumPy integer reference = the IR interpreter = Verilator RTL, bit for bit.
"""

import pytest

from siliconize import device
from siliconize.frontend import compile_file
from siliconize.tools import find_verilator

from .test_ml import _check_module_matches, _generate, _simulate_module

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import UnsupportedLayer  # noqa: E402
from siliconize.ml.layout import choose_layout  # noqa: E402
from siliconize.ml.onnx_frontend import graph_from_onnx  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")

T, F, H, C = 5, 3, 4, 3                  # time steps, features, hidden units, classes
GATES = {"lstm": 4, "gru": 3}
X = np.random.RandomState(14).randn(200, T * F)


def check(qm, reference, x, tmp_path, label, rtl=True, vectors=30, target=None):
    """(a) the importer and the int8 model against the framework's float output ``reference`` (N, C);
    (b) Python = NumPy integer model = IR = RTL on the generated module."""
    reference = np.asarray(reference, dtype=np.float64)
    assert np.allclose(qm.float_graph.forward(x), reference, atol=2e-4), "imported float graph differs from the framework"
    report = ml.evaluate(qm, x, reference.argmax(1), reference)
    rmse = np.sqrt(np.mean((qm.logits_float(x) - reference) ** 2)) / reference.std()
    print(f"ACCURACY {label}: class agreement {report['agreement']:.3f}, int8 logit rmse {rmse:.4f} of the logit std")
    assert report["agreement"] >= 0.9, report
    assert rmse <= 0.1, "int8 logits too far from the float model"
    path, mod = _generate(tmp_path, qm, device=target)
    _check_module_matches(qm, mod, "net", n=60)                           # Python = NumPy integer model
    if not rtl:
        return
    hw, compiler = compile_file(path)
    assert hw.warnings == []
    assert device.check_against_python(device.IRDevice(hw, getattr(compiler.module, hw.name), path.read_text()), vectors) > 0
    if find_verilator() is not None:
        _simulate_module(tmp_path, path, vectors=vectors)                 # Python = RTL (lint clean, Verilator)


# -- the same small model in every framework --------------------------------------------------
def _weights(cell, seq, seed=0):
    """Canonical-order weights (LSTM i f g o, GRU r z n) of ``cell`` + a classifier over the last / every state."""
    rng, g = np.random.RandomState(seed), GATES[cell]
    return {"w_ih": rng.randn(g * H, F) * 0.8, "w_hh": rng.randn(g * H, H) * 0.8, "b_ih": rng.randn(g * H) * 0.4,
            "b_hh": rng.randn(g * H) * 0.4, "fc_w": rng.randn(C, H * (T if seq else 1)), "fc_b": rng.randn(C) * 0.3}


def _numpy_graph(cell, seq, w):
    cls = ml.LSTM if cell == "lstm" else ml.GRU
    return ml.ModelGraph([cls(w["w_ih"], w["w_hh"], w["b_ih"], w["b_hh"], steps=T, sequence=seq),
                          ml.Dense(w["fc_w"], w["fc_b"])], T * F)


def _torch(cell, seq, w):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(F, H, batch_first=True)
            self.fc = nn.Linear(H * (T if seq else 1), C)

        def forward(self, x):
            y, h = self.rnn(x.view(-1, T, F))
            return self.fc(y.flatten(1) if seq else (h[0] if cell == "lstm" else h)[0])

    net = Net().eval()
    with torch.no_grad():
        for name, value in (("weight_ih_l0", w["w_ih"]), ("weight_hh_l0", w["w_hh"]), ("bias_ih_l0", w["b_ih"]),
                            ("bias_hh_l0", w["b_hh"])):
            getattr(net.rnn, name).copy_(torch.tensor(value))
        net.fc.weight.copy_(torch.tensor(w["fc_w"]))
        net.fc.bias.copy_(torch.tensor(w["fc_b"]))
        reference = net(torch.tensor(X, dtype=torch.float32)).numpy()
    return net, reference


def _keras(cell, seq, w):
    import keras

    z = np.concatenate([np.arange(H, 2 * H), np.arange(H), np.arange(2 * H, 3 * H)])      # r z n <-> z r h
    layer = (keras.layers.LSTM if cell == "lstm" else keras.layers.GRU)(H, return_sequences=seq)
    model = keras.Sequential([keras.layers.Input((T, F)), layer] + ([keras.layers.Flatten()] if seq else [])
                             + [keras.layers.Dense(C)])
    if cell == "lstm":
        layer.set_weights([w["w_ih"].T, w["w_hh"].T, w["b_ih"] + w["b_hh"]])
    else:
        layer.set_weights([w["w_ih"][z].T, w["w_hh"][z].T, np.stack([w["b_ih"][z], w["b_hh"][z]])])
    model.layers[-1].set_weights([w["fc_w"].T, w["fc_b"]])
    return model, model.predict(X.reshape(-1, T, F), verbose=0)


def _onnx_model(nodes, inits, shape_in, shape_out):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        nodes, "net", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape_in)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape_out)],
        [numpy_helper.from_array(np.asarray(v, dtype=np.float32 if np.asarray(v).dtype.kind == "f" else np.int64), k)
         for k, v in inits.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _onnx_recurrent(cell, seq, w, layout=0):
    from onnx import helper

    order = [0, 3, 1, 2] if cell == "lstm" else [1, 0, 2]          # canonical i f g o / r z n -> ONNX i o f c / z r h

    def gates(m):
        return np.concatenate([m[k * H:(k + 1) * H] for k in order])

    op = cell.upper()
    attrs = {"hidden_size": H, "layout": layout}
    if cell == "gru":
        attrs["linear_before_reset"] = 1
    outs = ["seq", ""] if seq else ["", "last"] if cell == "gru" else ["", "last", ""]
    nodes = [helper.make_node(op, ["x", "W", "R", "B"], outs[:2], **attrs),
             helper.make_node("Reshape", ["seq" if seq else "last", "shape"], ["flat"]),
             helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["y"], transB=1)]
    inits = {"W": gates(w["w_ih"])[None], "R": gates(w["w_hh"])[None], "B": np.concatenate([gates(w["b_ih"]), gates(w["b_hh"])])[None],
             "shape": [1, -1], "fc_w": w["fc_w"], "fc_b": w["fc_b"]}
    shape_in = [T, 1, F] if layout == 0 else [1, T, F]
    model = _onnx_model(nodes, inits, shape_in, [1, C])
    if layout:                         # onnxruntime only runs time-major recurrent layers
        return model, None
    import onnxruntime as ort

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    reference = np.concatenate([session.run(None, {"x": row.reshape(shape_in).astype(np.float32)})[0] for row in X])
    return model, reference


FRAMEWORKS = ["torch", "onnx", "keras"]


def _build(fw, cell, seq, w):
    if fw == "torch":
        pytest.importorskip("torch")
        return _torch(cell, seq, w)
    if fw == "keras":
        pytest.importorskip("keras")
        return _keras(cell, seq, w)
    pytest.importorskip("onnxruntime")
    return _onnx_recurrent(cell, seq, w)


def _import(fw, model, x):
    return {"torch": ml.from_torch, "keras": ml.from_keras, "onnx": ml.from_onnx}[fw](model, x)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("seq", [False, True], ids=["last", "sequence"])
def test_recurrent_matches_framework_and_int8_tracks_it(cell, fw, seq, tmp_path):
    """Float import = framework; int8 within the accuracy report; Python = integer reference = IR. The RTL runs for the
    last-state model on every front end and for the sequence output on PyTorch."""
    w = _weights(cell, seq)
    model, reference = _build(fw, cell, seq, w)
    qm = _import(fw, model, X)
    assert [type(s).__name__ for s in qm.stages] == ["QRecurrent", "QDense"]
    check(qm, reference, X, tmp_path, f"{cell} {fw} {'sequence' if seq else 'last state'}",
          rtl=(not seq or fw == "torch") and find_verilator() is not None)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_onnx_time_major_and_batch_major_layouts_agree(cell):
    pytest.importorskip("onnxruntime")
    w = _weights(cell, False)
    graphs = [graph_from_onnx(_onnx_recurrent(cell, False, w, layout)[0]) for layout in (0, 1)]
    assert np.allclose(graphs[0].forward(X), graphs[1].forward(X), atol=1e-5)
    assert np.allclose(graphs[0].forward(X), _numpy_graph(cell, False, w).forward(X), atol=1e-5)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_gate_weights_move_to_block_ram_when_the_gates_do_not_fit(cell, tmp_path):
    """The gate matrices are logic (one hidden-unit loop, `_lstm`) while they fit the device, else ROMs read by one
    multiply-accumulate per gate row (`_lstm_rom`); both are bit-exact to the integer reference, in RTL too."""
    w = _weights(cell, False)
    graph = _numpy_graph(cell, False, w)
    qm = ml.from_graph(graph, X)
    stage = qm.stages[0]
    assert id(stage) not in choose_layout(qm).ram_layers                   # the largest known device holds the gates
    layout = choose_layout(qm, "ice40up5k")
    assert id(stage) in layout.ram_layers
    path, _ = _generate(tmp_path, qm, device="ice40up5k")
    source = path.read_text()
    assert f"def _{cell}_rom(" in source and f"def _{cell}(" not in source and "def _gates(" not in source
    check(qm, graph.forward(X), X, tmp_path, f"{cell} gate ROMs", target="ice40up5k")


# -- the mechanism, framework-free ---------------------------------------------------------------
@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_integer_reference_tracks_the_float_recurrence(cell):
    graph = _numpy_graph(cell, True, _weights(cell, True))
    qm = ml.from_graph(graph, X)
    stage = qm.stages[0]
    rec = graph.layers[0]
    float_states = rec.forward(X)
    int_states = stage.forward(qm.quantize_input(X)) * stage.out_scale
    assert np.abs(int_states).max() <= 127 / 128
    assert np.sqrt(np.mean((int_states - float_states) ** 2)) < 0.02          # h steps are 1/128
    assert stage.tables["sig"][0] == 0 and stage.tables["sig"][255] == 128    # exact tables on the 7-bit grid
    assert stage.shift == max(stage.shift, 1) and len(stage.weights) == GATES[cell] * H + (H if cell == "gru" else 0)


def test_stacked_layers_and_a_recurrent_model_without_dense():
    w1, w2 = _weights("lstm", True, 1), _weights("gru", False, 2)
    graph = ml.ModelGraph([ml.LSTM(w1["w_ih"], w1["w_hh"], w1["b_ih"], w1["b_hh"], steps=T, sequence=True),
                           ml.GRU(np.random.RandomState(3).randn(3 * H, H), w2["w_hh"], None, None, steps=T)], T * F)
    qm = ml.from_graph(graph, X)
    assert qm.out_features == H
    assert qm.forward_int(qm.quantize_input(X[:3])).shape == (3, H)


def test_recurrent_refusals():
    rng = np.random.RandomState(0)
    cell = ml.LSTM(rng.randn(4 * H, F), rng.randn(4 * H, H), steps=T)
    with pytest.raises(UnsupportedLayer, match="expects 15 inputs"):
        ml.ModelGraph([ml.Dense(rng.randn(7, 4)), cell], 4)
    with pytest.raises(UnsupportedLayer, match="do not fit 4 gates"):
        ml.LSTM(rng.randn(10, F), rng.randn(10, H))


def test_front_ends_refuse_what_they_cannot_run():
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import helper

    w = _weights("lstm", False)
    model = _onnx_recurrent("lstm", False, w)[0]
    node = next(n for n in model.graph.node if n.op_type == "LSTM")
    node.attribute.extend([helper.make_attribute("direction", "bidirectional")])
    with pytest.raises(UnsupportedLayer, match="only a forward layer"):
        graph_from_onnx(model)
    gru = _onnx_recurrent("gru", False, _weights("gru", False))[0]
    next(n for n in gru.graph.node if n.op_type == "GRU").attribute[-1].i = 0            # linear_before_reset = 0
    with pytest.raises(UnsupportedLayer, match="linear_before_reset=1"):
        graph_from_onnx(gru)
    keras = pytest.importorskip("keras")
    bidi = keras.Sequential([keras.layers.Input((T, F)), keras.layers.Bidirectional(keras.layers.LSTM(H)),
                             keras.layers.Dense(C)])
    with pytest.raises(UnsupportedLayer, match="Bidirectional"):
        ml.from_keras(bidi, X)
    assert onnx is not None


# -- resampling: ConvTranspose, Upsample -------------------------------------------------------------
IMG = (1, 3, 3)                          # one input channel, so the channels-last Keras model has the same flat input
XI = np.random.RandomState(15).randn(200, 9)
KINDS = ["decoder", "nearest", "bilinear", "bilinear_aligned", "transposed_1d"]


def _image_weights(seed=0):
    r = np.random.RandomState(seed)
    return {"convt": r.randn(1, 2, 3, 3) * 0.8, "convt_b": r.randn(2) * 0.3, "conv": r.randn(2, 1, 3, 3) * 0.8, "conv_b": r.randn(2) * 0.3,
            "fc_dec": r.randn(C, 2 * 6 * 6) * 0.4, "fc_up": r.randn(C, 2 * 6 * 6) * 0.4, "fc_b": r.randn(C) * 0.3,
            "convt1": r.randn(1, 2, 4) * 0.8, "convt1_b": r.randn(2) * 0.3, "fc_1d": r.randn(C, 2 * 10) * 0.4}


def _image_torch(kind, w):
    import torch
    from torch import nn

    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    if kind == "decoder":
        mods = [nn.ConvTranspose2d(1, 2, 3, stride=2, padding=1, output_padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(72, C)]
        params = [("weight", w["convt"]), ("bias", w["convt_b"])]
    elif kind == "transposed_1d":
        mods = [nn.ConvTranspose1d(1, 2, 4, stride=2), nn.ReLU(), nn.Flatten(), nn.Linear(20, C)]
        params = [("weight", w["convt1"]), ("bias", w["convt1_b"])]
    else:
        up = nn.Upsample(scale_factor=2, mode="nearest") if kind == "nearest" else \
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=kind == "bilinear_aligned")
        mods = [nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), up, nn.Flatten(), nn.Linear(72, C)]
        params = [("weight", w["conv"]), ("bias", w["conv_b"])]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(*mods)

        def forward(self, x):
            return self.layers(x.view(-1, 1, 4) if kind == "transposed_1d" else x.view(-1, *IMG))

    net = Net().eval()
    with torch.no_grad():
        for name, value in params:
            getattr(mods[0], name).copy_(t(value))
        mods[-1].weight.copy_(t(w["fc_1d" if kind == "transposed_1d" else "fc_dec" if kind == "decoder" else "fc_up"]))
        mods[-1].bias.copy_(t(w["fc_b"]))
        x = XI[:, :4] if kind == "transposed_1d" else XI
        return net, net(t(x)).numpy(), x


def _image_keras(kind, w):
    import keras

    d = keras.layers
    if kind == "decoder":
        head = [d.Input((3, 3, 1)), d.Conv2DTranspose(2, 3, strides=2, padding="same"), d.ReLU(), d.Flatten(), d.Dense(C)]
        sets = [w["convt"].transpose(2, 3, 1, 0), w["convt_b"]]       # (in, out, kh, kw) -> (kh, kw, out, in)
    elif kind == "transposed_1d":
        head = [d.Input((4, 1)), d.Conv1DTranspose(2, 4, strides=2, padding="valid"), d.ReLU(), d.Flatten(), d.Dense(C)]
        sets = [w["convt1"].transpose(2, 1, 0), w["convt1_b"]]
    else:
        up = d.UpSampling2D(2, interpolation="nearest" if kind == "nearest" else "bilinear")
        head = [d.Input((3, 3, 1)), d.Conv2D(2, 3, padding="same"), d.ReLU(), up, d.Flatten(), d.Dense(C)]
        sets = [w["conv"].transpose(2, 3, 1, 0), w["conv_b"]]
    model = keras.Sequential(head)
    model.layers[0].set_weights(sets)
    fc = w["fc_1d" if kind == "transposed_1d" else "fc_dec" if kind == "decoder" else "fc_up"]
    # the Dense weights see the channels-last flatten order (H, W, C): permute them from the (C, H, W) the model above lists
    size = (2, 10) if kind == "transposed_1d" else (2, 6, 6)
    fc_keras = np.moveaxis(fc.reshape(C, *size), 1, -1).reshape(C, -1)
    model.layers[-1].set_weights([fc_keras.T, w["fc_b"]])
    x = XI[:, :4] if kind == "transposed_1d" else XI
    return model, model.predict(x.reshape(-1, *model.input_shape[1:]), verbose=0), x


def _image_onnx(kind, w):
    from onnx import helper

    if kind in ("decoder", "transposed_1d"):
        one_d = kind == "transposed_1d"
        conv = helper.make_node("ConvTranspose", ["x", "w", "b"], ["c"], strides=[2] if one_d else [2, 2],
                                pads=[0, 0] if one_d else [1, 1, 1, 1], **({} if one_d else {"output_padding": [1, 1]}))
        inits = {"w": w["convt1"] if one_d else w["convt"], "b": w["convt1_b"] if one_d else w["convt_b"]}
        shape_in = [1, 1, 4] if one_d else [1, 1, 3, 3]
    else:
        ctm = "align_corners" if kind == "bilinear_aligned" else "half_pixel"
        conv = helper.make_node("Conv", ["x", "w", "b"], ["c0"], pads=[1, 1, 1, 1])
        inits = {"w": w["conv"], "b": w["conv_b"], "scales": [1.0, 1.0, 2.0, 2.0], "roi": np.zeros(0)}
        shape_in = [1, 1, 3, 3]
    fc = w["fc_1d" if kind == "transposed_1d" else "fc_dec" if kind == "decoder" else "fc_up"]
    nodes = [conv]
    if kind in ("decoder", "transposed_1d"):
        nodes.append(helper.make_node("Relu", ["c"], ["r"]))
    else:
        nodes += [helper.make_node("Relu", ["c0"], ["r0"]),
                  helper.make_node("Resize", ["r0", "roi", "scales"], ["r"], mode="nearest" if kind == "nearest" else "linear",
                                   coordinate_transformation_mode=ctm if kind != "nearest" else "asymmetric",
                                   **({"nearest_mode": "floor"} if kind == "nearest" else {}))]
    nodes += [helper.make_node("Flatten", ["r"], ["f"]), helper.make_node("Gemm", ["f", "fc", "fb"], ["y"], transB=1)]
    inits.update(fc=fc, fb=w["fc_b"])
    model = _onnx_model(nodes, inits, shape_in, [1, C])
    import onnxruntime as ort

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x = XI[:, :4] if kind == "transposed_1d" else XI
    return model, np.concatenate([session.run(None, {"x": r.reshape(shape_in).astype(np.float32)})[0] for r in x]), x


def _image_from(fw, kind, w):
    if fw == "onnx":
        pytest.importorskip("onnxruntime")
        return _image_onnx(kind, w)
    if fw == "torch":
        pytest.importorskip("torch")
        return _image_torch(kind, w)
    pytest.importorskip("keras")
    if kind == "bilinear_aligned":
        pytest.skip("Keras UpSampling2D has no align_corners option")
    return _image_keras(kind, w)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_resampling_matches_framework_and_int8_tracks_it(kind, fw, tmp_path):
    model, reference, x = _image_from(fw, kind, _image_weights())
    qm = _import(fw, model, x)
    names = [type(s).__name__ for s in qm.stages]
    assert ("QGather" in names) and qm.folded, names
    check(qm, reference, x, tmp_path, f"{kind} {fw}", rtl=find_verilator() is not None and fw != "keras")


def test_resampling_geometry_framework_free():
    """Zero insertion + flipped conv = the textbook transposed convolution; nearest repeats; bilinear sums to one."""
    r = np.random.RandomState(4)
    w, x = r.randn(2, 3, 3, 3), r.randn(5, 2 * 4 * 4)
    layers = ml.ConvTranspose2D(w, None, stride=2, padding=1, output_padding=1)
    graph = ml.ModelGraph(layers + [ml.Flatten(), ml.Dense(r.randn(2, 3 * 8 * 8))], 32, in_shape=(2, 4, 4))
    assert graph.shapes[1:3] == [(2, 10, 10), (3, 8, 8)]
    ref = np.zeros((5, 3, 8, 8))            # scatter: out[o, s*i + k - p, s*j + l - p] += x[c, i, j] * w[c, o, k, l]
    big = np.zeros((5, 3, 11, 11))
    for c in range(2):
        for i in range(4):
            for j in range(4):
                big[:, :, 2 * i:2 * i + 3, 2 * j:2 * j + 3] += x.reshape(5, 2, 4, 4)[:, c, i, j, None, None, None] * w[c]
    ref = big[:, :, 1:9, 1:9]
    assert np.allclose(graph.layers[1].forward(graph.layers[0].forward(x)).reshape(5, 3, 8, 8), ref)
    up = ml.ModelGraph([ml.Upsample(scale=(2, 3), mode="linear"), ml.Flatten(), ml.Dense(r.randn(2, 6 * 9))], 9, in_shape=(1, 3, 3))
    assert up.shapes[1] == (1, 6, 9)
    q = ml.from_graph(up, r.randn(50, 9)).stages[0]
    assert all(sum(row) == 1 << q.shift for row in q.weights)
    with pytest.raises(UnsupportedLayer, match="resize mode"):
        ml.Upsample(size=(4, 4), mode="cubic")
    with pytest.raises(UnsupportedLayer, match="padding <= kernel"):
        ml.ConvTranspose2D(w, None, padding=3)
