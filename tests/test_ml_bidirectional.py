# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml bidirectional LSTM / GRU: PyTorch ``bidirectional=True``, Keras ``Bidirectional``, ONNX
``direction="bidirectional"``.

A Bidirectional layer is a composite: the model graph replaces it by the existing LSTM / GRU for the forward direction,
a second one on the time-reversed input for the backward direction, a time reversal (Flip) and a Concat. Checked as the
unidirectional layers are (tests/test_ml_recurrent.py, whose model sizes and ``check`` helper are used here): the
importer against the framework's float output, the int8 model against that output, and Python = NumPy integer model =
IR = RTL simulation, bit for bit, on the generated module. The vendor netlist leg is in test_ml_ise.py.
"""

import pytest

from siliconize.tools import find_verilator

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml.onnx_frontend import graph_from_onnx  # noqa: E402

from . import test_ml_recurrent as R  # noqa: E402
from .test_ml_recurrent import C, F, GATES, H, T, X  # noqa: E402

CELLS = ["lstm", "gru"]
FRAMEWORKS = ["torch", "onnx", "keras"]


def _weights(cell, seq):
    """Two weight sets (forward, backward) and a classifier over the last states or every step (2 * hidden wide)."""
    fwd, bwd = R._weights(cell, seq, seed=0), R._weights(cell, seq, seed=1)
    fwd["fc_w"] = np.random.RandomState(2).randn(C, 2 * H * (T if seq else 1))
    return fwd, bwd


def _cell(cell, w, seq):
    cls = ml.LSTM if cell == "lstm" else ml.GRU
    return cls(w["w_ih"], w["w_hh"], w["b_ih"], w["b_hh"], steps=T, sequence=seq)


def _numpy_graph(cell, seq, ws):
    fwd, bwd = ws
    return ml.ModelGraph([ml.Bidirectional(_cell(cell, fwd, seq), _cell(cell, bwd, seq)),
                          ml.Dense(fwd["fc_w"], fwd["fc_b"])], T * F)


# -- the layer, framework-free --------------------------------------------------------------------------
@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("seq", [False, True], ids=["last", "sequence"])
def test_bidirectional_float_layer_is_two_passes_over_the_sequence(cell, seq):
    ws = _weights(cell, seq)
    graph = _numpy_graph(cell, seq, ws)
    assert [l.kind for l in graph.layers][:3] == [cell.upper(), "Reshape", "Flip"]
    forward = _cell(cell, ws[0], True).forward(X).reshape(len(X), T, H)
    backward = _cell(cell, ws[1], True).forward(X.reshape(len(X), T, F)[:, ::-1].reshape(len(X), -1)).reshape(len(X), T, H)
    out = np.concatenate([forward, backward[:, ::-1]], -1) if seq else np.concatenate([forward[:, -1], backward[:, -1]], -1)
    dense = graph.layers[-1]
    assert np.allclose(graph.forward(X), out.reshape(len(X), -1) @ dense.weight.T + dense.bias)
    assert graph.shapes[graph.sources(len(graph.layers) - 1)[0]] == ((T, 2 * H) if seq else (2 * H,))


def test_bidirectional_sequence_flag_follows_the_front_end():
    ws = _weights("lstm", False)
    layer = ml.Bidirectional(_cell("lstm", ws[0], False), _cell("lstm", ws[1], False))
    layer.sequence = True                                  # the front ends decide it after building the layer
    assert layer.forward_layer.sequence and layer.backward_layer.sequence and layer.out_shape((T * F,)) == (T, 2 * H)


def test_bidirectional_refusals():
    rng = np.random.RandomState(0)
    lstm = ml.LSTM(rng.randn(4 * H, F), rng.randn(4 * H, H), steps=T)
    with pytest.raises(ml.UnsupportedLayer, match="one kind and size"):
        ml.Bidirectional(lstm, ml.GRU(rng.randn(3 * H, F), rng.randn(3 * H, H), steps=T))
    with pytest.raises(ml.UnsupportedLayer, match="one kind and size"):
        ml.Bidirectional(lstm, ml.LSTM(rng.randn(4 * H, F), rng.randn(4 * H, H), steps=T + 1))
    with pytest.raises(ml.UnsupportedLayer, match="expects 15 inputs"):
        ml.ModelGraph([ml.Dense(rng.randn(7, 4)), ml.Bidirectional(lstm, ml.LSTM(rng.randn(4 * H, F),
                                                                                 rng.randn(4 * H, H), steps=T))], 4)


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("seq", [False, True], ids=["last", "sequence"])
def test_int8_bidirectional_tracks_float_and_generated_module_is_bit_exact(cell, seq, tmp_path):
    graph = _numpy_graph(cell, seq, _weights(cell, seq))
    qm = ml.from_graph(graph, X)
    assert [type(s).__name__ for s in qm.stages].count("QRecurrent") == 2
    R.check(qm, graph.forward(X), X, tmp_path, f"bi{cell} numpy {'sequence' if seq else 'last'}",
            rtl=cell == "lstm" and not seq and find_verilator() is not None)


def test_gate_weights_move_to_block_ram_for_both_directions(tmp_path):
    """On a device where the gates do not fit in logic, both directions use the ROM loop (`_lstm_rom`)."""
    from siliconize.ml.layout import choose_layout

    graph = _numpy_graph("lstm", False, _weights("lstm", False))
    qm = ml.from_graph(graph, X)
    layout = choose_layout(qm, "ice40up5k")
    recurrent = [s for s in qm.stages if type(s).__name__ == "QRecurrent"]
    assert len(recurrent) == 2 and all(id(s) in layout.ram_layers for s in recurrent)
    R.check(qm, graph.forward(X), X, tmp_path, "bilstm gate ROMs", target="ice40up5k")


# -- the importers --------------------------------------------------------------------------------------------
def _torch(cell, seq, ws):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(F, H, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(2 * H * (T if seq else 1), C)

        def forward(self, x):
            y, h = self.rnn(x.view(-1, T, F))
            last = (h[0] if cell == "lstm" else h).permute(1, 0, 2).flatten(1)         # the two final states side by side
            return self.fc(y.flatten(1) if seq else last)

    net = Net().eval()
    with torch.no_grad():
        for suffix, w in (("", ws[0]), ("_reverse", ws[1])):
            for name, key in (("weight_ih_l0", "w_ih"), ("weight_hh_l0", "w_hh"), ("bias_ih_l0", "b_ih"), ("bias_hh_l0", "b_hh")):
                getattr(net.rnn, name + suffix).copy_(torch.tensor(w[key]))
        net.fc.weight.copy_(torch.tensor(ws[0]["fc_w"]))
        net.fc.bias.copy_(torch.tensor(ws[0]["fc_b"]))
        reference = net(torch.tensor(X, dtype=torch.float32)).numpy()
    return net, reference


def _keras(cell, seq, ws):
    import keras

    z = np.concatenate([np.arange(H, 2 * H), np.arange(H), np.arange(2 * H, 3 * H)])      # r z n <-> z r h
    inner = (keras.layers.LSTM if cell == "lstm" else keras.layers.GRU)(H, return_sequences=seq)
    layer = keras.layers.Bidirectional(inner, merge_mode="concat")
    model = keras.Sequential([keras.layers.Input((T, F)), layer] + ([keras.layers.Flatten()] if seq else [])
                             + [keras.layers.Dense(C)])
    weights = []
    for w in ws:
        if cell == "lstm":
            weights += [w["w_ih"].T, w["w_hh"].T, w["b_ih"] + w["b_hh"]]
        else:
            weights += [w["w_ih"][z].T, w["w_hh"][z].T, np.stack([w["b_ih"][z], w["b_hh"][z]])]
    layer.set_weights(weights)
    model.layers[-1].set_weights([ws[0]["fc_w"].T, ws[0]["fc_b"]])
    return model, model.predict(X.reshape(-1, T, F), verbose=0)


def _onnx(cell, seq, ws):
    from onnx import helper

    order = [0, 3, 1, 2] if cell == "lstm" else [1, 0, 2]          # canonical i f g o / r z n -> ONNX i o f c / z r h

    def gates(m):
        return np.concatenate([m[k * H:(k + 1) * H] for k in order])

    attrs = {"hidden_size": H, "direction": "bidirectional"}
    if cell == "gru":
        attrs["linear_before_reset"] = 1
    outs = ["seq", ""] if seq else ["", "last", ""] if cell == "lstm" else ["", "last"]
    nodes = [helper.make_node(cell.upper(), ["x", "W", "R", "B"], outs[:2] if cell == "gru" else outs, **attrs),
             helper.make_node("Reshape", ["seq" if seq else "last", "shape"], ["flat"]),
             helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["y"], transB=1)]
    inits = {"W": np.stack([gates(w["w_ih"]) for w in ws]), "R": np.stack([gates(w["w_hh"]) for w in ws]),
             "B": np.stack([np.concatenate([gates(w["b_ih"]), gates(w["b_hh"])]) for w in ws]),
             "shape": [1, -1], "fc_w": ws[0]["fc_w"], "fc_b": ws[0]["fc_b"]}
    model = R._onnx_model(nodes, inits, [T, 1, F], [1, C])
    import onnxruntime as ort

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    reference = np.concatenate([session.run(None, {"x": row.reshape(T, 1, F).astype(np.float32)})[0] for row in X])
    return model, reference


def _build(fw, cell, seq, ws):
    if fw == "torch":
        pytest.importorskip("torch")
        return _torch(cell, seq, ws)
    if fw == "keras":
        pytest.importorskip("keras")
        return _keras(cell, seq, ws)
    pytest.importorskip("onnxruntime")
    return _onnx(cell, seq, ws)


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("seq", [False, True], ids=["last", "sequence"])
def test_bidirectional_matches_framework_and_int8_tracks_it(cell, fw, seq, tmp_path):
    """Float import = framework; int8 within the accuracy report; Python = integer reference = IR. The RTL runs for the
    last-state GRU on PyTorch and the sequence output of the LSTM on PyTorch (the LSTM last state is in the numpy test)."""
    ws = _weights(cell, seq)
    model, reference = _build(fw, cell, seq, ws)
    qm = R._import(fw, model, X)
    assert [type(s).__name__ for s in qm.stages].count("QRecurrent") == 2 and qm.stages[-1].__class__.__name__ == "QDense"
    R.check(qm, reference, X, tmp_path, f"bi{cell} {fw} {'sequence' if seq else 'last state'}",
            rtl=fw == "torch" and (cell, seq) in (("gru", False), ("lstm", True)) and find_verilator() is not None)


def test_torch_takes_the_last_step_of_the_sequence_and_stacked_layers():
    """``out[:, -1]`` of a bidirectional layer is NOT its last states (the backward half has seen one step only), and
    ``num_layers=2`` feeds the (steps, 2 * hidden) sequence of the first layer into the second."""
    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(3)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(F, H, num_layers=2, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(2 * H, C)

        def forward(self, x):
            y, _ = self.rnn(x.view(-1, T, F))
            return self.fc(y[:, -1])

    net = Net().eval()
    with torch.no_grad():
        reference = net(torch.tensor(X, dtype=torch.float32)).numpy()
    qm = ml.from_torch(net, X)
    assert np.allclose(qm.float_graph.forward(X), reference, atol=2e-4)
    assert [type(s).__name__ for s in qm.stages].count("QRecurrent") == 4
    assert np.mean(qm.predict_int(X) == reference.argmax(-1)) > 0.85


def test_onnx_reverse_direction_and_unsupported_forms_are_refused():
    pytest.importorskip("onnxruntime")
    from onnx import helper

    ws = _weights("lstm", False)
    model = _onnx("lstm", False, ws)[0]
    node = next(n for n in model.graph.node if n.op_type == "LSTM")
    next(a for a in node.attribute if a.name == "direction").s = b"reverse"
    with pytest.raises(ml.UnsupportedLayer, match="forward or bidirectional"):
        graph_from_onnx(model)
    keras = pytest.importorskip("keras")
    summed = keras.Sequential([keras.layers.Input((T, F)), keras.layers.Bidirectional(keras.layers.LSTM(H), merge_mode="sum"),
                               keras.layers.Dense(C)])
    with pytest.raises(ml.UnsupportedLayer, match="merge_mode='concat'"):
        ml.from_keras(summed, X)
    assert helper is not None
