# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml Softmax, LayerNorm and RMSNorm (integer only) and BatchNorm (folded into the layer before it).

One set of parameters builds the same model in every framework, so each front end is checked against its own
framework's float output (the importer), then the int8 model against that output (the accuracy-report terms:
argmax agreement and, for Softmax, the largest probability error), then Python == IR == RTL simulation on the
generated module (the shared helpers of tests/test_ml.py).
"""

import pytest

from siliconize.testbench import generate_inputs, golden_outputs
from siliconize.tools import find_verilator

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.frontend import compile_file  # noqa: E402
from tests.test_ml import _check_module_matches, _generate, _simulate_module  # noqa: E402

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")

OPS = ["softmax", "layernorm", "rmsnorm", "batchnorm"]
N_IN, N_HID, N_OUT = 4, 8, 3
EPS = {"softmax": 0.0, "batchnorm": 1e-5, "layernorm": 1e-5, "rmsnorm": 1e-6}


def _params(seed=0):
    r = np.random.RandomState(seed)
    return dict(w1=r.randn(N_HID, N_IN), b1=r.randn(N_HID), gamma=0.5 + r.rand(N_HID), beta=0.3 * r.randn(N_HID),
                mean=0.5 * r.randn(N_HID), var=0.5 + r.rand(N_HID), w2=r.randn(N_OUT, N_HID), b2=r.randn(N_OUT))


def _data(n=400, seed=1):
    return np.random.RandomState(seed).randn(n, N_IN)


def _numpy_graph(op, p):
    """The model of ``op`` as a ModelGraph: Dense, [norm], [ReLU], Dense, [Softmax]."""
    mid = {"softmax": [ml.ReLU()], "layernorm": [ml.LayerNorm(p["gamma"], p["beta"], EPS["layernorm"])],
           "rmsnorm": [ml.RMSNorm(p["gamma"], EPS["rmsnorm"])], "batchnorm": [ml.ReLU()]}[op]
    d1 = ml.Dense(p["w1"], p["b1"])
    if op == "batchnorm":
        ml.graph.fold_batchnorm([d1], p["mean"], p["var"], p["gamma"], p["beta"], EPS["batchnorm"])
    return ml.ModelGraph([d1, *mid, ml.Dense(p["w2"], p["b2"])] + ([ml.Softmax()] if op == "softmax" else []), N_IN)


def _agree(qm, x, framework_out, label):
    """Accuracy-report terms of the int8 model against the framework's float output; returns the figures."""
    ref = np.asarray(framework_out, dtype=np.float64)
    y = ref.argmax(-1)
    r = ml.evaluate(qm, x, y, ref)
    assert r["importer_agreement"] == 1.0 and np.abs(qm.float_graph.forward(x) - ref).max() < 1e-4, label
    r["max_prob_err"] = float(np.abs(qm.forward_int(qm.quantize_input(x)) / 255 - ref).max()) if ref.min() >= 0 else None
    return r


# -- framework models from the same parameters -------------------------------------------------------
def _torch(op, p):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    l1, l2 = nn.Linear(N_IN, N_HID), nn.Linear(N_HID, N_OUT)
    for lin, (w, b) in ((l1, (p["w1"], p["b1"])), (l2, (p["w2"], p["b2"]))):
        lin.weight.data, lin.bias.data = t(w), t(b)
    if op == "batchnorm":
        bn = nn.BatchNorm1d(N_HID, eps=EPS[op])
        bn.weight.data, bn.bias.data, bn.running_mean, bn.running_var = t(p["gamma"]), t(p["beta"]), t(p["mean"]), t(p["var"])
        mid = [bn, nn.ReLU()]
    elif op == "layernorm":
        ln = nn.LayerNorm(N_HID, eps=EPS[op])
        ln.weight.data, ln.bias.data = t(p["gamma"]), t(p["beta"])
        mid = [ln]
    elif op == "rmsnorm":
        rms = nn.RMSNorm(N_HID, eps=EPS[op])
        rms.weight.data = t(p["gamma"])
        mid = [rms]
    else:
        mid = [nn.ReLU()]
    model = nn.Sequential(l1, *mid, l2, *([nn.Softmax(dim=-1)] if op == "softmax" else [])).eval()
    return model, lambda x: model(t(x)).detach().numpy()


def _keras(op, p):
    keras = pytest.importorskip("keras")
    L = keras.layers
    mid = {"softmax": [L.ReLU()], "layernorm": [L.LayerNormalization(epsilon=EPS[op])],
           "rmsnorm": [L.RMSNormalization(epsilon=EPS[op])], "batchnorm": [L.BatchNormalization(epsilon=EPS[op]), L.ReLU()]}[op]
    model = keras.Sequential([keras.Input(shape=(N_IN,)), L.Dense(N_HID), *mid, L.Dense(N_OUT)]
                             + ([L.Softmax()] if op == "softmax" else []))
    model.layers[0].set_weights([p["w1"].T, p["b1"]])
    model.layers[-2 if op == "softmax" else -1].set_weights([p["w2"].T, p["b2"]])
    norm = {"layernorm": [p["gamma"], p["beta"]], "rmsnorm": [p["gamma"]],
            "batchnorm": [p["gamma"], p["beta"], p["mean"], p["var"]]}.get(op)
    if norm:
        model.layers[1].set_weights(norm)
    return model, lambda x: model.predict(x, verbose=0)


def _onnx(op, p):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh

    f = lambda a, n: nh.from_array(np.asarray(a, dtype=np.float32), n)  # noqa: E731
    inits = [f(p["w1"], "w1"), f(p["b1"], "b1"), f(p["w2"], "w2"), f(p["b2"], "b2")]
    nodes = [h.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1)]
    last = "h"
    if op == "batchnorm":
        inits += [f(p[k], k) for k in ("gamma", "beta", "mean", "var")]
        nodes += [h.make_node("BatchNormalization", ["h", "gamma", "beta", "mean", "var"], ["n"], epsilon=EPS[op]),
                  h.make_node("Relu", ["n"], ["r"])]
        last = "r"
    elif op == "layernorm":
        inits += [f(p["gamma"], "gamma"), f(p["beta"], "beta")]
        nodes.append(h.make_node("LayerNormalization", ["h", "gamma", "beta"], ["n"], axis=-1, epsilon=EPS[op]))
        last = "n"
    elif op == "rmsnorm":
        inits.append(f(p["gamma"], "gamma"))
        nodes.append(h.make_node("RMSNormalization", ["h", "gamma"], ["n"], axis=-1, epsilon=EPS[op]))
        last = "n"
    else:
        nodes.append(h.make_node("Relu", ["h"], ["r"]))
        last = "r"
    nodes.append(h.make_node("Gemm", [last, "w2", "b2"], ["z"], transB=1))
    if op == "softmax":
        nodes.append(h.make_node("Softmax", ["z"], ["y"], axis=-1))
    out = "y" if op == "softmax" else "z"
    graph = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, N_IN])],
                         [h.make_tensor_value_info(out, T.FLOAT, [1, N_OUT])], inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 23)])
    model.ir_version = 11
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(model.SerializeToString())
    return model, lambda x: np.vstack([sess.run(None, {"x": r[None].astype(np.float32)})[0] for r in x])


FRONT_ENDS = {"torch": (_torch, ml.from_torch), "keras": (_keras, ml.from_keras), "onnx": (_onnx, ml.from_onnx)}
# the front ends tested per op (every op on at least three; torch's ExportedProgram and a QDQ ONNX graph below)


@pytest.mark.parametrize("fw", sorted(FRONT_ENDS))
@pytest.mark.parametrize("op", OPS)
def test_front_end_matches_framework_and_int8_tracks_it(op, fw):
    build, importer = FRONT_ENDS[fw]
    p = _params()
    model, run = build(op, p)
    x = _data()
    qm = importer(model, x)
    r = _agree(qm, x, run(x), f"{fw} {op}")
    # measured over 400 inputs (seed 1), the same in every front end: argmax agreement 0.9875 (softmax), 0.990
    # (layernorm), 0.9825 (rmsnorm), 1.0 (batchnorm); the largest Softmax probability error 0.071
    # (one uint8 step is 0.004: the error is the int8 step of the logits before the softmax)
    assert r["agreement"] >= 0.97, r
    if op == "softmax":
        assert r["max_prob_err"] < 0.08, r
    kinds = [type(l).__name__ for l in qm.float_graph.layers]
    expected = {"softmax": ["Dense", "ReLU", "Dense", "Softmax"], "layernorm": ["Dense", "LayerNorm", "Dense"],
                "rmsnorm": ["Dense", "RMSNorm", "Dense"], "batchnorm": ["Dense", "ReLU", "Dense"]}[op]
    assert kinds == expected                    # BatchNorm has no layer of its own: it is folded into the Dense


def test_softmax_on_the_other_front_ends():
    """TFLite (SOFTMAX, converted from Keras) and JAX (jax.nn.softmax) import the same model."""
    p, x = _params(), _data()
    keras_model, run = _keras("softmax", p)
    jax = pytest.importorskip("jax")
    fn = lambda q, v: jax.nn.softmax(jax.nn.relu(v @ q["w1"].T + q["b1"]) @ q["w2"].T + q["b2"])  # noqa: E731
    params = {k: np.asarray(p[k], np.float32) for k in ("w1", "b1", "w2", "b2")}
    qm = ml.from_jax(fn, params, x)
    r = _agree(qm, x, np.asarray(fn(params, x.astype(np.float32))), "jax softmax")
    assert r["agreement"] >= 0.97 and r["max_prob_err"] < 0.08, r
    tf = pytest.importorskip("tensorflow")
    blob = tf.lite.TFLiteConverter.from_keras_model(keras_model).convert()
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

    def run_tflite(rows):
        out = []
        for row in rows:
            it.set_tensor(i, row[None].astype("float32"))
            it.invoke()
            out.append(it.get_tensor(o)[0])
        return np.array(out)

    qm = ml.from_tflite(blob, x)
    r = _agree(qm, x, run_tflite(x), "tflite softmax")
    assert r["agreement"] >= 0.97 and r["max_prob_err"] < 0.08, r


def test_torch_exported_program_and_onnx_qdq():
    torch = pytest.importorskip("torch")
    p, x = _params(), _data()
    model, run = _torch("layernorm", p)
    ep = torch.export.export(model, (torch.zeros(1, N_IN),))
    qm = ml.from_torch(ep, x)
    assert qm.float_graph.summary() == ml.from_torch(model, x).float_graph.summary()
    onnx_model, run_onnx = _onnx("softmax", p)
    assert _agree(ml.from_onnx(onnx_model, x), x, run_onnx(x), "onnx")["agreement"] >= 0.97


# -- bit-exactness: NumPy reference == generated Python == siliconize IR == RTL simulation --------------------
@pytest.mark.parametrize("op", OPS)
def test_generated_module_equals_reference_ir_and_rtl(tmp_path, op):
    p = _params(3)
    x = _data(300, 5)
    qm = ml.from_graph(_numpy_graph(op, p), x)
    path, mod = _generate(tmp_path, qm)
    _check_module_matches(qm, mod, "net", n=300)
    hw, _ = compile_file(path)
    assert hw.warnings == []
    inputs, _ = generate_inputs(hw, 200, seed=5)
    for args, exp in zip(inputs, golden_outputs(mod.net, hw, inputs)):
        got = hw.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == exp
    if find_verilator() is not None:
        _simulate_module(tmp_path, path, vectors=300)


@needs_sim
@pytest.mark.parametrize("outputs", ["logits", "class"])
def test_softmax_output_modes_rtl(tmp_path, outputs):
    qm = ml.from_graph(_numpy_graph("softmax", _params(2)), _data())
    path, mod = _generate(tmp_path, qm, outputs=outputs)
    _check_module_matches(qm, mod, "net", n=200, outputs=outputs)
    _simulate_module(tmp_path, path, vectors=200)


def test_argmax_of_softmax_is_argmax_of_its_input(tmp_path):
    """Softmax then Argmax: the class is the argmax of the logits, also where the uint8 probabilities tie."""
    g = _numpy_graph("softmax", _params(4))
    x = _data(2000, 6)
    qm = ml.from_graph(ml.ModelGraph(g.layers + [ml.Argmax()], N_IN), x)
    assert qm.argmax and (qm.predict_int(x) == g.predict(x)).mean() > 0.97
    # a model with a tiny logit scale: the probabilities are all about 1/3, so uint8 rounding ties unequal logits
    flat = ml.ModelGraph([ml.Dense(0.01 * _params(5)["w2"][:, :N_IN]), ml.Softmax(), ml.Argmax()], N_IN)
    qm = ml.from_graph(flat, x)
    q = np.random.RandomState(7).randint(-128, 128, size=(3000, N_IN))
    probs, scores = qm.forward_int(q), qm.forward_int(q, scores=True)
    assert (probs.argmax(-1) != scores.argmax(-1)).sum() > 50           # the probabilities alone would give a wrong class
    assert np.array_equal(qm.predict_int(q, quantized=True), scores.argmax(-1))
    path, mod = _generate(tmp_path, qm)
    _check_module_matches(qm, mod, "net", n=500)                         # the module's class output is the scores' argmax


def test_integer_ops_track_float_ops_on_int8_inputs():
    """The layer alone, on random int8 vectors (and the extremes): Softmax within one uint8 step of the float function
    of the dequantized input, LayerNorm / RMSNorm within one output step (measured 0.60 and 0.87)."""
    from siliconize.ml.quantize import QSoftmax, _quantize_norm, softmax_table

    rng = np.random.RandomState(0)
    n, scale = 16, 0.05
    q = rng.randint(-128, 128, size=(500, n))
    q[0], q[1], q[2] = 127, 0, [-128] + [127] * (n - 1)
    ranges = [(-128, 127)] * n
    probs = QSoftmax(scale, softmax_table(scale), n, [0] * n).forward(q)
    assert np.abs(probs - 255 * ml.Softmax().forward(q * scale)).max() <= 0.51      # measured 0.50: only the rounding
    for layer in (ml.LayerNorm(0.5 + rng.rand(n), rng.randn(n) * 0.2, 1e-5), ml.RMSNorm(0.5 + rng.rand(n), 1e-6)):
        exact = layer.forward(q * scale)
        out_scale = np.abs(exact).max() / 127
        stage = _quantize_norm(layer, scale, ranges, out_scale)
        err = np.abs(stage.forward(q) - exact / out_scale).max()
        assert err <= 1.0, (layer, err)


# -- errors keep the existing clear refusal -----------------------------------------------------------
def test_refusals():
    g = _numpy_graph("softmax", _params())
    with pytest.raises(ml.UnsupportedLayer, match="axis 3"):
        ml.ModelGraph([ml.Dense(np.ones((3, 4))), ml.Softmax(3), ml.Dense(np.ones((2, 3)))], 4)
    with pytest.raises(ml.UnsupportedLayer, match="expects 5 features"):
        ml.ModelGraph([ml.Dense(np.ones((3, 4))), ml.RMSNorm(np.ones(5))], 4)
    with pytest.raises(ml.UnsupportedLayer, match="BatchNorm can only be folded"):
        ml.graph.fold_batchnorm([ml.Dense(np.ones((3, 4))), ml.ReLU()], 0, 1, 1, 0, 1e-5)
    assert g.layers[-1].describe() == "Softmax"
    keras = pytest.importorskip("keras")
    L = keras.layers
    bad = keras.Sequential([keras.Input(shape=(4,)), L.Dense(3, activation="relu"), L.BatchNormalization(), L.Dense(2)])
    with pytest.raises(ml.UnsupportedLayer, match="BatchNorm can only be folded"):
        ml.from_keras(bad, _data())
