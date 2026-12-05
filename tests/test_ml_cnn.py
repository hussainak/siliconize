# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml feature-map layers: Conv2D/Conv1D, MaxPool/AvgPool, Flatten, and the ONNX and JAX front ends.

Chain under test: framework float model -> ModelGraph -> QuantizedModel (NumPy integer reference) -> generated
module (Python) -> siliconize IR/RTL (Verilator) -> XST netlist (heavy). The committed example is
examples/ml/ocr8_cnn_fpga.py (trained by examples/ml/train_ocr8_torch.py) and ocr8_jax_fpga.py (train_ocr8_jax.py).
"""

import copy
import importlib.util
from pathlib import Path

import pytest

from benchmarks import harness
from siliconize.board_design import board_defaults
from siliconize.frontend import compile_file
from siliconize.tools import find_verilator, find_yosys

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml.onnx_frontend import graph_from_onnx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ML_EXAMPLES = ROOT / "examples" / "ml"
needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"_cnn_test_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _graph(variant, seed=0):
    rng = np.random.RandomState(seed)
    r = rng.randn
    if variant == "conv_pool_dense":
        layers, shape = [ml.Conv2D(r(2, 1, 3, 3), r(2)), ml.ReLU(), ml.MaxPool(2), ml.Flatten(), ml.Dense(r(3, 2))], (1, 4, 4)
    elif variant == "padded_strided_avg":
        layers, shape = [ml.Conv2D(r(3, 2, 3, 3), r(3), stride=2, padding=1), ml.ReLU(), ml.AvgPool(2, 1), ml.Flatten(),
                         ml.Dense(r(4, 3 * 2 * 2), r(4))], (2, 5, 5)
    elif variant == "two_convs":
        layers, shape = [ml.Conv2D(r(2, 1, 3, 3), r(2), padding=1), ml.ReLU(), ml.MaxPool(2),
                         ml.Conv2D(r(3, 2, 3, 3), r(3), padding=1), ml.ReLU(), ml.MaxPool(2), ml.Flatten(),
                         ml.Dense(r(4, 3), r(4)), ml.ReLU(), ml.Dense(r(2, 4), r(2))], (1, 4, 4)
    elif variant == "conv1d":
        layers, shape = [ml.Conv1D(r(3, 2, 3), r(3), stride=2, padding=1), ml.ReLU(), ml.MaxPool((1, 2)), ml.Flatten(),
                         ml.Dense(r(2, 6))], (2, 1, 8)
    else:
        raise ValueError(variant)
    return ml.ModelGraph(layers, int(np.prod(shape)), in_shape=shape), rng


VARIANTS = ["conv_pool_dense", "padded_strided_avg", "two_convs", "conv1d"]


# -- float layers ---------------------------------------------------------------------------------
def test_float_layers_match_naive_loops():
    rng = np.random.RandomState(0)
    conv = ml.Conv2D(rng.randn(3, 2, 3, 2), rng.randn(3), stride=(2, 1), padding=(1, 0))
    pool = ml.MaxPool((2, 3), (1, 2))
    avg = ml.AvgPool(2)
    g = ml.ModelGraph([conv, pool, avg, ml.Flatten(), ml.Dense(rng.randn(2, 1 * 1 * 3))], 2 * 5 * 6, in_shape=(2, 5, 6))
    x = rng.randn(4, 60)
    maps = x.reshape(4, 2, 5, 6)
    padded = np.pad(maps, ((0, 0), (0, 0), (1, 1), (0, 0)))
    oh, ow = (5 + 2 - 3) // 2 + 1, 6 - 2 + 1
    y = np.zeros((4, 3, oh, ow))
    for o in range(3):
        for r in range(oh):
            for c in range(ow):
                win = padded[:, :, 2 * r:2 * r + 3, c:c + 2]
                y[:, o, r, c] = (win * conv.weight[o]).sum(axis=(1, 2, 3)) + conv.bias[o]
    assert np.allclose(conv.forward(x), y.reshape(4, -1))
    assert g.shapes[1] == (3, oh, ow)


@pytest.mark.parametrize("layers, message", [
    ([ml.Conv2D(np.ones((2, 1, 3, 3)))], "needs an image"),
    ([ml.MaxPool(2)], "needs an image"),
    ([ml.Conv2D(np.ones((2, 3, 3, 3))), ml.Flatten(), ml.Dense(np.ones((1, 1)))], "expects 3 input channels"),
    ([ml.Conv2D(np.ones((2, 1, 9, 9))), ml.Flatten(), ml.Dense(np.ones((1, 1)))], "does not fit"),
])
def test_bad_feature_graphs(layers, message):
    shape = (1, 4, 4) if "needs an image" not in message else None
    with pytest.raises(ml.UnsupportedLayer, match=message):
        ml.ModelGraph(layers, 16, in_shape=shape)


# -- quantization and the generated module (Python only) -----------------------------------------------
@pytest.mark.parametrize("variant", VARIANTS)
def test_quantized_cnn_tracks_float_model(variant):
    g, rng = _graph(variant)
    x = rng.randn(300, g.in_features)
    qm = ml.from_graph(g, x)
    assert np.mean(qm.predict_int(x) == g.predict(x)) > 0.9
    assert qm.folded


@pytest.mark.parametrize("variant", VARIANTS)
def test_generated_cnn_module_equals_integer_reference(tmp_path, variant):
    g, rng = _graph(variant, seed=3)
    qm = ml.from_graph(g, rng.randn(200, g.in_features))
    path = tmp_path / "net.py"
    qm.write(path, "net")
    mod = _load(path)
    q = np.vstack([rng.randint(-128, 128, size=(25, g.in_features)), np.full(g.in_features, 127),
                   np.full(g.in_features, -128)])
    for row, ref in zip(q, qm.forward_int(q)):
        assert mod.net([int(v) for v in row]) == (ref.tolist(), int(np.argmax(ref)))
    # the same compiled by siliconize as for the board: hardware loops, exact widths, no warnings
    hw, _ = compile_file(path, "net", option_defaults=board_defaults("mojo_v3"))
    assert hw.warnings == [] and len(hw.stages) >= 2


def test_mlp_codegen_is_unchanged_by_the_folded_layout(tmp_path):
    """A model without feature maps keeps the unrolled layout (the committed Iris modules)."""
    g = ml.ModelGraph([ml.Dense(np.ones((3, 4))), ml.ReLU(), ml.Dense(np.ones((2, 3)))], 4)
    qm = ml.from_graph(g, np.random.RandomState(0).randn(20, 4))
    assert not qm.folded and "_conv" not in qm.to_siliconize_source("net")


def test_input_normalization_folds_into_a_convolution():
    g, rng = _graph("conv_pool_dense")
    x = rng.rand(10, 16) * 16
    folded = g.fold_input_normalization(0.0, 16.0)
    assert np.allclose(folded.forward(x), g.forward(x / 16))
    padded, _ = _graph("padded_strided_avg")
    with pytest.raises(ml.UnsupportedLayer, match="padded"):
        padded.fold_input_normalization(1.0, 2.0)


# -- RTL / netlist of generated modules (small model) ---------------------------------------------------
def _built(path, top, out_dir, vectors=20):
    return harness.build(path, top, board="mojo_v3", vectors=vectors, out_dir=out_dir)


@pytest.fixture
def tiny_cnn(tmp_path):
    g, rng = _graph("conv_pool_dense", seed=7)
    path = tmp_path / "tiny.py"
    ml.from_graph(g, rng.randn(100, 16)).write(path, "tiny")
    return path


@needs_sim
def test_tiny_cnn_rtl_matches_python(tiny_cnn, tmp_path):
    lint_result, sim = harness.rtl(_built(tiny_cnn, "tiny", tmp_path / "b"))
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


@pytest.mark.heavy
@pytest.mark.skipif(harness.needs_ise is not None, reason=str(harness.needs_ise))
def test_tiny_cnn_ise_netlist_matches_python(tiny_cnn, ise_dir):
    r = harness.netlist(_built(tiny_cnn, "tiny", ise_dir))
    assert r.ok, r.summary


# -- the committed digits CNNs (PyTorch, and the same network in JAX) -----------------------------------
OCR8 = ["ocr8_cnn", "ocr8_cnn4", "ocr8_jax"]


@pytest.mark.parametrize("top", OCR8)
def test_ocr8_example_runs_as_python(top):
    mod = _load(ML_EXAMPLES / f"{top}_fpga.py")
    acc = np.mean([mod.predict(f) == y for f, y in mod.EXAMPLES])
    assert acc >= 0.93


@needs_sim
@pytest.mark.parametrize("top", OCR8)
def test_ocr8_example_rtl_matches_python(tmp_path, top):
    b = _built(ML_EXAMPLES / f"{top}_fpga.py", top, tmp_path, vectors=12)
    lint_result, sim = harness.rtl(b)
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


@needs_yosys
@pytest.mark.parametrize("top", OCR8)
def test_ocr8_example_fits_xc6slx9(tmp_path, top):
    r = harness.resources(_built(ML_EXAMPLES / f"{top}_fpga.py", top, tmp_path, vectors=4))
    assert r["LUT"] <= 5720 and r["DSP"] <= 16, r


@pytest.mark.heavy
@pytest.mark.skipif(harness.needs_ise is not None, reason=str(harness.needs_ise))
@pytest.mark.parametrize("top", ["ocr8_cnn", "ocr8_cnn4"])
def test_ocr8_example_ise_netlist_matches_python(ise_dir, top):
    # 25,000 cycles per image: the event-driven netlist simulation takes minutes per vector
    r = harness.netlist(_built(ML_EXAMPLES / f"{top}_fpga.py", top, ise_dir, vectors=2))
    assert r.ok, r.summary


@pytest.mark.heavy
@pytest.mark.skipif(harness.needs_ise_timing is not None, reason=str(harness.needs_ise_timing))
@pytest.mark.parametrize("top", ["ocr8_cnn", "ocr8_cnn4"])
def test_ocr8_example_ise_timing_met_at_50mhz(ise_dir, top):
    r = harness.ise_timing(_built(ML_EXAMPLES / f"{top}_fpga.py", top, ise_dir, vectors=4), 50.0)
    assert r.report is not None, r.summary
    assert r.ok, r.summary


# -- JAX ----------------------------------------------------------------------------------------------
def _jax_cnns():
    """Conv nets in the layouts JAX code uses, with their parameters and a flat input row size."""
    jax = pytest.importorskip("jax")
    jnp, lax = jax.numpy, jax.lax
    r = np.random.RandomState(3).randn
    f = lambda *s: r(*s).astype(np.float32)          # noqa: E731

    def nchw(p, x):                                   # two input channels, SAME padding, max pooling, a bias add
        y = lax.conv_general_dilated(x.reshape(-1, 2, 6, 6), p["w"], (1, 1), "SAME",
                                     dimension_numbers=("NCHW", "OIHW", "NCHW")) + p["b"][None, :, None, None]
        y = lax.reduce_window(jax.nn.relu(y), -jnp.inf, lax.max, (1, 1, 2, 2), (1, 1, 2, 2), "VALID")
        return y.reshape(y.shape[0], -1) @ p["d"] + p["e"]

    def nhwc(p, x):                                   # flax style: channels last, average pooling, a strided conv
        y = jax.nn.relu(lax.conv_general_dilated(x.reshape(-1, 6, 6, 1), p["w"], (1, 1), ((1, 1), (1, 1)),
                                                 dimension_numbers=("NHWC", "HWIO", "NHWC")) + p["b"])
        y = lax.reduce_window(y, 0.0, lax.add, (1, 2, 2, 1), (1, 1, 1, 1), "VALID") / 4
        y = jnp.maximum(lax.conv_general_dilated(y, p["w2"], (2, 2), "VALID",
                                                 dimension_numbers=("NHWC", "HWIO", "NHWC")) + p["b2"], 0)
        return y.reshape(y.shape[0], -1) @ p["d"]

    def ncw(p, x):                                    # 1-D, strided and padded
        y = lax.conv_general_dilated(x.reshape(-1, 2, 10), p["w"], (2,), ((1, 1),),
                                     dimension_numbers=("NCW", "OIW", "NCW")) + p["b"][None, :, None]
        return jax.nn.relu(y).reshape(y.shape[0], -1) @ p["d"]

    return {"nchw": (nchw, dict(w=f(3, 2, 3, 3), b=f(3), d=f(27, 4), e=f(4)), 72),
            "nhwc": (nhwc, dict(w=f(3, 3, 1, 3), b=f(3), w2=f(3, 3, 3, 4), b2=f(4), d=f(16, 3)), 36),
            "ncw": (ncw, dict(w=f(3, 2, 3), b=f(3), d=f(15, 2)), 20)}


@pytest.mark.parametrize("layout", ["nchw", "nhwc", "ncw"])
def test_jax_cnn_matches_jax(layout):
    from siliconize.ml.jax_frontend import graph_from_jax

    fn, params, n = _jax_cnns()[layout]
    x = np.random.RandomState(4).randn(40, n)
    graph = graph_from_jax(fn, params, x[:1])
    assert any(isinstance(l, ml.Conv2D) for l in graph.layers) and graph.in_features == n
    assert np.allclose(graph.forward(x), np.asarray(fn(params, x.astype(np.float32))), atol=1e-4)
    qm = ml.from_jax(fn, params, x)
    assert np.mean(qm.predict_int(x) == np.argmax(np.asarray(fn(params, x.astype(np.float32))), -1)) > 0.8


def test_jax_cnn_errors():
    jax = pytest.importorskip("jax")
    lax = jax.lax
    from siliconize.ml.jax_frontend import graph_from_jax

    def conv(y, layout, **kw):
        w = np.ones((3, 3, 2, 2) if layout[0] == "NHWC" else (2, 2, 3, 3), np.float32)
        return lax.conv_general_dilated(y, w, (1, 1), ((1, 1), (1, 1)), dimension_numbers=layout, **kw)

    nchw, nhwc = ("NCHW", "OIHW", "NCHW"), ("NHWC", "HWIO", "NHWC")
    flat = lambda y: y.reshape(y.shape[0], -1) @ np.ones((32, 2), np.float32)            # noqa: E731
    cases = {   # message: fn(params, x) on a row of 32 values
        "channels-first": lambda p, x: flat(conv(x.reshape(-1, 4, 4, 2), nhwc)),           # a 2-channel NHWC row
        "lhs\\) dilation": lambda p, x: conv(x.reshape(-1, 2, 4, 4), nchw, lhs_dilation=(2, 2)).sum(axis=(1, 2, 3)),
        "average pooling": lambda p, x: flat(lax.reduce_window(conv(x.reshape(-1, 2, 4, 4), nchw), 0.0, lax.add,
                                                                (1, 1, 1, 1), (1, 1, 1, 1), "VALID")),
        "flatten it first": lambda p, x: conv(x.reshape(-1, 2, 4, 4), nchw) @ np.ones((4, 2), np.float32),
        "pooling is only supported after a convolution": lambda p, x: flat(lax.reduce_window(
            x.reshape(-1, 2, 4, 4), -np.inf, lax.max, (1, 1, 1, 1), (1, 1, 1, 1), "VALID")),
    }
    for message, fn in cases.items():
        with pytest.raises(ml.UnsupportedLayer, match=message):
            graph_from_jax(fn, {}, np.zeros((1, 32)))


def test_ocr8_jax_training_script(tmp_path):
    pytest.importorskip("jax")
    results = _load(ML_EXAMPLES / "train_ocr8_jax.py").main(tmp_path / "ocr8_jax_fpga.py")
    assert results["importer_max_abs_diff"] < 1e-4
    assert results["test"]["int_accuracy"] >= 0.93 and results["test"]["agreement"] >= 0.98
    hw, _ = compile_file(tmp_path / "ocr8_jax_fpga.py", "ocr8_jax")
    assert hw.warnings == []


# -- ONNX ---------------------------------------------------------------------------------------------
onnx = pytest.importorskip("onnx")


def _onnx_cnn(rng, pad=1, qdq=False):
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh

    w1, b1 = rng.randn(3, 1, 3, 3).astype(np.float32), rng.randn(3).astype(np.float32)
    w2, b2 = rng.randn(4, 3 * 2 * 2).astype(np.float32), rng.randn(4).astype(np.float32)
    inits = [nh.from_array(w1, "w1"), nh.from_array(b1, "b1"), nh.from_array(w2, "w2"), nh.from_array(b2, "b2")]
    nodes = []
    if qdq:       # the weight stored as int8 behind a DequantizeLinear, activations in Q/DQ pairs
        scale = np.abs(w1).max() / 127
        inits[0] = nh.from_array(np.round(w1 / scale).astype(np.int8), "w1_q")
        inits += [nh.from_array(np.array(scale, np.float32), "w1_s"), nh.from_array(np.array(0, np.int8), "w1_z"),
                  nh.from_array(np.array(0.05, np.float32), "a_s"), nh.from_array(np.array(0, np.int8), "a_z")]
        nodes += [h.make_node("DequantizeLinear", ["w1_q", "w1_s", "w1_z"], ["w1"]),
                  h.make_node("QuantizeLinear", ["x", "a_s", "a_z"], ["xq"]),
                  h.make_node("DequantizeLinear", ["xq", "a_s", "a_z"], ["xd"])]
    src = "xd" if qdq else "x"
    nodes += [h.make_node("Conv", [src, "w1", "b1"], ["c"], kernel_shape=[3, 3], pads=[pad] * 4),
              h.make_node("Relu", ["c"], ["r"]),
              h.make_node("MaxPool", ["r"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
              h.make_node("Flatten", ["p"], ["f"]),
              h.make_node("Gemm", ["f", "w2", "b2"], ["y"], transB=1),
              h.make_node("ArgMax", ["y"], ["cls"], axis=1, keepdims=0)]
    graph = h.make_graph(nodes, "cnn", [h.make_tensor_value_info("x", T.FLOAT, [1, 1, 6, 6])],
                         [h.make_tensor_value_info("cls", T.INT64, [1])], inits)
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])


@pytest.mark.parametrize("qdq", [False, True])
def test_onnx_cnn_matches_onnxruntime(qdq):
    ort = pytest.importorskip("onnxruntime")
    rng = np.random.RandomState(1)
    model = _onnx_cnn(rng, pad=0, qdq=qdq)
    x = rng.randn(40, 36).astype(np.float32)
    graph = graph_from_onnx(model)
    assert graph.in_shape == (1, 6, 6) and isinstance(graph.layers[-1], ml.Argmax)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ref = np.concatenate([sess.run(None, {"x": row.reshape(1, 1, 6, 6)})[0] for row in x])
    assert np.array_equal(graph.predict(x), ref)
    qm = ml.from_onnx(model, x)
    assert np.mean(qm.predict_int(x) == ref) > 0.8


def test_onnx_errors():
    from onnx import TensorProto as T
    from onnx import helper as h

    def one(op, **kw):
        g = h.make_graph([h.make_node(op, ["x"], ["y"], **kw)], "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 4])],
                         [h.make_tensor_value_info("y", T.FLOAT, [1, 4])])
        return h.make_model(g)

    for op in ("Softplus", "QLinearConv"):
        with pytest.raises(ml.UnsupportedLayer, match=op):
            graph_from_onnx(one(op))


# ---- PyTorch model files: .pt2 (torch.export.save), state_dict .pt, .safetensors ----------------------------------

def _torch_models():
    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(0)
    cnn = nn.Sequential(nn.Unflatten(1, (1, 6, 6)), nn.Conv2d(1, 2, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                        nn.Linear(2 * 2 * 2, 3))
    mlp = nn.Sequential(nn.Linear(5, 4), nn.ReLU(), nn.Linear(4, 3))
    rng = np.random.RandomState(1)
    return torch, {"cnn": (cnn, rng.randn(8, 36)), "mlp": (mlp, rng.randn(8, 5))}


def _module_text(qm, tmp_path, name):
    path = tmp_path / f"{name}.py"
    qm.write(str(path), top_name="m")
    return path.read_text()


@pytest.mark.parametrize("kind", ["cnn", "mlp"])
@pytest.mark.parametrize("source", ["pt2", "exported", "state_dict", "safetensors"])
def test_torch_model_files_match_direct_import(tmp_path, kind, source):
    torch, models = _torch_models()
    model, x = models[kind]
    model.eval()
    direct = ml.from_torch(model, x)
    row = torch.as_tensor(x[:1], dtype=torch.float32)
    kwargs = {}
    if source in ("pt2", "exported"):
        with torch.no_grad():
            ep = torch.export.export(model, (row,))
        if source == "pt2":
            torch.export.save(ep, str(tmp_path / "m.pt2"))
            arg = tmp_path / "m.pt2"
        else:
            arg = ep
    else:
        arg = copy.deepcopy(model)         # same architecture, weights zeroed: only the file can supply them
        for p in arg.parameters():
            torch.nn.init.zeros_(p)
        if source == "state_dict":
            torch.save(model.state_dict(), tmp_path / "w.pt")
            kwargs["weights"] = tmp_path / "w.pt"
        else:
            pytest.importorskip("safetensors")
            from safetensors.torch import save_file

            save_file(model.state_dict(), str(tmp_path / "w.safetensors"))
            kwargs["weights"] = str(tmp_path / "w.safetensors")
    qm = ml.from_torch(arg, x, **kwargs)
    assert _module_text(qm, tmp_path, "a") == _module_text(direct, tmp_path, "b")
    assert (qm.predict_int(x) == direct.predict_int(x)).all()


def test_torch_exported_image_input_needs_no_input_shape(tmp_path):
    torch, models = _torch_models()
    model, x = models["cnn"]
    direct = ml.from_torch(model[1:], x, input_shape=(1, 6, 6))
    with torch.no_grad():
        ep = torch.export.export(model[1:], (torch.zeros(1, 1, 6, 6),))
    qm = ml.from_torch(ep, x)
    assert _module_text(qm, tmp_path, "a") == _module_text(direct, tmp_path, "b")
    with pytest.raises(ValueError, match="differs"):
        ml.from_torch(ep, x, input_shape=(2, 3, 6))


def test_torch_model_file_errors(tmp_path):
    torch, models = _torch_models()
    model, x = models["mlp"]
    with torch.no_grad():
        ep = torch.export.export(model, (torch.zeros(1, 5),))
    torch.export.save(ep, str(tmp_path / "m.pt2"))
    (tmp_path / "w.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="expected .safetensors"):
        ml.from_torch(model, x, weights=tmp_path / "w.bin")
    with pytest.raises(ValueError, match="weights= is for an nn.Module"):
        ml.from_torch(tmp_path / "m.pt2", x, weights=tmp_path / "w.pt")
    with pytest.raises(ValueError, match="weights= is for an nn.Module"):
        ml.from_torch(ep, x, weights=tmp_path / "w.pt")
    with pytest.raises(ValueError, match="does not match"):      # exported on 5 features, calibrated on 4
        ml.from_torch(ep, x[:, :4])
    torch.save(model, tmp_path / "whole.pt")                     # a whole pickled model is refused, not unpickled
    with pytest.raises(ValueError, match="weights_only=False"):
        ml.from_torch(model, x, weights=tmp_path / "whole.pt")
    bad = {k: v for k, v in model.state_dict().items() if not k.startswith("2.")}
    torch.save(bad, tmp_path / "missing.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        ml.from_torch(model, x, weights=tmp_path / "missing.pt")
    other = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    torch.save(other.state_dict(), tmp_path / "shape.pt")
    with pytest.raises(RuntimeError, match="size mismatch"):
        ml.from_torch(model, x, weights=tmp_path / "shape.pt")
