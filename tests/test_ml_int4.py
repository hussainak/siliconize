# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml 4-bit weights (M13.7): ``weight_bits=4`` on every import function.

Chain: framework float model -> ModelGraph -> int4 QuantizedModel (NumPy) -> generated Python -> siliconize IR ->
Verilator RTL, on the Iris MLP and the digits CNN from two front ends each (scikit-learn / ONNX, PyTorch / ONNX).
"""

import importlib.util
import sys
import warnings
from pathlib import Path

import pytest

from benchmarks import harness
from siliconize.board_design import board_defaults
from siliconize.tools import find_verilator, find_yosys

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("sklearn")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import report  # noqa: E402
from siliconize.ml.datasets import digits_split, iris_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples" / "ml"))
needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")

CASES = ["iris_sklearn", "iris_onnx", "digits_torch", "digits_onnx"]
_cache: dict = {}


def _onnx_file(directory, module, name, example):
    import torch

    path = directory / f"{name}.onnx"
    torch.onnx.export(module, example, str(path), input_names=["x"], output_names=["y"], dynamo=False, opset_version=13)
    return path


def _ort(path, shape):
    """Float logits of the ONNX file for rows (the exported batch is one)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return lambda x: np.concatenate([sess.run(None, {"x": np.asarray(r, dtype=np.float32).reshape(shape)})[0]
                                     for r in x]).astype(np.float64)


def _case(name, directory):
    """(float_logits, build(weight_bits) -> QuantizedModel, (x_train, y_train, x_test, y_test)), trained once."""
    if name in _cache:
        return _cache[name]
    import torch

    if name.startswith("iris"):
        split = iris_split()
        import train_sklearn

        pipe = train_sklearn.train()
        if name == "iris_sklearn":
            out = (lambda x: train_sklearn.float_logits(pipe, x),
                   lambda bits: ml.from_sklearn(pipe, split[0], weight_bits=bits), split)
        else:
            scaler, mlp = (s for _, s in pipe.steps)
            hidden = mlp.hidden_layer_sizes[0]
            net = torch.nn.Sequential(torch.nn.Linear(4, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 3))
            with torch.no_grad():
                for lin, w, b in zip((net[0], net[2]), mlp.coefs_, mlp.intercepts_):
                    lin.weight.copy_(torch.tensor(w.T)), lin.bias.copy_(torch.tensor(b))
            import train_onnx

            raw = train_onnx.RawFeatures(net, scaler.mean_, scaler.scale_).eval()
            path = _onnx_file(directory, raw, name, torch.zeros(1, 4))
            out = (_ort(path, (1, 4)), lambda bits: ml.from_onnx(path, split[0], weight_bits=bits), split)
    else:
        import train_ocr8_torch

        split = digits_split()
        model = train_ocr8_torch.train()
        norm = (0.0, 16.0)
        if name == "digits_torch":
            def float_logits(x):
                with torch.no_grad():
                    return model(torch.tensor(x / 16, dtype=torch.float32)).double().numpy()

            out = (float_logits, lambda bits: ml.from_torch(model, split[0], normalize=norm, weight_bits=bits), split)
        else:
            path = _onnx_file(directory, model[1:], name, torch.zeros(1, 1, 8, 8))   # without the Unflatten
            raw = _ort(path, (1, 1, 8, 8))
            out = (lambda x: raw(x / 16),
                   lambda bits: ml.from_onnx(path, split[0], normalize=norm, input_shape=(1, 8, 8), weight_bits=bits),
                   split)
    _cache[name] = out
    return out


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("int4_models")


@pytest.fixture(params=CASES)
def case(request, models_dir):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (request.param,) + _case(request.param, models_dir)


def test_int4_weights_are_four_bit_and_accuracy_is_reported(case):
    name, float_logits, build, (xt, yt, xe, ye) = case
    q4 = build(4)
    text, rows = report.weight_bits_report(q4, xt, {"train": (xt, yt), "test": (xe, ye)}, float_logits)
    print(f"\n{name}\n{text}")
    assert q4.weight_bits == 4
    for st in q4.stages:
        if hasattr(st, "weight"):
            w = np.asarray(st.weight)
            assert w.min() >= -7 and w.max() <= 7 and np.abs(w).max() >= 4   # the 15 levels are used
    test = rows["test"]
    # int4 stays close to the float model and to int8 (the figures are in docs/ML.md)
    assert test["int4"]["agreement"] >= 0.80
    assert test["int4"]["int_accuracy"] >= test["int4"]["float_accuracy"] - 0.15
    assert test["int8"]["agreement"] >= test["int4"]["agreement"] - 0.05


def test_default_is_int8_and_unchanged():
    g = ml.ModelGraph([ml.Dense(np.random.RandomState(0).randn(3, 4)), ml.ReLU(),
                       ml.Dense(np.random.RandomState(1).randn(2, 3))], 4)
    x = np.random.RandomState(2).randn(50, 4)
    default, eight = ml.from_graph(g, x), ml.from_graph(g, x, weight_bits=8)
    assert default.weight_bits == 8
    assert default.to_siliconize_source("n") == eight.to_siliconize_source("n")
    assert "int8 weights" in default.to_siliconize_source("n")
    assert "int4 weights" in ml.from_graph(g, x, weight_bits=4).to_siliconize_source("n")
    with pytest.raises(ValueError, match="weight_bits"):
        ml.from_graph(g, x, weight_bits=9)


def test_generated_python_equals_integer_reference(case, tmp_path):
    name, _, build, (_, _, xe, _) = case
    q4 = build(4)
    path = tmp_path / "net.py"
    q4.write(path, "net")
    spec = importlib.util.spec_from_file_location(f"_int4_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    q = np.vstack([q4.quantize_input(xe[:20]), np.full(q4.in_features, 127), np.full(q4.in_features, -128)])
    for row, ref in zip(q, q4.forward_int(q)):
        assert mod.net([int(v) for v in row]) == (ref.tolist(), int(np.argmax(ref)))


@needs_sim
def test_int4_rtl_is_bit_exact_with_python(case, tmp_path):
    _, _, build, _ = case
    path = tmp_path / "net.py"
    build(4).write(path, "net")
    b = harness.build(path, "net", options=board_defaults("mojo_v3"), vectors=6, out_dir=tmp_path / "b")
    lint_result, sim = harness.rtl(b)
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


@needs_yosys
@pytest.mark.parametrize("name", ["iris_sklearn", "digits_torch"])
def test_int4_needs_fewer_luts_than_int8(name, models_dir, tmp_path):
    _, build, _ = _case(name, models_dir)
    luts = {}
    for bits in (8, 4):
        path = tmp_path / f"w{bits}.py"
        build(bits).write(path, "net")
        b = harness.build(path, "net", options=board_defaults("mojo_v3"), vectors=2, out_dir=tmp_path / f"b{bits}")
        luts[bits] = harness.resources(b)["LUT"]
    print(f"\n{name}: LUTs int8 {luts[8]}, int4 {luts[4]}")
    assert luts[4] < luts[8], luts
