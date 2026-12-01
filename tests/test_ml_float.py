# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml float inference (M14.7): ``weight_format="float16" | "bfloat16" | "float32"`` on the import functions.

Chain: ModelGraph -> FloatModel (NumPy reference) -> generated Python module over Float types (the golden model) ->
siliconize IR -> Verilator RTL, on the Iris MLP (scikit-learn) and a small CNN; the digits CNN (PyTorch) checks the
NumPy reference against the generated module and the accuracy report.
"""

import importlib.util
import sys
import warnings
from pathlib import Path

import pytest

from benchmarks import harness
from siliconize import floats
from siliconize.board_design import board_defaults
from siliconize.tools import find_verilator

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import floatmodel, layout, report  # noqa: E402
from siliconize.ml.datasets import iris_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples" / "ml"))
needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
FORMATS = ["float16", "bfloat16", "float32"]
_cache: dict = {}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _iris():
    if "iris" not in _cache:
        pytest.importorskip("sklearn")
        import train_sklearn

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _cache["iris"] = (train_sklearn.train(), train_sklearn)
    pipe, mod = _cache["iris"]
    return pipe, mod, iris_split()


def _small_cnn(seed=3):
    """1x4x4 -> Conv(1 -> 2, 3x3, padding 1) -> ReLU -> MaxPool(2) -> Flatten -> Dense(8 -> 3)."""
    rng = np.random.RandomState(seed)
    layers = [ml.Conv2D(rng.randn(2, 1, 3, 3) * 0.6, rng.randn(2) * 0.3, padding=1), ml.ReLU(), ml.MaxPool((2, 2)),
              ml.Flatten(), ml.Dense(rng.randn(3, 8) * 0.5, rng.randn(3) * 0.2)]
    return ml.ModelGraph(layers, 16, in_shape=(1, 4, 4)), rng.randn(40, 16) * 2


# -- the number format ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", FORMATS)
def test_round_to_equals_the_hardware_conversion(fmt):
    e, m, _ = floatmodel.FORMATS[fmt]
    t = floats.FloatType(e, m)
    rng = np.random.RandomState(0)
    vals = np.concatenate([rng.randn(300) * 10.0 ** rng.randint(-12, 6, 300), [0.0, -0.0, 65504.0, 65519.9, 65520.0, 1e39,
                                                                               6e-8, 3e-8, 1e-45, np.inf, -np.inf]])
    ref = [float(t(float(v))) for v in vals]                       # the compiler's own float64 -> format conversion
    got = floatmodel.round_to(vals, e, m)
    assert [float(g) for g in got] == ref


# -- options -------------------------------------------------------------------------------------------------
def test_weight_format_excludes_weight_bits_and_int8_stays_default():
    g = ml.ModelGraph([ml.Dense(np.random.RandomState(0).randn(3, 4)), ml.ReLU(),
                       ml.Dense(np.random.RandomState(1).randn(2, 3))], 4)
    x = np.random.RandomState(2).randn(50, 4)
    for bits in (4, 8):
        with pytest.raises(ValueError, match="exclusive"):
            ml.from_graph(g, x, weight_bits=bits, weight_format="float16")
    with pytest.raises(ValueError, match="weight_format must be"):
        ml.from_graph(g, x, weight_format="float8")
    assert isinstance(ml.from_graph(g, x), ml.QuantizedModel) and ml.from_graph(g, x).weight_bits == 8
    assert ml.from_graph(g, x).to_siliconize_source("n") == ml.from_graph(g, x, weight_bits=8).to_siliconize_source("n")
    assert isinstance(ml.from_graph(g, x, weight_format="bfloat16"), ml.FloatModel)


def test_unsupported_layers_are_refused_by_name():
    rng = np.random.RandomState(0)
    for layer, word in ((ml.Activation("sigmoid"), "Activation"), (ml.Softmax(), "Softmax"), (ml.LayerNorm(np.ones(3)), "LayerNorm")):
        g = ml.ModelGraph([ml.Dense(rng.randn(3, 4)), layer, ml.Dense(rng.randn(2, 3))], 4)
        with pytest.raises(ml.UnsupportedLayer, match=rf"layer 1 .*{word}.*weight_format='float16'"):
            ml.from_graph(g, rng.randn(5, 4), weight_format="float16")


# -- the MLP ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", FORMATS)
def test_iris_python_module_equals_the_numpy_reference(fmt, tmp_path):
    pipe, tr, (xt, yt, xe, ye) = _iris()
    fm = ml.from_sklearn(pipe, xt, weight_format=fmt)
    mod = _load(fm.write(tmp_path / "net.py", "net"), f"_float_{fmt}")
    T = getattr(mod, fm.type_name)
    rows = np.vstack([xe, xt[:30], np.zeros(4), np.full(4, 1e3), np.full(4, -1e3)])
    ref, cls = fm.forward(rows), fm.predict(rows)
    for row, r, c in zip(rows, ref, cls):
        out = mod.net(*[T(float(f)) for f in row])
        assert [float(v) for v in out[:-1]] == list(r) and int(out[-1]) == c
        assert mod.predict(list(row)) == c


@pytest.mark.parametrize("fmt", ["float16", "bfloat16"])
def test_iris_accuracy_report(fmt):
    pipe, tr, (xt, yt, xe, ye) = _iris()
    fm = ml.from_sklearn(pipe, xt, weight_format=fmt)
    text, rows = report.float_format_report(fm, xt, {"train": (xt, yt), "test": (xe, ye)}, lambda x: tr.float_logits(pipe, x))
    print(f"\n{text}")
    test = rows["test"]
    assert test[fmt]["agreement"] >= 0.95 and test["int8"]["agreement"] >= 0.95
    assert test[fmt]["int_accuracy"] >= test[fmt]["float_accuracy"] - 0.07
    assert f"float inference ({fmt}".lower() in text.lower() and "int8" in text


@needs_sim
@pytest.mark.parametrize("fmt", ["float16", "bfloat16"])
def test_iris_rtl_is_bit_exact_with_python(fmt, tmp_path):
    pipe, _, (xt, *_) = _iris()
    path = ml.from_sklearn(pipe, xt, weight_format=fmt).write(tmp_path / "net.py", "net")
    b = harness.build(path, "net", options=board_defaults("mojo_v3"), clock=50, vectors=6, out_dir=tmp_path / "b")
    lint_result, sim = harness.rtl(b)
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


def test_op_counts_and_weight_accounting():
    pipe, _, (xt, *_) = _iris()
    fm = ml.from_sklearn(pipe, xt, weight_format="float16")
    assert fm.op_counts() == {"mul": 56, "add": 56, "cmp": 8 + 2} and fm.n_weights == 56
    assert fm.weight_bits == 16 and ml.from_sklearn(pipe, xt, weight_format="float32").weight_bits == 32
    dev = {"ram_block_bits": 16384}
    assert fm.weight_ram_bits(dev) == 2 * 16384        # one block per layer


# -- the CNN ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", FORMATS)
def test_small_cnn_python_module_equals_the_numpy_reference(fmt, tmp_path):
    g, x = _small_cnn()
    fm = ml.from_graph(g, x, weight_format=fmt)
    mod = _load(fm.write(tmp_path / "net.py", "net"), f"_cnn_{fmt}")
    T = getattr(mod, fm.type_name)
    ref, cls = fm.forward(x), fm.predict(x)
    for row, r, c in zip(x, ref, cls):
        out = mod.net(*[T(float(f)) for f in row])
        assert [float(v) for v in out[:-1]] == list(r) and int(out[-1]) == c


@needs_sim
def test_small_cnn_float16_rtl_is_bit_exact_with_python(tmp_path):
    g, x = _small_cnn()
    path = ml.from_graph(g, x, weight_format="float16").write(tmp_path / "net.py", "net")
    b = harness.build(path, "net", options=board_defaults("mojo_v3"), clock=50, vectors=4, out_dir=tmp_path / "b")
    lint_result, sim = harness.rtl(b)
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


def test_digits_cnn_module_equals_reference_and_accuracy(tmp_path):
    pytest.importorskip("torch")
    import torch
    import train_ocr8_torch

    from siliconize.ml.datasets import digits_split

    xt, yt, xe, ye = digits_split()
    model = train_ocr8_torch.train()

    def float_logits(x):
        with torch.no_grad():
            return model(torch.tensor(x / 16, dtype=torch.float32)).double().numpy()

    for fmt in ("float16", "bfloat16"):
        fm = ml.from_torch(model, xt, normalize=(0.0, 16.0), weight_format=fmt)
        text, rows = report.float_format_report(fm, xt, {"test": (xe, ye)}, float_logits)
        print(f"\n{text}")
        assert rows["test"][fmt]["agreement"] >= 0.97 and rows["test"][fmt]["int_accuracy"] >= 0.90
        mod = _load(fm.write(tmp_path / f"{fmt}.py", "net"), f"_digits_{fmt}")
        T = getattr(mod, fm.type_name)
        for row, r, c in zip(xe[:6], fm.forward(xe[:6]), fm.predict(xe[:6])):
            out = mod.net(*[T(float(f)) for f in row])
            assert [float(v) for v in out[:-1]] == list(r) and int(out[-1]) == c


# -- fit ---------------------------------------------------------------------------------------------------------
def test_a_model_that_cannot_fit_is_reported_and_the_format_is_not_changed(tmp_path):
    pipe, _, (xt, *_) = _iris()
    fm = ml.from_sklearn(pipe, xt, weight_format="float16")
    est = fm.fit_estimate("xc6slx9")
    assert est["luts"] == 56 * 302 + 56 * 238 and est["dsp"] == 56 and not est["fits"]
    with pytest.raises(ml.ModelDoesNotFit, match=r"does not fit xc6slx9.*at least 30240 LUTs.*not changed"):
        fm.write(tmp_path / "net.py", "net", device="xc6slx9")
    assert not (tmp_path / "net.py").exists()
    assert fm.weight_format == "float16"
    big = layout.DEFAULT_DEVICE                          # the largest known device holds it
    assert fm.fit_estimate(big)["fits"] and fm.write(tmp_path / "ok.py", "net", device=big)


def test_small_float_model_fits_and_header_reports_the_cost(tmp_path):
    g = ml.ModelGraph([ml.Dense(np.random.RandomState(0).randn(2, 3)), ml.ReLU(), ml.Dense(np.random.RandomState(1).randn(2, 2))], 3)
    fm = ml.from_graph(g, np.zeros((2, 3)), weight_format="bfloat16")
    text = fm.write(tmp_path / "net.py", "net", device="xc6slx9").read_text()
    assert "Cost      : 10 multiplies, 10 adds" in text and "from siliconize import BFloat16, UInt" in text
