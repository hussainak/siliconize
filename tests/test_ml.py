# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
"""siliconize.ml: model import, integer quantization, code generation and verification.

Framework-specific tests are skipped when PyTorch / TensorFlow / JAX are not installed; the
quantization math and code generation are tested with NumPy-only models, and the committed
generated modules (examples/ml/*_fpga.py) are compiled and simulated without any framework.
"""

import importlib.util
import itertools
import random
from fractions import Fraction
from pathlib import Path

import pytest

from benchmarks import harness
from siliconize.frontend import compile_file
from siliconize.testbench import emit_testbench, generate_inputs, golden_outputs, vector_file
from siliconize.tools import find_verilator, find_yosys, lint, simulate, synthesize
from siliconize.verilog import emit_verilog

np = pytest.importorskip("numpy")

import siliconize.ml as ml  # noqa: E402
from siliconize.ml import codegen  # noqa: E402
from siliconize.ml.quantize import quantize_input_array  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ML_EXAMPLES = ROOT / "examples" / "ml"
FRAMEWORKS = ["torch", "keras", "jax", "onnx", "sklearn", "tflite"]

needs_sim = pytest.mark.skipif(find_verilator() is None, reason="verilator not installed")
needs_yosys = pytest.mark.skipif(find_yosys() is None, reason="yosys not installed")


def _load(path: Path, name: str | None = None):
    spec = importlib.util.spec_from_file_location(name or f"_ml_test_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _random_graph(seed=0, sizes=(4, 8, 3), relu_last=False):
    rng = np.random.RandomState(seed)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(ml.Dense(rng.randn(b, a), rng.randn(b)))
        if i < len(sizes) - 2 or relu_last:
            layers.append(ml.ReLU())
    return ml.ModelGraph(layers, sizes[0]), rng


def _generate(tmp_path, qm, top="net", **kwargs):
    path = tmp_path / f"{top}.py"
    qm.write(path, top, **kwargs)
    return path, _load(path)


def _check_module_matches(qm, mod, top, n=1500, seed=1, outputs="both"):
    """The generated Python == QuantizedModel.forward_int on random int8 inputs (+ extremes)."""
    rng = np.random.RandomState(seed)
    lo, hi = (0, qm.input_ids - 1) if qm.input_ids else (-128, 127)       # token ids or int8 features
    q = rng.randint(lo, hi + 1, size=(n, qm.in_features))
    q = np.vstack([q, np.full(qm.in_features, lo), np.full(qm.in_features, hi), np.zeros(qm.in_features, int)])
    ref, scores = qm.forward_int(q), qm.forward_int(q, scores=True)     # the class is the argmax of the scores
    fn = getattr(mod, top)
    for row, r, sc in zip(q, ref, scores):
        out = fn([int(v) for v in row])                      # one Array[SInt[8], n] argument
        values = [int(v) for v in r]
        cls = int(np.argmax(sc))
        expected = {"both": (values, cls), "logits": values, "class": cls}[outputs]
        assert out == expected, (row, out, expected)


# -- quantization math (no framework) ------------------------------------------------------
@pytest.mark.parametrize("bits", [8, 15, 16, 24])
def test_quantize_multiplier(bits):
    rng = random.Random(bits)
    reals = [rng.uniform(1e-6, 4.0) for _ in range(500)] + [0.5, 1.0, 1.5, 2.0 ** -20, 3.999]
    for real in reals:
        m, n = ml.quantize_multiplier(real, bits)
        assert n >= 1
        assert (1 << (bits - 1)) <= m <= (1 << bits) or n == 1
        assert abs(m / (1 << n) - real) <= real * 2.0 ** -(bits - 1)
    with pytest.raises(ValueError):
        ml.quantize_multiplier(0.0)
    with pytest.raises(ValueError):
        ml.quantize_multiplier(-1.0)


def test_requantize_is_round_half_up_for_negative_values():
    """(acc*m + 2**(n-1)) >> n == floor(acc*m/2**n + 1/2) exactly, including ties and negatives."""
    assert ml.requantize(-3, 1, 1) == -1      # -1.5 -> -1 (half up), not -2
    assert ml.requantize(3, 1, 1) == 2        #  1.5 ->  2
    assert ml.requantize(-5, 1, 2) == -1      # -1.25 -> -1
    assert ml.requantize(-7, 1, 2) == -2      # -1.75 -> -2
    rng = random.Random(0)
    for _ in range(5000):
        acc = rng.randint(-(1 << 24), 1 << 24)
        m = rng.randint(1, 1 << 15)
        n = rng.randint(1, 40)
        exact = Fraction(acc * m, 1 << n) + Fraction(1, 2)
        assert ml.requantize(acc, m, n) == exact.numerator // exact.denominator


def test_input_quantization():
    q = quantize_input_array([0.0, 0.1, 0.124, 0.125, -0.125, -0.126, 100.0, -100.0], 0.25)   # exact ties
    assert q.tolist() == [0, 0, 0, 1, 0, -1, 127, -128]   # half up: 0.5 -> 1, -0.5 -> 0


def test_quantized_model_tracks_float_model():
    graph, rng = _random_graph(0)
    x = rng.randn(500, 4) * 2
    qm = ml.from_graph(graph, x)
    assert np.mean(qm.predict_int(x) == graph.predict(x)) > 0.97
    rel = np.abs(qm.logits_float(x) - graph.forward(x)).max() / np.abs(graph.forward(x)).max()
    assert rel < 0.05
    # per-tensor works too, but per-channel must not be worse by much
    qt = ml.from_graph(graph, x, per_channel=False)
    assert np.mean(qt.predict_int(x) == graph.predict(x)) > 0.9


def test_fold_input_normalization():
    graph, rng = _random_graph(1)
    mean, std = rng.randn(4), rng.rand(4) + 0.5
    x = rng.randn(50, 4) * 3 + 1
    folded = graph.fold_input_normalization(mean, std)
    assert np.allclose(folded.forward(x), graph.forward((x - mean) / std))
    assert "folded" in folded.notes[0]


@pytest.mark.parametrize("layers, message", [
    ([ml.Dense(np.ones((3, 4))), ml.Argmax(), ml.ReLU()], "Argmax must be the last"),
    ([ml.Dense(np.ones((3, 5)))], "expects 5 inputs"),
    ([ml.ReLU()], "no Dense"),
])
def test_unsupported_graphs(layers, message):
    with pytest.raises(ml.UnsupportedLayer, match=message):
        ml.ModelGraph(layers, 4)


# -- generated module == integer reference == siliconize IR ---------------------------------------
@pytest.mark.parametrize("variant", ["mlp", "deep_linear_hidden", "relu_out_argmax", "leading_relu"])
def test_generated_module_is_exact(tmp_path, variant):
    rng = np.random.RandomState(3)
    if variant == "mlp":
        layers = [ml.Dense(rng.randn(8, 4), rng.randn(8)), ml.ReLU(), ml.Dense(rng.randn(3, 8), rng.randn(3))]
    elif variant == "deep_linear_hidden":    # hidden layer without ReLU: clamp to [-128, 127]
        layers = [ml.Dense(rng.randn(6, 4), rng.randn(6)), ml.Dense(rng.randn(5, 6)), ml.ReLU(),
                  ml.Dense(rng.randn(2, 5), rng.randn(2))]
    elif variant == "relu_out_argmax":
        layers = [ml.Dense(rng.randn(5, 4), rng.randn(5)), ml.ReLU(), ml.Dense(rng.randn(4, 5), rng.randn(4)),
                  ml.ReLU(), ml.Argmax()]
    else:
        layers = [ml.ReLU(), ml.Dense(rng.randn(3, 4), rng.randn(3))]
    graph = ml.ModelGraph(layers, 4)
    x = rng.randn(300, 4)
    qm = ml.from_graph(graph, x)
    path, mod = _generate(tmp_path, qm)
    _check_module_matches(qm, mod, "net")
    # host-side helpers agree with the QuantizedModel
    assert [mod.quantize_input(r) for r in x[:50]] == qm.quantize_input(x[:50]).tolist()
    assert [mod.predict(r) for r in x[:50]] == qm.predict_int(x[:50]).tolist()
    # siliconize compiles it without width warnings, and its IR is bit-exact with the Python
    hw, compiler = compile_file(path)
    assert hw.warnings == [] and hw.name == "net"
    inputs, _ = generate_inputs(hw, 400, seed=5)
    expected = golden_outputs(mod.net, hw, inputs)
    for args, exp in zip(inputs, expected):
        got = hw.interpret(*args)
        assert (got if isinstance(got, tuple) else (got,)) == exp


@pytest.mark.parametrize("outputs", ["logits", "class"])
def test_output_modes(tmp_path, outputs):
    graph, rng = _random_graph(4, (3, 5, 4))
    qm = ml.from_graph(graph, rng.randn(200, 3))
    path, mod = _generate(tmp_path, qm, outputs=outputs)
    _check_module_matches(qm, mod, "net", n=400, outputs=outputs)
    hw, _ = compile_file(path)
    assert hw.warnings == []
    assert len(hw.outputs) == (4 if outputs == "logits" else 1)


def test_constant_products_are_the_compilers_choice(tmp_path):
    """The generated source has plain `*`; the compiler makes the int8 weight products shifts and adds."""
    graph, rng = _random_graph(0)
    qm = ml.from_graph(graph, rng.randn(200, 4))
    path, _ = _generate(tmp_path, qm)
    assert "_times" not in path.read_text() and "w * x" in path.read_text()
    hw, _ = compile_file(path)
    kept = [n for n in hw.live_nodes() if n.op == "mul"]
    assert all(abs(next(a for a in n.args if a.is_const).attrs["value"]) >= 2**8 for n in kept)  # only requantizers


def test_bad_codegen_arguments():
    graph, rng = _random_graph(0)
    qm = ml.from_graph(graph, rng.randn(20, 4))
    with pytest.raises(ValueError):
        qm.to_siliconize_source("net", outputs="probabilities")
    with pytest.raises(ValueError):
        qm.to_siliconize_source("_private")


@needs_sim
def test_generated_module_hardware_simulation(tmp_path):
    """Full siliconize flow on a freshly generated module: compile, lint, RTL simulation."""
    graph, rng = _random_graph(7, (4, 6, 3))
    qm = ml.from_graph(graph, rng.randn(200, 4))
    path, mod = _generate(tmp_path, qm)
    _simulate_module(tmp_path, path)


def _simulate_module(tmp_path, path, vectors=600, options=None):
    hw, compiler = compile_file(path, None, options)
    assert hw.warnings == []
    inputs, _ = generate_inputs(hw, vectors, seed=11)
    outputs = golden_outputs(getattr(compiler.module, hw.name), hw, inputs)
    (tmp_path / "d.v").write_text(emit_verilog(hw))
    (tmp_path / "v.hex").write_text(vector_file(hw, inputs, outputs))
    (tmp_path / "tb.v").write_text(emit_testbench(hw, len(inputs), "v.hex"))
    assert lint(tmp_path, "d.v", hw.name).ok
    result = simulate(tmp_path, "d.v", "tb.v", hw.name, "verilator")
    assert result.ok, result.output[-2000:]
    return hw


# -- the committed examples (no framework needed) ---------------------------------------------
@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_committed_example_runs_as_python(fw):
    from siliconize.ml.datasets import iris_split

    mod = _load(ML_EXAMPLES / f"iris_{fw}_fpga.py")
    _, _, x_test, y_test = iris_split()
    assert [list(f) for f, _ in mod.EXAMPLES] == x_test.tolist()
    acc = np.mean([mod.predict(f) == y for f, y in mod.EXAMPLES])
    assert acc >= 0.9
    values, cls = getattr(mod, f"iris_{fw}")(mod.quantize_input(mod.EXAMPLES[0][0]))
    assert len(values) == 3 and cls == max(range(3), key=lambda j: (values[j], -j))


@needs_sim
@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_committed_example_hardware_simulation(tmp_path, fw):
    hw = _simulate_module(tmp_path, ML_EXAMPLES / f"iris_{fw}_fpga.py")
    assert [str(n.attrs["type"]) for n in hw.inputs] == ["SInt[8]"] * 4


@needs_yosys
def test_committed_example_fits_xc6slx9(tmp_path):
    path = ML_EXAMPLES / "iris_torch_fpga.py"
    hw, _ = compile_file(path)
    (tmp_path / "d.v").write_text(emit_verilog(hw))
    r = synthesize(tmp_path, "d.v", hw.name, "spartan6")
    assert r.ok, r.summary
    counts = {k: int(v) for v, k in (item.split(" ", 1) for item in r.summary.split(", "))}
    luts = sum(v for k, v in counts.items() if k.startswith("LUT"))
    assert counts.get("DSP48A1", 0) <= 16 and luts <= 5720, r.summary


# -- the committed examples as built for the Mojo (--clock 50MHz): the vendor-tool chain -----------
def _built(fw, out_dir):
    """The way scripts/hw_regress.py builds it: pipelined to 80 MHz (margin for the board wrapper at 50); golden vectors from the Python."""
    return harness.build(ML_EXAMPLES / f"iris_{fw}_fpga.py", f"iris_{fw}", name=f"iris_{fw}", clock=80, out_dir=out_dir)


@needs_sim
@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_committed_example_pipelined_rtl_matches_python(tmp_path, fw):
    lint_result, sim = harness.rtl(_built(fw, tmp_path))
    assert lint_result.ok, lint_result.summary
    assert sim.ok, sim.summary


@needs_yosys
@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_committed_example_pipelined_fits_xc6slx9(tmp_path, fw):
    r = harness.resources(_built(fw, tmp_path))
    assert r["LUT"] <= 5720 and r["DSP"] <= 16, r


@pytest.mark.heavy
@pytest.mark.skipif(harness.needs_ise is not None, reason=str(harness.needs_ise))
@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_committed_example_ise_netlist_matches_python(ise_dir, fw):
    r = harness.netlist(_built(fw, ise_dir))
    assert r.ok, r.summary


@pytest.mark.heavy
@pytest.mark.skipif(harness.needs_ise_timing is not None, reason=str(harness.needs_ise_timing))
@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_committed_example_ise_timing_met_at_50mhz(ise_dir, fw):
    r = harness.ise_timing(_built(fw, ise_dir), 50.0)
    assert r.report is not None, r.summary
    assert r.ok, r.summary


# -- framework front ends ----------------------------------------------------------------------
def _train_script(fw):
    return _load(ML_EXAMPLES / f"train_{fw}.py", f"_ml_train_{fw}")


def _check_training_run(results, importer_tol=1e-4):
    assert results["importer_max_abs_diff"] < importer_tol
    for split in ("train", "test"):
        r = results[split]
        assert r["importer_agreement"] == 1.0
        assert r["float_accuracy"] >= 0.9 and r["int_accuracy"] >= 0.9
        assert r["agreement"] >= 0.95


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_training_script_end_to_end(tmp_path, fw):
    for module in {"torch": ["torch"], "keras": ["tensorflow"], "jax": ["jax"], "onnx": ["torch", "onnx", "onnxruntime"], "sklearn": ["sklearn"],
              "tflite": ["tensorflow"]}[fw]:
        pytest.importorskip(module)
    out = tmp_path / f"iris_{fw}_fpga.py"
    results = _train_script(fw).main(out)
    _check_training_run(results, 0.25 if fw == "tflite" else 1e-4)    # tflite: the framework logits are int8 kernels
    mod = _load(out)
    hw, _ = compile_file(out)
    assert hw.warnings == []
    inputs, _ = generate_inputs(hw, 300, seed=2)
    assert golden_outputs(getattr(mod, f"iris_{fw}"), hw, inputs) == [
        tuple(v if isinstance(v, tuple) else (v,)) for v in (hw.interpret(*a) for a in inputs)]


def test_torch_frontend_variants():
    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(0)

    class Manual(nn.Module):                         # parameters + F.relu + matmul written by hand
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(5, 3))
            self.b1 = nn.Parameter(torch.randn(5))
            self.out = nn.Linear(5, 2, bias=False)
            self.drop = nn.Dropout(0.5)

        def forward(self, x):
            h = torch.relu(x @ self.w1.T + self.b1)
            return self.out(self.drop(h))

    x = np.random.RandomState(0).randn(64, 3)
    for model in (Manual(), nn.Sequential(nn.Flatten(), nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))):
        model.eval()
        qm = ml.from_torch(model, x)
        with torch.no_grad():
            ref = model(torch.tensor(x, dtype=torch.float32)).double().numpy()
        assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-5)
        assert np.mean(qm.predict_int(x) == ref.argmax(1)) >= 0.9


def test_torch_frontend_errors():
    torch = pytest.importorskip("torch")
    from torch import nn

    x = np.zeros((4, 3))
    cases = [
        (nn.Sequential(nn.Linear(3, 4), nn.Softplus(), nn.Linear(4, 2)), "softplus"),
    ]
    for model, message in cases:
        with pytest.raises(ml.UnsupportedLayer, match=message):
            ml.from_torch(model, x)
    conv = nn.Sequential(nn.Unflatten(1, (1, 8)), nn.Conv1d(1, 2, 3, dilation=2), nn.Flatten(), nn.Linear(8, 2))
    with pytest.raises(ml.UnsupportedLayer, match="dilation"):
        ml.from_torch(conv, np.zeros((2, 8)))


def test_keras_frontend_errors_and_variants():
    pytest.importorskip("tensorflow")
    import keras

    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.Input(shape=(3,)), keras.layers.Dense(4), keras.layers.ReLU(),
                              keras.layers.Dropout(0.3), keras.layers.Dense(2, use_bias=False)])
    x = np.random.RandomState(1).randn(32, 3)
    qm = ml.from_keras(model, x)
    assert np.allclose(qm.float_graph.forward(x), model.predict(x, verbose=0), atol=1e-5)
    bad = keras.Sequential([keras.Input(shape=(3,)), keras.layers.Dense(4, activation="softplus")])
    with pytest.raises(ml.UnsupportedLayer, match="softplus"):
        ml.from_keras(bad, x)
    bad = keras.Sequential([keras.Input(shape=(3,)), keras.layers.Dense(4), keras.layers.LayerNormalization(axis=[1, -1])])
    with pytest.raises(ml.UnsupportedLayer, match="LayerNormalization"):
        ml.from_keras(bad, x)


def test_jax_frontend_errors_and_variants():
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp

    rng = np.random.RandomState(0)
    params = {"w": rng.randn(5, 3).astype(np.float32), "b": rng.randn(5).astype(np.float32),
              "v": rng.randn(2, 5).astype(np.float32)}

    @jax.jit
    def column_style(p, x):                          # W @ x on a single vector, jnp.maximum as ReLU
        return p["v"] @ jnp.maximum(p["w"] @ x + p["b"], 0.0)

    x = rng.randn(40, 3)
    qm = ml.from_jax(column_style, params, x, example_x=x[0])
    assert qm.in_features == 3
    ref = np.stack([np.asarray(column_style(params, jnp.asarray(r, dtype=jnp.float32))) for r in x])
    assert np.allclose(qm.float_graph.forward(x), ref, atol=1e-4)

    def with_argmax(p, x):
        return jnp.argmax(jax.nn.relu(x @ p["w"].T + p["b"]) @ p["v"].T, axis=-1)

    qm = ml.from_jax(with_argmax, params, x)
    assert qm.argmax and np.mean(qm.predict_int(x) == np.asarray(with_argmax(params, x))) >= 0.9

    qm = ml.from_jax(lambda p, x: jnp.tanh(x @ p["w"].T), params, x)      # a table after the last Dense layer
    assert isinstance(qm.stages[-1], ml.QLut)
    # a skip connection is a graph (see tests/test_ml_graph_ops.py)
    skip = ml.from_jax(lambda p, x: jax.nn.relu(x @ p["w"].T) @ p["v"].T + x[:, :2], params, x)
    assert skip.float_graph.is_dag
